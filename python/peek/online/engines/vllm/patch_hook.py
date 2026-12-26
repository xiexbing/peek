# Copyright 2026 Bing Xie
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""vllm integration: inject peek's pending-tree and (optionally) its LPM/CLPM
scheduler into the vllm v1 scheduler.

Gated by the same env vars as the sglang integration so benchmark drivers can
flip engines with a single export:

    PEEK_ONLINE_ENABLED=1   python -m vllm.entrypoints.openai.api_server ...   # eviction+sched
    PEEK_ONLINE_SCHEDULER=1 python -m vllm.entrypoints.openai.api_server ...   # sched only
    PEEK_ONLINE_CLPM=1      python -m vllm.entrypoints.openai.api_server ...   # cluster-LPM
    # no flags:      runs vanilla vllm

Integration surface (tested against vllm 0.36.0, v1 engine):

    Scheduler.__init__
        -> give the scheduler a BlockTree (its waiting requests as a radix tree
           of prefix-cache block hashes) and turn on vLLM's cache-aware reorder.
    Scheduler._reorder_waiting_by_cached_prefix
        -> peek's order instead of vLLM's windowed one. vLLM calls it after the
           running requests are scheduled, only on steps that may admit.
    Scheduler.schedule / add_request / finish_requests
        -> keep the BlockTree in sync with the waiting queue.
    BlockPool.get_new_blocks (PEEK_ONLINE_EVICTION=1)
        -> demand-aware victims, see below.

We hook by monkey-patching at module import time. Call sites:
    import peek.online.engines.vllm.patch_hook         # once per scheduler process
Or use scripts/peek_sitecustomize so the import fires before vllm instantiates
Scheduler, in the spawned engine-core process too.

Eviction: vllm takes the oldest free blocks. Peek scans the free queue from its
head and prefers blocks no waiting request needs; only when fewer than N such
blocks are within the scan cap does it take the lowest-priority needed ones (and
beyond that, stock's choice). `PEEK_ONLINE_EVICTION_SCAN_CAP` (default 4xN, min
256) bounds the per-call scan. vllm's block model has no ancestor walk, so each
mode scores a block by its own demand, depth and last access.
"""

from __future__ import annotations

import logging
import math
import os
import time as _time


def _flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes", "on")


# Legacy back-compat: PEEK_ONLINE_ENABLED=1 -> scheduler + (tried) eviction,
# PEEK_ONLINE_ENABLED=full -> same (no distinction on vllm since we have no LPM-full
# variant beyond peek_lpm).
_LEGACY = os.environ.get("PEEK_ONLINE_ENABLED", "").lower()
_LEGACY_ANY = _LEGACY in ("1", "true", "yes", "on", "full")

_EVICTION = _flag("PEEK_ONLINE_EVICTION") or _LEGACY_ANY
_SCHEDULER = (
    _flag("PEEK_ONLINE_SCHEDULER") or _LEGACY_ANY
    or _flag("PEEK_ONLINE_LPM") or _flag("PEEK_ONLINE_CLPM")
)
_PEEK_LPM = _flag("PEEK_ONLINE_LPM")
_PEEK_CLPM = _flag("PEEK_ONLINE_CLPM")
_PEEK_CLPM_AGE_ALPHA = float(os.environ.get("PEEK_ONLINE_CLPM_AGE_ALPHA", "0"))
_PEEK_CLPM_BIGLANE_SHARE = float(os.environ.get("PEEK_ONLINE_CLPM_BIGLANE_SHARE", "0.7"))
_PEEK_CLPM_GROUP_MAJOR = _flag("PEEK_ONLINE_CLPM_GROUP_MAJOR")
_PEEK_CLPM_DYNAMIC_LANE = _flag("PEEK_ONLINE_CLPM_DYNAMIC_LANE")
_PEEK_CLPM_SLO_BUDGET_S = float(os.environ.get("PEEK_ONLINE_CLPM_SLO_BUDGET_S", "2.0"))

# Mirror sglang's LPM>N FCFS fallback. Stock vllm FCFS is already arrival-
# ordered in the deque, so "fallback" just means we skip reordering above the
# threshold to keep scheduler overhead bounded.
_LPM_FB_THRESHOLD = int(os.environ.get("PEEK_ONLINE_LPM_FALLBACK_THRESHOLD", "128"))

# Warm threshold and shortest shared prefix that forms a cluster, in tokens.
_CHECK_THRESHOLD = int(os.environ.get("PEEK_ONLINE_IN_BATCH_CHECK", "32"))
_MIN_CLUSTER_DEPTH = int(os.environ.get("PEEK_ONLINE_CLPM_MIN_CLUSTER_DEPTH", "32"))
# In-batch deferral of requests sharing a cold prefix; -1 = off, the default:
# vLLM caches a request's blocks when it is scheduled, so siblings already reuse
# them within the same step, and deferring them only delays them. Set 32 for
# sglang's rule.
_DEPRIO_THRESHOLD = int(os.environ.get("PEEK_ONLINE_IN_BATCH_DEPRIO", "-1"))

_PHASE_TRACKING = _flag("PEEK_ONLINE_PHASE_TRACKING") or _SCHEDULER
_PHASE_DUMP_PATH_TEMPLATE = os.environ.get(
    "PEEK_ONLINE_PHASE_DUMP_PATH", "/tmp/peek_phases_{pid}.json"
)
_PROFILE = _flag("PEEK_ONLINE_PROFILE")
_VALIDATE = _flag("PEEK_ONLINE_VALIDATE")

# Per-call cap on free-queue scan when picking eviction victims. None ->
# default to max(4*N, _MIN_SCAN_CAP). Caps keep overhead bounded even when
# the free queue is enormous.
_EVICTION_SCAN_CAP = os.environ.get("PEEK_ONLINE_EVICTION_SCAN_CAP")
_EVICTION_SCAN_CAP = int(_EVICTION_SCAN_CAP) if _EVICTION_SCAN_CAP else 0
_EVICTION_MIN_SCAN_CAP = 256

# Eviction priority formula. Mirrors sglang's PEEK_ONLINE_EVICTION_MODE knob:
#   plain    -- priority = demand                                 (binary protect)
#   cluster  -- priority = demand x (1 + max_chain_depth)         (depth-of-sharing)
#   recency  -- priority = demand − W x age_seconds                (linear aging)
#   decay    -- priority = demand x exp(−age_seconds / τ)          (exponential aging)
#
# `recency` and `decay` need a per-block last-access timestamp that vllm
# doesn't track natively. Peek fabricates it by patching `BlockPool.touch`
# (cache-hit stamps) and `BlockPool.cache_full_blocks` (initial-cache stamps).
_EVICTION_MODE = os.environ.get("PEEK_ONLINE_EVICTION_MODE", "plain").lower()
if _EVICTION_MODE not in ("plain", "cluster", "recency", "decay"):
    import warnings
    warnings.warn(
        f"peek.vllm: PEEK_ONLINE_EVICTION_MODE={_EVICTION_MODE!r} not recognized. "
        "Falling back to 'plain'.",
        stacklevel=2,
    )
    _EVICTION_MODE = "plain"
# recency: tokens-at-risk subtracted per second of age. 100 ≈ sglang default.
_EVICTION_RECENCY_W = float(os.environ.get("PEEK_ONLINE_EVICTION_RECENCY_W", "100"))
# decay: exponential half-life parameter (seconds).
_EVICTION_DECAY_TAU = float(os.environ.get("PEEK_ONLINE_EVICTION_DECAY_TAU", "30"))
# True iff the mode needs per-block last_access_time (drives BlockPool patches).
_EVICTION_NEEDS_LAST_ACCESS = _EVICTION_MODE in ("recency", "decay")
_VALIDATE_PATH = os.environ.get(
    "PEEK_ONLINE_VALIDATE_PATH", "/tmp/peek_validate_{pid}.json"
)

_ENABLED = _SCHEDULER or _PHASE_TRACKING or _EVICTION
_log = logging.getLogger("peek.vllm")

_vstats: dict = {
    "sync_checks": 0,
    "sync_extra_in_peek": 0,
    "sync_missing_in_peek": 0,
    "sync_token_mismatch": 0,
    "first_violation_logged": False,
}
_prof: dict = {
    "sync_calls": 0, "sync_skipped": 0, "sync_ns": 0,
    "insert_calls": 0, "insert_ns": 0,
    "discard_calls": 0, "discard_ns": 0,
    "calc_priority_calls": 0, "calc_priority_fallbacks": 0, "calc_priority_ns": 0,
    "evict_calls": 0, "evict_demand_aware": 0, "evict_fallback": 0,
    "evict_ns": 0, "evict_scanned": 0, "evict_zero_demand_picked": 0,
}


def _evict_priority(demand: int, depth: int, last_access) -> float:
    """Higher = more protected. `demand` > 0."""
    if _EVICTION_MODE == "cluster":
        return demand * (1 + depth)
    if _EVICTION_MODE == "plain":
        return demand
    age = _time.time() - last_access if last_access else 0.0
    if _EVICTION_MODE == "recency":
        return demand - _EVICTION_RECENCY_W * age
    return demand * (
        math.exp(-age / _EVICTION_DECAY_TAU) if _EVICTION_DECAY_TAU > 0 else 1.0)


def _install() -> None:
    """Install monkey-patches on vllm v1 scheduler. Idempotent per-process:
    guards with a flag on the Scheduler class so a second import is a no-op."""
    from peek.online.engines.vllm.block_tree import BlockTree

    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import UnitaryKVCacheCoordinator
    from vllm.v1.core.kv_cache_utils import (
        get_block_hash, make_block_hash_with_group_id,
    )
    from vllm.v1.core.sched.request_queue import (
        FCFSRequestQueue, TalliedRequestQueue,
    )
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.request import RequestStatus

    if getattr(Scheduler, "_peek_installed", False):
        return
    # Fail before patching anything if this vllm lacks a hook point.
    _orig_init = Scheduler.__init__
    _orig_schedule = Scheduler.schedule
    _orig_add_request = Scheduler.add_request
    _orig_finish_requests = Scheduler.finish_requests
    _orig_reorder = Scheduler._reorder_waiting_by_cached_prefix
    _orig_get_new_blocks = BlockPool.get_new_blocks
    Scheduler._peek_installed = True

    # Per-rid phase timings keyed by str rid; same schema as sglang hook.
    _phase_timings: dict = {}

    # --- Waiting-queue sync ------------------------------------------------

    def _sync(scheduler) -> None:
        tree = scheduler._peek_tree
        t0 = _time.perf_counter_ns() if _PROFILE else 0
        waiting = list(scheduler.waiting)
        change = tree.sync(waiting)
        if change is not None and _PHASE_TRACKING:
            now_wall = _time.time()
            arrived, gone = change
            for rid in arrived:
                slot = _phase_timings.get(rid)
                if slot is None or "pick_ts" in slot:
                    _phase_timings[rid] = {"arrive_ts": now_wall}
            for rid in gone:
                _phase_timings[rid].setdefault("pick_ts", now_wall)
        if _PROFILE:
            _prof["sync_calls"] += 1
            if change is None:
                _prof["sync_skipped"] += 1
            else:
                _prof["insert_calls"] += len(change[0])
                _prof["discard_calls"] += len(change[1])
            _prof["sync_ns"] += _time.perf_counter_ns() - t0
        if _VALIDATE:
            missing = sum(r.request_id not in tree for r in waiting)
            extra = len(tree) - (len(waiting) - missing)
            wrong = sum(
                [tree._hash[i] for i in tree.path(r)] != list(r.block_hashes)
                for r in waiting if r.request_id in tree)
            _vstats["sync_checks"] += 1
            _vstats["sync_missing_in_peek"] += missing
            _vstats["sync_extra_in_peek"] += extra
            _vstats["sync_token_mismatch"] += wrong
            if (missing or extra or wrong) and not _vstats["first_violation_logged"]:
                _vstats["first_violation_logged"] = True
                _log.warning(
                    "peek VALIDATE: first sync violation -- missing=%d extra=%d "
                    "hash_mm=%d wq_size=%d", missing, extra, wrong, len(waiting))

    # --- Cached prefix of every waiting request ----------------------------

    def _walk_scope(kvm) -> bool:
        """Whether one walk of the tree gives what a per-request lookup does: a
        single full-attention group hashed at its own block size."""
        c = kvm.coordinator
        return (
            isinstance(c, UnitaryKVCacheCoordinator)
            and type(c.single_type_managers[0]) is FullAttentionManager
            and c.dcp_world_size == 1
            and c.group_block_size == c.block_pool.hash_block_size
        )

    def _cached_tokens(scheduler, reqs) -> list:
        """Each request's prefix-cache hit in tokens, as admission caps it."""
        kvm = scheduler.kv_cache_manager
        if not scheduler._peek_walk:
            # Side-effect-free: takes no references, emits no events.
            return [min(kvm.get_num_cached_tokens(r), r.get_max_cache_hit_length())
                    for r in reqs]
        tree, pool = scheduler._peek_tree, kvm.block_pool
        bs = pool.hash_block_size
        get_one_block = pool.cached_block_hash_to_block.get_one_block
        hits = tree.cached_blocks(
            lambda key: get_one_block(key) is not None,
            lambda h: make_block_hash_with_group_id(h, 0),
        )
        return [
            min(hits[tree.tree_id(r)], r.get_max_cache_hit_length() // bs) * bs
            if kvm.prefix_cache_lookup_enabled(r) else 0
            for r in reqs
        ]

    # --- Order -------------------------------------------------------------

    def _blocks(tokens: int, bs: int) -> int:
        return tokens if tokens < 0 else -(-tokens // bs)

    def _cluster_order(scheduler, reqs, hits):
        tree = scheduler._peek_tree
        bs = scheduler.kv_cache_manager.block_pool.hash_block_size
        out = tree.tree.clpm_order(
            rids=[tree.tree_id(r) for r in reqs],
            main_hits=[h // bs for h in hits],
            tok_lens=[len(tree.path(r)) for r in reqs],
            arrival=[r.arrival_time for r in reqs],
            has_arrival=True,
            now=_time.time(),
            check_threshold=_CHECK_THRESHOLD // bs,
            deprioritize_threshold=_blocks(_DEPRIO_THRESHOLD, bs),
            age_alpha=_PEEK_CLPM_AGE_ALPHA / bs,
            big_lane_share=_PEEK_CLPM_BIGLANE_SHARE,
            group_major=_PEEK_CLPM_GROUP_MAJOR,
            dynamic_lane=_PEEK_CLPM_DYNAMIC_LANE,
            slo_budget_s=_PEEK_CLPM_SLO_BUDGET_S,
            prev_b=scheduler._peek_fair_share,
            min_cluster_depth=_blocks(_MIN_CLUSTER_DEPTH, bs),
        )
        if out is None:
            raise RuntimeError("the pending tree is out of sync with the queue")
        order, _, lane = out
        if lane is not None:
            scheduler._peek_fair_share = lane[5]
        return order

    def _lpm_order(scheduler, reqs, hits):
        """Deepest cached prefix first, then arrival; requests sharing a cold
        prefix with one ahead go last if in-batch deferral is on."""
        deferred = [False] * len(reqs)
        if _DEPRIO_THRESHOLD >= 0:
            tree = scheduler._peek_tree
            n = max(1, _blocks(
                _DEPRIO_THRESHOLD, scheduler.kv_cache_manager.block_pool.hash_block_size))
            seen = set()
            for i, (r, hit) in enumerate(zip(reqs, hits)):
                path = tree.path(r)
                if hit > _CHECK_THRESHOLD or len(path) < n:
                    continue
                head = path[n - 1]      # hashes chain: the last names them all
                deferred[i] = head in seen
                seen.add(head)
        return sorted(range(len(reqs)), key=lambda i: (
            deferred[i], 0 if deferred[i] else -hits[i], reqs[i].arrival_time))

    def _reorder(scheduler) -> None:
        waiting = scheduler.waiting
        if (len(scheduler.running) + scheduler.num_waiting_for_streaming_input
                >= scheduler.max_num_active_reqs):
            return      # nothing can be admitted this step
        # As vLLM's own reorder: only plain waiting requests move, among the
        # positions they hold. Blocked or partly computed ones stay put.
        head = list(waiting)
        slots = [
            i for i, r in enumerate(head)
            if r.status == RequestStatus.WAITING and not r.num_computed_tokens
        ]
        if len(slots) < 2 or (_PEEK_LPM and len(slots) > _LPM_FB_THRESHOLD):
            return
        reqs = [head[i] for i in slots]
        if not all(r.request_id in scheduler._peek_tree for r in reqs):
            _sync(scheduler)    # called outside schedule()
        hits = _cached_tokens(scheduler, reqs)
        order = (_cluster_order if _PEEK_CLPM else _lpm_order)(scheduler, reqs, hits)
        if order == list(range(len(reqs))):
            return
        reordered = list(head)
        for slot, i in zip(slots, order):
            reordered[slot] = reqs[i]
        # Through the queue's own methods, so a tallied queue keeps its counts.
        waiting.remove_requests(head)
        for r in reversed(reordered):
            waiting.prepend_request(r)

    # --- Scheduler hooks ---------------------------------------------------

    def _patched_init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        self._peek_tree = BlockTree()
        self._peek_fair_share = 0.3
        self._peek_orders = False
        kvm = self.kv_cache_manager
        self._peek_walk = _walk_scope(kvm)
        if _EVICTION:
            kvm.block_pool._peek_tree = self._peek_tree
            kvm.block_pool._peek_last_access = {}
        if not _SCHEDULER:
            return
        queue = self.waiting
        if isinstance(queue, TalliedRequestQueue):
            queue = queue._queue
        # Priority queues carry user-set semantics peek must not break.
        if not isinstance(queue, FCFSRequestQueue) or not kvm.enable_caching:
            _log.warning("peek: needs fcfs scheduling and prefix caching; "
                         "vllm's own order is kept")
            return
        if self.cache_aware_window:
            _log.warning("peek: replaces --cache-aware-admission-window: "
                         "it orders the whole waiting queue")
        self._peek_orders = True
        # Non-zero makes schedule() call _reorder_waiting_by_cached_prefix.
        self.cache_aware_window = 1

    def _patched_reorder(self):
        if not getattr(self, "_peek_orders", False):
            return _orig_reorder(self)
        t0 = _time.perf_counter_ns() if _PROFILE else 0
        try:
            _reorder(self)
        except Exception:
            # The order is only a preference; never fail a step over it.
            self._peek_orders = False
            self.cache_aware_window = 0
            _log.exception("peek: ordering failed; arrival order from now on")
        if _PROFILE:
            _prof["calc_priority_calls"] += 1
            _prof["calc_priority_ns"] += _time.perf_counter_ns() - t0

    def _patched_schedule(self, *args, **kwargs):
        # Before the step, so eviction for running requests sees the queue too.
        _sync(self)
        return _orig_schedule(self, *args, **kwargs)

    def _patched_add_request(self, request, *args, **kwargs):
        result = _orig_add_request(self, request, *args, **kwargs)
        if _PHASE_TRACKING:
            # Stamped here, so arrivals between two steps are not late.
            _phase_timings.setdefault(request.request_id, {"arrive_ts": _time.time()})
        return result

    def _patched_finish_requests(self, request_ids, *args, **kwargs):
        result = _orig_finish_requests(self, request_ids, *args, **kwargs)
        if any(r.request_id in self._peek_tree for r in result):
            # An idle engine may not step again: release aborted requests now.
            _sync(self)
        return result

    Scheduler.__init__ = _patched_init
    Scheduler._reorder_waiting_by_cached_prefix = _patched_reorder
    Scheduler.schedule = _patched_schedule
    Scheduler.add_request = _patched_add_request
    Scheduler.finish_requests = _patched_finish_requests

    # --- BlockPool.get_new_blocks: demand-aware victims --------------------

    def _victims(pool, tree, num_blocks):
        """Blocks to hand out instead of the free queue's first ones, or None
        to keep those."""
        queue = pool.free_block_queue
        last_access = pool._peek_last_access
        cap = _EVICTION_SCAN_CAP or max(num_blocks * 4, _EVICTION_MIN_SCAN_CAP)
        picked: list = []       # no waiting request needs these
        needed: list = []       # (priority, position, block)
        blk, end = queue.fake_free_list_head.next_free_block, queue.fake_free_list_tail
        scanned = 0
        while blk is not end and len(picked) < num_blocks and scanned < cap:
            demand = depth = 0
            if blk.block_hash is not None:
                demand, depth = tree.demand(get_block_hash(blk.block_hash))
            if demand:
                needed.append((
                    _evict_priority(demand, depth, last_access.get(blk.block_id)),
                    scanned, blk))
            else:
                picked.append(blk)
            blk = blk.next_free_block
            scanned += 1
        if _PROFILE:
            _prof["evict_scanned"] += scanned
            _prof["evict_zero_demand_picked"] += len(picked)
        if not needed:
            return None         # the queue's first blocks already are the pick
        if len(picked) < num_blocks:
            needed.sort(key=lambda x: x[:2])
            picked += [b for _, _, b in needed[:num_blocks - len(picked)]]
        return picked if len(picked) == num_blocks else None

    def _peek_get_new_blocks(self, num_blocks):
        t0 = _time.perf_counter_ns() if _PROFILE else 0
        tree = getattr(self, "_peek_tree", None)
        victims = None
        if (tree is not None and len(tree) and self.enable_caching
                and 0 < num_blocks <= self.get_num_free_blocks()):
            victims = _victims(self, tree, num_blocks)
        if victims is not None:
            # Move them to the front and let vllm allocate as always, so its
            # own bookkeeping (events, metrics, reuse watchers) runs unchanged.
            queue = self.free_block_queue
            for blk in victims:
                queue.remove(blk)
            queue.prepend_n(victims)
        if _PROFILE:
            _prof["evict_calls"] += 1
            _prof["evict_fallback" if victims is None else "evict_demand_aware"] += 1
            _prof["evict_ns"] += _time.perf_counter_ns() - t0
        return _orig_get_new_blocks(self, num_blocks)

    if _EVICTION:
        BlockPool.get_new_blocks = _peek_get_new_blocks
        _log.warning("peek: BlockPool.get_new_blocks patched (eviction mode=%s)",
                     _EVICTION_MODE)

        # recency / decay: stamp a block when it is first cached and when a
        # request hits it. Keyed by block id, so bounded by the pool.
        if _EVICTION_NEEDS_LAST_ACCESS:
            _orig_touch = BlockPool.touch
            _orig_cache_full = BlockPool.cache_full_blocks

            def _stamp(pool, blocks) -> None:
                last_access = getattr(pool, "_peek_last_access", None)
                if last_access is not None:
                    now = _time.time()
                    for blk in blocks:
                        if blk.block_hash is not None:
                            last_access[blk.block_id] = now

            def _peek_touch(self, blocks):
                _stamp(self, blocks)
                return _orig_touch(self, blocks)

            def _peek_cache_full(self, request, blocks, num_cached_blocks,
                                 num_full_blocks, *args, **kwargs):
                result = _orig_cache_full(self, request, blocks, num_cached_blocks,
                                          num_full_blocks, *args, **kwargs)
                _stamp(self, blocks[num_cached_blocks:num_full_blocks])
                return result

            BlockPool.touch = _peek_touch
            BlockPool.cache_full_blocks = _peek_cache_full

    _log.warning(
        "peek: vllm hooks installed (sched=%s, clpm=%s, peek_lpm=%s, evict=%s, "
        "check=%d, deprio=%d, min_cluster_depth=%d)",
        _SCHEDULER, _PEEK_CLPM, _PEEK_LPM, _EVICTION,
        _CHECK_THRESHOLD, _DEPRIO_THRESHOLD, _MIN_CLUSTER_DEPTH,
    )

    # Periodic dumps (phase, validate, profile) -- same pattern as sglang hook.
    if _PHASE_TRACKING:
        import threading as _pthreading
        import json as _pjson

        _phase_path = _PHASE_DUMP_PATH_TEMPLATE.format(pid=os.getpid())

        def _phase_dump_loop():
            while True:
                if _phase_timings:
                    try:
                        with open(_phase_path, "w") as f:
                            _pjson.dump(_phase_timings, f)
                    except Exception:
                        pass
                _time.sleep(1.0)

        _pt = _pthreading.Thread(target=_phase_dump_loop, daemon=True)
        _pt.start()
        _log.warning("peek: phase-tracking active; dump -> %s", _phase_path)

    if _VALIDATE:
        import threading as _vthreading
        import json as _vjson

        _vpath = _VALIDATE_PATH.format(pid=os.getpid())

        def _vdump_loop():
            while True:
                try:
                    with open(_vpath, "w") as f:
                        _vjson.dump(_vstats, f)
                except Exception:
                    pass
                _time.sleep(2.0)

        _vt = _vthreading.Thread(target=_vdump_loop, daemon=True)
        _vt.start()
        _log.warning("peek: validation dump; path=%s", _vpath)

    if _PROFILE:
        import threading as _ppthreading
        import json as _ppjson

        _ppath = os.environ.get(
            "PEEK_ONLINE_PROFILE_PATH", "/tmp/peek_profile_{pid}.json",
        ).format(pid=os.getpid())

        def _prof_dump_loop():
            while True:
                try:
                    snap = dict(_prof)
                    with open(_ppath, "w") as f:
                        _ppjson.dump(snap, f)
                except Exception:
                    pass
                _time.sleep(2.0)

        _ppt = _ppthreading.Thread(target=_prof_dump_loop, daemon=True)
        _ppt.start()
        _log.warning("peek: profile dump; path=%s", _ppath)


if _ENABLED:
    try:
        _install()
    except ModuleNotFoundError as e:
        # Expected when this hook is imported in an env that does not have
        # vllm installed (e.g. the sglang env, where peek_sitecustomize tries
        # both engines and lets the wrong one no-op). Log at debug only.
        # A missing vllm SUBmodule means an unsupported version: be loud.
        if e.name == "vllm":
            _log.debug("peek: vllm not importable (%s); skipping vllm hook", e)
        else:
            _log.exception("peek: vllm integration failed; running vanilla: %s", e)
    except Exception as e:
        _log.exception("peek: vllm integration failed; running vanilla: %s", e)
else:
    _log.debug("peek: no PEEK_* flag set; vllm runs vanilla")
