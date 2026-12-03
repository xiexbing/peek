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

"""sglang integration: inject peek's demand-aware eviction strategy and keep
peek's pending tree in sync with the scheduler's waiting queue.

Gated by env var so the same binary can run vanilla (baseline) or peek-enabled
with no code changes:

    PEEK_ONLINE_ENABLED=1 python -m sglang.launch_server ...     # peek active
    python -m sglang.launch_server ...                    # vanilla baseline

Integration strategy (eviction-only -- does not touch LPM scheduling):

1. Monkey-patch `RadixCache.__init__` to replace its eviction_strategy with
   PeekDemandStrategy referencing a singleton PendingTree.
2. Monkey-patch `Scheduler.process_input_requests` to sync the pending tree
   against `self.waiting_queue` on every scheduler iteration. This is a
   diff-based sync -- it tolerates any sglang mutation path (append, pop,
   list-comprehension reassignment) without needing to know about each one.

The singleton PendingTree is fine because a single sglang scheduler process
owns one waiting_queue. For multi-replica deployments peek would need to be
scoped per scheduler, but that's out of scope for this benchmark.
"""

from __future__ import annotations

import logging
import os
import time as _time
from array import array as _array


def _flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes", "on")


# Legacy back-compat. PEEK_ONLINE_ENABLED=1 turns on eviction; PEEK_ONLINE_ENABLED=full
# additionally turns on peek's scheduling (now LPM-semantic, cluster-ranked).
_LEGACY = os.environ.get("PEEK_ONLINE_ENABLED", "").lower()
_LEGACY_ANY = _LEGACY in ("1", "true", "yes", "on", "full")
_LEGACY_FULL = _LEGACY == "full"

# Per-mechanism toggles:
#   PEEK_ONLINE_SCHEDULER=1        -- peek's scheduler (LPM primary, in-batch pioneer/
#                             sibling split, cluster-size pioneer ordering,
#                             no >128 fallback)
#   PEEK_ONLINE_EVICTION=1         -- peek's queue-aware RadixCache eviction
#   PEEK_ONLINE_PHASE_TRACKING=1   -- dump per-rid {arrive_ts, pick_ts} to
#                             /tmp/peek_phases.json. No scheduler/eviction
#                             override; works for baseline LPM too so the
#                             client can decouple queue_wait vs prefill+decode.
# Reserved for future mechanisms: PEEK_ONLINE_HANDOFF, PEEK_ONLINE_SESSION_HORIZON.
_EVICTION = _flag("PEEK_ONLINE_EVICTION") or _LEGACY_ANY
_SCHEDULER = (
    _flag("PEEK_ONLINE_SCHEDULER") or _LEGACY_FULL
    or _flag("PEEK_ONLINE_LPM") or _flag("PEEK_ONLINE_CLPM")
)
# Note: _PEEK_LPM is defined below; this ordering forward-references it via
# os.environ so _SCHEDULER picks up PEEK_ONLINE_LPM=1 before _PEEK_LPM is read.
# Handoff reverted: testing on shared-system-prompts with decode=8 tokens at
# queue<128 regime showed handoff adds ≤0.25pp cache hit and at decode=8
# rate=15 actively harmed throughput. The natural main_hit resort already
# promotes siblings during pioneer's decode window. Code kept out of the
# scheduler path; Rust primitive `longest_match_along` remains for future
# experiments. Re-enable via git if/when we build a different mechanism.

_PHASE_TRACKING = (
    _flag("PEEK_ONLINE_PHASE_TRACKING") or _EVICTION or _SCHEDULER
)
# Phase dumps are per-process because sglang runs several Python processes
# (tokenizer manager, scheduler, detokenizer, etc.) that all import this
# module. Only the scheduler process populates _phase_timings from its sync
# hook; other processes would overwrite the single file with empty dicts
# otherwise. Client reads all matching PID-suffixed files and merges.
_PHASE_DUMP_PATH_TEMPLATE = os.environ.get(
    "PEEK_ONLINE_PHASE_DUMP_PATH", "/tmp/peek_phases_{pid}.json"
)

# Default on: rank pioneers by cluster size (peek's enhancement over sglang).
# Set PEEK_ONLINE_RANK_BY_SIZE=0 to reproduce sglang's LPM order exactly for A/B.
_RANK_BY_SIZE = os.environ.get("PEEK_ONLINE_RANK_BY_SIZE", "1").lower() not in (
    "0", "false", "no", "off",
)
# PEEK_ONLINE_VALIDATE_LPM_ORDER=1 -- on every scheduler tick where peek_lpm runs,
# independently recompute the sort using sglang's own _sort_by_longest_prefix
# on the same (queue state, deprio set) and record any mismatches to
# /tmp/peek_lpm_order_diffs_{pid}.json. Ground-truth request-by-request sort
# parity check. Adds one extra O(N log N) sort per tick -- leave off for perf
# runs, turn on for correctness validation.
_VALIDATE_LPM_ORDER = _flag("PEEK_ONLINE_VALIDATE_LPM_ORDER")
_LPM_ORDER_DIFF_PATH = os.environ.get(
    "PEEK_ONLINE_LPM_ORDER_DIFF_PATH", "/tmp/peek_lpm_order_diffs_{pid}.json"
)

# PEEK_ONLINE_LPM=1 -- pure LPM-semantic scheduler backed by peek primitives.
#
# Produces byte-identical sort output to stock sglang LPM (single-scalar
# `-main_hit`, deprioritized reqs banished to the end) but sources
# everything from peek -- no call into sglang's LPM functions:
#   - main_hit per rid comes from one dualwalk of the pending tree (instead
#     of N separate radix match_prefix calls like stock LPM)
#   - in-batch deprio uses peek's exact-threshold tokens[:K] claim set
#     (same semantic as sglang's aux-tree check, no aux tree built)
#   - the sort itself runs in Rust (`_core.lpm_sort_order`) -- no per-compare
#     Python callback overhead
#   - cluster_info / cluster-size ranking is NOT consulted
#
# Implies PEEK_ONLINE_SCHEDULER=1. Use as an A/B baseline against stock LPM to
# isolate peek's scheduling-data-plane overhead from its ordering-policy
# changes. If peek_lpm beats stock LPM, it's because dualwalk is cheaper
# than N match_prefix calls; if peek beats peek_lpm, it's because of
# cluster-size ordering.
_PEEK_LPM = _flag("PEEK_ONLINE_LPM")
_PEEK_LPM = _flag("PEEK_ONLINE_LPM")
# PEEK_ONLINE_CLPM=1 -- cluster-LPM. Keeps peek_lpm's LPM-exact main_hit
# primary ordering, then applies a tiebreak ladder (Lane A key):
#   (section_id, -main_hit, -req_score, -cluster_size, arrival_ns)
# where section_id ∈ {0=warm, 1=pioneer, 2=sibling} and
#   req_score = Σ (pending_count x edge_length) along rid's ancestor chain
#              in peek's pending tree.
# Implies PEEK_ONLINE_SCHEDULER=1. Cross-window fairness is provided by the
# stride-interleaved fairness lane (Lane B), not an arrival-window bucket.
_PEEK_CLPM = _flag("PEEK_ONLINE_CLPM")
# Age-weighted main_hit alpha: virtual main_hit tokens added per second of
# wait. Default 400 -> 5s-waited cold req ties a warm req at main_hit=2000.
# Set 0 to disable aging (falls back to raw main_hit + req_score tiebreaks).
_PEEK_CLPM_AGE_ALPHA = float(os.environ.get("PEEK_ONLINE_CLPM_AGE_ALPHA", "0"))
# Lane A (dense-cluster-preferring) share of admissions. 1.0 -> pure W=0
# ordering (cache-locality only); 0.0 -> pure FCFS fairness; 0.7 default
# gives big lanes 70% of admissions, small-cluster fairness lane 30%.
_PEEK_CLPM_BIGLANE_SHARE = float(os.environ.get("PEEK_ONLINE_CLPM_BIGLANE_SHARE", "0.7"))
# PEEK_ONLINE_CLPM_GROUP_MAJOR=1 -> Lane A sorts by group (cluster_node) rather than
# per-req; within each section, all members of the top-scoring group admit
# back-to-back. Group score = depth x size. Singletons are groups of score 0
# (admitted last within their section, arrival-ordered).
_PEEK_CLPM_GROUP_MAJOR = _flag("PEEK_ONLINE_CLPM_GROUP_MAJOR")
# PEEK_ONLINE_CLPM_DYNAMIC_LANE=1 -> recompute Lane B share per tick from queue
# composition (singleton fraction) + oldest-singleton age, EMA-smoothed.
# Overrides PEEK_ONLINE_CLPM_BIGLANE_SHARE.
_PEEK_CLPM_DYNAMIC_LANE = _flag("PEEK_ONLINE_CLPM_DYNAMIC_LANE")
# SLO budget (seconds) for the dynamic-lane age-pressure denominator.
_PEEK_CLPM_SLO_BUDGET_S = float(os.environ.get("PEEK_ONLINE_CLPM_SLO_BUDGET_S", "2.0"))
# Queue length past which peek_lpm bypasses to FCFS, mirroring stock sglang
# LPM. Read once here rather than inside calc_priority: that runs on every
# scheduler iteration, and re-reading os.environ there put an env lookup and an
# int() parse in the hot path.
_LPM_FB_THRESHOLD = int(
    os.environ.get("PEEK_ONLINE_LPM_FALLBACK_THRESHOLD", "128")
)
# Ablation: skip the dual-walk and take the sort key from per-request matching
# (the signal stock LPM uses). Same reason for reading it here.
_SKIP_DUALWALK = _flag("PEEK_ONLINE_LPM_SKIP_DUALWALK")
# PEEK_ONLINE_LAZY_MATCH_PREFIX=1 turns on the lazy variant: calc_priority uses
# dualwalk for the sort key, and match_prefix (populating prefix_indices)
# runs only for the top K reqs in the sorted queue. Reqs past K this tick
# stay unpopulated; they'll be populated next tick when they rise to the top.
# Savings matter only when queue size > K (the current scenario has
# queue ~30-45 which is always < K, so expect no benefit there -- lazy's
# big win is at queue > 128, where LPM falls back to FCFS but peek keeps
# sorting).
_LAZY_MATCH_PREFIX = _flag("PEEK_ONLINE_LAZY_MATCH_PREFIX")
# The dual-walk co-descends the radix cache with a cursor
# (peek.online.cache_match.stepwise_matcher) instead of re-walking it from the
# root for every pending edge. Same hits, so the same order. ON by default;
# PEEK_ONLINE_DUALWALK_STEPWISE=0 restores the original full-path walk.
# PEEK_ONLINE_DUALWALK_VERIFY=1 additionally runs the full-path walk every
# tick and counts disagreements in _prof["dualwalk_mismatches"].
_DUALWALK_STEPWISE = os.environ.get(
    "PEEK_ONLINE_DUALWALK_STEPWISE", "1").lower() in ("1", "true", "yes", "on")
_DUALWALK_VERIFY = _flag("PEEK_ONLINE_DUALWALK_VERIFY")
# Native dual-walk: mirror sglang 0.5.23's Python tree-core structure in Rust
# (peek.online.cache_mirror) and co-walk it with the pending tree in one native
# call, skipped entirely when neither tree changed since the last cycle.
# Default on; PEEK_ONLINE_CACHE_MIRROR=0 restores the Python stepwise walk.
_CACHE_MIRROR = os.environ.get("PEEK_ONLINE_CACHE_MIRROR", "1") != "0"
# Native Cluster-LPM ordering (PendingTree.clpm_order), identical to the Python
# reference. Default on; PEEK_ONLINE_CLPM_NATIVE=0 restores the Python sort.
# PEEK_ONLINE_CLPM_VERIFY=1 also runs the reference each tick and counts
# disagreements in _prof["clpm_mismatches"].
_CLPM_NATIVE = os.environ.get("PEEK_ONLINE_CLPM_NATIVE", "1") != "0"
_CLPM_VERIFY = _flag("PEEK_ONLINE_CLPM_VERIFY")
# PEEK_ONLINE_CLUSTER_VERIFY=1 checks the bulk all_cluster_info() DFS against
# per-rid cluster_info() for every waiting request each tick; disagreements
# count in _prof["cluster_mismatches"] (ticks checked: "cluster_verify_ticks").
_CLUSTER_VERIFY = _flag("PEEK_ONLINE_CLUSTER_VERIFY")
_LAZY_K = int(os.environ.get("PEEK_ONLINE_LAZY_K", "128"))
# The per-request match_prefix loop in calc_priority is skipped whenever the
# dual-walk supplies the sort key: sglang (0.5.9) re-runs match_prefix for each
# request it actually admits (Req.init_next_round_input, called just before
# PrefillAdder.add_one_req), so prefix_indices set here are overwritten before
# admission reads them. PEEK_ONLINE_EAGER_MATCH_PREFIX=1 restores the old
# always-match behaviour (A/B for overhead and ordering parity).
_EAGER_MATCH_PREFIX = _flag("PEEK_ONLINE_EAGER_MATCH_PREFIX")

# Any peek machinery active -> need sync and install (phase tracking is
# cheap enough that we install the sync hook whenever it's requested, even
# if no scheduler/eviction override is on -- baseline LPM runs get phase
# data this way).
_ENABLED = _EVICTION or _SCHEDULER or _PHASE_TRACKING

_PROFILE = _flag("PEEK_ONLINE_PROFILE")
_VALIDATE = _flag("PEEK_ONLINE_VALIDATE")

_VALIDATE_PATH = os.environ.get(
    "PEEK_ONLINE_VALIDATE_PATH", "/tmp/peek_validate_{pid}.json"
)

# Validation counters -- populated only when PEEK_ONLINE_VALIDATE=1. Each key tracks a
# distinct correctness violation category. Zero across the board = peek's view
# of the waiting queue and cache matches sglang's actual state.
_vstats: dict = {
    "sync_checks": 0,
    "sync_extra_in_peek": 0,      # rid in peek but not in waiting_queue
    "sync_missing_in_peek": 0,    # rid in waiting_queue but not in peek
    "sync_token_mismatch": 0,     # rid's peek tokens != req.origin_input_ids
    "first_violation_logged": False,
}

_log = logging.getLogger("peek.sglang")

# Per-section cumulative timing (populated only when PEEK_ONLINE_PROFILE=1).
_prof: dict = {
    "sync_calls": 0, "sync_skipped": 0, "sync_ns": 0,
    "insert_calls": 0, "insert_ns": 0,
    "discard_calls": 0, "discard_ns": 0,
    "calc_priority_calls": 0, "calc_priority_fallbacks": 0, "calc_priority_ns": 0,
    # Breakdown of calc_priority_ns: per-request match_prefix loop, dual-walk,
    # and the cLPM/LPM sort. dualwalk_mismatches counts verify-mode ticks
    # where the stepwise and full-path dual-walks disagreed (must stay 0).
    "match_prefix_ns": 0, "dualwalk_ns": 0, "sort_ns": 0,
    "dualwalk_mismatches": 0,
    "mirror_walks": 0, "mirror_reused": 0, "mirror_fallbacks": 0,
    "mirror_mismatches": 0, "clpm_verify_ticks": 0, "clpm_mismatches": 0,
    "cluster_verify_ticks": 0, "cluster_mismatches": 0,
    # Disagg-prefill queue split (see _pending_reqs). bootstrap_len/waiting_len
    # are sampled on every slow-path sync; their ratio tells you where the
    # backlog actually sits in a PD deployment.
    "pd_sync_calls": 0, "pd_bootstrap_len_sum": 0, "pd_waiting_len_sum": 0,
}

# In SGLang's disaggregated PREFILL role, Scheduler.process_input_requests does
# NOT append arrivals to waiting_queue -- it hands them to
# disagg_prefill_bootstrap_queue, and they only reach waiting_queue once the KV
# bootstrap handshake with a decode worker completes (scheduler.py, the
# `elif self.disaggregation_mode == DisaggregationMode.PREFILL` branch). The
# real pending backlog therefore lives in the bootstrap queue: syncing only
# waiting_queue makes peek's tree see a near-empty queue (measured: 3 inserts
# across a 400-request run; DLPM saw mean queue depth 1.01).
#
# Set PEEK_ONLINE_PD_BOOTSTRAP_SYNC=0 to restore the waiting_queue-only view.
_PD_BOOTSTRAP_SYNC = os.environ.get(
    "PEEK_ONLINE_PD_BOOTSTRAP_SYNC", "1"
).lower() not in ("0", "false", "no", "off")


def _pending_reqs(scheduler):
    """The requests peek should treat as PENDING for demand/eviction purposes.

    Non-disaggregated (DisaggregationMode.NULL): exactly scheduler.waiting_queue,
    unchanged.

    Disaggregated PREFILL: waiting_queue + disagg_prefill_bootstrap_queue.queue,
    deduped by rid, waiting_queue first (those arrived earlier -- they have
    already bootstrapped). Returns a list; callers treat it as a set of rids.

    NOTE: this widens peek's *demand* signal only. calc_priority is handed
    sglang's waiting_queue by the engine and can only reorder requests that are
    actually runnable, so peek's scheduling half still sees just the
    post-bootstrap residue in PD mode. Eviction reads through here and does get
    the full picture.
    """
    wq = scheduler.waiting_queue
    if not _PD_BOOTSTRAP_SYNC:
        return wq
    bq = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
    bootstrap = getattr(bq, "queue", None) if bq is not None else None
    if not bootstrap:
        return wq
    if _PROFILE:
        _prof["pd_sync_calls"] += 1
        _prof["pd_bootstrap_len_sum"] += len(bootstrap)
        _prof["pd_waiting_len_sum"] += len(wq)
    seen = {req.rid for req in wq}
    combined = list(wq)
    for req in bootstrap:
        if req.rid not in seen:
            seen.add(req.rid)
            combined.append(req)
    return combined


def _install() -> None:
    """Install monkey-patches. Called lazily only when PEEK_ONLINE_ENABLED is set so
    importing this module in a vanilla run is a no-op beyond the env check."""
    # sglang 0.5.23: the default tree_cache is UnifiedRadixCache on a tree core
    # whose backend defaults to "rust". peek's demand-aware eviction plugs in
    # through UnifiedTreeCore.eviction_strategy.get_priority(), which ONLY the
    # PYTHON tree core consults (the Rust core decides victims internally and
    # exposes no dynamic-score hook). So when peek is active, pin the Python
    # tree core. setdefault lets an explicit override still win. Measured tax
    # vs the Rust core is ~1% TTFT / <1% throughput on 24B/H100 (GPU-bound).
    if _EVICTION or _SCHEDULER:
        os.environ.setdefault("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python")
    from peek import PendingTree, PeekDemandStrategy

    peek_tree = PendingTree()

    # Per-rid phase timings. Keyed by rid_str (same as server's req.rid, which
    # the client sees in the OpenAI response `id` field -> direct join).
    # arrive_ts: wall-clock when the rid first enters the waiting queue.
    # pick_ts:   wall-clock when the scheduler pulls it out of waiting
    #            (waiting_queue diff transitions rid from present -> absent).
    # Using time.time() so the client can match against its own wall-clock.
    _phase_timings: dict = {}
    # arrive_ts of CURRENTLY pending rids only (the sort's input). Same values
    # as _phase_timings[rid]["arrive_ts"], without scanning every rid ever seen.
    _pending_arrive: dict = {}
    # string rid -> u64 interned rid (peek speaks u64, sglang uses strings),
    # plus the reverse map so a departing rid can be evicted from both without
    # scanning. Unlike _phase_timings these are pure working state: only rids
    # currently in the waiting queue are ever looked up, so they are pruned in
    # _sync as rids leave. _counter never rewinds, so a retracted rid that comes
    # back is assigned a fresh id and cannot collide with its own stale entry.
    rid_interner: dict[str, int] = {}
    _rid_unintern: dict[int, str] = {}
    _counter = [0]

    def _intern(rid_str: str) -> int:
        rid_int = rid_interner.get(rid_str)
        if rid_int is None:
            _counter[0] += 1
            rid_int = _counter[0]
            rid_interner[rid_str] = rid_int
            _rid_unintern[rid_int] = rid_str
        return rid_int

    # --- 1. RadixCache eviction strategy injection ---------------------------
    # Only install when PEEK_ONLINE_EVICTION is on. Scheduling-only modes leave the
    # stock LRU strategy in place so the eviction axis can be A/B-tested
    # independently of the scheduling axis.

    if _EVICTION:
        from sglang.srt.mem_cache.radix_cache import RadixCache

        _orig_radix_init = RadixCache.__init__
        _patched_caches: list = []

        def _patched_radix_init(self, params):
            _orig_radix_init(self, params)
            self.eviction_strategy = PeekDemandStrategy(peek_tree)
            _patched_caches.append(self)
            _log.warning("peek: injected PeekDemandStrategy into RadixCache")

        RadixCache.__init__ = _patched_radix_init

        # sglang 0.5.23 native path: the default tree_cache is UnifiedRadixCache,
        # whose Python tree core (UnifiedTreeCore, pinned above) builds its
        # eviction heap keyed by `eviction_strategy.get_priority(node)` (see
        # components/full.py _evict_device_start). Override that strategy with
        # peek's demand-aware one — UnifiedTreeNode carries .key/.parent/
        # .last_access_time, exactly what PeekDemandStrategy.get_priority walks,
        # so no node-shape changes are needed. This is the UnifiedRadixCache
        # analogue of the RadixCache.__init__ patch above; whichever cache the
        # server instantiates gets peek's eviction.
        try:
            from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
                UnifiedTreeCore,
            )

            _orig_utc_init = UnifiedTreeCore.__init__

            def _patched_utc_init(self, *a, **k):
                _orig_utc_init(self, *a, **k)
                self.eviction_strategy = PeekDemandStrategy(peek_tree)
                _log.warning(
                    "peek: injected PeekDemandStrategy into UnifiedTreeCore "
                    "(0.5.23 native radix cache)"
                )

            UnifiedTreeCore.__init__ = _patched_utc_init

        except Exception:  # pragma: no cover - older sglang without unified core
            _log.debug("peek: UnifiedTreeCore unavailable; native-core eviction inject skipped")

        # Per-victim eviction trace: log first N evictions' chosen victim with
        # its (demandxdepth, path_len, access_time). Lets us verify that heap
        # pops actually follow the policy (low priority first). Gated by
        # PEEK_ONLINE_EVICTION_DEBUG=1 so default runs don't pay the overhead.
        if _flag("PEEK_ONLINE_EVICTION_DEBUG"):
            from peek.online.eviction import _max_ancestor_demand
            _orig_evict = RadixCache.evict
            _trace_path = "/tmp/peek_eviction_trace_{pid}.jsonl".format(pid=os.getpid())
            _trace_n = [0]
            _trace_max = 2000  # log up to 2000 victim events per process
            _trace_fh = [None]

            def _open_trace():
                if _trace_fh[0] is None:
                    try:
                        _trace_fh[0] = open(_trace_path, "w")
                    except Exception:
                        _trace_fh[0] = False
                return _trace_fh[0]

            def _patched_evict(self, params):
                # We can't cheaply intercept each heappop without rewriting
                # evict(). Instead, sample the state at function entry: log
                # priority of the minimum and the 90th-percentile of the
                # heap, to confirm the policy imposes a real ordering. Also
                # log a post-hoc summary of what was popped by comparing
                # leaf membership before/after.
                fh = _open_trace()
                leaves_before = list(self.evictable_leaves) if fh else []
                result = _orig_evict(self, params)
                if fh and fh is not False and _trace_n[0] < _trace_max:
                    try:
                        leaves_after = set(self.evictable_leaves)
                        evicted_this_call = [n for n in leaves_before if n not in leaves_after]
                        # Sample at most 8 evicted victims to keep trace readable.
                        for v in evicted_this_call[:8]:
                            if _trace_n[0] >= _trace_max:
                                break
                            try:
                                val, plen, lvls = _max_ancestor_demand(v, peek_tree)
                                rec = {
                                    "ev_idx": _trace_n[0],
                                    "priority_value": int(val),
                                    "path_len": int(plen),
                                    "levels": int(lvls),
                                    "last_access_time": float(
                                        getattr(v, "last_access_time", 0.0)
                                    ),
                                    "leaf_key_len": int(len(getattr(v.key, "token_ids", [])) if getattr(v, "key", None) else 0),
                                    "num_evicted_this_call": len(evicted_this_call),
                                    "heap_size_at_entry": len(leaves_before),
                                }
                                import json as _jj
                                fh.write(_jj.dumps(rec) + "\n")
                                fh.flush()
                                _trace_n[0] += 1
                            except Exception:
                                pass
                    except Exception:
                        pass
                return result

            RadixCache.evict = _patched_evict
            _log.warning(
                "peek: RadixCache.evict patched for per-victim trace -> %s (up to %d events)",
                _trace_path, _trace_max,
            )

    # --- 2. Scheduler waiting-queue sync -------------------------------------

    from sglang.srt.managers.scheduler import Scheduler

    _orig_process_input = Scheduler.process_input_requests

    # Cache of last-seen {rid_str} to short-circuit when the queue hasn't changed.
    _last_rids: set = set()
    _mirror_memo: list = [None, None]   # [(pending_ver, mirror_ver), hits]
    _mirror_warned: list = [False]

    def _sync(scheduler) -> None:
        """Diff peek tree against the scheduler's pending requests and bring it
        in sync. `_pending_reqs` resolves to waiting_queue normally, and to
        waiting_queue + disagg_prefill_bootstrap_queue in the PD prefill role.

        Fast path: if the pending rid set hasn't changed since last sync, skip
        all work. Common case in a busy event loop where peek's scheduling hook
        runs on every iteration but the queue only changes when arrivals/picks
        happen."""
        t0 = _time.perf_counter_ns() if _PROFILE else 0
        wq = _pending_reqs(scheduler)
        # Fast path: identical set of rids -> nothing changed.
        if len(wq) == len(_last_rids):
            current_strs = {req.rid for req in wq}
            if current_strs == _last_rids:
                if _PROFILE:
                    _prof["sync_calls"] += 1
                    _prof["sync_skipped"] += 1
                    _prof["sync_ns"] += _time.perf_counter_ns() - t0
                return
        else:
            current_strs = {req.rid for req in wq}

        # Slow path: rebuild sets and diff.
        now_wall = _time.time() if _PHASE_TRACKING else 0.0
        current_ints: set[int] = set()
        for req in wq:
            rid_int = _intern(req.rid)
            current_ints.add(rid_int)
            if rid_int not in _seen_this_session:
                # Timer starts BEFORE the token list is materialised: that
                # concat (4096+ ints on W1 cell C) exists solely to feed the
                # pending trie, so it is part of peek's per-request cost. It
                # used to be excluded, which understated Part A in peek's
                # favour -- and on long-prefix cells it is the dominant term,
                # not a rounding error.
                if _PROFILE:
                    t1 = _time.perf_counter_ns()
                _oi, _oo = req.origin_input_ids, req.output_ids
                if (type(_oi) is _array
                        and _oi.typecode == "q"
                        and (not _oo or (type(_oo) is _array and _oo.typecode == "q"))):
                    # sglang 0.5.23 stores token ids as array('q'): hand the raw
                    # buffers to Rust (one memcpy each) instead of building a
                    # Python list of every prompt token.
                    _ob = _oo.tobytes() if _oo else b""
                    try:
                        peek_tree.insert_i64_bytes(rid_int, _oi.tobytes(), _ob)
                    except ValueError:
                        peek_tree.discard(rid_int)
                        peek_tree.insert_i64_bytes(rid_int, _oi.tobytes(), _ob)
                else:
                    tokens = list(_oi) + list(_oo or [])
                    try:
                        peek_tree.insert(rid_int, tokens)
                    except ValueError:
                        peek_tree.discard(rid_int)
                        peek_tree.insert(rid_int, tokens)
                if _PROFILE:
                    _prof["insert_calls"] += 1
                    _prof["insert_ns"] += _time.perf_counter_ns() - t1
                _seen_this_session.add(rid_int)
                # Phase: new rid -> record arrive_ts (first time observed in
                # the waiting queue via this scheduler's sync).
                if _PHASE_TRACKING:
                    _phase_timings[req.rid] = {"arrive_ts": now_wall}
                    _pending_arrive[req.rid] = now_wall
        for rid_int in list(_seen_this_session):
            if rid_int not in current_ints:
                if _PROFILE:
                    t1 = _time.perf_counter_ns()
                peek_tree.discard(rid_int)
                # Drop the interner entry too -- the rid is gone from the queue
                # and only queued rids are ever interned or looked up. Keeping
                # it would leak one entry per request for the server's lifetime.
                _departed = _rid_unintern.pop(rid_int, None)
                if _departed is not None:
                    rid_interner.pop(_departed, None)
                if _PROFILE:
                    _prof["discard_calls"] += 1
                    _prof["discard_ns"] += _time.perf_counter_ns() - t1
                _seen_this_session.discard(rid_int)
        # Phase: rids that were in last_rids but are no longer pending were
        # picked by the scheduler (pulled from waiting -> running batch) or
        # aborted. In PD prefill this now fires on the bootstrap->pick
        # transition, so arrive_ts..pick_ts covers bootstrap wait too.
        # Works off the string rid set directly.
        if _PHASE_TRACKING:
            for rid_str in _last_rids - current_strs:
                _pending_arrive.pop(rid_str, None)
                slot = _phase_timings.get(rid_str)
                if slot is not None and "pick_ts" not in slot:
                    slot["pick_ts"] = now_wall

        _last_rids.clear()
        _last_rids.update(current_strs)
        if _PROFILE:
            _prof["sync_calls"] += 1
            _prof["sync_ns"] += _time.perf_counter_ns() - t0

    # "seen this session" = rids currently tracked by peek. Separate from
    # rid_interner so we can distinguish "first time seen" from "previously
    # saw, removed, now back" (retraction case).
    _seen_this_session: set[int] = set()

    def _validate_sync(scheduler) -> None:
        """After _sync, verify the invariant: peek.tree tracks EXACTLY the rids
        `_pending_reqs` reports (waiting_queue, plus the disagg bootstrap queue
        in the PD prefill role), with matching tokens. Counts mismatches by
        category and logs the first occurrence. Cheap -- one pass over queue,
        plus one peek.tokens() lookup per rid."""
        wq = _pending_reqs(scheduler)
        wq_ints = set()
        # Build wq_ints and check every waiting rid is in peek with correct tokens.
        token_mismatches = 0
        missing = 0
        for req in wq:
            rid_int = rid_interner.get(req.rid)
            if rid_int is None:
                missing += 1
                continue
            wq_ints.add(rid_int)
            # peek's stored tokens = origin_input_ids + output_ids at insert time.
            expected = list(req.origin_input_ids) + list(req.output_ids or [])
            stored = peek_tree.tokens(rid_int)
            if stored is None:
                missing += 1
                continue
            if stored != expected:
                token_mismatches += 1
        # Every peek-tracked rid must also be in waiting_queue.
        extra = 0
        for rid_int in _seen_this_session:
            if rid_int not in wq_ints:
                extra += 1
        _vstats["sync_checks"] += 1
        if missing or extra or token_mismatches:
            _vstats["sync_missing_in_peek"] += missing
            _vstats["sync_extra_in_peek"] += extra
            _vstats["sync_token_mismatch"] += token_mismatches
            if not _vstats["first_violation_logged"]:
                _vstats["first_violation_logged"] = True
                _log.warning(
                    "peek VALIDATE: first sync violation -- missing=%d extra=%d token_mm=%d "
                    "wq_size=%d peek_tracked=%d",
                    missing, extra, token_mismatches, len(wq), len(_seen_this_session),
                )

    def _patched_process_input(self, recv_reqs):
        result = _orig_process_input(self, recv_reqs)
        _sync(self)
        if _VALIDATE:
            _validate_sync(self)
        return result

    Scheduler.process_input_requests = _patched_process_input

    # --- 3. Also sync right before get_next_batch_to_run ---------------------
    # Arrivals happen in process_input_requests; departures happen inside
    # get_next_batch_to_run and other post-batch cleanup paths. Hook before
    # the batch forms so peek tree reflects pre-pick state (useful if eviction
    # fires during the pick).

    _orig_get_next_batch = Scheduler.get_next_batch_to_run

    def _patched_get_next_batch(self, *args, **kwargs):
        # sglang 0.5.23: get_next_batch_to_run(self, running_batch, last_batch)
        # -> NextBatchPlan. Forward whatever the engine passes and return its
        # result unchanged; only the pre-pick sync side effect is needed here.
        _sync(self)
        if _VALIDATE:
            _validate_sync(self)
        return _orig_get_next_batch(self, *args, **kwargs)

    Scheduler.get_next_batch_to_run = _patched_get_next_batch

    _log.warning(
        "peek: installed hooks on RadixCache.__init__, "
        "Scheduler.process_input_requests, Scheduler.get_next_batch_to_run",
    )

    # --- 4. Scheduler policy ------------------------------------------------
    # PEEK_ONLINE_SCHEDULER=1 installs peek's scheduler: LPM-semantic primary sort by
    # longest prefix against sglang's radix cache, in-batch pioneer/sibling
    # split via peek's pending tree (replaces sglang's throwaway aux tree),
    # cluster-size pioneer ordering, no >128 FCFS fallback.

    if _SCHEDULER and _CACHE_MIRROR:
        # Native dual-walk: every Python tree core gets a structural mirror at
        # construction (independent of the eviction axis).
        try:
            from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
                UnifiedTreeCore as _UTC,
            )
            _orig_utc_init_m = _UTC.__init__

            def _utc_init_mirror(self, *a, **k):
                _orig_utc_init_m(self, *a, **k)
                try:
                    from peek.online import cache_mirror as _cm
                    _cm.attach(self)
                except Exception as _e:
                    _log.warning("peek: cache mirror unavailable (%s); "
                                 "Python dual-walk in use", _e)

            _UTC.__init__ = _utc_init_mirror
        except ImportError:
            pass  # sglang 0.5.12: no UnifiedTreeCore -> Python dual-walk

    if _SCHEDULER:
        from sglang.srt.managers.schedule_policy import (
            SchedulePolicy,
            CacheAwarePolicy,
            IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD,
            IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD,
        )
        # sglang 0.5.23 canonical per-request match-and-adopt helper: matches
        # token_ids against tree_cache and populates req.prefix_len + last_node/
        # best_match_node/host-hit fields (the replacement for the old manual
        # match_prefix + Req.prefix_indices assignment).
        from sglang.srt.mem_cache.common import match_kv_cache as _match_kv_cache
        from peek.online.lpm_integration import peek_sort_inplace

        _orig_calc_priority = SchedulePolicy.calc_priority

        def _patched_calc_priority(self, waiting_queue, running_batch=None,
                                   *args, **kwargs):
            # sglang 0.5.23 added a 3rd param `processed_tokens: int = 0` and
            # changed the return type bool->None. *args/**kwargs forward that
            # (and any future param) to the original transparently. Our own
            # return value is ignored by the 0.5.23 caller; we keep the historic
            # `return True` below for 0.5.12 parity (harmless on 0.5.23).
            tcp = _time.perf_counter_ns() if _PROFILE else 0
            # Only override when LPM is the configured policy. Other policies
            # (FCFS, DFS_WEIGHT, LOF, RANDOM) delegate to sglang's original.
            if self.policy != CacheAwarePolicy.LPM:
                if _PROFILE:
                    _prof["calc_priority_calls"] += 1
                    _prof["calc_priority_fallbacks"] += 1
                    _prof["calc_priority_ns"] += _time.perf_counter_ns() - tcp
                return _orig_calc_priority(self, waiting_queue, running_batch,
                                           *args, **kwargs)

            # Stock sglang LPM bypasses to FCFS when the queue is long -- both
            # because scheduler overhead grows super-linearly AND because LPM's
            # signal quality degrades at long queues (most reqs tied at
            # main_hit=0, cache churn outpaces admission decisions). peek_lpm
            # mirrors this fallback to preserve apples-to-apples perf parity
            # with stock LPM. Env-tunable so we can later probe how far peek's
            # cheaper pending-tree maintenance lets us push the threshold.
            if _PEEK_LPM and len(waiting_queue) > _LPM_FB_THRESHOLD:
                if _PROFILE:
                    _prof["calc_priority_calls"] += 1
                    _prof["calc_priority_fallbacks"] += 1
                    _prof["calc_priority_ns"] += _time.perf_counter_ns() - tcp
                # FCFS: waiting_queue already arrives in arrival order; a
                # stable noop-sort is a safe no-op equivalent to FCFS.
                return

            # Dualwalk over peek's pending tree alongside sglang's radix
            # cache: one pass that computes main_hit per rid. Replaces LPM's
            # N per-req match_prefix walks for the sort-key signal. Admission
            # does not need prefix_indices from here: sglang re-matches each
            # request it admits (see _EAGER_MATCH_PREFIX).
            #
            # PEEK_ONLINE_LPM_SKIP_DUALWALK=1 -- ablation flag: skip the dualwalk and
            # fall back to len(r.prefix_indices) as the sort key (same signal
            # stock LPM uses). Diagnoses whether dualwalk's pure-Python
            # _cache_match callback is the overhead culprit.
            cache_root = getattr(self.tree_cache, "root_node", None)
            rid_to_int = {r.rid: _intern(r.rid) for r in waiting_queue}
            dualwalk_hits = None
            tdw = _time.perf_counter_ns() if _PROFILE else 0
            _mirror = None
            if _CACHE_MIRROR and not _SKIP_DUALWALK:
                _mirror = getattr(getattr(self.tree_cache, "tree_core", None),
                                  "_peek_mirror", None)
                if _mirror is not None and _mirror.broken() is not None:
                    if not _mirror_warned[0]:
                        _mirror_warned[0] = True
                        _log.warning("peek: cache mirror stopped tracking (%s); "
                                     "Python dual-walk in use", _mirror.broken())
                    _mirror = None
                    _prof["mirror_fallbacks"] += 1
            if _mirror is not None:
                _mk = (peek_tree.version(), _mirror.version())
                if _mirror_memo[0] == _mk:
                    dualwalk_hits = _mirror_memo[1]
                    _prof["mirror_reused"] += 1
                else:
                    dualwalk_hits = peek_tree.compute_main_hits_mirror(_mirror)
                    _mirror_memo[0], _mirror_memo[1] = _mk, dualwalk_hits
                    _prof["mirror_walks"] += 1
                if _DUALWALK_VERIFY and cache_root is not None:
                    from peek.online.cache_match import stepwise_matcher
                    _st, _rc = stepwise_matcher(cache_root)
                    _ref = peek_tree.compute_main_hits_stepwise(_st, _rc, 1)
                    if _ref != dualwalk_hits:
                        _prof["mirror_mismatches"] += 1
                        _log.warning(
                            "peek: native mirror dual-walk disagrees with the "
                            "Python walk on %d rids",
                            sum(1 for k in _ref if _ref[k] != dualwalk_hits.get(k)))
            elif cache_root is not None and not _SKIP_DUALWALK:
                from peek.online.cache_match import (
                    full_path_matcher, stepwise_matcher,
                )
                try:
                    # min_pending_count=1 walks every edge exactly (LPM-faithful
                    # -- every req's prefix length is computed as if queried
                    # individually, no approximation).
                    # An extension built before compute_main_hits_stepwise
                    # existed would raise AttributeError below and silently
                    # fall back to a prefix_indices sort key (a different
                    # order); use the full-path walk instead.
                    if _DUALWALK_STEPWISE and hasattr(
                            peek_tree, "compute_main_hits_stepwise"):
                        step, root_cursor = stepwise_matcher(cache_root)
                        dualwalk_hits = peek_tree.compute_main_hits_stepwise(
                            step, root_cursor, 1)
                        if _DUALWALK_VERIFY:
                            ref = peek_tree.compute_main_hits(
                                full_path_matcher(cache_root), 1)
                            if ref != dualwalk_hits:
                                _prof["dualwalk_mismatches"] += 1
                                _log.warning(
                                    "peek: stepwise dualwalk disagrees with "
                                    "full-path walk on %d rids",
                                    sum(1 for k in ref
                                        if ref[k] != dualwalk_hits.get(k)))
                    else:
                        dualwalk_hits = peek_tree.compute_main_hits(
                            full_path_matcher(cache_root), 1)
                except Exception as _e:
                    _log.warning("peek: dualwalk failed (%s); falling back to "
                                 "prefix_indices-based sort key", _e)
            if _PROFILE:
                _prof["dualwalk_ns"] += _time.perf_counter_ns() - tdw

            # Per-request match_prefix: only when the sort key must come from
            # prefix_indices (dual-walk skipped or failed), when the LPM-order
            # validator replays sglang's own sort, or when forced for A/B.
            _need_eager = (
                _EAGER_MATCH_PREFIX
                or dualwalk_hits is None
                or (_VALIDATE_LPM_ORDER and _PEEK_LPM)
            )
            tmp = _time.perf_counter_ns() if _PROFILE else 0
            if _need_eager and not _LAZY_MATCH_PREFIX:
                for r in waiting_queue:
                    # 0.5.23: adopt the match the canonical way. Sets r.prefix_len
                    # (int) + r.last_node/best_match_node/host-hit fields; indices
                    # are derived from last_node at allocation (Req.prefix_indices
                    # and MatchResult.device_indices were both removed).
                    _match_kv_cache(r, self.tree_cache)
            if _PROFILE:
                _prof["match_prefix_ns"] += _time.perf_counter_ns() - tmp
            if dualwalk_hits is None:
                # sglang 0.5.23 native UnifiedRadixCache exposes no root_node to
                # co-descend, so the dualwalk is unavailable. main_hit is then the
                # resident matched-prefix length that the eager match_kv_cache
                # block above adopted onto each req as Req.prefix_len — which is
                # exactly LPM's signal (device_prefix_len), just computed per-req
                # instead of in one tree co-walk. (Re-adding a native dualwalk via
                # tree_core.root_node_handle()/node_by_id() is a later optimization.)
                dualwalk_hits = {
                    rid_to_int[r.rid]: int(getattr(r, "prefix_len", 0) or 0)
                    for r in waiting_queue
                }
            if _CLUSTER_VERIFY:
                bulk = peek_tree.all_cluster_info()
                bad = sum(1 for rid_int in rid_to_int.values()
                          if bulk.get(rid_int) != peek_tree.cluster_info(rid_int))
                _prof["cluster_verify_ticks"] += 1
                if bad:
                    _prof["cluster_mismatches"] += 1
                    _log.warning(
                        "peek: all_cluster_info disagrees with per-rid "
                        "cluster_info on %d rids", bad)

            # Peek-native LPM sort: LPM-faithful order (-main_hit, is_depr,
            # rid) driven by dualwalk; in-batch deprio via peek cluster_info.
            # With PEEK_ONLINE_LPM=1, use single-scalar key that's byte-identical
            # to sglang's _sort_by_longest_prefix -- the whole sort runs in
            # Rust via _core.lpm_sort_order.
            tsort = _time.perf_counter_ns() if _PROFILE else 0
            if _VALIDATE_LPM_ORDER and _PEEK_LPM:
                _validation_queue_snapshot = list(waiting_queue)
            if _PEEK_CLPM:
                # Cluster-LPM: arrival-bucket + section + tiebreak ladder.
                from peek.online.lpm_integration import (
                    peek_clpm_sort_inplace, peek_clpm_sort_native,
                )
                arr_ts_map = _pending_arrive if _PHASE_TRACKING else None
                _clpm_kw = dict(
                    check_threshold=IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD,
                    deprioritize_threshold=IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD,
                    main_hits=dualwalk_hits,
                    arrival_ts=arr_ts_map,
                    age_alpha=_PEEK_CLPM_AGE_ALPHA,
                    big_lane_share=_PEEK_CLPM_BIGLANE_SHARE,
                    group_major=_PEEK_CLPM_GROUP_MAJOR,
                    dynamic_lane=_PEEK_CLPM_DYNAMIC_LANE,
                    slo_budget_s=_PEEK_CLPM_SLO_BUDGET_S,
                )
                if _CLPM_VERIFY:
                    # One clock for both calls: the age terms read `now`.
                    _clpm_kw["now_s"] = _time.time()
                    # Reference on a copy, with the controller state saved and
                    # restored so the live (native) call sees the same inputs.
                    import peek.online.lpm_integration as _li
                    _st = dict(_li._dyn_lane_state); _ss = dict(_li._dyn_lane_stats)
                    _ref_q = list(waiting_queue)
                    _ref_d = peek_clpm_sort_inplace(_ref_q, rid_to_int, peek_tree, **_clpm_kw)
                    _li._dyn_lane_state.clear(); _li._dyn_lane_state.update(_st)
                    _li._dyn_lane_stats.clear(); _li._dyn_lane_stats.update(_ss)
                _sort_fn = peek_clpm_sort_native if _CLPM_NATIVE else peek_clpm_sort_inplace
                _peek_depr = _sort_fn(waiting_queue, rid_to_int, peek_tree, **_clpm_kw)
                if _CLPM_VERIFY:
                    _prof["clpm_verify_ticks"] += 1
                    if ([r.rid for r in _ref_q] != [r.rid for r in waiting_queue]
                            or set(_ref_d) != set(_peek_depr)):
                        _prof["clpm_mismatches"] += 1
                        _log.warning("peek: native cLPM order disagrees with the "
                                     "Python reference (queue=%d)", len(waiting_queue))
            else:
                _peek_depr = peek_sort_inplace(
                    waiting_queue,
                    rid_to_int,
                    peek_tree,
                    check_threshold=IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD,
                    deprioritize_threshold=IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD,
                    # Honor PEEK_ONLINE_RANK_BY_SIZE (default on): rank pioneers
                    # by cluster size. Set the flag to 0 for byte-exact stock
                    # LPM order in A/B runs. peek_lpm_sort forces plain LPM
                    # regardless (it takes the Rust fast path).
                    rank_by_cluster_size=_RANK_BY_SIZE,
                    main_hits=dualwalk_hits,
                    peek_lpm_sort=_PEEK_LPM,
                )
            if _PROFILE:
                _prof["sort_ns"] += _time.perf_counter_ns() - tsort
            if _VALIDATE_LPM_ORDER and _PEEK_LPM:
                # Re-sort a COPY of the pre-sort queue using sglang's own
                # _sort_by_longest_prefix with peek's deprio set. If the
                # peek_lpm pipeline is LPM-byte-identical, the resulting
                # rid orderings must match exactly.
                _ref_q = list(_validation_queue_snapshot)
                try:
                    from sglang.srt.managers.schedule_policy import (
                        SchedulePolicy as _SP,
                    )
                    _SP._sort_by_longest_prefix(_ref_q, _peek_depr)
                    _peek_order = [r.rid for r in waiting_queue]
                    _ref_order = [r.rid for r in _ref_q]
                    if _peek_order != _ref_order:
                        _first_diff = next(
                            (i for i, (a, b) in enumerate(zip(_peek_order, _ref_order))
                             if a != b),
                            None,
                        )
                        _mismatch = {
                            "tick_ts": _time.time(),
                            "queue_len": len(_peek_order),
                            "first_diff_at": _first_diff,
                            "peek_head": _peek_order[:20],
                            "ref_head": _ref_order[:20],
                            "peek_tail": _peek_order[-10:],
                            "ref_tail": _ref_order[-10:],
                        }
                        _log.warning(
                            "peek_lpm ORDER MISMATCH at tick: queue_len=%d "
                            "first_diff_at=%s", len(_peek_order), _first_diff,
                        )
                        import json as _json
                        _pth = _LPM_ORDER_DIFF_PATH.format(pid=os.getpid())
                        try:
                            with open(_pth, "a") as _f:
                                _f.write(_json.dumps(_mismatch) + "\n")
                        except Exception:
                            pass
                except Exception as _e:
                    _log.warning("peek_lpm validation failed: %s", _e)

            # Lazy match_prefix: after sorting, populate prefix_indices only
            # for the top-K reqs most likely to admit this tick. Reqs beyond
            # K stay with their default (empty/None) prefix_indices; if
            # sglang's admission path happens to consider them, they get a
            # cold prefill for this tick (they'll rise to top next tick and
            # be populated then). Savings are O(N-K) per call when queue > K.
            if _LAZY_MATCH_PREFIX:
                k = min(len(waiting_queue), _LAZY_K)
                for i in range(k):
                    r = waiting_queue[i]
                    # Skip if already matched this tick (prefix_len>0 set by a
                    # prior match_kv_cache call). 0.5.23: no prefix_indices.
                    if int(getattr(r, "prefix_len", 0) or 0) > 0:
                        continue
                    _match_kv_cache(r, self.tree_cache)

            if _PROFILE:
                _prof["calc_priority_calls"] += 1
                _prof["calc_priority_ns"] += _time.perf_counter_ns() - tcp
            # Matches sglang's LPM contract: True signals prefix_indices
            # have been populated by the policy.
            return True

        SchedulePolicy.calc_priority = _patched_calc_priority
        _log.warning(
            "peek: installed scheduler (check=%d, deprioritize=%d, "
            "rank_by_size=%s, no >128 FCFS fallback)",
            IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD,
            IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD,
            _RANK_BY_SIZE,
        )

    # Periodic phase-timings dump -- always-on when _PHASE_TRACKING is active.
    # Written to a fixed path (no pid suffix) so the client can pick it up
    # without needing to know the server pid. The dump is idempotent: the
    # client reads it once at end-of-run; concurrent-write races during
    # bench are harmless because the client only reads AFTER all requests
    # finish.
    if _PHASE_TRACKING:
        import threading as _pthreading
        import json as _pjson

        _phase_path = _PHASE_DUMP_PATH_TEMPLATE.format(pid=os.getpid())

        def _phase_dump_loop():
            while True:
                # Only write if we actually have data. sglang's tokenizer
                # manager / detokenizer / ipc subprocesses also import us
                # but never populate _phase_timings -- skipping them avoids
                # stomping on the scheduler process's file.
                if _phase_timings:
                    try:
                        with open(_phase_path, "w") as f:
                            _pjson.dump(_phase_timings, f)
                    except Exception:
                        pass
                _time.sleep(1.0)

        _pt = _pthreading.Thread(target=_phase_dump_loop, daemon=True)
        _pt.start()
        _log.warning(
            "peek: phase-tracking active; dumping arrive/pick timings to %s",
            _phase_path,
        )

    # Periodic validation dump -- same pattern as profile: the scheduler
    # subprocess may be killed hard, so write validation counters to a known
    # file every 2 seconds from a background thread.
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
        _log.warning("peek: validation dump thread started; path=%s", _vpath)

    # Periodic profile dump -- sglang's scheduler subprocess may be killed
    # hard so atexit is unreliable. Instead, write stats to a known file
    # every 2 seconds from a background thread.
    if _PROFILE:
        import threading
        import json as _json

        _profile_path_template = os.environ.get(
            "PEEK_ONLINE_PROFILE_PATH", "/tmp/peek_profile_{pid}.json"
        )
        _profile_path = _profile_path_template.format(pid=os.getpid())

        def _dump_loop():
            # ATOMIC write (temp + os.replace). A plain open(path,"w") on a 2 s
            # timer can be killed by the driver's pkill between truncate and
            # write, leaving a 0-byte profile -- 2 of 89 files in the
            # 2026-07-26 campaign, one of which was an arm's only profile.
            _tmp = f"{_profile_path}.{os.getpid()}.tmp"
            while True:
                try:
                    snapshot = dict(_prof)
                    from peek.online.lpm_integration import (
                        _dyn_lane_stats, _clpm_native_stats,
                    )
                    snapshot["dyn_lane"] = dict(_dyn_lane_stats)
                    snapshot["clpm_native"] = dict(_clpm_native_stats)
                    with open(_tmp, "w") as f:
                        _json.dump(snapshot, f)
                    os.replace(_tmp, _profile_path)
                except Exception:
                    pass
                _time.sleep(2.0)

        t = threading.Thread(target=_dump_loop, daemon=True)
        t.start()
        _log.warning("peek: profile dump thread started; path=%s", _profile_path)


if _ENABLED:
    try:
        _install()
    except ModuleNotFoundError as e:
        # Expected when this hook is imported in an env that does not have
        # sglang installed (e.g. the vllm env, where peek_sitecustomize tries
        # both engines and lets the wrong one no-op). Log at debug only.
        if (e.name or "").split(".")[0] == "sglang":
            _log.debug("peek: sglang not importable (%s); skipping sglang hook", e)
        else:
            _log.exception("peek: integration failed; continuing as vanilla: %s", e)
    except Exception as e:
        _log.exception("peek: integration failed; continuing as vanilla: %s", e)
else:
    _log.debug("peek: PEEK_ONLINE_ENABLED not set; running as vanilla sglang")
