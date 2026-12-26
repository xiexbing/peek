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

Tested against sglang 1.0.1. Each part below is installed only when its flag
asks for it:

1. Eviction: replace the prefix cache's `eviction_strategy` with
   PeekDemandStrategy over the pending tree (`UnifiedTreeCore`, and the legacy
   `RadixCache`).
2. Sync: before each input batch and each scheduling pass, diff the pending
   tree against the scheduler's waiting requests (`PendingQueue`). Diffing
   tolerates any path that changes the queue.
3. Scheduling: under `--schedule-policy lpm`, replace the order
   `SchedulePlanner.calc_priority` returns. Passes peek cannot rank exactly
   (see `_install_scheduler`) are stock sglang's.

The singleton pending tree is fine because a single sglang scheduler process
owns one waiting queue (each dp rank is its own process).
"""

from __future__ import annotations

import logging
import os
import time as _time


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
# Shortest shared prefix, in tokens, that makes waiting requests a cluster, so
# a chat template common to every request does not. 0 restores the paper's
# setting (any shared token).
_PEEK_CLPM_MIN_CLUSTER_DEPTH = int(
    os.environ.get("PEEK_ONLINE_CLPM_MIN_CLUSTER_DEPTH", "32")
)
# SLO budget (seconds) for the dynamic-lane age-pressure denominator.
_PEEK_CLPM_SLO_BUDGET_S = float(os.environ.get("PEEK_ONLINE_CLPM_SLO_BUDGET_S", "2.0"))
# Queue length past which peek_lpm hands the pass to stock sglang LPM, which
# itself goes to bounded LPM or FCFS there. Read once here: calc_priority runs
# on every scheduler iteration.
_LPM_FB_THRESHOLD = int(
    os.environ.get("PEEK_ONLINE_LPM_FALLBACK_THRESHOLD", "128")
)
# Ablation: skip the dual-walk and take the sort key from per-request matching
# (the signal stock LPM uses). Same reason for reading it here.
_SKIP_DUALWALK = _flag("PEEK_ONLINE_LPM_SKIP_DUALWALK")
# The dual-walk co-descends the radix cache with a cursor
# (peek.online.cache_match.stepwise_matcher) instead of re-walking it from the
# root for every pending edge. Same hits, so the same order. ON by default;
# PEEK_ONLINE_DUALWALK_STEPWISE=0 restores the original full-path walk.
# PEEK_ONLINE_DUALWALK_VERIFY=1 additionally runs the full-path walk every
# tick and counts disagreements in _prof["dualwalk_mismatches"].
_DUALWALK_STEPWISE = os.environ.get(
    "PEEK_ONLINE_DUALWALK_STEPWISE", "1").lower() in ("1", "true", "yes", "on")
_DUALWALK_VERIFY = _flag("PEEK_ONLINE_DUALWALK_VERIFY")
# Native dual-walk: mirror sglang's Python tree-core structure in Rust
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
# The per-request match in calc_priority is skipped whenever the dual-walk
# supplies the sort key: sglang matches each request it actually admits again
# (Req.init_next_round_input). PEEK_ONLINE_EAGER_MATCH_PREFIX=1 matches every
# waiting request anyway (A/B for overhead and ordering parity).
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


def _pending_reqs(waiting, bootstrap):
    """The requests peek treats as PENDING for demand/eviction purposes: the
    waiting queue and, in the disaggregated PREFILL role, the bootstrap queue,
    deduped by rid, waiting queue first.

    NOTE: this widens peek's *demand* signal only. calc_priority can only order
    requests that are actually runnable, so in PD mode peek's scheduling half
    still sees just the post-bootstrap residue.
    """
    wq = list(waiting)
    if not _PD_BOOTSTRAP_SYNC or not bootstrap:
        return wq
    if _PROFILE:
        _prof["pd_sync_calls"] += 1
        _prof["pd_bootstrap_len_sum"] += len(bootstrap)
        _prof["pd_waiting_len_sum"] += len(wq)
    seen = {req.rid for req in wq}
    return wq + [req for req in bootstrap if req.rid not in seen]


def _scheduler_pending(scheduler):
    bq = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
    return _pending_reqs(scheduler.waiting_queue, getattr(bq, "queue", None))


def _walk_scope(tree_cache):
    """Why the native co-walk cannot give this cache's matches, or None.

    The co-walk equals per-request matching only where the mirror models the
    cache exactly: page_size 1, FULL attention alone, no EAGLE keys, no session
    cache, and no cache linker probing an external store per match. A HiCache
    host tier is in scope: a node stays in the tree while resident on device
    *or* host, so the walk's hit is device_prefix_len + host_hit_length."""
    core = getattr(tree_cache, "tree_core", None)
    if core is None or getattr(core, "root_node", None) is None:
        return "no Python tree core"
    if getattr(tree_cache, "enable_session_radix_cache", False):
        return "session radix cache"
    probes = getattr(tree_cache, "probes_external_store", None)
    if probes is not None and probes():
        return "a cache linker probes the store per match"
    if int(getattr(core, "page_size", 1)) != 1:
        return f"page_size={core.page_size}"
    if getattr(core, "is_eagle", False):
        return "EAGLE bigram keys"
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    if tuple(core.component_types) != (ComponentType.FULL,):
        return "components beyond FULL attention"
    return None


def _install_scheduler(pending, _sync) -> None:
    """Rank `--schedule-policy lpm` passes with peek.

    Every waiting request's cached prefix comes from one co-walk of the pending
    tree and a native mirror of the cache tree. Where the co-walk is out of
    scope (`_walk_scope`; e.g. SWA or Mamba models), Cluster-LPM takes them from
    sglang's own per-request match, and PEEK_ONLINE_LPM=1 is simply stock LPM.

    Stock sglang ranks a pass when the policy is not plain lpm, when a waiting
    request's match depends on more than its token ids (LoRA, cache_salt,
    multimodal, streaming session, dLLM), under Unlimited-OCR document reuse or
    SGLANG_RADIX_FORCE_MISS, and for PEEK_ONLINE_LPM=1 past the queue threshold.
    """
    from sglang.srt.environ import envs
    from sglang.srt.managers.schedule_policies.planner import (
        IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD as CHECK,
        IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD as DEPRIORITIZE,
        SchedulePlanner,
    )
    from sglang.srt.managers.schedule_policies.rankers.lpm import LpmRanker
    from sglang.srt.runtime_context import get_parallel
    import peek.online.lpm_integration as li
    from peek.online import cache_mirror
    from peek.online.cache_match import (
        device_prefix_reader, full_path_matcher, stepwise_matcher,
    )

    peek_tree = pending.tree
    if _CACHE_MIRROR:
        # Every Python tree core gets a structural mirror at construction.
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
            UnifiedTreeCore,
        )
        _orig_utc_init = UnifiedTreeCore.__init__

        def _utc_init_mirror(self, *a, **k):
            _orig_utc_init(self, *a, **k)
            cache_mirror.attach(self)

        UnifiedTreeCore.__init__ = _utc_init_mirror

    memo = [None, None]     # [(mirror, pending version, mirror version), hits]
    warned = set()

    def _warn_once(why: str) -> None:
        if why not in warned:
            warned.add(why)
            _log.warning("peek: %s", why)

    def _python_walk(root, stepwise=True):
        if stepwise:
            step, cursor = stepwise_matcher(root)
            return peek_tree.compute_main_hits_stepwise(step, cursor, 1)
        return peek_tree.compute_main_hits(full_path_matcher(root), 1)

    def _walk(tree_cache):
        """{tree id: resident prefix length}, or None if out of scope."""
        if _SKIP_DUALWALK:
            return None
        why = _walk_scope(tree_cache)
        if why is not None:
            _warn_once(f"co-walk out of scope ({why}); matching per request")
            return None
        root = tree_cache.tree_core.root_node
        mirror = cache_mirror.get(tree_cache) if _CACHE_MIRROR else None
        if mirror is None:
            hits = _python_walk(root, _DUALWALK_STEPWISE)
            if _DUALWALK_VERIFY and hits != _python_walk(root, not _DUALWALK_STEPWISE):
                _prof["dualwalk_mismatches"] += 1
                _log.warning("peek: stepwise and full-path dual-walks disagree")
            return hits
        broken = mirror.broken()
        if broken is not None:
            _prof["mirror_fallbacks"] += 1
            _warn_once(f"cache mirror stopped tracking ({broken}); "
                       "matching per request until the cache is reset")
            return None
        key = (id(mirror), peek_tree.version(), mirror.version())
        if memo[0] == key:
            _prof["mirror_reused"] += 1
        else:
            memo[:] = key, peek_tree.compute_main_hits_mirror(mirror)
            _prof["mirror_walks"] += 1
        if _DUALWALK_VERIFY and memo[1] != _python_walk(root):
            _prof["mirror_mismatches"] += 1
            _log.warning("peek: native mirror dual-walk disagrees with the Python walk")
        return memo[1]

    def _cluster_sort(queue, order_hits, processed_tokens) -> None:
        # Under TP/PP every rank must admit the same batch, so the fairness
        # lane's clock is processed prefill tokens there, as uniboost's is.
        parallel = get_parallel()
        if parallel.tp_size > 1 or parallel.pp_size > 1:
            alpha = envs.SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN.get()
            s_per_token = (alpha if alpha > 0 else 64.0) * 1e-6
            # +1 so a stamp of 0 does not read as "no arrival time".
            arrival = {r.rid: s_per_token * (r.arrival_processed_tokens + 1)
                       for r in queue}
            now = s_per_token * (processed_tokens + 1)
        else:
            arrival = {r.rid: r.time_stats.wait_queue_entry_time for r in queue}
            now = _time.perf_counter()
        kw = dict(
            check_threshold=CHECK,
            deprioritize_threshold=DEPRIORITIZE,
            main_hits=order_hits,
            arrival_ts=arrival,
            age_alpha=_PEEK_CLPM_AGE_ALPHA,
            big_lane_share=_PEEK_CLPM_BIGLANE_SHARE,
            group_major=_PEEK_CLPM_GROUP_MAJOR,
            dynamic_lane=_PEEK_CLPM_DYNAMIC_LANE,
            slo_budget_s=_PEEK_CLPM_SLO_BUDGET_S,
            now_s=now,
            min_cluster_depth=_PEEK_CLPM_MIN_CLUSTER_DEPTH,
        )
        if _CLPM_VERIFY:
            # Reference on a copy, with the controller state restored so the
            # live call sees the same inputs.
            state, stats = dict(li._dyn_lane_state), dict(li._dyn_lane_stats)
            ref = list(queue)
            ref_depr = li.peek_clpm_sort_inplace(ref, pending.ids, peek_tree, **kw)
            li._dyn_lane_state.clear(); li._dyn_lane_state.update(state)
            li._dyn_lane_stats.clear(); li._dyn_lane_stats.update(stats)
        sort = li.peek_clpm_sort_native if _CLPM_NATIVE else li.peek_clpm_sort_inplace
        depr = sort(queue, pending.ids, peek_tree, **kw)
        if _CLPM_VERIFY:
            _prof["clpm_verify_ticks"] += 1
            if [r.rid for r in ref] != [r.rid for r in queue] or ref_depr != depr:
                _prof["clpm_mismatches"] += 1
                _log.warning("peek: native cLPM order disagrees with the "
                             "Python reference (queue=%d)", len(queue))

    def _lpm_sort(queue, reuse, check_hits) -> None:
        before = list(queue) if _VALIDATE_LPM_ORDER and _PEEK_LPM else None
        depr = li.peek_sort_inplace(
            queue, pending.ids, peek_tree,
            check_threshold=CHECK,
            deprioritize_threshold=DEPRIORITIZE,
            # Set PEEK_ONLINE_RANK_BY_SIZE=0 to drop cluster grouping.
            # PEEK_ONLINE_LPM=1 forces plain LPM regardless.
            rank_by_cluster_size=_RANK_BY_SIZE,
            main_hits=reuse,
            peek_lpm_sort=_PEEK_LPM,
            check_hits=check_hits,
        )
        if before is not None:
            # sglang's own sort on the pre-sort queue and peek's deprio set.
            LpmRanker().sort(before, depr)
            mine, ref = [r.rid for r in queue], [r.rid for r in before]
            if mine != ref:
                at = next(i for i, (a, b) in enumerate(zip(mine, ref)) if a != b)
                _log.warning("peek_lpm ORDER MISMATCH: queue_len=%d "
                             "first_diff_at=%d", len(mine), at)
                import json
                with open(_LPM_ORDER_DIFF_PATH.format(pid=os.getpid()), "a") as f:
                    f.write(json.dumps({
                        "tick_ts": _time.time(), "queue_len": len(mine),
                        "first_diff_at": at, "peek_head": mine[:20],
                        "ref_head": ref[:20], "peek_tail": mine[-10:],
                        "ref_tail": ref[-10:]}) + "\n")

    def _peek_rank(self, queue, processed_tokens, bootstrap_queue):
        """Sort `queue` in place; False to leave the pass to stock sglang."""
        cache = self.tree_cache
        if (
            not queue
            or not isinstance(self.ranker, LpmRanker)
            or self._lpm_with_priority
            or (_PEEK_LPM and len(queue) > _LPM_FB_THRESHOLD)
            or envs.SGLANG_RADIX_FORCE_MISS.get()
            or getattr(cache, "uocr_doc_reuse", None) is not None
        ):
            return False
        _sync(_pending_reqs(queue, list(bootstrap_queue)))
        if not pending.rankable(queue):
            return False

        t = _time.perf_counter_ns() if _PROFILE else 0
        hits = _walk(cache)
        walked = hits is not None
        if _PROFILE:
            _prof["dualwalk_ns"] += _time.perf_counter_ns() - t
        if not walked and _PEEK_LPM:
            return False    # stock LPM is the same order
        ids = pending.ids
        if not walked or _EAGER_MATCH_PREFIX:
            t = _time.perf_counter_ns() if _PROFILE else 0
            for r in queue:
                self._match_for_ranking(r)
            if _PROFILE:
                _prof["match_prefix_ns"] += _time.perf_counter_ns() - t
        if walked:
            for r in queue:
                hit = hits.get(ids[r.rid], 0)
                # What sglang's match would report; its load snapshot and
                # prefill coalescing read it. A miss needs no cap.
                r.num_matched_prefix_tokens = hit and min(
                    hit, r._compute_max_prefix_len(
                        len(r.origin_input_ids) + len(r.output_ids)))
        else:
            hits = {ids[r.rid]: max(r.prefix_len, r.num_matched_prefix_tokens)
                    for r in queue}

        if _CLUSTER_VERIFY:
            bulk = peek_tree.all_cluster_info()
            _prof["cluster_verify_ticks"] += 1
            if any(bulk.get(i) != peek_tree.cluster_info(i) for i in ids.values()):
                _prof["cluster_mismatches"] += 1
                _log.warning("peek: all_cluster_info disagrees with cluster_info")

        t = _time.perf_counter_ns() if _PROFILE else 0
        if _PEEK_CLPM:
            # The order's hit is the reusable one, as lpm sorts by. A request
            # whose resident prefix passes the in-batch check but whose reuse
            # does not (e.g. logprobs from its first token) stays warm, at the
            # lowest warm rank: lpm does not defer it either.
            _cluster_sort(queue, {
                ids[r.rid]: h if (h := hits.get(ids[r.rid], 0)) <= CHECK
                else max(r.num_matched_prefix_tokens, CHECK + 1)
                for r in queue
            }, processed_tokens)
        else:
            check = hits
            if not walked:
                check = {ids[r.rid]: r.prefix_len for r in queue}
            elif getattr(cache.tree_core, "enable_hicache", False):
                device = device_prefix_reader(cache.tree_core.root_node, CHECK + 1)
                check = {
                    ids[r.rid]: h if (h := hits.get(ids[r.rid], 0)) <= CHECK
                    else device(r)
                    for r in queue
                }
            _lpm_sort(queue,
                      {ids[r.rid]: r.num_matched_prefix_tokens for r in queue},
                      check)
        if _PROFILE:
            _prof["sort_ns"] += _time.perf_counter_ns() - t

        bounded = self._bounded
        if bounded is not None and bounded.active:
            # peek ranks the whole queue: drop stock LPM's committed window.
            bounded.members = []
            bounded._next_members = []
            bounded._next_selected = False
            bounded.active = False
            if self.on_bounded_lpm_state_change is not None:
                self.on_bounded_lpm_state_change(False)
        if walked:
            # The walk touches no cache node: refresh recency as fcfs does.
            self._touch_waiting_prefixes(queue, bootstrap_queue)
        return True

    _orig_calc_priority = SchedulePlanner.calc_priority

    def _patched_calc_priority(self, waiting, running_reqs=None,
                               processed_tokens=0, bootstrap_queue=(),
                               *args, **kwargs):
        """The waiting requests in admission order (a new list)."""
        t = _time.perf_counter_ns() if _PROFILE else 0
        queue = list(waiting)
        self._peek_ranked = _peek_rank(self, queue, processed_tokens, bootstrap_queue)
        if not self._peek_ranked:
            queue = _orig_calc_priority(
                self, queue, running_reqs, processed_tokens, bootstrap_queue,
                *args, **kwargs)
        if _PROFILE:
            _prof["calc_priority_calls"] += 1
            _prof["calc_priority_fallbacks"] += not self._peek_ranked
            _prof["calc_priority_ns"] += _time.perf_counter_ns() - t
        return queue

    _patched_calc_priority.stock = _orig_calc_priority     # for parity tests
    SchedulePlanner.calc_priority = _patched_calc_priority

    _orig_prefix_matched = SchedulePlanner.waiting_queue_prefix_matched

    def _patched_prefix_matched(self, waiting_queue):
        # Peek ranks queues of any length, so their match counts are fresh
        # where stock lpm has fallen back to fcfs.
        return (getattr(self, "_peek_ranked", False)
                or _orig_prefix_matched(self, waiting_queue))

    SchedulePlanner.waiting_queue_prefix_matched = _patched_prefix_matched
    _log.warning(
        "peek: installed scheduler (clpm=%s, lpm=%s, check=%d, deprioritize=%d)",
        _PEEK_CLPM, _PEEK_LPM, CHECK, DEPRIORITIZE,
    )


def _install() -> None:
    """Install monkey-patches. Called lazily only when PEEK_ONLINE_ENABLED is set so
    importing this module in a vanilla run is a no-op beyond the env check."""
    # The default tree_cache is UnifiedRadixCache on a tree core whose backend
    # defaults to "rust". Both peek's eviction (eviction_strategy.get_priority)
    # and its cache mirror need the PYTHON tree core, so pin it when peek is
    # active. setdefault lets an explicit override still win.
    if _SCHEDULER:
        # Fail before patching anything if this sglang has no SchedulePlanner.
        import sglang.srt.managers.schedule_policies.planner  # noqa: F401
    if _EVICTION or _SCHEDULER:
        os.environ.setdefault("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python")
    from peek import PeekDemandStrategy
    from peek.online.engines.sglang.pending_queue import PendingQueue

    pending = PendingQueue()
    peek_tree = pending.tree

    # Per-rid phase timings. Keyed by rid_str (same as server's req.rid, which
    # the client sees in the OpenAI response `id` field -> direct join).
    # arrive_ts: wall-clock when the rid first enters the waiting queue.
    # pick_ts:   wall-clock when the scheduler pulls it out of waiting
    #            (waiting_queue diff transitions rid from present -> absent).
    # Using time.time() so the client can match against its own wall-clock.
    _phase_timings: dict = {}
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

        # The default tree_cache is UnifiedRadixCache, whose Python tree core
        # (pinned above) keys its eviction heap by
        # `eviction_strategy.get_priority(node)` (components/full.py).
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
            UnifiedTreeCore,
        )

        _orig_utc_init = UnifiedTreeCore.__init__

        def _patched_utc_init(self, *a, **k):
            _orig_utc_init(self, *a, **k)
            self.eviction_strategy = PeekDemandStrategy(peek_tree)
            _log.warning("peek: injected PeekDemandStrategy into UnifiedTreeCore")

        UnifiedTreeCore.__init__ = _patched_utc_init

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

    def _sync(reqs) -> None:
        """Make the pending tree hold exactly `reqs`; stamp phase timings."""
        t0 = _time.perf_counter_ns() if _PROFILE else 0
        change = pending.sync(reqs)
        if change is not None and _PHASE_TRACKING:
            now_wall = _time.time()
            arrived, gone = change
            for rid in arrived:
                _phase_timings[rid] = {"arrive_ts": now_wall}
            # Gone = picked by the scheduler, or aborted.
            for rid in gone:
                slot = _phase_timings.get(rid)
                if slot is not None:
                    slot.setdefault("pick_ts", now_wall)
        if _PROFILE:
            _prof["sync_calls"] += 1
            if change is None:
                _prof["sync_skipped"] += 1
            else:
                _prof["insert_calls"] += len(change[0])
                _prof["discard_calls"] += len(change[1])
            _prof["sync_ns"] += _time.perf_counter_ns() - t0

    def _sync_scheduler(scheduler) -> None:
        reqs = _scheduler_pending(scheduler)
        _sync(reqs)
        if not _VALIDATE:
            return
        missing, extra, token_mm = pending.mismatches(reqs)
        _vstats["sync_checks"] += 1
        if missing or extra or token_mm:
            _vstats["sync_missing_in_peek"] += missing
            _vstats["sync_extra_in_peek"] += extra
            _vstats["sync_token_mismatch"] += token_mm
            if not _vstats["first_violation_logged"]:
                _vstats["first_violation_logged"] = True
                _log.warning(
                    "peek VALIDATE: first sync violation -- missing=%d extra=%d "
                    "token_mm=%d wq_size=%d peek_tracked=%d",
                    missing, extra, token_mm, len(reqs), len(pending),
                )

    def _patched_process_input(self, recv_reqs):
        result = _orig_process_input(self, recv_reqs)
        _sync_scheduler(self)
        return result

    Scheduler.process_input_requests = _patched_process_input

    # --- 3. Also sync right before get_next_batch_to_run ---------------------
    # Arrivals happen in process_input_requests; departures happen inside
    # get_next_batch_to_run and other post-batch cleanup paths. Hook before
    # the batch forms so peek tree reflects pre-pick state (useful if eviction
    # fires during the pick).

    _orig_get_next_batch = Scheduler.get_next_batch_to_run

    def _patched_get_next_batch(self, *args, **kwargs):
        _sync_scheduler(self)
        return _orig_get_next_batch(self, *args, **kwargs)

    Scheduler.get_next_batch_to_run = _patched_get_next_batch

    _log.warning(
        "peek: installed hooks on "
        "Scheduler.process_input_requests, Scheduler.get_next_batch_to_run",
    )

    if _SCHEDULER:
        _install_scheduler(pending, _sync)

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
        # A missing sglang SUBmodule means an unsupported version: be loud.
        if e.name == "sglang":
            _log.debug("peek: sglang not importable (%s); skipping sglang hook", e)
        else:
            _log.exception("peek: integration failed; continuing as vanilla: %s", e)
    except Exception as e:
        _log.exception("peek: integration failed; continuing as vanilla: %s", e)
else:
    _log.debug("peek: PEEK_ONLINE_ENABLED not set; running as vanilla sglang")
