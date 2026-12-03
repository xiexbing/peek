"""Measurement-only shim for benchmarks/sglang_pr/overhead.sh (never part of the PR).

Active only when SGLANG_PR_TIMING_PATH is set (overhead.sh puts this directory on
PYTHONPATH for the server only). When sglang's schedule_policy module loads, wraps
SchedulePolicy.calc_priority (wall time per call, queue length) and
PendingQueueTree.device_hits (walk used vs per-request fallback), and dumps the
counters to SGLANG_PR_TIMING_PATH.format(pid=...) every 200 calls and at exit.
"""

import os

_PATH = os.environ.get("SGLANG_PR_TIMING_PATH")

if _PATH:
    import atexit
    import importlib.abc
    import importlib.machinery
    import json
    import sys
    import time

    _TARGET = "sglang.srt.managers.schedule_policy"
    _stats = {
        "calls": 0,
        "ns": 0,
        "queue_sum": 0,
        "nonempty_calls": 0,
        "nonempty_ns": 0,
        "walk": 0,
        "walk_fallback": 0,
        "ns_by_queue": {},  # bucket -> [calls, ns]
    }
    # SGLANG_PR_VERIFY_LPM=1: after each peek-lpm pass, rank the same queue with a
    # shadow lpm (no 128 cutoff) on the same cache state and compare the order
    # and num_matched_prefix_tokens. Outside the timed region; the shadow's own
    # matching touches cache recency as lpm would, so time a separate run.
    _VERIFY = os.environ.get("SGLANG_PR_VERIFY_LPM") == "1"
    if _VERIFY:
        _stats["verify"] = {
            "passes": 0,
            "order_mismatch": 0,
            "matched_mismatch": 0,
            "requests": 0,
            "max_queue": 0,
            "examples": [],
        }

    def _dump():
        try:
            with open(_PATH.format(pid=os.getpid()), "w") as f:
                json.dump(_stats, f)
        except Exception:
            pass

    def _bucket(n):
        for b in (0, 1, 4, 16, 64, 128, 256):
            if n <= b:
                return str(b)
        return "256+"

    def _instrument(mod):
        sp = mod.SchedulePolicy
        orig = sp.calc_priority

        def calc_priority(self, waiting, *a, **k):
            n = len(waiting)
            t0 = time.perf_counter_ns()
            out = orig(self, waiting, *a, **k)
            dt = time.perf_counter_ns() - t0
            s = _stats
            s["calls"] += 1
            s["ns"] += dt
            s["queue_sum"] += n
            if n:
                s["nonempty_calls"] += 1
                s["nonempty_ns"] += dt
            b = s["ns_by_queue"].setdefault(_bucket(n), [0, 0])
            b[0] += 1
            b[1] += dt
            if _VERIFY and n and self.policy == mod.CacheAwarePolicy.PEEK_LPM:
                _verify(self, waiting, out, a, k)
            if s["calls"] % 200 == 0:
                _dump()
            return out

        def _verify(self, waiting, out, a, k):
            shadow = getattr(self, "_pr_shadow_lpm", None)
            if shadow is None:
                shadow = sp(
                    "lpm",
                    self.tree_cache,
                    self.enable_hierarchical_cache,
                    self.enable_priority_scheduling,
                    self.schedule_low_priority_values_first,
                    bounded_lpm_enabled=False,
                )
                self._pr_shadow_lpm = shadow
            peek_order = [r.rid for r in out]
            peek_matched = [r.num_matched_prefix_tokens for r in out]
            cutoff = mod.WAITING_QUEUE_PREFIX_MATCH_MAX
            mod.WAITING_QUEUE_PREFIX_MATCH_MAX = 1 << 30
            try:
                lpm_out = orig(shadow, list(waiting), *a, **k)
            finally:
                mod.WAITING_QUEUE_PREFIX_MATCH_MAX = cutoff
            lpm_order = [r.rid for r in lpm_out]
            lpm_matched = [r.num_matched_prefix_tokens for r in out]
            v = _stats["verify"]
            v["passes"] += 1
            v["requests"] += len(out)
            v["max_queue"] = max(v["max_queue"], len(out))
            bad_order = peek_order != lpm_order
            bad_matched = peek_matched != lpm_matched
            v["order_mismatch"] += bad_order
            v["matched_mismatch"] += bad_matched
            if (bad_order or bad_matched) and len(v["examples"]) < 5:
                v["examples"].append(
                    {
                        "queue": len(out),
                        "walk": self.pending_tree is not None
                        and self.pending_tree.walkable(),
                        "peek": list(zip(peek_order, peek_matched))[:20],
                        "lpm": list(
                            zip(lpm_order, [r.num_matched_prefix_tokens for r in lpm_out])
                        )[:20],
                    }
                )

        sp.calc_priority = calc_priority

        pt = getattr(mod, "PendingQueueTree", None)
        if pt is not None:
            orig_hits = pt.device_hits

            def device_hits(self, q):
                h = orig_hits(self, q)
                _stats["walk" if h is not None else "walk_fallback"] += 1
                return h

            pt.device_hits = device_hits

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            _instrument(module)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())
    atexit.register(_dump)
