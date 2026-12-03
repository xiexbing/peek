"""calc_priority cost vs queue depth: peek-lpm (walk) vs lpm (stock cutoff) vs lpm uncapped.

Workload shaped like s15 cell C: G groups with P-token shared prefixes (half of the
groups cached), each request = group prefix + unique 64-token tail. Each pass adds
a few arrivals so the pending tree changes (walk memo does not short-circuit).
"""
import random, statistics, sys, time
from array import array

import sglang.srt.managers.schedule_policy as spm
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

G, P, TAIL, PASSES = 100, 4096, 64, 30


def make(policy, n, rng_seed=0):
    kit = UnifiedRadixCacheFixtures()
    kit.cfg = CacheConfig(page_size=1, kv_size=G * P + 8192, max_context_len=P + 1024)
    cache, alloc, pool = build_fixture(kit.cfg, tree_core_backend="python")
    rng = random.Random(rng_seed)
    prefixes = [[rng.randrange(1, 150000) for _ in range(P)] for _ in range(G)]
    for p in prefixes[: G // 2]:
        kit._insert(cache, alloc, pool, p)
    sp = SchedulePolicy(policy=policy, tree_cache=cache, enable_hierarchical_cache=False,
                        enable_priority_scheduling=False, schedule_low_priority_values_first=False)
    ctr = [0]

    def req():
        ctr[0] += 1
        g = min(int(rng.paretovariate(1.0)) - 1, G - 1)  # Zipf-ish group popularity
        toks = prefixes[g] + [rng.randrange(150000, 200000) for _ in range(TAIL)]
        return Req(f"r{ctr[0]}", "", array("q", toks), SamplingParams())

    q = [req() for _ in range(n)]
    return sp, q, req


def bench(policy, n, uncapped=False):
    old = spm.WAITING_QUEUE_PREFIX_MATCH_MAX
    if uncapped:
        spm.WAITING_QUEUE_PREFIX_MATCH_MAX = 10**9
    try:
        sp, q, req = make(policy, n)
        sp.calc_priority(list(q))  # warm: builds the pending tree
        ts = []
        for _ in range(PASSES):
            q = q[4:] + [req() for _ in range(4)]  # 4 admitted, 4 arrive
            t = time.perf_counter()
            sp.calc_priority(list(q))
            ts.append(time.perf_counter() - t)
        return statistics.median(ts) * 1e6
    finally:
        spm.WAITING_QUEUE_PREFIX_MATCH_MAX = old


if __name__ == "__main__":
    print(f"{'N':>6} {'peek-lpm walk':>14} {'lpm (stock)':>12} {'lpm uncapped':>13}   us/pass (median of {PASSES})")
    for n in [int(x) for x in sys.argv[1:]] or [64, 128, 512, 2048]:
        a = bench("peek-lpm", n)
        b = bench("lpm", n)
        c = bench("lpm", n, uncapped=True)
        print(f"{n:>6} {a:>14.0f} {b:>12.0f} {c:>13.0f}", flush=True)
