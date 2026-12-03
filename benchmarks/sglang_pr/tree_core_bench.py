"""KV-cache operation cost under peek-lpm: Rust tree core (sglang's default) vs the
Python tree core (which peek-lpm selects) vs the Python core with peek's mirror attached.

Per operation: insert a request's tokens (a shared 4096-token group prefix + a unique
64-token tail, so most inserts split or extend), then match a new request against the
cache, as admission does. Medians over many operations; microseconds.
"""
import random, statistics, sys, time
from array import array

from sglang.srt.managers.pending_tree import PendingQueueTree
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

G, P, TAIL, OPS = 50, 4096, 64, 400


def run(backend, mirror):
    kit = UnifiedRadixCacheFixtures()
    kit.cfg = CacheConfig(page_size=1, kv_size=(G * P + OPS * TAIL) * 2, max_context_len=P + 1024)
    cache, alloc, pool = build_fixture(kit.cfg, tree_core_backend=backend)
    if mirror:
        assert PendingQueueTree().attach_cache(cache) is None
    rng = random.Random(0)
    prefixes = [[rng.randrange(1, 150000) for _ in range(P)] for _ in range(G)]
    ins, mat = [], []
    for i in range(OPS):
        toks = prefixes[i % G] + [rng.randrange(150000, 200000) for _ in range(TAIL)]
        t = time.perf_counter()
        kit._insert(cache, alloc, pool, toks)
        ins.append(time.perf_counter() - t)
        q = prefixes[rng.randrange(G)] + [rng.randrange(150000, 200000) for _ in range(TAIL)]
        r = Req(f"m{i}", "", array("q", q), SamplingParams())
        t = time.perf_counter()
        match_kv_cache(r, cache)
        mat.append(time.perf_counter() - t)
    return statistics.median(ins) * 1e6, statistics.median(mat) * 1e6


if __name__ == "__main__":
    print(f"{'tree core':<22} {'insert us':>10} {'match us':>10}   (median of {OPS})")
    for label, backend, mirror in (
        ("rust (default)", "rust", False),
        ("python", "python", False),
        ("python + peek mirror", "python", True),
    ):
        i, m = run(backend, mirror)
        print(f"{label:<22} {i:>10.1f} {m:>10.1f}", flush=True)
