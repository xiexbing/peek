"""On a real sglang UnifiedRadixCache (GPU fixtures shipped with sglang), over
random scheduler lifecycles -- arrivals, admissions, aborts, retractions,
namespaced requests and cache entries, evictions, flushes:

* PEEK_ONLINE_LPM=1 returns exactly stock sglang LPM's order and
  num_matched_prefix_tokens on every pass, with and without a HiCache host tier;
* Cluster-LPM's native walk and sort agree with their Python references.

Runs in subprocesses: patch_hook reads its flags at import time.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("sglang")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("sglang's cache fixtures need a GPU", allow_module_level=True)

SCRIPT = textwrap.dedent(r'''
    import os, random, sys, warnings
    warnings.filterwarnings("ignore")
    mode, seed, hicache, tmp = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4]
    os.environ.update(
        PEEK_ONLINE_PHASE_DUMP_PATH=os.path.join(tmp, "ph_{pid}.json"),
        PEEK_ONLINE_DUALWALK_VERIFY="1")
    if mode == "lpm":
        os.environ.update(PEEK_ONLINE_LPM="1")
    else:
        os.environ.update(
            PEEK_ONLINE_CLPM="1", PEEK_ONLINE_CLPM_GROUP_MAJOR="1",
            PEEK_ONLINE_CLPM_DYNAMIC_LANE="1", PEEK_ONLINE_CLPM_VERIFY="1",
            PEEK_ONLINE_EVICTION="1", PEEK_ONLINE_EVICTION_MODE="cluster")
    from array import array
    import peek.online.engines.sglang.patch_hook as ph
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.test.kits.unified_radix_cache.config import CacheConfig
    from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

    rng = random.Random(seed)
    # Odd seeds let namespaced requests wait; those passes are stock's.
    ns_rate = 0.05 if seed % 2 else 0.0
    kit = UnifiedRadixCacheFixtures()
    kit.cfg = CacheConfig(page_size=1, kv_size=1 << 13, max_context_len=1024)
    if hicache:
        import unittest
        class Kit(UnifiedRadixCacheFixtures, unittest.TestCase):
            def runTest(self): pass
        cfg, kit = kit.cfg, Kit(); kit.cfg = cfg
        cache, alloc, pool = kit._build_hicache_fixture(tree_core_backend="python")
    else:
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
        cache, alloc, pool = build_fixture(kit.cfg, tree_core_backend="python")
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
    assert isinstance(cache.tree_core, UnifiedTreeCore)

    def planner():
        # Bounded LPM off: peek's order is compared with plain lpm's.
        return SchedulePlanner("lpm", cache, hicache, False, False, bounded_lpm_enabled=False)
    peek, stock = planner(), planner()
    stock_calc = SchedulePlanner.calc_priority.stock

    def tokens(n):
        return [rng.randrange(1, 6) for _ in range(n)]
    def insert(toks, **ns):
        if alloc.available_size() < len(toks) + 64:
            cache.evict(EvictParams(num_tokens=512))
        kit._insert(cache, alloc, pool, toks, **ns)
    def cached(r):
        insert(list(r.origin_input_ids) + list(r.output_ids),
               extra_key=r.extra_key, cache_salt=r.cache_salt)

    prefixes = [tokens(rng.randrange(8, 60)) for _ in range(6)]
    queue, running, passes, ranked, nid = [], [], 0, 0, 0
    for step in range(400):
        op = rng.random()
        if op < 0.30:
            for _ in range(rng.randrange(1, 5)):
                nid += 1
                r = Req(f"r{nid}", "", array("q", rng.choice(prefixes)[: rng.randrange(1, 60)]
                        + tokens(rng.randrange(1, 12))), SamplingParams())
                r.time_stats.set_wait_queue_entry_time()
                if rng.random() < ns_rate: r.cache_salt = "tenant"
                elif rng.random() < ns_rate: r.extra_key = "lora-a"
                queue.append(r)
        elif op < 0.50 and queue:
            # Enough admissions that the queue, and any namespaced request in
            # it, drains now and then.
            for r in queue[: rng.randrange(1, 12)]:
                queue.remove(r); cached(r); running.append(r)
        elif op < 0.55 and queue:
            queue.remove(rng.choice(queue))
        elif op < 0.64 and running:
            r = rng.choice(running)
            r.output_ids = array("q", list(r.output_ids) + tokens(3))
            if rng.random() < 0.5:
                cached(r); running.remove(r); queue.append(r)
        elif op < 0.70:
            insert(rng.choice(prefixes) + tokens(4), cache_salt=rng.choice(["tenant", None]),
                   extra_key=rng.choice(["lora-a", None]))
        elif op < 0.80:
            cache.evict(EvictParams(num_tokens=rng.randrange(1, 64)))
        elif op < 0.82:
            cache.reset(); running.clear()
        if not queue:
            continue
        got = peek.calc_priority(list(queue))
        passes += 1; ranked += peek._peek_ranked
        assert sorted(r.rid for r in got) == sorted(r.rid for r in queue)
        mine = [(r.rid, r.num_matched_prefix_tokens) for r in got]
        ref = [(r.rid, r.num_matched_prefix_tokens) for r in stock_calc(stock, list(queue))]
        if mode == "lpm":
            assert mine == ref, (step, mine, ref)
        else:
            assert sorted(mine) == sorted(ref), step
        queue = got
    p = ph._prof
    if not ns_rate:
        assert ranked == passes, (ranked, passes)
    print("COUNTS", passes, ranked, {k: v for k, v in p.items() if "mirror" in k}, flush=True)
    assert p["mirror_walks"] > 20 and p["mirror_fallbacks"] == 0
    assert p["mirror_mismatches"] == p["clpm_mismatches"] == 0
    print("RESULT ok", passes, ranked, p["mirror_walks"], p["clpm_verify_ticks"], flush=True)
    os._exit(0)
''')


@pytest.mark.parametrize("hicache", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("mode", ["lpm", "clpm"])
def test_random_lifecycles(mode, seed, hicache, tmp_path):
    script = tmp_path / "parity.py"
    script.write_text(SCRIPT)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PEEK_")}
    out = subprocess.run(
        [sys.executable, str(script), mode, str(seed), str(int(hicache)), str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=600)
    assert "RESULT ok" in out.stdout, out.stdout[-2000:] + out.stderr[-5000:]
