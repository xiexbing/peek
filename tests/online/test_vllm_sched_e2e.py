"""peek's vLLM hooks on a real Scheduler and BlockPool (CPU, no model): random
traffic over shared prefixes in a pool too small for it, so requests are
admitted, preempted, aborted and their blocks evicted. On every reorder the
tree walk must give what vLLM's own per-request lookup gives; every request
must finish and every block must come back.

Runs in subprocesses: patch_hook reads its flags at import time.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("vllm")

COMMON = textwrap.dedent(r'''
    import json, os, random, sys, time
    os.environ["PEEK_ONLINE_VALIDATE"] = os.environ["PEEK_ONLINE_PROFILE"] = "1"
    tmp = sys.argv[1]
    for k in ("PHASE_DUMP", "VALIDATE", "PROFILE"):
        os.environ[f"PEEK_ONLINE_{k}_PATH"] = os.path.join(tmp, k + "_{pid}.json")
    import peek.online.engines.vllm.patch_hook as ph
    import torch
    from vllm import SamplingParams
    from vllm.config import (CacheConfig, ModelConfig, ParallelConfig,
                             SchedulerConfig, VllmConfig)
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import (FullAttentionManager,
                                                           SlidingWindowManager)
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

    BS = 16
    model = os.path.join(tmp, "model"); os.makedirs(model, exist_ok=True)
    json.dump(dict(model_type="opt", architectures=["OPTForCausalLM"], vocab_size=50272,
                   hidden_size=64, num_attention_heads=2, num_hidden_layers=1, ffn_dim=64,
                   word_embed_proj_dim=64, max_position_embeddings=2048),
              open(os.path.join(model, "config.json"), "w"))

    def make_scheduler(num_blocks, max_num_seqs=8, sliding_window=None, **sched):
        mc = ModelConfig(model=model, dtype="float16", seed=0, skip_tokenizer_init=True)
        cc = CacheConfig(block_size=BS, gpu_memory_utilization=0.9, enable_prefix_caching=True)
        vc = VllmConfig(
            model_config=mc, cache_config=cc, parallel_config=ParallelConfig(),
            scheduler_config=SchedulerConfig(
                max_num_seqs=max_num_seqs, max_num_batched_tokens=512, max_model_len=2048,
                enable_chunked_prefill=True, is_encoder_decoder=False, watermark=0.0, **sched))
        spec = AttentionSpec(block_size=BS, num_kv_heads=1, head_size=1, dtype=torch.float32)
        layer = (FullAttentionManager.layer_config(spec) if sliding_window is None else
                 SlidingWindowManager.layer_config(spec, sliding_window=sliding_window))
        cc.num_gpu_blocks = num_blocks
        kc = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=[
            KVCacheGroup({"layer": layer.spec}, layer.manager_config, BS, layer.spec.dcp_sharded)])
        return Scheduler(vllm_config=vc, kv_cache_config=kc, block_size=BS, collect_stats=True,
                         structured_output_manager=StructuredOutputManager(vc))

    init_none_hash(sha256)
    hasher = get_request_block_hasher(BS, sha256)
    def make_req(rid, toks, max_tokens=8, **kw):
        sp = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        sp.update_from_generation_config({}, 2)
        return Request(request_id=rid, prompt_token_ids=toks, sampling_params=sp,
                       pooling_params=None, block_hasher=hasher, **kw)
''')

RANDOM = COMMON + textwrap.dedent(r'''
    rng = random.Random(int(sys.argv[2]))
    window = int(sys.argv[3]) or None
    sched = make_scheduler(90, sliding_window=window)
    assert sched._peek_orders and sched._peek_walk == (window is None)
    kvm = sched.kv_cache_manager
    free0 = kvm.block_pool.get_num_free_blocks()

    # Check every reorder's hits against vLLM's own lookup, and that a reorder
    # is a permutation.
    checked = [0, 0]
    inner = Scheduler._reorder_waiting_by_cached_prefix
    def reorder(self):
        before = list(self.waiting)
        plain = [r for r in before if r.status == RequestStatus.WAITING and not r.num_computed_tokens]
        want = {r.request_id: kvm.get_num_cached_tokens(r) for r in plain}
        if self._peek_walk:
            tree, pool = self._peek_tree, kvm.block_pool
            from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id as mk
            got = tree.cached_blocks(
                lambda k: pool.cached_block_hash_to_block.get_one_block(k) is not None,
                lambda h: mk(h, 0))
            for r in plain:
                hit = min(got[tree.tree_id(r)], (r.num_tokens - 1) // BS) * BS
                assert hit == want[r.request_id], (r.request_id, hit, want[r.request_id])
        inner(self)
        after = list(self.waiting)
        assert sorted(map(id, after)) == sorted(map(id, before))
        for a, b in zip(before, after):       # blocked / partly computed: in place
            if a not in plain:
                assert a is b
        checked[0] += 1; checked[1] += after != before
    Scheduler._reorder_waiting_by_cached_prefix = reorder

    heads = [[rng.randrange(5, 5000) for _ in range(rng.choice([8, 40, 96, 200]))] for _ in range(8)]
    n = finished = aborted = 0
    for step in range(1500):
        if step < 600 and rng.random() < 0.5:
            for _ in range(rng.randrange(1, 4)):
                toks = rng.choice(heads) + [rng.randrange(5, 5000) for _ in range(rng.randrange(1, 60))]
                kw = {"cache_salt": "t"} if rng.random() < 0.1 else {}
                sched.add_request(make_req(f"r{n}", toks, rng.randrange(1, 40), **kw)); n += 1
        if rng.random() < 0.05 and len(sched.waiting):
            rid = rng.choice(list(sched.waiting)).request_id
            aborted += len(sched.finish_requests(rid, RequestStatus.FINISHED_ABORTED))
            assert rid not in sched._peek_tree
        if not sched.has_unfinished_requests() and step >= 600:
            break
        out = sched.schedule()
        ids = list(out.num_scheduled_tokens)
        toks = []
        for i in ids:
            r = sched.requests[i]
            toks.append([rng.randrange(5, 5000)] if r.num_computed_tokens >= r.num_tokens else [])
        res = sched.update_from_output(out, ModelRunnerOutput(req_ids=ids, sampled_token_ids=toks))
        finished += sum(o.finish_reason is not None for e in res.values() for o in e.outputs)
    assert not sched.has_unfinished_requests(), (len(sched.waiting), len(sched.running))
    assert finished + aborted == n, (finished, aborted, n)
    assert kvm.block_pool.get_num_free_blocks() == free0
    sched.schedule()
    assert len(sched._peek_tree) == 0 and not sched._peek_tree._id_of
    assert sched._peek_orders, "ordering failed and was switched off"
    v = ph._vstats
    assert v["sync_checks"] > 100
    assert v["sync_missing_in_peek"] == v["sync_extra_in_peek"] == v["sync_token_mismatch"] == 0
    print("RESULT ok", n, aborted, *checked, ph._prof["evict_demand_aware"], flush=True)
    os._exit(0)
''')

ORDER = COMMON + textwrap.dedent(r'''
    head = list(range(100, 164))
    def mixed():
        return [make_req(i, t) for i, t in [
            ("s1", [1] * 64), ("a1", head + [1] * 20), ("s2", [2] * 64), ("a2", head + [2] * 20),
            ("s3", [3] * 64), ("a3", head + [3] * 20), ("s4", [4] * 64)]]
    def order(s):
        return [r.request_id for r in s.waiting]
    def cache(s, toks):
        r, m = make_req("seed", toks), s.kv_cache_manager
        assert m.allocate_slots(r, r.num_tokens) is not None
        r.num_computed_tokens = r.num_tokens
        m.free(r)

    s = make_scheduler(200)
    now = time.time()
    for i, r in enumerate(mixed()):
        r.arrival_time = now - 1 + i / 100
        s.add_request(r)
    s._peek_tree.sync(list(s.waiting))
    s._reorder_waiting_by_cached_prefix()
    # The cluster's members lead, with the oldest request from the fairness lane.
    assert order(s) == ["a1", "s1", "a2", "a3", "s2", "s3", "s4"], order(s)

    s = make_scheduler(200)
    cache(s, [3] * 64)
    for r in mixed(): s.add_request(r)
    s._peek_tree.sync(list(s.waiting))
    s._reorder_waiting_by_cached_prefix()
    assert order(s)[0] == "s3", order(s)          # cached first

    # Eviction: the oldest free cached block is needed by a waiting request, so
    # a newer, unneeded one goes instead; stock would take the oldest.
    s = make_scheduler(20)
    pool = s.kv_cache_manager.block_pool
    cache(s, head + [9])
    cache(s, [7] * 65)
    s.add_request(make_req("w", head + [5] * 20))
    s._peek_tree.sync(list(s.waiting))
    pool.get_new_blocks(pool.get_num_free_blocks() - 4)
    probe = make_req("p", head + [8])
    assert s.kv_cache_manager.get_num_cached_tokens(probe) == 64
    assert s.kv_cache_manager.get_num_cached_tokens(make_req("q", [7] * 65)) == 0
    # A priority queue keeps vLLM's order.
    assert not make_scheduler(20, policy="priority")._peek_orders
    print("RESULT ok", flush=True)
    os._exit(0)
''')

CLPM = dict(PEEK_PRESET="peek-online")
LPM = dict(PEEK_ONLINE_LPM="1", PEEK_ONLINE_EVICTION="1")


def _run(script, tmp_path, *args, **flags):
    path = tmp_path / "e2e.py"
    path.write_text(script)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PEEK_")}
    # The preset is resolved by the startup shim; do the same here.
    path.write_text("import peek.preset; peek.preset.apply()\n" + script)
    out = subprocess.run([sys.executable, str(path), str(tmp_path), *map(str, args)],
                         env={**env, **flags}, capture_output=True, text=True, timeout=600)
    assert "RESULT ok" in out.stdout, out.stdout[-3000:] + out.stderr[-6000:]
    print([x for x in out.stdout.splitlines() if "RESULT" in x])


@pytest.mark.parametrize("window", [0, 64])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("flags", [
    CLPM, LPM, dict(LPM, PEEK_ONLINE_IN_BATCH_DEPRIO="32"),
    dict(CLPM, PEEK_ONLINE_EVICTION_MODE="recency"),
], ids=["preset", "lpm", "lpm-defer", "recency"])
def test_random_traffic(flags, seed, window, tmp_path):
    _run(RANDOM, tmp_path, seed, window, **flags)


def test_order_and_eviction(tmp_path):
    _run(ORDER, tmp_path, **CLPM)
