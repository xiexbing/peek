# sglang_pr: benchmarks for sglang's `--schedule-policy peek-lpm`

sglang PR: https://github.com/sgl-project/sglang/pull/54988 (branch `peek-lpm` of
github.com/xiexbing/sglang). It adds `--schedule-policy peek-lpm`: lpm's exact order, computed by
one walk of a radix tree of the waiting queue against a native mirror of the KV cache (PEEK §3.1,
Algorithm 1). The native core is [`peek-kv`](https://pypi.org/project/peek-kv/), built from this
repo (`packaging/peek-kv`). `PR_BODY.md` is the PR description, with the results.

```bash
bash benchmarks/sglang_pr/setup.sh        # env + sglang peek-lpm + peek-kv (PEEK_KV=local: build here)
conda activate /workspace/peek-env-sglmain
bash benchmarks/sglang_pr/test.sh         # the PR's unit tests + lpm's own
bash benchmarks/sglang_pr/overhead.sh     # live server: lpm-rust / lpm-py / peek-lpm
```

| Script | Measures |
|---|---|
| `test.sh` | Unit tests: walk hits == `match_kv_cache`; peek-lpm's order == lpm's |
| `overhead.sh` | Live server (Qwen3-1.7B): µs per pass, TTFT, throughput, cache hit; `burst` preset for a deep queue |
| `output_identity.py` | Greedy, deterministic inference: generated text peek-lpm vs lpm |
| `depth_bench.py` | `calc_priority` alone against queue depth (peek-lpm vs lpm) |
| `pending_overhead_bench.py` | Pending-tree sync and walk inside a peek-lpm pass |
| `fallback_bench.py` | Passes that fall back to lpm |
| `tree_core_bench.py` | Python vs Rust tree core, with and without the mirror |
| `memory_bench.py` | Pending tree and mirror memory |

`timing/sitecustomize.py` is a measurement-only shim (server only, via `PYTHONPATH`); it is not
part of the PR. The scripts default to `/workspace` paths; set `SGL`, `ENV_DIR` or `WS` to change.
