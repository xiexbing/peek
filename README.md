# PEEK

PEEK schedules LLM serving requests by looking at the waiting queue. Requests that are queued together often share a prefix: a system prompt, a document, a conversation. A per-request policy such as longest-prefix-match (LPM) ranks each request by its own cache hit, so it cannot see that a prefix nobody has cached yet is about to be needed by many waiting requests. PEEK keeps the queue as a radix tree and uses it to:

- **compute every waiting request's cache hit in one walk** (`peek-lpm`): the queue tree is co-walked against a mirror of the KV cache tree, so each shared prefix is compared once per scheduling pass instead of once per request. The order is exactly LPM's, at a fraction of its cost.
- **admit requests that share a prefix together** (`peek`): waiting requests that share a prefix of at least 32 tokens form a cluster, and clusters are admitted contiguously, largest shared work first, so the shared prefix is computed once instead of being computed, evicted and computed again. An oldest-first fairness lane, whose share adapts each pass between 0.1 and 0.6, keeps requests outside any cluster from starving.

Paper: *PEEK: Predictive Queue-Informed KV Cache Management for LLM Serving*, [arXiv:2607.02525](https://arxiv.org/abs/2607.02525) ([PDF](paper/peek.pdf)).

## Using PEEK in SGLang and vLLM

PEEK is being added to both engines as scheduling policies, backed by the `peek-kv` package from this repository:

| Engine | Policy | Pull request | Status |
|---|---|---|---|
| SGLang | `--schedule-policy peek-lpm` | [sgl-project/sglang#54988](https://github.com/sgl-project/sglang/pull/54988) | in review |
| SGLang | `--schedule-policy peek` | [sgl-project/sglang#55574](https://github.com/sgl-project/sglang/pull/55574) (on #54988) | in review |
| vLLM | `--scheduling-policy peek-lpm` | [vllm-project/vllm#72116](https://github.com/vllm-project/vllm/pull/72116) | in review |
| vLLM | `--scheduling-policy peek` | [vllm-project/vllm#72311](https://github.com/vllm-project/vllm/pull/72311) (on #72116) | in review |

Once merged, enable it with the engine's `peek` extra:

```bash
pip install "sglang[peek]"
python -m sglang.launch_server --model-path <model> --schedule-policy peek

pip install "vllm[peek]"
vllm serve <model> --scheduling-policy peek
```

Until then, install the engine from the pull request's branch (`xiexbing/sglang` or `xiexbing/vllm`, branch `peek`) and `pip install "peek-kv>=0.3.0"`. Each pull request documents where its policy applies; outside that scope `peek` and `peek-lpm` fall back to the engine's LPM (SGLang) or FCFS (vLLM, without prefix caching).

## peek-kv

`peek-kv` ([PyPI](https://pypi.org/project/peek-kv/)) is PEEK's native core, in Rust with Python bindings:

- `PendingTree`: the waiting requests as a radix tree, updated incrementally as requests arrive and leave.
- `CacheMirror`: a copy of a KV cache tree's token structure, kept current from the cache's add / split / remove / reset events.
- `PendingTree.compute_main_hits_mirror(mirror)` and `compute_main_hits_stepwise(...)`: every waiting request's cache hit from one co-walk.
- `PendingTree.clpm_order(...)`: PEEK's cluster-LPM admission order with the fairness lane.

```python
from peek_kv import CacheMirror, PendingTree
```

Wheels are published for Linux x86_64. To build from source (Rust stable, Python ≥ 3.9):

```bash
pip install maturin
maturin develop --release      # or: maturin build --release
pip install pytest && pytest tests
(cd peek-radix && cargo test)  # the pure-Rust radix tree
```

Layout: `peek-radix/` is the pure-Rust arena radix tree; `src/` holds the Python bindings (`pending.rs`, `mirror.rs`) and the cluster order (`clpm.rs`); `python-kv/peek_kv/` is the Python package and its type stubs.

## Earlier versions

Before the engine integrations, PEEK shipped as a `peek` package that patched the engines at runtime. Those versions remain available:

- [`v0.1.0-sglang0.5.9`](https://github.com/xiexbing/peek/tree/v0.1.0-sglang0.5.9): SGLang 0.5.9 and vLLM, the version evaluated in the paper.
- [`sglang-0.5.23`](https://github.com/xiexbing/peek/tree/sglang-0.5.23): the same online scheduler ported to SGLang 0.5.23.

## Citation

See [CITATION.cff](CITATION.cff) and [AUTHORS](AUTHORS).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
