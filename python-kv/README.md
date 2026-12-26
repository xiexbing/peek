# peek-kv

The native core of **PEEK** (*Predictive Queue-Informed KV Cache Management for LLM Serving*; Bing Xie, Zhipeng Wang, Masahiro Tanaka, Zhen Zheng), packaged on its own for serving engines.

- `PendingTree`: the requests waiting to be scheduled, as a radix tree updated incrementally as requests arrive and leave.
- `CacheMirror`: a copy of a KV cache tree's token structure, kept current from the cache's add / split / remove / reset events.
- `PendingTree.compute_main_hits_mirror(mirror)`: one co-walk of the two gives every waiting request's cache hit, comparing each shared prefix once instead of once per request.
- `PendingTree.clpm_order(...)`: PEEK's cluster-LPM admission order, which admits waiting requests that share a prefix together, with an oldest-first fairness lane.

It backs the `peek-lpm` and `peek` scheduling policies in SGLang (`--schedule-policy`, `pip install "sglang[peek]"`) and vLLM (`--scheduling-policy`, `pip install "vllm[peek]"`).

```python
from peek_kv import CacheMirror, PendingTree
```

Source: https://github.com/xiexbing/peek. License: Apache-2.0.
