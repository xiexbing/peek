## Motivation

`--schedule-policy lpm` matches every waiting request against the KV cache on every pass, so a prefix shared by *n* waiting requests is walked *n* times. On long shared prefixes this costs ~3 ms per pass at 128 waiting; above 128, lpm gives up and falls back to FCFS.

## What this adds

`--schedule-policy peek-lpm`: **lpm's exact order**, computed from a radix tree of the waiting queue (PEEK §3.1, Algorithm 1).

- `PendingQueueTree` (`managers/pending_tree.py`) keeps the waiting queue as a radix tree, updated as requests arrive and leave.
- One co-walk of this tree and a native mirror of the KV cache gives every request's device hit, comparing each shared prefix once. Hits equal what `match_kv_cache` sets, and the sort is lpm's own, so the order is identical.
- No 128-request cutoff on walk passes (§3.3); `SGLANG_PEEK_LPM_PREFIX_MATCH_MAX` (default 0) re-imposes one.
- `UnifiedTreeCore.structure_observer`: an optional hook (`None` by default) on add, split, remove and reset that keeps the mirror current.
- The tree comes from the optional `peek-kv` package (`pip install "sglang[peek]"`). No other policy touches the new code.

## Scope

Deliberately narrow: **peek-lpm is never more expensive than lpm.** Where the walk applies it is cheaper; everywhere else it *is* lpm.

| | When | peek-lpm |
|---|---|---|
| **Walk** | Device-only KV cache, Python tree core (peek-lpm selects it), `page_size = 1`, full attention, no namespaced request waiting | lpm's order via the walk, no cutoff |
| **lpm, whole deployment** (checked at startup) | HiCache / storage, session cache, Rust tree core, `page_size > 1`, SWA / mamba, EAGLE | Switched to lpm, cutoff and bounded window included |
| **lpm, this pass** (checked every pass) | A LoRA / `extra_key`, `cache_salt`, multimodal positional-override or dLLM request is waiting; external linker; `SGLANG_RADIX_FORCE_MISS` | lpm's matching and cutoff; the walk resumes when that request leaves |

Follow-ups: walk support for the lpm rows, and PEEK §3.2 (cLPM ordering, fairness lane, queue-aware eviction).

Known difference: walk passes refresh LRU recency through the existing waiting-prefix refresh, not lpm's per-match touch, so eviction recency can differ slightly. Admission order does not.

## Cost

`calc_priority` per pass (100 groups × 4096-token shared prefixes, half cached; median of 30; H100):

| waiting | peek-lpm | lpm | saving |
|---|---|---|---|
| 8 | 0.10 ms | 0.23 ms | 2.2× |
| 16 | 0.13 ms | 0.40 ms | 3.2× |
| 32 | 0.15 ms | 1.08 ms | 7.4× |
| 64 | 0.18 ms | 2.00 ms | 11× |
| 128 | 0.31 ms | 2.94 ms | 9.5× |
| 512 | 1.18 ms | FCFS (ranking: 12.3 ms) | 10× vs ranking |
| 2048 | 3.11 ms | FCFS (ranking: 58.8 ms) | 19× vs ranking |

Pending-tree overhead within a peek-lpm pass (same workload; 4 requests leave and 4 arrive per pass; separate run):

| waiting | sync | walk | rest of the pass (lpm's own check and sort) | total |
|---|---|---|---|---|
| 8 | 36 µs | 11 µs | 33 µs | 79 µs |
| 32 | 41 µs | 19 µs | 70 µs | 129 µs |
| 128 | 56 µs | 54 µs | 158 µs | 268 µs |
| 512 | 130 µs | 193 µs | 466 µs | 789 µs |
| 2048 | 526 µs | 895 µs | 1,847 µs | 3,269 µs |

Sync diffs the queue against the tree (O(N)) and inserts arrivals: one 4,160-token request takes 7–18 µs.

Per waiting request, and as a share of one scheduling cycle (a decode step: 2.7 ms for Qwen3-1.7B on H100, measured on the live server; larger models have longer steps, so smaller shares):

| waiting | peek-lpm per request | lpm per request (ranking) | peek-lpm pass, % of cycle | lpm pass, % of cycle |
|---|---|---|---|---|
| 8 | 9.9 µs | 29 µs | 2.9% | 9% |
| 32 | 4.0 µs | 34 µs | 4.8% | 40% |
| 128 | 2.1 µs | 23 µs | 9.9% | 109% |
| 512 | 1.5 µs | 24 µs | 29% | 456% (FCFS instead: 0.4%) |
| 2048 | 1.6 µs | 29 µs | 121% | 2178% (FCFS instead: 0.9%) |

The queue is ranked once per prefill batch, not every decode step. On the live server: 0.14 ms per pass at 4 req/s (5% of a cycle; lpm 0.23 ms, 9%), and 6.1 ms with ~300 waiting (about two cycles, 150 passes in the run), where lpm stops ranking.

Memory: the pending tree holds ~3 bytes per waiting token (26 MB at 2048 waiting × 4K tokens); the mirror ~4 bytes per cached token (4 MB per 1M). The Python tree core peek-lpm selects costs the same as the Rust core per cache operation (insert 150 vs 151 µs, match 44 vs 42 µs; +3% insert with the mirror).

## Tests

All at head `9736b98`, `peek-kv` 0.1.0 installed from PyPI. GPU runs started at `3343c54`; the commits since add a guard against a second cache observer (never created), tests and comments, so behavior is the same.

- [x] Unit, 63 passed (26 in `test_peek_lpm_policy.py`): walk hits == `match_kv_cache` through inserts, splits, evictions and namespaced entries; order and `num_matched_prefix_tokens` == lpm's; retraction; out-of-range tokens fall back; scope boundaries. A randomized test runs 6 × 250-step lifecycles (arrivals, LoRA / `cache_salt`, admission, aborts, retraction, eviction, flush) and requires peek-lpm == lpm after every pass; it fails on the pre-fix retraction bug.
- [x] Live server, Qwen3-1.7B on H100, 100 groups × 4096-token prefixes:
  - 4 req/s, 1,200 requests: 140 µs/pass vs lpm's 234 µs (Rust core) / 249 µs (Python core); TTFT p50 30.9 / 28.5 / 30.7 ms; 3.33 req/s and 95.81% cache hit for all three.
  - Deep queue (8 running, 800 sent at once, up to 752 waiting): peek-lpm ranked all 150 passes by the walk (6.1 ms/pass); lpm fell back to FCFS above 128. TTFT p50 20.9 vs 28.9 s, throughput 13.9 vs 12.7 req/s, cache hit 94.0 vs 94.3%. One run each.
  - Shadow lpm (uncapped) checked every pass: 0 order or match mismatches in 993 passes at 4 req/s and in 148 passes at up to 752 waiting (46,234 requests ranked).
  - Greedy, `--enable-deterministic-inference`: generated text identical to lpm on 200/200 requests (lpm vs a second lpm run: also 200/200).

## Authors

Bing Xie, Zhipeng Wang, Masahiro Tanaka, Zhen Zheng. *PEEK: Predictive Queue-Informed KV Cache Management for LLM Serving* (2026), https://github.com/xiexbing/peek
