# SPDX-License-Identifier: Apache-2.0
"""CPU-only comparison of the reference and native online scheduling paths.

Requires a release build of the native extension. No serving engine, model,
dataset, or CUDA installation is required. See benchmarks/README.md.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
from time import perf_counter_ns
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from peek import PendingTree
from peek.online import lpm_integration


REPO = Path(__file__).resolve().parents[1]
NOW = 100.0


@dataclass
class Request:
    rid: str
    origin_input_ids: list[int]
    output_ids: list[int] = field(default_factory=list)
    prefix_indices: list[int] = field(default_factory=list)


def cache_node(tokens=()):
    # Only the read-only SGLang radix-node protocol is needed by the cursor.
    return SimpleNamespace(key=SimpleNamespace(token_ids=tuple(tokens)), children={})


def match_from_root(root, tokens):
    # Same token comparison and slicing as the original SGLang callback.
    consumed = 0
    while consumed < len(tokens):
        children = getattr(root, "children", {})
        child = children.get(tokens[consumed])
        if child is None:
            return consumed
        edge = list(child.key.token_ids)
        remaining = tokens[consumed:]
        common = 0
        for a, b in zip(edge, remaining):
            if a != b:
                break
            common += 1
        consumed += common
        if common < len(edge):
            return consumed
        root = child
    return consumed


def fixture(size, length, group_size, seed):
    rng = random.Random(seed)
    tree, root = PendingTree(), cache_node()
    queue, rid_map, arrivals = [], {}, {}
    for first in range(0, size, group_size):
        group = first // group_size
        prefix = [10_000 + group] + [rng.randrange(1000) for _ in range(length - 1)]
        for index in range(first, min(first + group_size, size)):
            tokens = prefix + [100_000 + index]
            rid = str(index + 1)
            queue.append(Request(rid, tokens))
            rid_map[rid] = index + 1
            arrivals[rid] = NOW - rng.random() * 3.0
            tree.insert(index + 1, tokens)
        # Alternate full prefix + one suffix, partial prefix, and a miss.
        if group % 3 != 2:
            cached = prefix + [100_000 + first] if group % 3 == 0 else prefix[:length // 2]
            if cached:
                root.children[cached[0]] = cache_node(cached)
    rng.shuffle(queue)
    return tree, root, queue, rid_map, arrivals


def load_reference(ref, path):
    """Use the actual old adapter, not the new adapter's overflow fallback."""
    if path is not None:
        source = path.read_bytes()
        label = str(path)
    else:
        label = subprocess.check_output(
            ["git", "rev-parse", "--verify", ref + "^{commit}"], cwd=REPO, text=True
        ).strip()
        source = subprocess.check_output(
            ["git", "show", label + ":python/peek/online/lpm_integration.py"], cwd=REPO
        )
    module = ModuleType("reference_lpm_integration")
    exec(compile(source, label, "exec"), module.__dict__)
    return module, label


def measure(functions, resets, warmup, batches, iterations):
    samples = [[], []]
    for function, reset in zip(functions, resets):
        reset()
        for _ in range(warmup):
            function()
    for batch in range(batches):
        for index in (range(2) if batch % 2 == 0 else reversed(range(2))):
            resets[index]()
            start = perf_counter_ns()
            for _ in range(iterations):
                functions[index]()
            samples[index].append((perf_counter_ns() - start) / iterations / 1000)
    return {
        "reference_us": median(samples[0]),
        "native_us": median(samples[1]),
        "speedup": median(samples[0]) / median(samples[1]),
        "batch_us": {"reference": samples[0], "native": samples[1]},
    }


def run_case(args, reference, size, length):
    tree, root, queue, rid_map, arrivals = fixture(size, length, args.group_size, args.seed)

    def old_match():
        return tree.compute_main_hits(lambda tokens: match_from_root(root, tokens), 1)

    def new_match():
        return tree.compute_main_hits_cursor(root)

    hits = old_match()
    assert new_match() == hits, "Dual-Walk hit maps differ"
    kwargs = dict(main_hits=hits, arrival_ts=arrivals, group_major=True, dynamic_lane=True)

    def order(module):
        waiting = list(queue)
        deprioritized = module.peek_clpm_sort_inplace(waiting, rid_map, tree, **kwargs)
        return waiting, deprioritized

    def reset(module):
        module._dyn_lane_state.pop(id(tree), None)

    # Freeze age/EMA inputs, validate before timing, and reset the two EMA
    # states before each batch. Neither timed path includes a shadow check.
    with patch("time.time", new=lambda: NOW):
        reset(reference)
        reset(lpm_integration)
        for _ in range(12):
            old_queue, old_depr = order(reference)
            new_queue, new_depr = order(lpm_integration)
            assert [r.rid for r in old_queue] == [r.rid for r in new_queue], "cLPM order differs"
            assert old_depr == new_depr, "cLPM deprioritized IDs differ"
            assert reference._dyn_lane_state.get(id(tree)) == lpm_integration._dyn_lane_state.get(id(tree)), "EMA differs"

        try:
            dw = measure((old_match, new_match), (lambda: None, lambda: None),
                         args.warmup, args.batches, args.iterations)
            clpm = measure((lambda: order(reference), lambda: order(lpm_integration)),
                           (lambda: reset(reference), lambda: reset(lpm_integration)),
                           args.warmup, args.batches, args.iterations)
        finally:
            reset(reference)
            reset(lpm_integration)
    return {"queue_size": size, "prefix_tokens": length, "dualwalk": dw, "clpm": clpm}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument("--reference-ref", help="Trusted local Git ref before the cLPM optimization")
    ref.add_argument("--reference-file", type=Path, help="Trusted original lpm_integration.py")
    parser.add_argument("--queue-sizes", type=positive, nargs="+", default=[8, 32, 128])
    parser.add_argument("--prefix-lengths", type=positive, nargs="+", default=[128, 1024, 4096])
    parser.add_argument("--group-size", type=positive, default=4)
    parser.add_argument("--seed", type=int, default=1911)
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--batches", type=positive, default=7)
    parser.add_argument("--iterations", type=positive, default=25)
    parser.add_argument("--json", type=Path, help="Optional path for full timing samples")
    args = parser.parse_args()
    if not all(hasattr(PendingTree, name) for name in ("clpm_order", "compute_main_hits_cursor")):
        parser.error("Build the optimized PEEK extension in release mode first")
    reference, label = load_reference(args.reference_ref, args.reference_file)
    print(f"Reference: {label} | Python {platform.python_version()} | {platform.platform()}")
    print("Queue  Prefix | Dual-Walk reference/native (us), speedup | cLPM reference/native (us), speedup")
    results = []
    for size in args.queue_sizes:
        for length in args.prefix_lengths:
            row = run_case(args, reference, size, length)
            results.append(row)
            values = [f"{r['reference_us']:9.2f}/{r['native_us']:9.2f} {r['speedup']:6.2f}x"
                      for r in (row["dualwalk"], row["clpm"])]
            print(f"{size:5d} {length:7d} | {values[0]} | {values[1]}", flush=True)
    if args.json:
        config = {k: v for k, v in vars(args).items() if k not in ("json", "reference_file")}
        args.json.write_text(json.dumps({"reference": label, "python": platform.python_version(),
                                        "platform": platform.platform(), "config": config,
                                        "cases": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
