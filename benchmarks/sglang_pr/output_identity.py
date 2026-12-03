"""Generated-text identity: same prompts, greedy, deterministic server -> same text.

Sends a fixed shared-prefix workload (G groups x Q questions, shuffled with a
fixed seed) to a running sglang server and writes {request_id: text} as JSON.
Run it once per --schedule-policy and compare the files with --compare.

  python output_identity.py --port 30000 --out lpm.json
  python output_identity.py --compare lpm.json peek-lpm.json
"""

import argparse
import asyncio
import json
import random
import sys

WORDS = (
    "cache prefix token radix tree queue request schedule model layer batch "
    "memory latency throughput attention decode prefill shared group policy order"
).split()


def workload(groups, questions, prefix_words, seed):
    rng = random.Random(seed)
    reqs = []
    for g in range(groups):
        doc = " ".join(rng.choice(WORDS) for _ in range(prefix_words))
        for q in range(questions):
            ask = " ".join(rng.choice(WORDS) for _ in range(12))
            reqs.append((f"g{g}q{q}", f"Document {g}:\n{doc}\n\nQuestion {q}: {ask}\nAnswer:"))
    rng.shuffle(reqs)
    return reqs


async def run(args):
    import aiohttp

    url = f"http://127.0.0.1:{args.port}/v1/completions"
    sem = asyncio.Semaphore(args.concurrency)
    out = {}

    async def one(session, rid, prompt):
        async with sem:
            body = {
                "model": args.model,
                "prompt": prompt,
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
            }
            async with session.post(url, json=body) as r:
                r.raise_for_status()
                out[rid] = (await r.json())["choices"][0]["text"]

    reqs = workload(args.groups, args.questions, args.prefix_words, args.seed)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await asyncio.gather(*(one(s, rid, p) for rid, p in reqs))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=0, sort_keys=True)
    print(f"{len(out)} completions -> {args.out}")


def compare(paths):
    runs = [json.load(open(p)) for p in paths]
    base = runs[0]
    ok = True
    for p, r in zip(paths[1:], runs[1:]):
        diff = [k for k in base if base[k] != r.get(k)]
        missing = set(base) ^ set(r)
        status = "IDENTICAL" if not diff and not missing else "DIFFERENT"
        print(f"{paths[0]} vs {p}: {status} ({len(base) - len(diff)}/{len(base)} equal, {len(missing)} missing)")
        for k in diff[:3]:
            print(f"  {k}:\n    {base[k]!r}\n    {r.get(k)!r}")
        ok &= status == "IDENTICAL"
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--groups", type=int, default=20)
    ap.add_argument("--questions", type=int, default=10)
    ap.add_argument("--prefix-words", type=int, default=1500)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs="+")
    a = ap.parse_args()
    if a.compare:
        sys.exit(0 if compare(a.compare) else 1)
    asyncio.run(run(a))
