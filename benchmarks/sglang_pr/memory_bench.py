"""Resident memory of peek-kv's PendingTree holding N waiting requests
(100 groups x 4096-token shared prefixes + 64-token unique tails, as the cost bench)."""
import random
from array import array

from peek_kv._core import PendingTree


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024


rng = random.Random(0)
prefixes = [array("q", [rng.randrange(1, 150000) for _ in range(4096)]) for _ in range(100)]
reqs = []
for i in range(2048):
    tail = array("q", [rng.randrange(150000, 200000) for _ in range(64)])
    reqs.append((prefixes[min(int(rng.paretovariate(1.0)) - 1, 99)] + tail).tobytes())

for n in (128, 512, 2048):
    t = PendingTree()
    base = rss_mb()
    for i in range(n):
        t.insert_i64_bytes(i, reqs[i], b"")
    used = rss_mb() - base
    toks = n * 4160
    print(f"{n:>5} waiting: {used:6.1f} MB  ({used * 2**20 / toks:.1f} bytes per waiting token)")
    del t
