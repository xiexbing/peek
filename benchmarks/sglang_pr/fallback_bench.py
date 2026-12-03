"""peek-lpm cost when the walk cannot rank the pass (one cache_salt request in the queue)."""
import statistics
import sys
import time

import depth_bench as b


def run(n, salted):
    sp, q, req = b.make("peek-lpm", n)
    if salted:
        q[0].cache_salt = "tenant-a"  # stays in the queue every pass
    keep = q[0]
    sp.calc_priority(list(q))
    ts = []
    for _ in range(b.PASSES):
        q = [keep] + q[5:] + [req() for _ in range(4)]
        t = time.perf_counter()
        sp.calc_priority(list(q))
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e6


print(f"{'N':>6} {'walk':>10} {'fallback':>10}   us/pass")
for n in [int(x) for x in sys.argv[1:]] or [128, 512, 2048]:
    print(f"{n:>6} {run(n, False):>10.0f} {run(n, True):>10.0f}", flush=True)
