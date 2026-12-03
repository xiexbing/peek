"""Where peek-lpm's per-pass time goes: pending-tree sync (diff the queue, insert
arrivals, remove departures), the walk, and the rest of calc_priority (lpm's own
in-batch check and sort). Same workload as depth_bench.py; each pass admits 4
requests and 4 arrive. Medians of 30 passes, microseconds.
"""
import statistics
import sys
import time

import depth_bench as db

PASSES = 30


def bench(n):
    sp, q, req = db.make("peek-lpm", n)
    pt = sp.pending_tree
    sp.calc_priority(list(q))  # warm: builds the tree
    sync, walk, total, ins = [], [], [], []
    for _ in range(PASSES):
        q = q[4:] + [req() for _ in range(4)]
        t0 = time.perf_counter()
        pt.sync(q)  # 4 removes + 4 inserts
        t1 = time.perf_counter()
        pt.device_hits(q)  # sync is now a no-op: this is the walk
        t2 = time.perf_counter()
        sync.append(t1 - t0)
        walk.append(t2 - t1)
        q2 = q[4:] + [req() for _ in range(4)]
        t3 = time.perf_counter()
        sp.calc_priority(list(q2))  # full pass, for the total
        total.append(time.perf_counter() - t3)
        q = q2
    # One insert, alone: a 4160-token request into the tree.
    for _ in range(PASSES):
        r = req()
        t = time.perf_counter()
        pt._insert(r)
        ins.append(time.perf_counter() - t)
    med = lambda xs: statistics.median(xs) * 1e6
    return med(sync), med(walk), med(total), med(ins)


if __name__ == "__main__":
    print(f"{'N':>6} {'sync':>8} {'walk':>8} {'pass':>8} {'rest':>8} {'1 insert':>9}   us (median of {PASSES})")
    for n in [int(x) for x in sys.argv[1:]] or [8, 32, 128, 512, 2048]:
        s, w, t, i = bench(n)
        print(f"{n:>6} {s:>8.0f} {w:>8.0f} {t:>8.0f} {max(t - s - w, 0):>8.0f} {i:>9.1f}", flush=True)
