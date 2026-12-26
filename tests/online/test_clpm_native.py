# Copyright 2026 Bing Xie
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native Cluster-LPM (PendingTree.clpm_order via peek_clpm_sort_native) is
identical to the Python reference peek_clpm_sort_inplace: same admission order,
same deprioritized set, same dynamic-lane EMA state and stats, over randomized
queues and every option combination."""

import copy
import itertools
import random
from array import array

import pytest

from peek._core import PendingTree
import peek.online.lpm_integration as L


class R:
    def __init__(self, rid, toks, out, prefix_indices=None):
        self.rid = rid
        self.origin_input_ids = array("q", toks)
        self.output_ids = array("q", out)
        self.prefix_indices = prefix_indices


def _queue(rng):
    V = rng.choice([2, 5, 1000])
    bases = [[rng.randrange(V) for _ in range(rng.randrange(0, 80))] for _ in range(rng.randrange(1, 6))]
    pt, q, r2i, mh = PendingTree(), [], {}, {}
    n = rng.randrange(0, 70)
    for i in range(n):
        b = rng.choice(bases)
        toks = b[: rng.randrange(0, len(b) + 1)] + [rng.randrange(V) for _ in range(rng.randrange(0, 20))]
        out = [rng.randrange(V) for _ in range(rng.choice([0, 0, 0, 3]))]
        rid = f"r{i}"
        r2i[rid] = 1000 + i
        pt.insert(1000 + i, toks + out)
        q.append(R(rid, toks, out))
        mh[1000 + i] = rng.choice([0, 0, 1, 5, 31, 32, 33, 64, len(toks)])
    if rng.random() < 0.2:
        mh = {k: v for k, v in mh.items() if rng.random() < 0.7}   # missing hits -> 0
    rng.shuffle(q)
    now = 1_000_000.0
    mode = rng.random()
    if mode < 0.2:
        arr = None
    elif mode < 0.3:
        arr = {}
    else:
        arr = {r.rid: now - rng.random() * rng.choice([0.5, 3, 10]) for r in q if rng.random() < 0.9}
        if rng.random() < 0.3 and arr:
            arr[next(iter(arr))] = 0.0          # falsy arrival
    return pt, q, r2i, mh, arr


def _run(fn, pt, q, r2i, mh, arr, kw):
    qq = list(q)
    d = fn(qq, r2i, pt, main_hits=mh, arrival_ts=arr, **kw)
    return [r.rid for r in qq], set(d), dict(L._dyn_lane_state), dict(L._dyn_lane_stats)


OPTS = list(itertools.product(
    [False, True],                 # group_major
    [False, True],                 # dynamic_lane
    [0.0, 0.5, 3.0],               # age_alpha
    [0.0, 0.3, 0.7, 1.0],          # big_lane_share
    [(32, 32), (-1, 32), (0, 0), (1, 64), (64, 1)],  # (check, deprio) thresholds
    [0, 8, 32],                    # min_cluster_depth
))


@pytest.mark.parametrize("seed", range(40))
def test_native_equals_reference(seed, monkeypatch):
    import time
    monkeypatch.setattr(time, "time", lambda: 1_000_000.0)
    rng = random.Random(seed)
    for gm, dyn, alpha, share, (ct, dt), mcd in rng.sample(OPTS, 60):
        pt, q, r2i, mh, arr = _queue(rng)
        kw = dict(check_threshold=ct, deprioritize_threshold=dt, age_alpha=alpha,
                  big_lane_share=share, group_major=gm, dynamic_lane=dyn,
                  min_cluster_depth=mcd)
        # two consecutive cycles: the EMA carries state between them
        st0, ss0 = copy.deepcopy(L._dyn_lane_state), copy.deepcopy(L._dyn_lane_stats)
        ref = [_run(L.peek_clpm_sort_inplace, pt, q, r2i, mh, arr, kw) for _ in range(2)]
        L._dyn_lane_state.clear(); L._dyn_lane_state.update(st0)
        L._dyn_lane_stats.clear(); L._dyn_lane_stats.update(ss0)
        got = [_run(L.peek_clpm_sort_native, pt, q, r2i, mh, arr, kw) for _ in range(2)]
        assert got == ref, kw


def test_stale_tokens_fall_back_to_reference(monkeypatch):
    import time
    monkeypatch.setattr(time, "time", lambda: 1_000_000.0)
    rng = random.Random(1)
    pt, q, r2i, mh, arr = _queue(rng)
    while not q:
        pt, q, r2i, mh, arr = _queue(rng)
    # sglang abort rewrites origin_input_ids to one token while still queued
    q[0].origin_input_ids = array("q", [0])
    mh = {k: 0 for k in mh}
    kw = dict(check_threshold=32, deprioritize_threshold=1, big_lane_share=0.7)
    before = L._clpm_native_stats["stale_fallback"]
    ref = _run(L.peek_clpm_sort_inplace, pt, q, r2i, mh, arr, kw)
    got = _run(L.peek_clpm_sort_native, pt, q, r2i, mh, arr, kw)
    assert got[:2] == ref[:2]
    assert L._clpm_native_stats["stale_fallback"] == before + 1
