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

"""Eviction scorer: the memoized/cursor `_max_ancestor_demand` must give the
same eviction priority as the original per-level re-walk, under pending-tree
churn, sglang-style node splits, and leaf-eviction cascades. CPU-only."""
import random
from array import array

import pytest

from peek._core import PendingTree
from peek.online import eviction as ev

pytestmark = pytest.mark.skipif(
    not hasattr(PendingTree(), "demand_step"), reason="peek._core lacks demand_step (rebuild)"
)


def _reference(node, tree):
    """Original O(levels x path) algorithm, kept verbatim as the oracle."""
    segments = []
    cur = node
    while cur is not None and getattr(cur, "parent", None) is not None and cur.parent is not cur:
        key = getattr(cur, "key", None)
        if key is None:
            break
        segments.append(list(key.token_ids))
        cur = cur.parent
    if not segments:
        return 0, 0, 0
    mv = ml = lv = 0
    anc = []
    for seg in reversed(segments):
        anc = anc + seg
        lv += 1
        d = tree.pending_demand(anc)
        if d * len(anc) > mv:
            mv, ml = d * len(anc), len(anc)
        if d == 0 and mv > 0:
            break
    return mv, ml, lv


def _prio(t):  # what get_priority consumes: value*(1+levels), path_len
    return t[0] * (1 + t[2]), t[1]


class _Key:
    def __init__(self, toks):
        self.token_ids = array("q", toks)  # sglang 0.5.23 RadixKey.token_ids


class _Node:
    def __init__(self, toks, parent):
        self.key = _Key(toks) if toks is not None else None
        self.parent = parent
        self.children = []
        if parent is not None:
            parent.children.append(self)


def _full_path(n):
    out = []
    while n.parent is not None:
        out = list(n.key.token_ids) + out
        n = n.parent
    return out


@pytest.mark.parametrize("seed", range(12))
def test_memo_matches_reference_under_churn(seed):
    rng = random.Random(seed)
    vocab = rng.choice([3, 50, 32000])  # tiny vocab => many partial-edge matches
    root = _Node(None, None)
    leaves = []
    for _ in range(rng.randrange(1, 5)):
        t = _Node([rng.randrange(vocab) for _ in range(rng.randrange(1, 300))], root)
        for _ in range(rng.randrange(1, 5)):
            cur = t
            for _ in range(rng.randrange(1, 10)):
                cur = _Node([rng.randrange(vocab) for _ in range(rng.randrange(1, 200))], cur)
            leaves.append(cur)
    pt = PendingTree()
    live, rid = [], 0
    for _ in range(250):
        r = rng.random()
        if r < 0.3 and leaves:
            p = _full_path(rng.choice(leaves))
            pt.insert(rid, p[: rng.randrange(len(p) + 1)] + [rng.randrange(3) for _ in range(rng.randrange(4))])
            live.append(rid)
            rid += 1
        elif r < 0.45 and live:
            pt.discard(live.pop(rng.randrange(len(live))))
        elif r < 0.55 and leaves:  # split: new parent takes key[:k]
            n = rng.choice(leaves)
            toks = list(n.key.token_ids)
            if len(toks) > 1:
                k = rng.randrange(1, len(toks))
                p = n.parent
                p.children.remove(n)
                mid = _Node(toks[:k], p)
                n.key, n.parent = _Key(toks[k:]), mid
                mid.children.append(n)
        elif r < 0.65 and leaves:  # evict a leaf; cascade parent to leaf
            lf = leaves.pop(rng.randrange(len(leaves)))
            p = lf.parent
            p.children.remove(lf)
            lf.parent = None
            if p.parent is not None and not p.children:
                leaves.append(p)
        for lf in rng.sample(leaves, min(len(leaves), 6)):
            assert _prio(ev._max_ancestor_demand(lf, pt)) == _prio(_reference(lf, pt))
            assert _prio(ev._max_ancestor_demand_linear(lf, pt)) == _prio(_reference(lf, pt))


def test_duck_typed_tree_falls_back():
    class View:  # a duck-typed tree that only offers pending_demand
        def __init__(self, t):
            self.t = t

        def pending_demand(self, path):
            return self.t.pending_demand(path)

    pt = PendingTree()
    pt.insert(1, [1, 2, 3, 4])
    root = _Node(None, None)
    leaf = _Node([3, 4, 9], _Node([1, 2], root))
    assert _prio(ev._max_ancestor_demand(leaf, View(pt))) == _prio(_reference(leaf, pt))


def test_version_bumps_on_mutation():
    pt = PendingTree()
    v0 = pt.version()
    pt.insert(1, [1, 2])
    assert pt.version() > v0
    v1 = pt.version()
    pt.discard(1)
    assert pt.version() > v1
