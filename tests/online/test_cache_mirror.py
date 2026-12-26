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

"""CacheMirror tracks sglang's real Python UnifiedTreeCore exactly, and the
native mirror dual-walk equals the Python stepwise dual-walk.

Drives the REAL tree-core structural primitives (_add_new_node, _split_node,
_remove_leaf_from_parent, reset) on CPU with a stub KV component, through the
hooks peek installs. Each step compares:
  * mirror.paths()               vs  the real sglang tree's node paths
  * compute_main_hits_mirror     vs  compute_main_hits_stepwise(stepwise_matcher)
"""

import random

import pytest

sglang = pytest.importorskip("sglang")
try:
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
except Exception:  # pragma: no cover - older sglang
    pytest.skip("needs sglang's UnifiedTreeCore", allow_module_level=True)

from array import array
from types import SimpleNamespace

import torch
from sglang.srt.mem_cache.kv.plan import TreeSlot
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType

from peek._core import PendingTree
from peek.online import cache_mirror
from peek.online.cache_match import stepwise_matcher


class _Comp:
    """Stub FULL component: just enough surface for the structural primitives."""

    component_type = ComponentType.FULL
    is_evict_device_ongoing = False
    tree_core = None

    def reclaimable_value_len(self, node):
        cd = node.component_data[ComponentType.FULL]
        return 0 if cd.value is None else len(cd.value)

    def redistribute_on_node_split(self, new_parent, child):
        cd_c = child.component_data[ComponentType.FULL]
        cd_n = new_parent.component_data[ComponentType.FULL]
        n = len(new_parent.key)
        if cd_c.value is not None:
            cd_n.value, cd_c.value = cd_c.value[:n].clone(), cd_c.value[n:].clone()

    def discard_deleted_session_leaf(self, node):
        pass

    def refresh_lru(self, *a, **k):
        pass

    def __getattr__(self, name):  # any other hook the core calls: no-op
        return lambda *a, **k: None


def _core():
    params = SimpleNamespace(
        page_size=1, is_eagle=False, enable_session_radix_cache=False,
        eviction_policy="lru", eviction_policy_config=None,
        token_to_kv_pool_allocator=SimpleNamespace(device="cpu"),
        enable_kv_cache_events=False, dynamo_kv_event_format=False,
        kv_event_lora_names=None,
        tree_slots=(TreeSlot(component=str(ComponentType.FULL), family="full"),),
    )
    return UnifiedTreeCore(params, {ComponentType.FULL: _Comp()})


def _insert(core, toks):
    """Radix insert through the real primitives (split + add)."""
    node, i = core.root_node, 0
    while i < len(toks):
        child = node.children.get(toks[i])
        if child is None:
            core._add_new_node(node, RadixKey(array("q", toks[i:]), None),
                               torch.arange(len(toks) - i))
            return
        edge = list(child.key.token_ids)
        c = 0
        while c < len(edge) and i + c < len(toks) and edge[c] == toks[i + c]:
            c += 1
        if c < len(edge):
            new, _ = core._split_node(child.key, child, c)  # as sglang calls it
            node, i = new, i + c
            continue
        node, i = child, i + c


def _leaves(core):
    out, st = [], [core.root_node]
    while st:
        n = st.pop()
        if n is not core.root_node and not n.children:
            out.append(n)
        st.extend(n.children.values())
    return out


def _sg_paths(core):
    out, st = [], [(core.root_node, [])]
    while st:
        n, p = st.pop()
        for c in n.children.values():
            q = p + list(c.key.token_ids)
            out.append(q)
            st.append((c, q))
    return sorted(out)


def _python_hits(pt, core):
    step, cur = stepwise_matcher(core.root_node)
    return pt.compute_main_hits_stepwise(step, cur, 1)


@pytest.mark.parametrize("seed", range(12))
def test_mirror_tracks_real_tree_and_walk_matches(seed):
    rng = random.Random(seed)
    core = _core()
    m = cache_mirror.attach(core)
    V = rng.choice([3, 8, 50])            # small vocab -> many splits/collisions
    bases = [[rng.randrange(V) for _ in range(rng.randrange(1, 40))] for _ in range(6)]

    def seq():
        b = rng.choice(bases)
        return b[: rng.randrange(0, len(b) + 1)] + [rng.randrange(V) for _ in range(rng.randrange(0, 12))]

    pt = PendingTree()
    live, nxt = {}, 0
    for step in range(300):
        op = rng.random()
        if op < 0.45:
            t = seq()
            if t:
                _insert(core, t)
        elif op < 0.65:
            lv = _leaves(core)
            for n in rng.sample(lv, min(len(lv), rng.randrange(1, 4))):
                core._remove_leaf_from_parent(n)
        elif op < 0.67:
            core.reset()
        elif op < 0.85:
            t = seq()
            if t:
                pt.insert(nxt, t); live[nxt] = t; nxt += 1
        elif live:
            r = rng.choice(list(live)); pt.remove(r); del live[r]
        assert m.broken() is None, m.broken()
        assert m.paths() == _sg_paths(core), f"structure diverged at step {step}"
        assert pt.compute_main_hits_mirror(m) == _python_hits(pt, core), f"hits diverged at step {step}"


def test_bootstrap_from_populated_tree():
    rng = random.Random(7)
    core = _core()
    for _ in range(50):
        _insert(core, [rng.randrange(5) for _ in range(rng.randrange(1, 30))])
    m = cache_mirror.bootstrap(core)
    assert m.broken() is None and m.paths() == _sg_paths(core)


def _hits(m, *prompts):
    pt = PendingTree()
    for i, p in enumerate(prompts):
        pt.insert(i, p)
    hits = pt.compute_main_hits_mirror(m)
    return [hits.get(i, 0) for i in range(len(prompts))]


@pytest.mark.parametrize("ns", [{"extra_key": "lora-a"}, {"cache_salt": "s"}])
def test_namespaced_nodes_are_skipped(ns):
    core = _core()
    m = cache_mirror.attach(core)
    child = core._add_new_node(
        core.root_node, RadixKey(array("q", [1, 2, 3]), **ns), torch.arange(3))
    core._split_node(child.key, child, 2)
    core._remove_leaf_from_parent(child)
    _insert(core, [1, 2, 9])
    assert m.broken() is None
    assert _hits(m, [1, 2, 3], [1, 2, 9, 9]) == [2, 3]


@pytest.mark.parametrize("tokens", [array("q", [1, -1]), [1, 1 << 40]])
def test_unmirrorable_token_breaks_mirror(tokens):
    core = _core()
    m = cache_mirror.attach(core)
    node = SimpleNamespace(id=1, key=RadixKey(array("q", [1, 2])), children={})
    node.key.token_ids = tokens
    cache_mirror._add(m, int(core.root_node.id), 1, node.key)
    assert m.broken() is not None
    with pytest.raises(RuntimeError):
        PendingTree().compute_main_hits_mirror(m)
    core.reset()                          # a cache reset starts it again
    assert m.broken() is None


def test_insert_i64_bytes_equals_list_insert():
    rng = random.Random(3)
    a, b = PendingTree(), PendingTree()
    for rid in range(40):
        o = array("q", [rng.randrange(1 << 20) for _ in range(rng.randrange(0, 300))])
        out = array("q", [rng.randrange(1 << 20) for _ in range(rng.randrange(0, 5))])
        a.insert(rid, list(o) + list(out))
        b.insert_i64_bytes(rid, o.tobytes(), out.tobytes())
        assert a.tokens(rid) == b.tokens(rid)
    assert a.all_cluster_info() == b.all_cluster_info()
    with pytest.raises(ValueError):
        b.insert_i64_bytes(0, b"", b"")
    with pytest.raises(ValueError):
        b.insert_i64_bytes(999, array("q", [-1]).tobytes(), b"")
