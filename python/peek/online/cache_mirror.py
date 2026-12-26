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

"""Keep a native mirror (``peek._core.CacheMirror``) of sglang's
Python tree-core structure, so the scheduler's dual-walk runs in Rust.

sglang's ``UnifiedTreeCore`` changes its token structure in exactly five
methods; each is wrapped once at class level and replays its effect into the
instance's mirror (``tree_core._peek_mirror``):

* ``_add_new_node``            new child under a parent
* ``insert_host``              new host-only child (HiCache prefetch refill)
* ``_split_node``              node split (path set unchanged, ids change)
* ``_remove_leaf_from_parent`` leaf deleted
* ``reset``                    whole tree cleared

The walk then matches ``cache_match.stepwise_matcher`` exactly (it descends
``children`` by first token over every node, whatever tier holds its KV).
Namespaced nodes (LoRA ``extra_key``, ``cache_salt``) are skipped: a namespaced
subtree never holds an un-namespaced prefix, so the mirror stays exact for the
requests the walk ranks (it never ranks a namespaced one). Anything else the
mirror cannot represent exactly -- page_size != 1, bigram keys, key limits,
media identities, token ids outside u32 -- marks it broken, and the scheduler
matches per request instead. Never guesses. Tested against sglang 1.0.1.
"""

from __future__ import annotations

import logging
from array import array
from typing import Any, Optional

from peek._core import CacheMirror

_log = logging.getLogger(__name__)
_installed = False


def _namespaced(key: Any) -> bool:
    return (getattr(key, "extra_key", None) is not None
            or getattr(key, "cache_salt", None) is not None)


def _unmirrorable(key: Any) -> Optional[str]:
    if getattr(key, "is_bigram", False):
        return "bigram key"
    if getattr(key, "limit", None) is not None:
        return "limited key"
    media = getattr(key, "media_identity", None)
    if media is not None and media.boundaries:
        return "media identity"
    return None


def _add(m: CacheMirror, parent_id: int, node_id: int, key: Any) -> None:
    if _namespaced(key):
        return
    why = _unmirrorable(key)
    if why is not None:
        m.mark_broken(f"{why} at node {node_id}")
        return
    t = key.token_ids
    if isinstance(t, array) and t.typecode == "q":
        m.add(parent_id, node_id, t.tobytes())
        return
    try:
        m.add_list(parent_id, node_id, list(t))
    except (OverflowError, TypeError):
        m.mark_broken(f"unmirrorable token at node {node_id}")


def bootstrap(tree_core: Any) -> CacheMirror:
    """Build a mirror of ``tree_core``'s current structure (one DFS)."""
    root = tree_core.root_node
    m = CacheMirror(int(root.id))
    if int(getattr(tree_core, "page_size", 1)) != 1:
        m.mark_broken(f"page_size={tree_core.page_size}")
        return m
    stack = [root]
    while stack:
        n = stack.pop()
        for child in n.children.values():
            _add(m, int(n.id), int(child.id), child.key)
            stack.append(child)
    return m


def attach(tree_core: Any) -> CacheMirror:
    install_hooks()
    m = bootstrap(tree_core)
    tree_core._peek_mirror = m
    return m


def get(tree_cache: Any) -> Optional[CacheMirror]:
    """Mirror for a UnifiedRadixCache (or its tree core), else None."""
    tc = getattr(tree_cache, "tree_core", tree_cache)
    return getattr(tc, "_peek_mirror", None)


def install_hooks() -> None:
    global _installed
    if _installed:
        return
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    o_add = UnifiedTreeCore._add_new_node
    o_split = UnifiedTreeCore._split_node
    o_remove = UnifiedTreeCore._remove_leaf_from_parent
    o_reset = UnifiedTreeCore.reset
    o_host = UnifiedTreeCore.insert_host

    def _add_new_node(self, parent, key, *a, **k):
        node = o_add(self, parent, key, *a, **k)
        m = self.__dict__.get("_peek_mirror")
        if m is not None:
            _add(m, int(parent.id), int(node.id), node.key)
        return node

    def _split_node(self, key, child, split_len, *a, **k):
        out = o_split(self, key, child, split_len, *a, **k)
        m = self.__dict__.get("_peek_mirror")
        if m is not None and not _namespaced(child.key):
            m.split(int(child.id), int(out[0].id), int(split_len))
        return out

    def _remove_leaf_from_parent(self, node, *a, **k):
        nid = int(node.id)
        out = o_remove(self, node, *a, **k)
        m = self.__dict__.get("_peek_mirror")
        if m is not None and not _namespaced(node.key):
            m.remove(nid)
        return out

    def reset(self, *a, **k):
        out = o_reset(self, *a, **k)
        m = self.__dict__.get("_peek_mirror")
        if m is not None:
            m.reset(int(self.root_node.id))
            if int(getattr(self, "page_size", 1)) != 1:
                m.mark_broken(f"page_size={self.page_size}")
        return out

    def insert_host(self, *a, **k):
        out = o_host(self, *a, **k)
        m = self.__dict__.get("_peek_mirror")
        if m is not None:
            nid = getattr(out, "inserted_host_node", None)
            if nid is not None and not m.contains(int(nid)):
                node = self.node_by_id(nid)
                _add(m, int(node.parent.id), int(nid), node.key)
        return out

    UnifiedTreeCore._add_new_node = _add_new_node
    UnifiedTreeCore._split_node = _split_node
    UnifiedTreeCore._remove_leaf_from_parent = _remove_leaf_from_parent
    UnifiedTreeCore.reset = reset
    UnifiedTreeCore.insert_host = insert_host
    _installed = True
    _log.warning("peek: cache-mirror hooks installed on UnifiedTreeCore")
