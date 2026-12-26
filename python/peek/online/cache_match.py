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

"""Cache-side matchers for the dual-walk over sglang's radix cache.

Both matchers compute the same thing -- how far a token sequence descends
sglang's radix cache (children keyed by first token, edges in
``child.key.token_ids``) -- and are kept free of sglang imports so they can
be tested against fake trees.

* ``full_path_matcher`` is the original per-edge callback for
  ``PendingTree.compute_main_hits``: every call re-walks the cache from the
  root over the edge's FULL path, comparing token by token in Python.
* ``stepwise_matcher`` feeds ``PendingTree.compute_main_hits_stepwise``: the
  walk resumes from the parent edge's cache position (a cursor), so each
  shared prefix is compared once, and comparisons are C-level slice
  equality. Hits are identical to ``full_path_matcher``.
"""

from typing import Any, Callable, List, Tuple


def full_path_matcher(cache_root: Any) -> Callable[[List[int]], int]:
    """Original dual-walk callback: longest cached prefix of ``tokens``."""

    def _cache_match(tokens):
        cur = cache_root
        consumed = 0
        while consumed < len(tokens):
            first = tokens[consumed]
            children = getattr(cur, "children", {})
            child = children.get(first)
            if child is None:
                return consumed
            edge = list(child.key.token_ids)
            rem = tokens[consumed:]
            common = 0
            for a, b in zip(edge, rem):
                if a != b:
                    break
                common += 1
            consumed += common
            if common < len(edge):
                return consumed
            cur = child
        return consumed

    return _cache_match


def _common_len(a: List[int], a_off: int, b: List[int], b_off: int, n: int) -> int:
    """Length of the common prefix of a[a_off:a_off+n] and b[b_off:b_off+n].

    One C-level slice comparison in the common (fully matching) case; a
    binary search over slice comparisons only on the single mismatching edge.
    """
    if a[a_off:a_off + n] == b[b_off:b_off + n]:
        return n
    lo, hi = 0, n - 1  # common length is in [lo, hi]; a full match is excluded
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[a_off:a_off + mid] == b[b_off:b_off + mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def stepwise_matcher(cache_root: Any) -> Tuple[Callable, Any]:
    """Return ``(step_fn, root_cursor)`` for ``compute_main_hits_stepwise``.

    A cursor is ``(node, key_tokens, offset)``: the cache node last entered,
    its edge tokens, and how many of them are already matched. Edge token
    lists are materialized once per cache node per walk.
    """
    keys: dict = {}

    def _key(node) -> List[int]:
        k = keys.get(id(node))
        if k is None:
            k = list(node.key.token_ids)
            keys[id(node)] = k
        return k

    def step(cursor, edge: List[int]):
        node, key, off = cursor
        i, n = 0, len(edge)
        while i < n:
            if off < len(key):
                m = min(len(key) - off, n - i)
                c = _common_len(key, off, edge, i, m)
                i += c
                off += c
                if c < m:
                    return i, None
                continue
            child = getattr(node, "children", {}).get(edge[i])
            if child is None:
                return i, None
            node, key, off = child, _key(child), 0
        return i, (node, key, off)

    return step, (cache_root, [], 0)


def device_prefix_reader(cache_root: Any, limit: int) -> Callable[[Any], int]:
    """Reader of each request's device-resident prefix, up to ``limit`` tokens.

    Under HiCache the dual-walk's hit spans device and host, while stock LPM's
    in-batch check reads the device prefix alone. Requests sharing their first
    ``limit`` tokens share the answer, so the cache is walked once per distinct
    head. Use within one pass only: moving a prefix between tiers leaves the
    tree's structure unchanged."""
    memo: dict = {}

    def read(req: Any) -> int:
        head = tuple(req.origin_input_ids[:limit])
        if len(head) < limit:
            head += tuple((req.output_ids or ())[: limit - len(head)])
        found = memo.get(head)
        if found is None:
            node, n = cache_root, 0
            while n < len(head):
                child = node.children.get(head[n])
                # A node leaves the device only after its children, so the
                # device-resident part of a path is a prefix of it.
                if child is None or child.evicted:
                    break
                edge = tuple(child.key.token_ids[: len(head) - n])
                c = _common_len(edge, 0, head, n, len(edge))
                n += c
                if c < len(child.key):
                    break
                node = child
            found = memo[head] = n
        return found

    return read
