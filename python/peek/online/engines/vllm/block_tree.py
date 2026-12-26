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

"""vLLM's waiting requests as a ``PendingTree`` of prefix-cache block hashes.

Each waiting request is a path of its block hashes, so requests that share a
cached prefix share a path. Block hashes already cover everything that keys
vLLM's cache (multimodal inputs, LoRA, cache salt), so the tree's shared
prefixes are exactly the cache's. The tree also answers what eviction asks: how
many waiting requests need a given block. Kept free of vLLM imports.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from peek import PendingTree


class BlockTree:
    def __init__(self) -> None:
        self.tree = PendingTree()
        # The tree's tokens are 32-bit ids: each held block hash is interned
        # with a reference count (= waiting requests through it), and freed ids
        # are reused.
        self._id_of: Dict[bytes, int] = {}
        self._hash: List[Optional[bytes]] = []
        self._key: List[Any] = []       # cache key in group 0, built on demand
        self._refs: List[int] = []
        self._depth: List[int] = []     # position in the prefix, from 1
        self._free: List[int] = []
        # request_id -> (tree id, path of block ids, request)
        self._held: Dict[str, Tuple[int, List[int], Any]] = {}
        self._next = 0

    def __len__(self) -> int:
        return len(self._held)

    def __contains__(self, request_id: str) -> bool:
        return request_id in self._held

    def sync(self, requests: Sequence[Any]) -> Optional[Tuple[List[str], List[str]]]:
        """Make the tree hold exactly ``requests``. Returns (ids inserted, ids
        gone), or None if nothing changed."""
        held = self._held
        current = {r.request_id: r for r in requests}
        # By object and length too: an id can be reused by a new request, and a
        # preempted request comes back with more blocks.
        stale = [
            rid for rid, (_, path, r) in held.items()
            if current.get(rid) is not r or len(path) != len(r.block_hashes)
        ]
        for rid in stale:
            tree_id, path, _ = held.pop(rid)
            self.tree.discard(tree_id)
            self._release(path)
        arrived = []
        for rid, r in current.items():
            if rid not in held:
                path = self._intern(r.block_hashes)
                self.tree.insert(self._next, path)
                held[rid] = (self._next, path, r)
                self._next += 1
                arrived.append(rid)
        if not stale and not arrived:
            return None
        return arrived, [rid for rid in stale if rid not in current]

    def demand(self, block_hash: bytes) -> Tuple[int, int]:
        """(waiting requests whose prefix includes this block, its position in
        that prefix); (0, 0) if none."""
        i = self._id_of.get(block_hash)
        return (0, 0) if i is None else (self._refs[i], self._depth[i])

    def tree_id(self, request: Any) -> int:
        return self._held[request.request_id][0]

    def path(self, request: Any) -> List[int]:
        return self._held[request.request_id][1]

    def cached_blocks(
        self, is_cached: Callable[[Any], bool], cache_key: Callable[[bytes], Any]
    ) -> Dict[int, int]:
        """Each held request's leading cached blocks, by tree id, from one walk
        that checks each shared block once."""
        hashes, keys = self._hash, self._key

        def step(cursor, edge):
            for n, i in enumerate(edge):
                key = keys[i]
                if key is None:
                    key = keys[i] = cache_key(hashes[i])
                if not is_cached(key):
                    return n, None
            return len(edge), cursor

        return self.tree.compute_main_hits_stepwise(step, 0, 1)

    def _intern(self, block_hashes: Sequence[bytes]) -> List[int]:
        path = []
        for depth, h in enumerate(block_hashes, 1):
            i = self._id_of.get(h)
            if i is not None:
                self._refs[i] += 1
            elif self._free:
                i = self._free.pop()
                self._hash[i], self._refs[i], self._depth[i] = h, 1, depth
                self._id_of[h] = i
            else:
                i = len(self._hash)
                self._hash.append(h)
                self._key.append(None)
                self._refs.append(1)
                self._depth.append(depth)
                self._id_of[h] = i
            path.append(i)
        return path

    def _release(self, path: List[int]) -> None:
        for i in path:
            self._refs[i] -= 1
            if not self._refs[i]:
                del self._id_of[self._hash[i]]
                self._hash[i] = self._key[i] = None
                self._free.append(i)
