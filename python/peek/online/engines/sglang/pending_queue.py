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

"""sglang's waiting requests as a ``PendingTree``, synced by diffing.

Diffing membership covers every path that changes the queue (arrival,
admission, abort, retraction) without hooking any of them. Kept free of
sglang imports so it can be tested with plain objects.
"""

from __future__ import annotations

from array import array
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from peek import PendingTree


def _outside_token_match(req: Any) -> bool:
    """Whether token ids alone do not decide what ``req`` matches in the cache."""
    media = getattr(req, "media_prefix_identity", None)
    session = getattr(req, "session", None)
    is_dllm = getattr(req, "is_dllm", None)
    return bool(
        getattr(req, "extra_key", None) is not None      # LoRA namespace
        or getattr(req, "cache_salt", None) is not None
        or getattr(req, "positional_embed_overrides", None) is not None
        or (is_dllm is not None and is_dllm())
        # A streaming-session turn matches its slot's KV, outside the tree.
        or (session is not None and getattr(session, "streaming", False))
        or (media is not None and media.boundaries)
    )


class PendingQueue:
    def __init__(self) -> None:
        self.tree = PendingTree()
        self.ids: Dict[str, int] = {}   # rid -> the tree's integer id
        self._next = 0                  # never rewinds: ids are not reused
        # rid -> (req, prompt length, output length) as inserted. The object
        # and lengths catch what the rid alone does not: a retracted request
        # back with more output, an abort shrinking a queued prompt in place,
        # a finished request's rid reused by a new one.
        self._held: Dict[str, Tuple[Any, int, int]] = {}
        # Held requests whose cache match token ids alone do not decide.
        self.unrankable: Set[str] = set()

    def __len__(self) -> int:
        return len(self._held)

    def sync(self, reqs: Iterable[Any]) -> Optional[Tuple[List[str], List[str]]]:
        """Make the tree hold exactly ``reqs``. Returns (rids inserted, rids
        gone), or None if nothing changed."""
        reqs = list(reqs)
        current = {
            r.rid: (r, len(r.origin_input_ids), len(r.output_ids or ()))
            for r in reqs
        }
        held = self._held
        if current == held:
            return None
        for rid, entry in held.items():
            if current.get(rid) != entry:
                self.tree.discard(self.ids.pop(rid))
                self.unrankable.discard(rid)
        arrived = []
        for rid, (r, _, _) in current.items():
            if rid not in self.ids:
                self._insert(r)
                arrived.append(rid)
        gone = [rid for rid in held if rid not in current]
        self._held = current
        return arrived, gone

    def _insert(self, req: Any) -> None:
        i = self._next
        self._next += 1
        self.ids[req.rid] = i
        if _outside_token_match(req):
            self.unrankable.add(req.rid)
        prompt, output = req.origin_input_ids, req.output_ids
        try:
            if (
                type(prompt) is array and prompt.typecode == "q"
                and (not output or (type(output) is array and output.typecode == "q"))
            ):
                # Hand the int64 buffers to Rust: one copy, no Python list.
                self.tree.insert_i64_bytes(
                    i, prompt.tobytes(), output.tobytes() if output else b"")
            else:
                self.tree.insert(i, list(prompt) + list(output or ()))
        except (ValueError, OverflowError, TypeError):
            # A token id outside [0, 2^32).
            self.unrankable.add(req.rid)

    def rankable(self, waiting: Iterable[Any]) -> bool:
        """Whether tokens alone decide every waiting request's cache match."""
        bad = self.unrankable
        return not bad or not any(r.rid in bad for r in waiting)

    def mismatches(self, reqs: Iterable[Any]) -> Tuple[int, int, int]:
        """(missing, extra, token mismatches) of the tree against ``reqs``."""
        missing = wrong = 0
        rids = set()
        for r in reqs:
            rids.add(r.rid)
            i = self.ids.get(r.rid)
            stored = None if i is None else self.tree.tokens(i)
            if stored is None:
                missing += r.rid not in self.unrankable
            elif stored != list(r.origin_input_ids) + list(r.output_ids or ()):
                wrong += 1
        return missing, sum(rid not in rids for rid in self._held), wrong
