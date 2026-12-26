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

"""peek-kv: the native core of PEEK (https://github.com/xiexbing/peek).

``peek_kv._core`` provides ``PendingTree``, an incrementally maintained radix
tree of the requests waiting to be scheduled, and ``CacheMirror``, a copy of a
KV cache tree's token structure. One co-walk of the two
(``compute_main_hits_mirror``) gives every waiting request's KV-cache hit,
comparing each shared prefix once; ``clpm_order`` computes PEEK's cluster-LPM
admission order over the same tree.

It backs ``peek-lpm`` (the co-walk) and ``peek`` (cluster-LPM ordering) in
SGLang (``--schedule-policy``) and vLLM (``--scheduling-policy``).
"""

from peek_kv._core import CacheMirror, PendingTree

__all__ = ["CacheMirror", "PendingTree"]
