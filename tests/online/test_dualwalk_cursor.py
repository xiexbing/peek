# SPDX-License-Identifier: Apache-2.0

import random
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from peek import PendingTree


@dataclass
class CacheNode:
    tokens: tuple
    children: dict = field(default_factory=dict)

    @property
    def key(self):
        return SimpleNamespace(token_ids=self.tokens)


def compressed_cache(paths):
    root = CacheNode(())
    for path in paths:
        node = root
        for token in path:
            node = node.children.setdefault(token, CacheNode((token,)))

    # Coalesce unary paths; matching does not require markings at endpoints.
    def compress(node):
        for child in node.children.values():
            while len(child.children) == 1:
                descendant = next(iter(child.children.values()))
                child.tokens += descendant.tokens
                child.children = descendant.children
            compress(child)

    compress(root)
    return root


def match_from_root(root, tokens):
    hit = 0
    while hit < len(tokens):
        root = root.children.get(tokens[hit])
        if root is None:
            break
        end = hit
        for left, right in zip(root.tokens, tokens[hit:]):
            if left != right:
                break
            end += 1
        if end - hit != len(root.tokens):
            return end
        hit = end
    return hit


def assert_matches_reference(tree, root):
    reference = tree.compute_main_hits(lambda tokens: match_from_root(root, tokens), 1)
    assert tree.compute_main_hits_cursor(root) == reference
    return reference


def test_cursor_resumes_mid_edge_for_each_sibling():
    tree = PendingTree()
    tree.insert(1, [1, 2, 3, 4, 5])
    tree.insert(2, [1, 2, 9])
    tree.insert(3, [7, 8, 10, 11])
    tree.insert(4, [7, 8, 10, 12])
    tree.insert(5, [1, 2])
    tree.insert(6, [])
    root = compressed_cache([[1, 2, 3, 4], [7, 8]])
    assert assert_matches_reference(tree, root) == {1: 4, 2: 2, 3: 2, 4: 2, 5: 2, 6: 0}


@pytest.mark.parametrize("seed", [1, 42, 1911])
def test_cursor_after_tree_mutations(seed):
    rng = random.Random(seed)
    tree = PendingTree()
    requests = {}
    for index in range(60):
        if requests and index % 3 == 0:
            rid = rng.choice(list(requests))
            tree.remove(rid)
            del requests[rid]
        else:
            tokens = [rng.randrange(5) for _ in range(rng.randrange(9))]
            tree.insert(index, tokens)
            requests[index] = tokens
        cached = [tokens[:rng.randrange(len(tokens) + 1)]
                  for tokens in requests.values() if rng.randrange(3)]
        assert_matches_reference(tree, compressed_cache(cached))


def test_cursor_empty_pending_tree():
    assert assert_matches_reference(PendingTree(), compressed_cache([[1, 2]])) == {}
