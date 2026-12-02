# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
import random
import time

import pytest

from peek import PendingTree
from peek.online import lpm_integration


@dataclass
class Request:
    rid: str
    origin_input_ids: list
    output_ids: list = field(default_factory=list)
    prefix_indices: list = field(default_factory=list)


class PythonReference:
    def __init__(self, tree):
        self.compute_req_scores = tree.compute_req_scores
        self.all_cluster_info = tree.all_cluster_info

    def clpm_order(self, *args):
        # Exercise the production reference path with the same input state.
        raise OverflowError


@pytest.mark.parametrize("group_major", [False, True])
@pytest.mark.parametrize("dynamic_lane", [False, True])
@pytest.mark.parametrize("a_share", [0.0, 0.7, 1.0])
def test_native_clpm_matches_python(monkeypatch, group_major, dynamic_lane, a_share):
    monkeypatch.setattr(time, "time", lambda: 100.0)
    monkeypatch.setattr(lpm_integration, "_dyn_lane_state", {})
    rng = random.Random(1911)
    tree = PendingTree()
    paths = [
        [],
        [1, 2],
        [1, 2, 3],
        [1, 2, 3],
        [1, 2, 3, 4],
        [1, 2, 3, 5],
        [1, 2, 6],
        [9, 8, 7],
        [9, 8, 6],
        [30, 31, 32],
    ]
    requests = []
    rid_map = {}
    for index, tokens in enumerate(paths, start=1):
        rid = str(index)
        if index < len(paths):
            rid_map[rid] = index
            tree.insert(index, tokens)
        requests.append(Request(rid, tokens[:-1], tokens[-1:]))
    reference = PythonReference(tree)

    for _ in range(24):
        queue = rng.sample(requests, rng.randrange(len(requests) + 1))
        hits = {index: rng.choice([0, 1, 2, 3, 6]) for index in rid_map.values()}
        arrivals = {req.rid: rng.choice([98.0, 99.9, 100.0]) for req in queue[:-1]}
        kwargs = dict(
            check_threshold=2,
            deprioritize_threshold=2,
            main_hits=hits,
            arrival_ts=arrivals,
            age_alpha=2.0,
            big_lane_share=a_share,
            group_major=group_major,
            dynamic_lane=dynamic_lane,
        )
        rust_queue, python_queue = list(queue), list(queue)
        native_deprioritized = lpm_integration.peek_clpm_sort_inplace(
            rust_queue, rid_map, tree, **kwargs
        )
        reference_deprioritized = lpm_integration.peek_clpm_sort_inplace(
            python_queue, rid_map, reference, **kwargs
        )
        assert native_deprioritized == reference_deprioritized
        assert [req.rid for req in rust_queue] == [req.rid for req in python_queue]
        assert lpm_integration._dyn_lane_state.get(id(tree)) == (
            lpm_integration._dyn_lane_state.get(id(reference))
        )


def test_native_clpm_preserves_large_python_sort_keys():
    tree = PendingTree()
    queue = [Request("a", [1]), Request("b", [2])]
    tree.insert(1, [1])
    tree.insert(2, [2])
    lpm_integration.peek_clpm_sort_inplace(
        queue, {"a": 1, "b": 2}, tree, main_hits={1: 1, 2: 1 << 70}
    )
    assert [request.rid for request in queue] == ["b", "a"]
