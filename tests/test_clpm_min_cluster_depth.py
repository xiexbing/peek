"""clpm_order's min_cluster_depth: a shared head shorter than it forms no cluster."""

from peek_kv._core import PendingTree


def _lane(head_len: int, min_cluster_depth: int):
    tree = PendingTree()
    head = list(range(50000, 50000 + head_len))
    rids, tok_lens = [], []
    for i in range(20):
        toks = head + [7000 + 50 * i + j for j in range(40)]
        tree.insert(i, toks)
        rids.append(i)
        tok_lens.append(len(toks))
    out = tree.clpm_order(
        rids=rids,
        main_hits=[0] * 20,
        tok_lens=tok_lens,
        arrival=[1.0 + i for i in range(20)],
        has_arrival=True,
        now=30.0,
        check_threshold=32,
        deprioritize_threshold=32,
        age_alpha=0.0,
        big_lane_share=0.7,
        group_major=True,
        dynamic_lane=True,
        slo_budget_s=2.0,
        prev_b=0.3,
        min_cluster_depth=min_cluster_depth,
    )
    assert out is not None
    order, _, lane = out
    assert sorted(order) == rids
    return lane


def test_default_depth_clusters_any_shared_head():
    # 0.2.0 behaviour: an 8-token head makes all 20 requests one cluster.
    assert _lane(head_len=8, min_cluster_depth=0)[0] == 0


def test_shallow_head_forms_no_cluster():
    assert _lane(head_len=8, min_cluster_depth=32)[0] == 20


def test_head_at_least_min_depth_still_clusters():
    assert _lane(head_len=40, min_cluster_depth=32)[0] == 0
