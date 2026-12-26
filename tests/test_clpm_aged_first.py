"""clpm_order's aged_first: a request waiting past slo_budget_s leads the
fairness lane by arrival, whatever its section."""

from peek_kv._core import PendingTree


def _order(aged_first, cold_age, n_warm=30, budget=2.0, prev_b=0.3):
    # One cold request (no cache hit) and n_warm newer warm requests, each a
    # distinct prompt, so no clusters form.
    tree = PendingTree()
    now = 10_000.0
    rids, hits, lens, arrival = [], [], [], []
    toks = [9000 + j for j in range(40)]
    tree.insert(0, toks)
    rids.append(0)
    hits.append(0)
    lens.append(len(toks))
    arrival.append(now - cold_age)
    for i in range(1, n_warm + 1):
        toks = [10_000 * i + j for j in range(40)]
        tree.insert(i, toks)
        rids.append(i)
        hits.append(40)
        lens.append(len(toks))
        arrival.append(now - 0.1 + i * 1e-3)
    out = tree.clpm_order(
        rids=rids,
        main_hits=hits,
        tok_lens=lens,
        arrival=arrival,
        has_arrival=True,
        now=now,
        check_threshold=32,
        deprioritize_threshold=32,
        age_alpha=0.0,
        big_lane_share=1.0 - prev_b,
        group_major=True,
        dynamic_lane=True,
        slo_budget_s=budget,
        prev_b=prev_b,
        min_cluster_depth=32,
        aged_first=aged_first,
    )
    assert out is not None
    order = out[0]
    assert sorted(order) == rids
    return order


def test_default_keeps_sections_first():
    # 0.3.0 behaviour: the old cold request waits behind every warm one.
    assert _order(aged_first=False, cold_age=1099.0).index(0) == 30


def test_aged_cold_request_leads_the_lane():
    # Past the budget it takes the lane's first slot: within ceil(1/b) of the
    # front, b >= 0.1.
    pos = _order(aged_first=True, cold_age=1099.0).index(0)
    assert pos < 10, pos


def test_not_aged_keeps_sections_first():
    # Under the budget the order is 0.3.0's.
    assert _order(aged_first=True, cold_age=1.0) == _order(
        aged_first=False, cold_age=1.0
    )


def test_aged_first_without_arrival_is_a_no_op():
    tree = PendingTree()
    for i in range(3):
        tree.insert(i, [100 * i + j for j in range(40)])
    kw = dict(
        rids=[0, 1, 2],
        main_hits=[0, 40, 40],
        tok_lens=[40, 40, 40],
        arrival=[float("nan")] * 3,
        has_arrival=False,
        now=0.0,
        check_threshold=32,
        deprioritize_threshold=32,
        age_alpha=0.0,
        big_lane_share=0.7,
        group_major=True,
        dynamic_lane=False,
        slo_budget_s=2.0,
        prev_b=0.3,
    )
    assert tree.clpm_order(**kw, aged_first=True)[0] == tree.clpm_order(**kw)[0]


def test_aged_first_with_a_fixed_share():
    # With the dynamic lane off (fixed share), aged_first still applies.
    tree = PendingTree()
    now = 10_000.0
    rids, hits, arrival = [], [], []
    for i in range(11):
        tree.insert(i, [1000 * (i + 1) + j for j in range(40)])
        rids.append(i)
        hits.append(0 if i == 0 else 40)
        arrival.append(now - 500.0 if i == 0 else now - 0.1)
    kw = dict(
        rids=rids,
        main_hits=hits,
        tok_lens=[40] * 11,
        arrival=arrival,
        has_arrival=True,
        now=now,
        check_threshold=32,
        deprioritize_threshold=-1,
        age_alpha=0.0,
        big_lane_share=0.4,
        group_major=True,
        dynamic_lane=False,
        slo_budget_s=2.0,
        prev_b=0.6,
    )
    assert tree.clpm_order(**kw)[0].index(0) == 10
    assert tree.clpm_order(**kw, aged_first=True)[0].index(0) == 0


def test_absent_arrival_is_never_aged():
    # NaN or 0 arrival means unknown, not "waited since the epoch".
    tree = PendingTree()
    for i in range(3):
        tree.insert(i, [100 * (i + 1) + j for j in range(40)])
    for missing in (float("nan"), 0.0):
        kw = dict(
            rids=[0, 1, 2],
            main_hits=[0, 40, 40],
            tok_lens=[40] * 3,
            arrival=[missing, 9_999.9, 9_999.95],
            has_arrival=True,
            now=10_000.0,
            check_threshold=32,
            deprioritize_threshold=-1,
            age_alpha=0.0,
            big_lane_share=0.4,
            group_major=True,
            dynamic_lane=False,
            slo_budget_s=2.0,
            prev_b=0.6,
        )
        assert tree.clpm_order(**kw, aged_first=True)[0] == tree.clpm_order(**kw)[0]


def _lead_order(cold_ages, aged_first=True, aged_lead=True, n_warm=30):
    # Cold singletons with the given ages, then n_warm newer warm requests.
    tree = PendingTree()
    now = 10_000.0
    rids, hits, arrival = [], [], []
    for i, age in enumerate(cold_ages):
        tree.insert(i, [500_000 + 100 * i + j for j in range(40)])
        rids.append(i)
        hits.append(0)
        arrival.append(now - age)
    base = len(cold_ages)
    for i in range(n_warm):
        tree.insert(base + i, [10_000 * (i + 1) + j for j in range(40)])
        rids.append(base + i)
        hits.append(40)
        arrival.append(now - 0.1 + i * 1e-3)
    out = tree.clpm_order(
        rids=rids,
        main_hits=hits,
        tok_lens=[40] * len(rids),
        arrival=arrival,
        has_arrival=True,
        now=now,
        check_threshold=32,
        deprioritize_threshold=-1,
        age_alpha=0.0,
        big_lane_share=0.55,
        group_major=True,
        dynamic_lane=True,
        slo_budget_s=2.0,
        prev_b=0.45,
        min_cluster_depth=32,
        aged_first=aged_first,
        aged_lead=aged_lead,
    )
    assert sorted(out[0]) == rids
    # The led index is reported (only with aged_lead), and only when the lead
    # moved it first.
    if aged_lead:
        assert out[3] is None or out[3] == out[0][0]
    else:
        assert len(out) == 3
    return out[0]


def test_aged_lead_puts_the_oldest_aged_request_first():
    # Without the lead, b <= 0.5 gives position 0 to the cluster lane.
    assert _lead_order([1099.0], aged_lead=False)[0] != 0
    order = _lead_order([1099.0])
    assert order[0] == 0
    # The rest keep their relative order.
    assert order[1:] == [i for i in _lead_order([1099.0], aged_lead=False) if i != 0]


def test_aged_lead_picks_the_oldest_of_several():
    assert _lead_order([5.0, 50.0, 1.0])[0] == 1


def test_aged_lead_without_an_aged_request_is_a_no_op():
    assert _lead_order([1.0]) == _lead_order([1.0], aged_lead=False)


def test_aged_lead_needs_aged_first():
    assert _lead_order([1099.0], aged_first=False) == _lead_order(
        [1099.0], aged_first=False, aged_lead=False
    )


def _clustered_old(aged_lead=True):
    # Old requests in one cluster (shared 64-token head) and one younger aged
    # singleton: only the singleton counts as aged.
    tree = PendingTree()
    now = 10_000.0
    head = [700_000 + j for j in range(64)]
    rids, hits, lens, arrival = [], [], [], []
    for i in range(6):
        toks = head + [800_000 + 10 * i + j for j in range(8)]
        tree.insert(i, toks)
        rids.append(i)
        hits.append(0)
        lens.append(len(toks))
        arrival.append(now - 900.0 + i)
    toks = [900_000 + j for j in range(40)]
    tree.insert(6, toks)
    rids.append(6)
    hits.append(0)
    lens.append(len(toks))
    arrival.append(now - 10.0)
    for i in range(7, 37):
        toks = [10_000 * i + j for j in range(40)]
        tree.insert(i, toks)
        rids.append(i)
        hits.append(40)
        lens.append(len(toks))
        arrival.append(now - 0.1 + i * 1e-3)
    return tree.clpm_order(
        rids=rids,
        main_hits=hits,
        tok_lens=lens,
        arrival=arrival,
        has_arrival=True,
        now=now,
        check_threshold=32,
        deprioritize_threshold=-1,
        age_alpha=0.0,
        big_lane_share=0.55,
        group_major=True,
        dynamic_lane=True,
        slo_budget_s=2.0,
        prev_b=0.45,
        min_cluster_depth=32,
        aged_first=True,
        aged_lead=aged_lead,
    )


def test_clustered_requests_are_never_aged():
    # The cluster's members are older, but a clustered request is admitted
    # with its cluster: the lead goes to the aged singleton.
    out = _clustered_old()
    assert out[0][0] == 6 and out[3] == 6


def test_led_index_is_none_without_a_lead():
    assert len(_clustered_old(aged_lead=False)) == 3
    tree = PendingTree()
    tree.insert(0, list(range(40)))
    out = tree.clpm_order(
        rids=[0], main_hits=[0], tok_lens=[40], arrival=[9_999.9],
        has_arrival=True, now=10_000.0, check_threshold=32,
        deprioritize_threshold=-1, age_alpha=0.0, big_lane_share=0.55,
        group_major=True, dynamic_lane=True, slo_budget_s=2.0, prev_b=0.45,
        aged_first=True, aged_lead=True,
    )
    assert out[3] is None

