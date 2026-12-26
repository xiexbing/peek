// Copyright 2026 Bing Xie
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Native Cluster-LPM ordering: a line-for-line port of
//! `peek.online.lpm_integration.peek_clpm_sort_inplace` (same keys, same
//! stable sorts, same f64 arithmetic in the same order), so the order and the
//! deprioritized set are identical at `min_cluster_depth = 0` (the Python
//! version's `all_cluster_info` has no minimum depth). The Python version
//! stays as the reference and as the fallback.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::tree::{NodeId, Rid, Token};

use crate::pending::PendingTree;

pub struct ClpmParams {
    pub check_threshold: i64,
    pub deprioritize_threshold: i64,
    pub has_arrival: bool,
    pub now: f64,
    pub age_alpha: f64,
    pub big_lane_share: f64,
    pub group_major: bool,
    pub dynamic_lane: bool,
    pub slo_budget_s: f64,
    pub prev_b: f64,
    /// Shortest shared prefix, in tokens, that forms a cluster (0 = any).
    pub min_cluster_depth: usize,
    /// Fairness lane: a request that has waited at least `slo_budget_s` leads
    /// it by arrival, whatever its section. Otherwise the lane sorts by
    /// section first, so an old cold request waits behind every newer warm one
    /// (0.3.0 behaviour, the default).
    pub aged_first: bool,
    /// With `aged_first`: the oldest aged request (by arrival) goes to
    /// position 0 of the whole order. The caller sets it when its fairness
    /// credit is due, so the lane's share holds across calls even when only
    /// position 0 is admitted per call.
    pub aged_lead: bool,
}

/// Dynamic-lane controller outputs for the caller's stats/state.
pub struct DynLane {
    pub n_single: u32,
    pub singles_no_arrival: u32,
    pub singleton_frac: f64,
    pub age_pressure: f64,
    pub raw_b: f64,
    pub smoothed_b: f64,
}

pub enum ClpmOut {
    /// (admission order as queue indices, deprioritized queue indices, dyn-lane,
    /// the queue index `aged_lead` moved to position 0, if any)
    Done(Vec<usize>, Vec<usize>, Option<DynLane>, Option<usize>),
    /// A request's current token length disagrees with the pending tree's copy
    /// (e.g. sglang rewrote an aborted request's prompt): the caller must use
    /// the Python reference for this cycle.
    StaleTokens,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GKey {
    Group(NodeId),
    Single(usize),
}

/// `rids[i]`, `main_hits[i]`, `tok_lens[i]`, `arrival[i]` describe queue
/// position i (`arrival` NaN = absent from the arrival map).
pub fn clpm_order(
    pt: &PendingTree,
    rids: &[Rid],
    main_hits: &[i64],
    tok_lens: &[usize],
    arrival: &[f64],
    p: &ClpmParams,
) -> ClpmOut {
    let n = rids.len();
    // Only the score-sorted lane A reads per-request scores; group-major skips it.
    let req_scores = if p.group_major {
        FxHashMap::default()
    } else {
        pt.req_scores_map()
    };
    let all_info = pt.cluster_info_map(p.min_cluster_depth);

    // Pass 1: sections via in-batch prefix claims (queue order).
    let check_disabled = p.check_threshold < 0 || p.deprioritize_threshold < 0;
    let k = p.deprioritize_threshold.max(0) as usize;
    let mut section = vec![1i64; n];
    let mut deprio: Vec<usize> = Vec::new();
    let mut seen: FxHashSet<&[Token]> = FxHashSet::default();
    for i in 0..n {
        let mh = main_hits[i];
        if mh > p.check_threshold {
            section[i] = 0;
            continue;
        }
        if check_disabled {
            section[i] = 1;
            continue;
        }
        let Some(path) = pt.paths.get(&rids[i]) else {
            return ClpmOut::StaleTokens;
        };
        if path.len() != tok_lens[i] {
            return ClpmOut::StaleTokens;
        }
        if tok_lens[i] < k {
            section[i] = 1;
            continue;
        }
        let key = &path[..k];
        if seen.contains(key) {
            deprio.push(i);
            section[i] = 2;
        } else {
            seen.insert(key);
            section[i] = 1;
        }
    }

    let need_now = p.has_arrival && (p.age_alpha > 0.0 || p.dynamic_lane);
    let now = if need_now { p.now } else { 0.0 };
    let mut big_lane_share = p.big_lane_share;

    let info_of = |i: usize| all_info.get(&rids[i]).copied().flatten();

    let mut dyn_out = None;
    if p.dynamic_lane && n > 0 {
        let mut n_single = 0u32;
        let mut no_arr = 0u32;
        let mut oldest = 0.0f64;
        for i in 0..n {
            let is_single = match info_of(i) {
                None => true,
                Some((_, _, size)) => size < 2,
            };
            if is_single {
                n_single += 1;
                // Python: `at = arrival_ts.get(rid) if arrival_ts else None; if not at:`
                let at = if p.has_arrival { arrival[i] } else { f64::NAN };
                if at.is_nan() || at == 0.0 {
                    no_arr += 1;
                } else {
                    let age = if now != 0.0 { now - at } else { 0.0 };
                    if age > oldest {
                        oldest = age;
                    }
                }
            }
        }
        let singleton_frac = n_single as f64 / n as f64;
        let age_pressure = if p.slo_budget_s > 0.0 {
            (oldest / p.slo_budget_s).min(1.0)
        } else {
            0.0
        };
        let mut raw_b = 0.15 + 0.50 * singleton_frac + 0.30 * age_pressure;
        raw_b = raw_b.min(0.60).max(0.10);
        let smoothed_b = 0.7 * p.prev_b + 0.3 * raw_b;
        big_lane_share = 1.0 - smoothed_b;
        dyn_out = Some(DynLane {
            n_single,
            singles_no_arrival: no_arr,
            singleton_frac,
            age_pressure,
            raw_b,
            smoothed_b,
        });
    }

    // Pass 2: per-request keys.
    let mut lane_a: Vec<(i64, i64, i64, i64, i64)> = Vec::with_capacity(n);
    // (aged ? 0 : 1, section or 0, arrival, -hit): aged requests lead by
    // arrival alone; the rest keep (section, arrival, -hit).
    let mut lane_b: Vec<(i64, i64, i64, i64)> = Vec::with_capacity(n);
    // Reads p.now directly: `now` above is 0 unless the age or dynamic lane
    // needs it, and aged_first must work with a fixed share too.
    let aged_first = p.aged_first && p.has_arrival && p.slo_budget_s > 0.0 && p.now != 0.0;
    let mut gm: Vec<(i64, GKey, i64, i64, i64)> = Vec::with_capacity(n);
    for i in 0..n {
        let mh = main_hits[i];
        let (at, arrival_ns) = if p.has_arrival {
            let a = arrival[i];
            let at = if a.is_nan() { if now != 0.0 { now } else { 0.0 } } else { a };
            (at, (at * 1e9) as i64)
        } else {
            (0.0, 0)
        };
        let effective_mh = if p.has_arrival && p.age_alpha > 0.0 {
            let wait = (now - at).max(0.0);
            mh + (p.age_alpha * wait) as i64
        } else {
            mh
        };
        let sec = section[i];
        let req_score = req_scores.get(&rids[i]).copied().unwrap_or(0);
        let info = info_of(i);
        let cluster_size = info.map(|x| x.2 as i64).unwrap_or(0);
        lane_a.push((sec, -effective_mh, -req_score, -cluster_size, arrival_ns));
        // Only a request outside any cluster counts as aged: a clustered one
        // is admitted with its cluster, and pulling it ahead splits the
        // cluster. An absent arrival (NaN or 0, as in pass 1) never counts.
        let single = match info {
            None => true,
            Some((_, _, size)) => size < 2,
        };
        let aged = aged_first && single && {
            let a = arrival[i];
            !a.is_nan() && a != 0.0 && p.now - a >= p.slo_budget_s
        };
        lane_b.push(if aged {
            (0, 0, arrival_ns, -mh)
        } else {
            (1, sec, arrival_ns, -mh)
        });
        let (gkey, gscore) = match info {
            Some((node, depth, size)) if size >= 2 => {
                (GKey::Group(node), depth as i64 * size as i64)
            }
            _ => (GKey::Single(i), 0),
        };
        gm.push((sec, gkey, gscore, mh, arrival_ns));
    }

    let lane_a_order = || -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        if !p.group_major {
            idx.sort_by(|&x, &y| lane_a[x].cmp(&lane_a[y]));
            return idx;
        }
        // Buckets in first-appearance order (Python dict insertion order).
        let mut bucket_of: FxHashMap<(i64, GKey), usize> = FxHashMap::default();
        let mut buckets: Vec<((i64, i64, i64), Vec<usize>)> = Vec::new();
        for i in 0..n {
            let (sec, gkey, gscore, _, arr) = gm[i];
            match bucket_of.get(&(sec, gkey)) {
                Some(&b) => {
                    let (key, members) = &mut buckets[b];
                    key.1 = -gscore; // Python overwrites group_score each member
                    if arr < key.2 {
                        key.2 = arr;
                    }
                    members.push(i);
                }
                None => {
                    bucket_of.insert((sec, gkey), buckets.len());
                    buckets.push(((sec, -gscore, arr), vec![i]));
                }
            }
        }
        let mut order: Vec<usize> = (0..buckets.len()).collect();
        order.sort_by(|&x, &y| buckets[x].0.cmp(&buckets[y].0));
        let mut out = Vec::with_capacity(n);
        for b in order {
            let mut members = std::mem::take(&mut buckets[b].1);
            members.sort_by(|&x, &y| (-gm[x].3, gm[x].4).cmp(&(-gm[y].3, gm[y].4)));
            out.extend(members);
        }
        out
    };
    let lane_b_order = || -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&x, &y| lane_b[x].cmp(&lane_b[y]));
        idx
    };

    let order = if big_lane_share >= 1.0 - 1e-9 {
        lane_a_order()
    } else if big_lane_share <= 1e-9 {
        lane_b_order()
    } else {
        let a = lane_a_order();
        let b = lane_b_order();
        let a_stride = 1.0 / big_lane_share;
        let b_stride = 1.0 / (1.0 - big_lane_share);
        let (mut av, mut bv) = (a_stride, b_stride);
        let (mut ap, mut bp) = (0usize, 0usize);
        let mut picked = vec![false; n];
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            if av <= bv {
                while ap < n && picked[a[ap]] {
                    ap += 1;
                }
                if ap < n {
                    out.push(a[ap]);
                    picked[a[ap]] = true;
                    ap += 1;
                    av += a_stride;
                } else {
                    av = f64::INFINITY;
                }
            } else {
                while bp < n && picked[b[bp]] {
                    bp += 1;
                }
                if bp < n {
                    out.push(b[bp]);
                    picked[b[bp]] = true;
                    bp += 1;
                    bv += b_stride;
                } else {
                    bv = f64::INFINITY;
                }
            }
        }
        out
    };
    let mut order = order;
    let mut led = None;
    if aged_first && p.aged_lead {
        // Oldest aged request: lane B's head when one is aged (O(n) scan).
        let lead = (0..n)
            .filter(|&i| lane_b[i].0 == 0)
            .min_by_key(|&i| (lane_b[i].2, lane_b[i].3, i));
        if let Some(lead) = lead {
            let pos = order.iter().position(|&i| i == lead).unwrap();
            order[..=pos].rotate_right(1);
            led = Some(lead);
        }
    }
    ClpmOut::Done(order, deprio, dyn_out, led)
}
