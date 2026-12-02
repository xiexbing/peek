// SPDX-License-Identifier: Apache-2.0

use std::cmp::Reverse;

use rustc_hash::FxHashMap;

use super::PendingTree;
use crate::tree::{NodeId, Rid, ROOT};

/// Request ID, raw hit, effective hit, arrival time, singleton age, section.
pub(super) type InputRow = (Option<Rid>, i64, i64, i64, f64, u8);
type Cluster = (NodeId, usize, u32);
type Metadata = (i64, Option<Cluster>);

struct Candidate {
    hit: i64,
    effective_hit: i64,
    arrival: i64,
    singleton_age: f64,
    section: u8,
    score: i64,
    cluster: Option<Cluster>,
}

struct Group {
    section: u8,
    score: u64,
    earliest: i64,
    members: Vec<usize>,
}

impl PendingTree {
    fn clpm_metadata(&self) -> FxHashMap<Rid, Metadata> {
        let mut metadata = FxHashMap::default();
        metadata.reserve(self.paths.len());
        let mut stack = vec![(ROOT, 0, 0, None)];
        while let Some((id, depth, score, inherited)) = stack.pop() {
            let node = self.tree.node(id);
            let cluster = if id != ROOT && node.pending_count >= 2 {
                Some((id, depth, node.pending_count))
            } else {
                inherited
            };
            for &rid in &node.terminators {
                metadata.insert(rid, (score, cluster));
            }
            for &child_id in node.children.values() {
                let child = self.tree.node(child_id);
                let length = child.edge.len();
                stack.push((
                    child_id,
                    depth + length,
                    score + child.pending_count as i64 * length as i64,
                    cluster,
                ));
            }
        }
        metadata
    }

    pub(super) fn clpm_order(
        &self,
        rows: Vec<InputRow>,
        mut a_share: f64,
        group_major: bool,
        previous_b_share: Option<f64>,
        slo_budget_s: f64,
    ) -> (Vec<usize>, Option<f64>) {
        if rows.is_empty() {
            return (Vec::new(), None);
        }
        let metadata = self.clpm_metadata();
        let candidates: Vec<_> = rows
            .into_iter()
            .map(
                |(rid, hit, effective_hit, arrival, singleton_age, section)| {
                    let (score, cluster) = rid
                        .and_then(|id| metadata.get(&id).copied())
                        .unwrap_or_default();
                    Candidate {
                        hit,
                        effective_hit,
                        arrival,
                        singleton_age,
                        section,
                        score,
                        cluster,
                    }
                },
            )
            .collect();

        let next_b_share = previous_b_share.map(|previous| {
            let mut singletons = 0;
            let mut oldest_age: f64 = 0.0;
            for request in &candidates {
                if request.cluster.is_none() {
                    singletons += 1;
                    oldest_age = oldest_age.max(request.singleton_age);
                }
            }
            let pressure = if slo_budget_s > 0.0 {
                (oldest_age / slo_budget_s).min(1.0)
            } else {
                0.0
            };
            let fraction = singletons as f64 / candidates.len() as f64;
            let target = (0.15 + 0.50 * fraction + 0.30 * pressure).clamp(0.10, 0.60);
            let smoothed = 0.7 * previous + 0.3 * target;
            a_share = 1.0 - smoothed;
            smoothed
        });

        let lane_a = || locality_order(&candidates, group_major);
        let lane_b = || {
            let mut positions: Vec<_> = (0..candidates.len()).collect();
            positions.sort_unstable_by_key(|&index| {
                let request = &candidates[index];
                (
                    request.section,
                    request.arrival,
                    Reverse(request.hit),
                    index,
                )
            });
            positions
        };
        let order = if a_share >= 1.0 - 1e-9 {
            lane_a()
        } else if a_share <= 1e-9 {
            lane_b()
        } else {
            stride_interleave(lane_a(), lane_b(), a_share)
        };
        (order, next_b_share)
    }
}

fn locality_order(candidates: &[Candidate], group_major: bool) -> Vec<usize> {
    if !group_major {
        let mut positions: Vec<_> = (0..candidates.len()).collect();
        positions.sort_unstable_by_key(|&index| {
            let request = &candidates[index];
            (
                request.section,
                Reverse(request.effective_hit),
                Reverse(request.score),
                Reverse(request.cluster.map_or(0, |cluster| cluster.2)),
                request.arrival,
                index,
            )
        });
        return positions;
    }

    let mut groups: Vec<Group> = Vec::new();
    let mut cluster_groups = FxHashMap::default();
    for (index, request) in candidates.iter().enumerate() {
        let mut create_group = || {
            let position = groups.len();
            let score = request
                .cluster
                .map_or(0, |(_, depth, size)| depth as u64 * u64::from(size));
            groups.push(Group {
                section: request.section,
                score,
                earliest: request.arrival,
                members: Vec::new(),
            });
            position
        };
        let position = match request.cluster {
            Some((id, _, _)) => *cluster_groups
                .entry((request.section, id))
                .or_insert_with(create_group),
            None => create_group(),
        };
        let group = &mut groups[position];
        group.earliest = group.earliest.min(request.arrival);
        group.members.push(index);
    }
    // Stable ties preserve the Python reference path's first-seen group order.
    groups.sort_by_key(|group| (group.section, Reverse(group.score), group.earliest));
    let mut order = Vec::with_capacity(candidates.len());
    for mut group in groups {
        group.members.sort_unstable_by_key(|&index| {
            let request = &candidates[index];
            (Reverse(request.hit), request.arrival, index)
        });
        order.extend(group.members);
    }
    order
}

fn stride_interleave(a: Vec<usize>, b: Vec<usize>, a_share: f64) -> Vec<usize> {
    let count = a.len();
    let a_stride = 1.0 / a_share;
    let b_stride = 1.0 / (1.0 - a_share);
    let mut lanes = [
        (a.into_iter(), a_stride, a_stride),
        (b.into_iter(), b_stride, b_stride),
    ];
    let mut picked = vec![false; count];
    let mut order = Vec::with_capacity(count);
    while order.len() < count {
        let lane = usize::from(lanes[0].1 > lanes[1].1);
        let (remaining, clock, stride) = &mut lanes[lane];
        match remaining.find(|&index| !picked[index]) {
            Some(index) => {
                picked[index] = true;
                order.push(index);
                *clock += *stride;
            }
            None => *clock = f64::INFINITY,
        }
    }
    order
}
