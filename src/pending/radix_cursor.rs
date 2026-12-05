// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::PendingTree;
use crate::tree::{Rid, Token, ROOT};

#[derive(Clone, Copy)]
struct Position {
    edge: usize,
    offset: usize,
}

struct Edge<'py> {
    node: Bound<'py, PyAny>,
    tokens: Vec<Token>,
}

/// Snapshot the token segments touched by the walk for this scheduler call.
struct CacheWalk<'py> {
    edges: Vec<Edge<'py>>,
}

impl<'py> CacheWalk<'py> {
    fn extend(&mut self, mut position: Position, tokens: &[Token]) -> PyResult<(Position, usize)> {
        let mut matched = 0;
        while matched < tokens.len() {
            let edge = &self.edges[position.edge];
            if position.offset == edge.tokens.len() {
                let children = edge.node.getattr("children")?;
                let child = children.downcast::<PyDict>()?.get_item(tokens[matched])?;
                let Some(child) = child.filter(|node| !node.is_none()) else {
                    break;
                };
                let key = child.getattr("key")?.getattr("token_ids")?.extract()?;
                position = Position {
                    edge: self.edges.len(),
                    offset: 0,
                };
                self.edges.push(Edge {
                    node: child,
                    tokens: key,
                });
                continue;
            }

            let remaining = &edge.tokens[position.offset..];
            let limit = remaining.len().min(tokens.len() - matched);
            let equal = remaining[..limit]
                .iter()
                .zip(&tokens[matched..matched + limit])
                .take_while(|(left, right)| left == right)
                .count();
            matched += equal;
            position.offset += equal;
            if equal < limit {
                break;
            }
        }
        Ok((position, matched))
    }
}

impl PendingTree {
    pub(super) fn compute_main_hits_cursor(
        &self,
        root: Bound<'_, PyAny>,
    ) -> PyResult<HashMap<Rid, usize>> {
        let mut hits = HashMap::with_capacity(self.paths.len());
        let mut cache = CacheWalk {
            edges: vec![Edge {
                node: root,
                tokens: Vec::new(),
            }],
        };
        let mut stack = vec![(ROOT, 0, Position { edge: 0, offset: 0 })];
        let mut unmatched = Vec::new();
        while let Some((node_id, depth, position)) = stack.pop() {
            let node = self.tree.node(node_id);
            for &rid in &node.terminators {
                hits.insert(rid, depth);
            }
            for &child_id in node.children.values() {
                let child = self.tree.node(child_id);
                // Each sibling starts from the parent's position, including
                // when that position lies inside a compressed cache edge.
                let (next, matched) = cache.extend(position, &child.edge)?;
                if matched == child.edge.len() {
                    stack.push((child_id, depth + matched, next));
                } else {
                    self.assign_subtree_main_hit(
                        child_id,
                        depth + matched,
                        &mut hits,
                        &mut unmatched,
                    );
                }
            }
        }
        Ok(hits)
    }
}
