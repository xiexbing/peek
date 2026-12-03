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

//! Native mirror of sglang's radix-cache *structure* (token edges only).
//!
//! sglang 0.5.23's Python tree core changes its structure in exactly five
//! places: `_add_new_node`, `insert_host`, `_split_node`,
//! `_remove_leaf_from_parent`, and `reset`. peek hooks those and replays them
//! here, keyed by sglang's node id. The mirror then lets the scheduler compute
//! every pending request's cache hit with a native co-walk against the
//! pending tree, instead of a Python callback per edge.
//!
//! The mirror never guesses: any event it cannot apply exactly (unknown
//! parent, key it cannot represent) marks it `broken`, and callers fall back
//! to the Python dual-walk.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustc_hash::FxHashMap;

use crate::tree::Token;

const NIL: u32 = u32::MAX;

struct MNode {
    edge: Vec<Token>,
    parent: u32,
    children: FxHashMap<Token, u32>,
    sid: i64,
}

pub struct Mirror {
    nodes: Vec<MNode>,
    free: Vec<u32>,
    by_sid: FxHashMap<i64, u32>,
    root: u32,
    pub(crate) version: u64,
    pub(crate) broken: Option<String>,
}

impl Mirror {
    pub fn new(root_sid: i64) -> Self {
        let mut m = Mirror {
            nodes: Vec::new(),
            free: Vec::new(),
            by_sid: FxHashMap::default(),
            root: 0,
            version: 0,
            broken: None,
        };
        m.reset(root_sid);
        m
    }

    pub fn reset(&mut self, root_sid: i64) {
        self.nodes.clear();
        self.free.clear();
        self.by_sid.clear();
        self.nodes.push(MNode {
            edge: Vec::new(),
            parent: NIL,
            children: FxHashMap::default(),
            sid: root_sid,
        });
        self.root = 0;
        self.by_sid.insert(root_sid, 0);
        self.version += 1;
        self.broken = None;
    }

    fn alloc(&mut self, edge: Vec<Token>, parent: u32, sid: i64) -> u32 {
        let n = MNode { edge, parent, children: FxHashMap::default(), sid };
        let slot = if let Some(s) = self.free.pop() {
            self.nodes[s as usize] = n;
            s
        } else {
            self.nodes.push(n);
            (self.nodes.len() - 1) as u32
        };
        self.by_sid.insert(sid, slot);
        slot
    }

    fn mark_broken(&mut self, why: String) {
        if self.broken.is_none() {
            self.broken = Some(why);
        }
        self.version += 1;
    }

    /// New child `sid` under `parent_sid` with edge `edge`.
    pub fn add(&mut self, parent_sid: i64, sid: i64, edge: Vec<Token>) {
        if self.broken.is_some() {
            return;
        }
        let Some(&p) = self.by_sid.get(&parent_sid) else {
            return self.mark_broken(format!("add: unknown parent {parent_sid}"));
        };
        if edge.is_empty() {
            return self.mark_broken(format!("add: empty edge for {sid}"));
        }
        if self.by_sid.contains_key(&sid) {
            return self.mark_broken(format!("add: duplicate node {sid}"));
        }
        let first = edge[0];
        if self.nodes[p as usize].children.contains_key(&first) {
            return self.mark_broken(format!("add: child key collision under {parent_sid}"));
        }
        let slot = self.alloc(edge, p, sid);
        self.nodes[p as usize].children.insert(first, slot);
        self.version += 1;
    }

    /// sglang `_split_node`: `new_sid` takes `child_sid`'s place with the first
    /// `split_len` tokens; `child_sid` keeps the rest, under `new_sid`.
    pub fn split(&mut self, child_sid: i64, new_sid: i64, split_len: usize) {
        if self.broken.is_some() {
            return;
        }
        let Some(&c) = self.by_sid.get(&child_sid) else {
            return self.mark_broken(format!("split: unknown node {child_sid}"));
        };
        let elen = self.nodes[c as usize].edge.len();
        if split_len == 0 || split_len >= elen || self.by_sid.contains_key(&new_sid) {
            return self.mark_broken(format!(
                "split: bad split {child_sid} len={split_len}/{elen}"
            ));
        }
        let parent = self.nodes[c as usize].parent;
        let tail = self.nodes[c as usize].edge.split_off(split_len);
        let head = std::mem::replace(&mut self.nodes[c as usize].edge, tail);
        let first = head[0];
        let tail_first = self.nodes[c as usize].edge[0];
        let n = self.alloc(head, parent, new_sid);
        self.nodes[n as usize].children.insert(tail_first, c);
        self.nodes[c as usize].parent = n;
        self.nodes[parent as usize].children.insert(first, n);
        self.version += 1;
    }

    /// sglang `_remove_leaf_from_parent`. A node with children (never expected)
    /// is removed with its whole subtree, matching what a walk would then see.
    pub fn remove(&mut self, sid: i64) {
        if self.broken.is_some() {
            return;
        }
        let Some(&s) = self.by_sid.get(&sid) else {
            return self.mark_broken(format!("remove: unknown node {sid}"));
        };
        if s == self.root {
            return self.mark_broken("remove: root".to_string());
        }
        let parent = self.nodes[s as usize].parent;
        let first = self.nodes[s as usize].edge[0];
        if self.nodes[parent as usize].children.get(&first) == Some(&s) {
            self.nodes[parent as usize].children.remove(&first);
        }
        let mut stack = vec![s];
        while let Some(x) = stack.pop() {
            let node = std::mem::replace(
                &mut self.nodes[x as usize],
                MNode { edge: Vec::new(), parent: NIL, children: FxHashMap::default(), sid: -1 },
            );
            self.by_sid.remove(&node.sid);
            stack.extend(node.children.values().copied());
            self.free.push(x);
        }
        self.version += 1;
    }

    pub fn node_count(&self) -> usize {
        self.by_sid.len()
    }

    /// Continue a cache match from cursor `(node, off)` over `seg`.
    /// Returns (matched, node, off). Identical to cache_match.stepwise_matcher.
    #[inline]
    pub fn step(&self, mut node: u32, mut off: usize, seg: &[Token]) -> (usize, u32, usize) {
        let mut i = 0;
        let n = seg.len();
        while i < n {
            let edge = &self.nodes[node as usize].edge;
            if off < edge.len() {
                let m = (edge.len() - off).min(n - i);
                let a = &edge[off..off + m];
                let b = &seg[i..i + m];
                let c = if a == b {
                    m
                } else {
                    a.iter().zip(b).take_while(|(x, y)| x == y).count()
                };
                i += c;
                off += c;
                if c < m {
                    return (i, NIL, 0);
                }
                continue;
            }
            match self.nodes[node as usize].children.get(&seg[i]) {
                Some(&ch) => {
                    node = ch;
                    off = 0;
                }
                None => return (i, NIL, 0),
            }
        }
        (i, node, off)
    }

    pub fn root(&self) -> u32 {
        self.root
    }
}

/// sglang token buffers (`array('q')`) arrive as raw bytes (`arr.tobytes()`,
/// one memcpy). Native-endian i64 -> u32; None if any id does not fit.
pub fn tokens_from_i64_bytes(b: &[u8]) -> Option<Vec<Token>> {
    if b.len() % 8 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() / 8);
    for ch in b.chunks_exact(8) {
        let v = i64::from_ne_bytes(ch.try_into().unwrap());
        if !(0..=(u32::MAX as i64)).contains(&v) {
            return None;
        }
        out.push(v as Token);
    }
    Some(out)
}

#[pyclass(name = "CacheMirror", module = "peek._core")]
pub struct PyCacheMirror {
    pub(crate) inner: Mirror,
}

#[pymethods]
impl PyCacheMirror {
    #[new]
    fn new(root_sid: i64) -> Self {
        Self { inner: Mirror::new(root_sid) }
    }

    fn reset(&mut self, root_sid: i64) {
        self.inner.reset(root_sid)
    }

    /// `edge` = `RadixKey.token_ids.tobytes()` (int64 native-endian).
    fn add(&mut self, parent_sid: i64, sid: i64, edge: &Bound<'_, PyBytes>) {
        match tokens_from_i64_bytes(edge.as_bytes()) {
            Some(t) => self.inner.add(parent_sid, sid, t),
            None => self.inner.mark_broken(format!("add: undecodable key for {sid}")),
        }
    }

    /// Same as `add`, for callers holding a plain token list.
    fn add_list(&mut self, parent_sid: i64, sid: i64, edge: Vec<u32>) {
        self.inner.add(parent_sid, sid, edge)
    }

    fn split(&mut self, child_sid: i64, new_sid: i64, split_len: usize) {
        self.inner.split(child_sid, new_sid, split_len)
    }

    fn remove(&mut self, sid: i64) {
        self.inner.remove(sid)
    }

    fn contains(&self, sid: i64) -> bool {
        self.inner.by_sid.contains_key(&sid)
    }

    fn mark_broken(&mut self, why: String) {
        self.inner.mark_broken(why)
    }

    /// None if usable, else the first reason it stopped tracking sglang.
    fn broken(&self) -> Option<String> {
        self.inner.broken.clone()
    }

    fn version(&self) -> u64 {
        self.inner.version
    }

    fn node_count(&self) -> usize {
        self.inner.node_count()
    }

    /// Longest cached prefix of `tokens` (test/verify helper).
    fn match_len(&self, tokens: Vec<u32>) -> usize {
        self.inner.step(self.inner.root, 0, &tokens).0
    }

    /// Canonical structure: sorted list of (full_path_tokens) for every node.
    /// Test helper for comparing against sglang's tree.
    fn paths(&self) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let mut stack: Vec<(u32, Vec<Token>)> = vec![(self.inner.root, Vec::new())];
        while let Some((n, p)) = stack.pop() {
            for &c in self.inner.nodes[n as usize].children.values() {
                let mut q = p.clone();
                q.extend_from_slice(&self.inner.nodes[c as usize].edge);
                out.push(q.clone());
                stack.push((c, q));
            }
        }
        out.sort();
        out
    }
}
