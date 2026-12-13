//! State → node-id index: hashed for unbounded spaces, dense (generation-
//! stamped, O(1) reset) for bounded ones [FR-11, ADR-006].

use crate::hash::FxHashMap;
use std::collections::hash_map::Entry;
use std::hash::Hash;

pub(crate) enum NodeMap<S> {
    Hashed(FxHashMap<S, u32>),
    Dense {
        /// `(generation, node id)`; a slot is live iff its generation matches.
        slots: Vec<(u32, u32)>,
        generation: u32,
    },
}

impl<S: Copy + Eq + Hash> NodeMap<S> {
    pub(crate) fn new() -> Self {
        NodeMap::Hashed(FxHashMap::default())
    }

    /// Prepare for a new query, keeping allocations where possible.
    pub(crate) fn reset(&mut self, dense_capacity: Option<usize>) {
        match (dense_capacity, &mut *self) {
            (None, NodeMap::Hashed(m)) => m.clear(),
            (None, _) => *self = NodeMap::Hashed(FxHashMap::default()),
            (Some(cap), NodeMap::Dense { slots, generation }) => {
                if slots.len() < cap {
                    slots.resize(cap, (0, 0));
                }
                *generation = generation.wrapping_add(1);
                if *generation == 0 {
                    // Wrapped after 2^32 queries: clear stamps once.
                    slots.iter_mut().for_each(|s| s.0 = 0);
                    *generation = 1;
                }
            }
            (Some(cap), _) => {
                *self = NodeMap::Dense {
                    slots: vec![(0, 0); cap],
                    generation: 1,
                }
            }
        }
    }

    /// Look up `state`; if absent, assign it `next_id`. Returns
    /// `(id, newly_inserted)`.
    #[inline]
    pub(crate) fn get_or_insert(
        &mut self,
        state: &S,
        dense_index: impl FnOnce() -> usize,
        next_id: u32,
    ) -> (u32, bool) {
        match self {
            NodeMap::Hashed(m) => match m.entry(*state) {
                Entry::Occupied(e) => (*e.get(), false),
                Entry::Vacant(e) => {
                    e.insert(next_id);
                    (next_id, true)
                }
            },
            NodeMap::Dense { slots, generation } => {
                let slot = &mut slots[dense_index()];
                if slot.0 == *generation {
                    (slot.1, false)
                } else {
                    *slot = (*generation, next_id);
                    (next_id, true)
                }
            }
        }
    }
}
