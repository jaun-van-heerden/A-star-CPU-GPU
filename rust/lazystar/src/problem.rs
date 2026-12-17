use std::fmt::Debug;
use std::hash::Hash;

/// Edge and path cost: integer fixed-point (ADR-002).
///
/// Domains scale real-valued costs, e.g. grid moves cost 10 (straight) and
/// 14 (diagonal) to represent 1 and √2.
pub type Cost = u32;

/// Heuristic value meaning "the goal is unreachable from this state". Such
/// states are pruned without being pushed [FR-4b].
pub const INFINITE: Cost = Cost::MAX;

/// A search problem. Implement this to plug a domain into the [`Searcher`].
///
/// [`Searcher`]: crate::Searcher
pub trait Problem {
    /// A search state. Must be a small value type [FR-1].
    type State: Copy + Eq + Hash + Debug;

    /// Push every successor of `state`, with the edge cost, onto `out`.
    ///
    /// This should be cheap. Put expensive feasibility tests in
    /// [`vertex_valid`](Self::vertex_valid) / [`edge_valid`](Self::edge_valid)
    /// so that the searcher can defer them [FR-5].
    fn successors(&self, state: &Self::State, out: &mut Vec<(Self::State, Cost)>);

    /// Successors when the cost of reaching `state` is known to be `g`.
    /// The searcher always calls this one. Override it only when edge costs
    /// depend on arrival time, as in safe-interval planning; the default
    /// ignores `g` and calls [`successors`](Self::successors).
    #[inline]
    fn successors_from(&self, state: &Self::State, g: Cost, out: &mut Vec<(Self::State, Cost)>) {
        let _ = g;
        self.successors(state, out)
    }

    /// Lower bound on the cost from `state` to any goal (admissible), or
    /// [`INFINITE`] if no goal can be reached. Consistency is required for
    /// the optimality and weighted-A* bound guarantees.
    fn heuristic(&self, state: &Self::State) -> Cost;

    /// Goal test [FR-3].
    fn is_goal(&self, state: &Self::State) -> bool;

    /// Whether `state` itself is feasible. May be expensive; the searcher
    /// calls it at most once per state per query [FR-6].
    #[inline]
    fn vertex_valid(&self, state: &Self::State) -> bool {
        let _ = state;
        true
    }

    /// Whether moving from `from` to `to` is feasible (swept motion, swap
    /// conflicts...). Only called after both endpoints are known valid, and
    /// at most once per edge per query [FR-6].
    #[inline]
    fn edge_valid(&self, from: &Self::State, to: &Self::State) -> bool {
        let _ = (from, to);
        true
    }

    /// Opt in to dense node indexing for bounded spaces [FR-11]. When this
    /// returns `Some(n)`, [`dense_index`](Self::dense_index) must map every
    /// reachable state to a unique index `< n`.
    #[inline]
    fn dense_capacity(&self) -> Option<usize> {
        None
    }

    /// Dense index of `state`. Only called when
    /// [`dense_capacity`](Self::dense_capacity) is `Some`.
    #[inline]
    fn dense_index(&self, state: &Self::State) -> usize {
        let _ = state;
        unreachable!("dense_index called but dense_capacity() is None")
    }
}

impl<P: Problem + ?Sized> Problem for &P {
    type State = P::State;
    #[inline]
    fn successors(&self, state: &Self::State, out: &mut Vec<(Self::State, Cost)>) {
        (**self).successors(state, out)
    }
    #[inline]
    fn successors_from(&self, state: &Self::State, g: Cost, out: &mut Vec<(Self::State, Cost)>) {
        (**self).successors_from(state, g, out)
    }
    #[inline]
    fn heuristic(&self, state: &Self::State) -> Cost {
        (**self).heuristic(state)
    }
    #[inline]
    fn is_goal(&self, state: &Self::State) -> bool {
        (**self).is_goal(state)
    }
    #[inline]
    fn vertex_valid(&self, state: &Self::State) -> bool {
        (**self).vertex_valid(state)
    }
    #[inline]
    fn edge_valid(&self, from: &Self::State, to: &Self::State) -> bool {
        (**self).edge_valid(from, to)
    }
    #[inline]
    fn dense_capacity(&self) -> Option<usize> {
        (**self).dense_capacity()
    }
    #[inline]
    fn dense_index(&self, state: &Self::State) -> usize {
        (**self).dense_index(state)
    }
}
