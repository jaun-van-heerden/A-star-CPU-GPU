//! Smoother paths: penalise changes of motion direction ("turns").
//!
//! [`TurnPenalty`] wraps **any** [`Problem`]. The state becomes
//! `(state, heading)`, where the heading is the label of the last move, and
//! every move whose label differs from the current heading costs an extra
//! `penalty`.
//! * For a robot arm the label is "which joint, which direction", so the
//!   planner prefers long single-joint sweeps over a staircase.
//! * For an AGV the label is the compass direction, so turning (which costs
//!   real time on a differential-drive robot) is discouraged.
//!
//! Moves labelled `None` (waiting in place) keep the current heading and are
//! never penalised.
//!
//! Guarantees: the result is optimal for *path cost + turn penalties*. The
//! base heuristic stays admissible and consistent, because penalties are
//! non-negative. The goal predicate ignores the heading.

use lazystar::{Cost, FxHashMap, Problem};
use std::cell::RefCell;

type EdgeCache<S> = FxHashMap<(S, S), bool>;

/// Heading of a state that has not moved yet (start, or only waited).
pub const NO_HEADING: u8 = u8::MAX;

/// See the module docs.
pub struct TurnPenalty<P: Problem, L> {
    base: P,
    label: L,
    penalty: Cost,
    labels: u8,
    scratch: RefCell<Vec<(P::State, Cost)>>,
    /// Validity of underlying states and edges is independent of heading,
    /// so it is cached here: without the cache every heading variant of a
    /// configuration would repeat an expensive collision check.
    vertex_cache: RefCell<FxHashMap<P::State, bool>>,
    edge_cache: RefCell<EdgeCache<P::State>>,
}

impl<P: Problem, L: Fn(&P::State, &P::State) -> Option<u8>> TurnPenalty<P, L> {
    /// Wrap `base`. `label(from, to)` returns the move's heading in
    /// `0..labels`, or `None` for moves without one.
    pub fn new(base: P, labels: u8, penalty: Cost, label: L) -> Self {
        assert!(labels < NO_HEADING, "too many labels");
        TurnPenalty {
            base,
            label,
            penalty,
            labels,
            scratch: RefCell::new(Vec::new()),
            vertex_cache: RefCell::default(),
            edge_cache: RefCell::default(),
        }
    }

    /// The wrapped problem.
    pub fn base(&self) -> &P {
        &self.base
    }

    /// Start state for a search (no heading yet).
    pub fn start(&self, s: P::State) -> (P::State, u8) {
        (s, NO_HEADING)
    }
}

/// Number of heading changes along a path (waits ignored).
pub fn count_turns<S>(path: &[S], label: impl Fn(&S, &S) -> Option<u8>) -> usize {
    let mut last = None;
    let mut turns = 0;
    for w in path.windows(2) {
        if let Some(l) = label(&w[0], &w[1]) {
            if last.is_some_and(|p| p != l) {
                turns += 1;
            }
            last = Some(l);
        }
    }
    turns
}

impl<P: Problem, L: Fn(&P::State, &P::State) -> Option<u8>> Problem for TurnPenalty<P, L> {
    type State = (P::State, u8);

    fn successors(&self, (s, h): &Self::State, out: &mut Vec<(Self::State, Cost)>) {
        // Without g: forward as if g were unknown (time-independent bases).
        self.successors_from(&(*s, *h), 0, out)
    }

    fn successors_from(&self, (s, h): &Self::State, g: Cost, out: &mut Vec<(Self::State, Cost)>) {
        let mut buf = self.scratch.borrow_mut();
        buf.clear();
        // The base sees only its own path cost, not the turn penalties.
        // That is exact for time-independent bases (the default
        // `successors_from` ignores g); a time-dependent base under a turn
        // penalty is not supported.
        self.base.successors_from(s, g, &mut buf);
        for &(n, c) in buf.iter() {
            let (heading, extra) = match (self.label)(s, &n) {
                Some(l) if *h != NO_HEADING && l != *h => (l, self.penalty),
                Some(l) => (l, 0),
                None => (*h, 0),
            };
            out.push(((n, heading), c.saturating_add(extra)));
        }
    }

    #[inline]
    fn heuristic(&self, (s, _): &Self::State) -> Cost {
        self.base.heuristic(s)
    }

    #[inline]
    fn is_goal(&self, (s, _): &Self::State) -> bool {
        self.base.is_goal(s)
    }

    fn vertex_valid(&self, (s, _): &Self::State) -> bool {
        if let Some(&v) = self.vertex_cache.borrow().get(s) {
            return v;
        }
        let v = self.base.vertex_valid(s);
        self.vertex_cache.borrow_mut().insert(*s, v);
        v
    }

    fn edge_valid(&self, (a, _): &Self::State, (b, _): &Self::State) -> bool {
        if let Some(&v) = self.edge_cache.borrow().get(&(*a, *b)) {
            return v;
        }
        let v = self.base.edge_valid(a, b);
        self.edge_cache.borrow_mut().insert((*a, *b), v);
        v
    }

    fn dense_capacity(&self) -> Option<usize> {
        self.base.dense_capacity()?.checked_mul(self.labels as usize + 1)
    }

    fn dense_index(&self, (s, h): &Self::State) -> usize {
        let h = if *h == NO_HEADING { self.labels } else { *h };
        self.base.dense_index(s) * (self.labels as usize + 1) + h as usize
    }
}
