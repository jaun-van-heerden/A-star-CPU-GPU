//! Space-time planning over any [`SpatialGraph`] [FR-12].
//!
//! State = `(cell, t)`. One step = one tick; agents may wait. Other agents'
//! plans are respected through a [`ReservationTable`].

use crate::spatial::{ResumableDistance, SpatialGraph};
use lazystar::{Cost, FxHashMap, FxHashSet, Problem, INFINITE};
use std::collections::BTreeMap;
use std::cell::RefCell;

/// A space-time state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StState {
    /// Spatial cell.
    pub cell: u32,
    /// Time step.
    pub t: u32,
}

/// Default cap on dense `(cell, t)` slots (8 B each → 32 MiB). Larger
/// problems fall back to hashing so memory stays predictable (goal G3).
pub const DEFAULT_DENSE_LIMIT: usize = 1 << 22;

/// Source of exact cost-to-go values.
enum Distances {
    /// Precomputed for every cell.
    Exact(Vec<Cost>),
    /// Reverse Resumable A*, computed on demand.
    Lazy(RefCell<ResumableDistance>),
}

/// What a space-time search needs to know about other agents' plans.
pub trait Reservations {
    /// Whether `cell` is free at time `t`.
    fn vertex_free(&self, cell: u32, t: u32) -> bool;
    /// Whether moving `from → to` between `t` and `t+1` avoids a head-on swap.
    fn edge_free(&self, from: u32, to: u32, t: u32) -> bool;
    /// Time after which `cell` is never reserved again (`None`: parked on
    /// forever).
    fn free_after(&self, cell: u32) -> Option<u32>;

    /// Time from which `cell` is occupied forever (someone parked), if any.
    fn parked_from(&self, cell: u32) -> Option<u32>;

    /// Push, in increasing order, every time `t ≤ horizon` at which `cell` is
    /// reserved (vertex reservations; parking reported separately). The
    /// default scans with [`vertex_free`](Self::vertex_free).
    fn reserved_times(&self, cell: u32, horizon: u32, out: &mut Vec<u32>) {
        let stop = self.parked_from(cell).unwrap_or(u32::MAX).min(horizon.saturating_add(1));
        out.extend((0..stop).filter(|&t| !self.vertex_free(cell, t)));
    }
}

impl Reservations for ReservationTable {
    #[inline]
    fn vertex_free(&self, cell: u32, t: u32) -> bool {
        ReservationTable::vertex_free(self, cell, t)
    }
    #[inline]
    fn edge_free(&self, from: u32, to: u32, t: u32) -> bool {
        ReservationTable::edge_free(self, from, to, t)
    }
    #[inline]
    fn free_after(&self, cell: u32) -> Option<u32> {
        ReservationTable::free_after(self, cell)
    }
    #[inline]
    fn parked_from(&self, cell: u32) -> Option<u32> {
        self.parked.get(&cell).copied()
    }
}

/// A reservation table that can also **remove** a path (reference-counted),
/// for repair loops such as Large Neighbourhood Search that delete and
/// restore a few agents' plans many times. Slower to fill than
/// [`ReservationTable`]; use that one when nothing is ever removed.
#[derive(Clone, Debug, Default)]
pub struct DynamicReservations {
    vertex: FxHashMap<(u32, u32), u32>,
    edge: FxHashMap<(u32, u32, u32), u32>,
    /// cell → (park time → count)
    parked: FxHashMap<u32, BTreeMap<u32, u32>>,
    /// cell → (reserved time → count)
    times: FxHashMap<u32, BTreeMap<u32, u32>>,
}

fn bump<K: std::hash::Hash + Eq>(m: &mut FxHashMap<K, u32>, k: K, add: bool) {
    if add {
        *m.entry(k).or_insert(0) += 1;
    } else if let Some(c) = m.get_mut(&k) {
        *c -= 1;
        if *c == 0 {
            m.remove(&k);
        }
    }
}

fn bump_tree(m: &mut FxHashMap<u32, BTreeMap<u32, u32>>, cell: u32, t: u32, add: bool) {
    let tree = m.entry(cell).or_default();
    if add {
        *tree.entry(t).or_insert(0) += 1;
    } else if let Some(c) = tree.get_mut(&t) {
        *c -= 1;
        if *c == 0 {
            tree.remove(&t);
        }
    }
    if tree.is_empty() {
        m.remove(&cell);
    }
}

impl DynamicReservations {
    /// Empty table.
    pub fn new() -> Self {
        Self::default()
    }

    fn apply<G: SpatialGraph + ?Sized>(&mut self, graph: &G, path: &[u32], radius: u32, park: bool, add: bool) {
        let mut fp = Vec::new();
        for (t, &c) in path.iter().enumerate() {
            fp.clear();
            graph.footprint(c, radius, &mut fp);
            for &f in &fp {
                bump(&mut self.vertex, (f, t as u32), add);
                bump_tree(&mut self.times, f, t as u32, add);
            }
        }
        for (t, w) in path.windows(2).enumerate() {
            if w[0] != w[1] {
                bump(&mut self.edge, (w[0], w[1], t as u32), add);
            }
        }
        if park {
            if let Some(&last) = path.last() {
                fp.clear();
                graph.footprint(last, radius, &mut fp);
                for &f in &fp {
                    bump_tree(&mut self.parked, f, (path.len() - 1) as u32, add);
                }
            }
        }
    }

    /// Reserve a path (one cell per tick from `t = 0`), as
    /// [`ReservationTable::reserve_path`].
    pub fn add_path<G: SpatialGraph + ?Sized>(&mut self, graph: &G, path: &[u32], radius: u32, park: bool) {
        self.apply(graph, path, radius, park, true);
    }

    /// Exactly undo an earlier [`add_path`](Self::add_path) with the same
    /// arguments.
    pub fn remove_path<G: SpatialGraph + ?Sized>(&mut self, graph: &G, path: &[u32], radius: u32, park: bool) {
        self.apply(graph, path, radius, park, false);
    }
}

impl Reservations for DynamicReservations {
    #[inline]
    fn vertex_free(&self, cell: u32, t: u32) -> bool {
        !self.vertex.contains_key(&(cell, t)) && self.parked.get(&cell).and_then(|m| m.keys().next()).is_none_or(|&t0| t < t0)
    }
    #[inline]
    fn edge_free(&self, from: u32, to: u32, t: u32) -> bool {
        !self.edge.contains_key(&(to, from, t))
    }
    fn free_after(&self, cell: u32) -> Option<u32> {
        if self.parked.get(&cell).is_some_and(|m| !m.is_empty()) {
            return None;
        }
        Some(self.times.get(&cell).and_then(|m| m.keys().next_back()).map_or(0, |&t| t + 1))
    }
    fn parked_from(&self, cell: u32) -> Option<u32> {
        self.parked.get(&cell).and_then(|m| m.keys().next()).copied()
    }
    /// Exact per-cell index (no scan).
    fn reserved_times(&self, cell: u32, horizon: u32, out: &mut Vec<u32>) {
        if let Some(m) = self.times.get(&cell) {
            out.extend(m.range(..=horizon).map(|(&t, _)| t));
        }
    }
}

/// Space-time occupancy committed by already-planned agents.
#[derive(Clone, Debug, Default)]
pub struct ReservationTable {
    vertex: FxHashSet<(u32, u32)>,
    /// `(from, to, t)`: someone moves `from → to` between `t` and `t+1`.
    edge: FxHashSet<(u32, u32, u32)>,
    /// Cell occupied forever from this time (an agent parked at its goal).
    parked: FxHashMap<u32, u32>,
    /// Latest reserved time per cell (parking excluded).
    latest: FxHashMap<u32, u32>,
}

impl ReservationTable {
    /// Empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Remove all reservations.
    pub fn clear(&mut self) {
        self.vertex.clear();
        self.edge.clear();
        self.parked.clear();
        self.latest.clear();
    }

    /// Whether `cell` is free at time `t`.
    #[inline]
    pub fn vertex_free(&self, cell: u32, t: u32) -> bool {
        !self.vertex.contains(&(cell, t)) && self.parked.get(&cell).is_none_or(|&t0| t < t0)
    }

    /// Whether moving `from → to` between `t` and `t+1` avoids a head-on swap.
    #[inline]
    pub fn edge_free(&self, from: u32, to: u32, t: u32) -> bool {
        !self.edge.contains(&(to, from, t))
    }

    /// Time after which `cell` is never reserved again, or `None` if it is
    /// parked on forever.
    pub fn free_after(&self, cell: u32) -> Option<u32> {
        if self.parked.contains_key(&cell) {
            return None;
        }
        Some(self.latest.get(&cell).map_or(0, |&t| t + 1))
    }

    /// Forbid occupying `cell` at time `t` (e.g. a CBS vertex constraint).
    pub fn reserve_vertex(&mut self, cell: u32, t: u32) {
        self.vertex.insert((cell, t));
        let e = self.latest.entry(cell).or_insert(0);
        *e = (*e).max(t);
    }

    /// Forbid moving `from → to` between `t` and `t + 1` (e.g. a CBS edge
    /// constraint). Stored as the opposite move, which `edge_free` checks.
    pub fn forbid_move(&mut self, from: u32, to: u32, t: u32) {
        self.edge.insert((to, from, t));
    }

    /// Reserve a path given as one cell per tick starting at `t = 0`,
    /// inflated by `radius` (agents stay ≥ `radius + 1` cells apart).
    /// With `park`, the final cell stays occupied forever.
    pub fn reserve_path<G: SpatialGraph + ?Sized>(&mut self, graph: &G, path: &[u32], radius: u32, park: bool) {
        let mut fp = Vec::new();
        for (t, &c) in path.iter().enumerate() {
            fp.clear();
            graph.footprint(c, radius, &mut fp);
            for &f in &fp {
                self.vertex.insert((f, t as u32));
                let e = self.latest.entry(f).or_insert(0);
                *e = (*e).max(t as u32);
            }
        }
        for (t, w) in path.windows(2).enumerate() {
            if w[0] != w[1] {
                self.edge.insert((w[0], w[1], t as u32));
            }
        }
        if park {
            if let Some(&last) = path.last() {
                let t_end = (path.len() - 1) as u32;
                fp.clear();
                graph.footprint(last, radius, &mut fp);
                for &f in &fp {
                    let e = self.parked.entry(f).or_insert(t_end);
                    *e = (*e).min(t_end);
                }
            }
        }
    }
}

/// Single-agent space-time problem against a reservation table.
pub struct SpaceTimeProblem<'a, G: ?Sized, R: Reservations + ?Sized = ReservationTable> {
    graph: &'a G,
    reservations: &'a R,
    goal: u32,
    horizon: u32,
    /// Earliest arrival time from which parking at the goal is safe.
    earliest_goal_time: u32,
    dist: Distances,
    max_step: Cost,
    min_tick: Cost,
    dense_limit: usize,
}

impl<'a, G: SpatialGraph + ?Sized, R: Reservations + ?Sized> SpaceTimeProblem<'a, G, R> {
    /// Build a problem for an agent starting at `start`. Cost-to-go is
    /// computed lazily by Reverse Resumable A* aimed at `start`.
    ///
    /// Separation is handled entirely by the reservation table (reservations
    /// are inflated by each agent's radius when reserved), so the agent itself
    /// is checked as a single cell.
    pub fn new(graph: &'a G, reservations: &'a R, start: u32, goal: u32, horizon: u32) -> Self {
        let rra = ResumableDistance::new(graph, goal, start);
        Self::build(graph, reservations, goal, horizon, Distances::Lazy(RefCell::new(rra)))
    }

    /// Build a problem with a precomputed distance field, e.g. from
    /// [`distance_field`](crate::spatial::distance_field), reused across
    /// queries that share a goal.
    pub fn with_distance_field(graph: &'a G, reservations: &'a R, goal: u32, horizon: u32, dist: Vec<Cost>) -> Self {
        assert_eq!(dist.len(), graph.num_cells());
        Self::build(graph, reservations, goal, horizon, Distances::Exact(dist))
    }

    /// Change the dense-index slot cap (default [`DEFAULT_DENSE_LIMIT`]).
    pub fn with_dense_limit(mut self, slots: usize) -> Self {
        self.dense_limit = slots;
        self
    }

    fn build(graph: &'a G, reservations: &'a R, goal: u32, horizon: u32, dist: Distances) -> Self {
        // Reservations are already inflated, so only the goal cell matters:
        // parking is safe once no earlier agent ever comes within its radius.
        let earliest_goal_time = reservations.free_after(goal).unwrap_or(u32::MAX);
        SpaceTimeProblem {
            graph,
            reservations,
            goal,
            horizon,
            earliest_goal_time,
            dist,
            max_step: graph.max_step_cost(),
            min_tick: graph.min_tick_cost(),
            dense_limit: DEFAULT_DENSE_LIMIT,
        }
    }

    #[inline]
    fn cost_to_go(&self, cell: u32) -> Cost {
        match &self.dist {
            Distances::Exact(v) => v[cell as usize],
            Distances::Lazy(r) => r.borrow_mut().distance(self.graph, cell),
        }
    }

    /// Earliest time at which this agent may finish (`u32::MAX` if never).
    pub fn earliest_goal_time(&self) -> u32 {
        self.earliest_goal_time
    }
}

impl<G: SpatialGraph + ?Sized, R: Reservations + ?Sized> Problem for SpaceTimeProblem<'_, G, R> {
    type State = StState;

    #[inline]
    fn successors(&self, s: &StState, out: &mut Vec<(StState, Cost)>) {
        if s.t >= self.horizon {
            return;
        }
        let t = s.t + 1;
        out.push((StState { cell: s.cell, t }, self.graph.wait_cost()));
        self.graph.for_each_neighbor(s.cell, |c, w| out.push((StState { cell: c, t }, w)));
    }

    #[inline]
    fn heuristic(&self, s: &StState) -> Cost {
        let d = self.cost_to_go(s.cell);
        if d == INFINITE {
            return INFINITE;
        }
        // Prune states that cannot reach the goal before the horizon.
        let min_steps = d.div_ceil(self.max_step);
        if s.t as u64 + min_steps as u64 > self.horizon as u64 || self.earliest_goal_time > self.horizon {
            return INFINITE;
        }
        // Time-aware bound: if the goal only becomes safe at T, at least
        // (T - t) more ticks must be paid for. Max of two consistent
        // heuristics is consistent.
        let wait = self.earliest_goal_time.saturating_sub(s.t).saturating_mul(self.min_tick);
        d.max(wait)
    }

    #[inline]
    fn is_goal(&self, s: &StState) -> bool {
        s.cell == self.goal && s.t >= self.earliest_goal_time
    }

    #[inline]
    fn vertex_valid(&self, s: &StState) -> bool {
        self.graph.is_free(s.cell) && self.reservations.vertex_free(s.cell, s.t)
    }

    #[inline]
    fn edge_valid(&self, a: &StState, b: &StState) -> bool {
        a.cell == b.cell || self.reservations.edge_free(a.cell, b.cell, a.t)
    }

    #[inline]
    fn dense_capacity(&self) -> Option<usize> {
        let cap = self.graph.num_cells().checked_mul(self.horizon as usize + 1)?;
        (cap <= self.dense_limit).then_some(cap)
    }

    #[inline]
    fn dense_index(&self, s: &StState) -> usize {
        s.t as usize * self.graph.num_cells() + s.cell as usize
    }
}
