//! Space-time planning over any [`SpatialGraph`] [FR-12].
//!
//! State = `(cell, t)`. One step = one tick; agents may wait. Other agents'
//! plans are respected through a [`ReservationTable`].

use crate::spatial::{distance_field, SpatialGraph};
use lazystar::{Cost, FxHashMap, FxHashSet, Problem, INFINITE};

/// A space-time state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StState {
    /// Spatial cell.
    pub cell: u32,
    /// Time step.
    pub t: u32,
}

/// Dense indexing is used up to this many `(cell, t)` slots (8 B each).
const DENSE_LIMIT: usize = 1 << 25;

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
pub struct SpaceTimeProblem<'a, G: ?Sized> {
    graph: &'a G,
    reservations: &'a ReservationTable,
    goal: u32,
    horizon: u32,
    /// Earliest arrival time from which parking at the goal is safe.
    earliest_goal_time: u32,
    dist: Vec<Cost>,
    max_step: Cost,
}

impl<'a, G: SpatialGraph + ?Sized> SpaceTimeProblem<'a, G> {
    /// Build a problem. Computes the goal's distance field (backward Dijkstra).
    ///
    /// Separation is handled entirely by the reservation table (reservations
    /// are inflated by each agent's radius when reserved), so the agent itself
    /// is checked as a single cell.
    pub fn new(graph: &'a G, reservations: &'a ReservationTable, goal: u32, horizon: u32) -> Self {
        Self::with_distance_field(graph, reservations, goal, horizon, distance_field(graph, goal))
    }

    /// Build a problem with a precomputed distance field (reuse across queries
    /// that share a goal).
    pub fn with_distance_field(
        graph: &'a G,
        reservations: &'a ReservationTable,
        goal: u32,
        horizon: u32,
        dist: Vec<Cost>,
    ) -> Self {
        assert_eq!(dist.len(), graph.num_cells());
        // Reservations are already inflated, so only the goal cell matters:
        // parking is safe once no earlier agent ever comes within its radius.
        let earliest_goal_time = reservations.free_after(goal).unwrap_or(u32::MAX);
        SpaceTimeProblem { graph, reservations, goal, horizon, earliest_goal_time, dist, max_step: graph.max_step_cost() }
    }

    /// Earliest time at which this agent may finish (`u32::MAX` if never).
    pub fn earliest_goal_time(&self) -> u32 {
        self.earliest_goal_time
    }
}

impl<G: SpatialGraph + ?Sized> Problem for SpaceTimeProblem<'_, G> {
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
        let d = self.dist[s.cell as usize];
        if d == INFINITE {
            return INFINITE;
        }
        // Prune states that cannot reach the goal before the horizon.
        let min_steps = d.div_ceil(self.max_step);
        if s.t as u64 + min_steps as u64 > self.horizon as u64 {
            return INFINITE;
        }
        d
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
        (cap <= DENSE_LIMIT).then_some(cap)
    }

    #[inline]
    fn dense_index(&self, s: &StState) -> usize {
        s.t as usize * self.graph.num_cells() + s.cell as usize
    }
}
