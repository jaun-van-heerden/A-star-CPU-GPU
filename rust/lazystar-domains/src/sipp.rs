//! Safe Interval Path Planning (Phillips & Likhachev, ICRA 2011).
//!
//! A space-time search where a state is `(cell, safe interval)` instead of
//! `(cell, tick)`. A *safe interval* is a maximal run of ticks during which
//! no other agent reserves the cell. One successor means "wait at `u` as long
//! as needed, then move to `v`, arriving at the earliest feasible tick in one
//! of `v`'s safe intervals", so long waits become a single edge instead of
//! one state per tick.
//!
//! * **Objective:** arrival time (one tick per move or wait, costed at the
//!   graph's wait cost), the standard MAPF sum-of-costs objective. On graphs
//!   where every move costs the wait cost (4-connected grids) this is the
//!   same objective as [`SpaceTimeProblem`](crate::spacetime::SpaceTimeProblem),
//!   and the costs are tested equal.
//! * **Arrival times** come from the searcher's g-value through
//!   [`Problem::successors_from`]: `t = g / tick`, with the start at `t = 0`.
//!   Earliest arrival dominates (an agent can always wait inside an
//!   interval), so keeping one g per `(cell, interval)` is exact.
//! * **Goal:** the goal cell in its final, unbounded interval, so the agent
//!   can park there forever.

use crate::spacetime::Reservations;
use crate::spatial::SpatialGraph;
use lazystar::{Cost, FxHashMap, Problem, INFINITE};
use std::cell::RefCell;

/// `(cell, index of a safe interval at that cell)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SippState {
    /// Cell.
    pub cell: u32,
    /// Index into that cell's safe intervals (sorted by time).
    pub interval: u32,
}

/// Open end of the final interval.
const OPEN: u32 = u32::MAX;

/// SIPP for one agent against a set of reservations.
pub struct SippProblem<'a, G: ?Sized, R: ?Sized> {
    graph: &'a G,
    res: &'a R,
    goal: u32,
    horizon: u32,
    dist: Vec<Cost>,
    tick: Cost,
    /// Lower bound on ticks to the goal: `dist / max_step_cost`, rounded up.
    max_step: Cost,
    /// Earliest tick from which the goal is safe forever.
    goal_free_from: u32,
    /// Safe intervals per cell, `[start, end]` inclusive, built on demand.
    intervals: RefCell<FxHashMap<u32, Vec<(u32, u32)>>>,
    scratch: RefCell<Vec<u32>>,
}

impl<'a, G: SpatialGraph + ?Sized, R: Reservations + ?Sized> SippProblem<'a, G, R> {
    /// Problem towards `goal`, given exact distances `dist` to it (e.g. a
    /// [`distance_field`](crate::spatial::distance_field)). Requires every
    /// move to take one tick at the graph's wait cost (4-connected grids).
    pub fn new(graph: &'a G, res: &'a R, goal: u32, horizon: u32, dist: Vec<Cost>) -> Self {
        assert_eq!(dist.len(), graph.num_cells());
        let tick = graph.wait_cost();
        let p = SippProblem {
            graph,
            res,
            goal,
            horizon,
            dist,
            tick,
            max_step: graph.max_step_cost(),
            goal_free_from: 0,
            intervals: RefCell::default(),
            scratch: RefCell::default(),
        };
        let last = p.with_intervals(goal, |iv| iv.last().copied());
        SippProblem { goal_free_from: last.filter(|&(_, e)| e == OPEN).map_or(OPEN, |(s, _)| s), ..p }
    }

    fn with_intervals<T>(&self, cell: u32, f: impl FnOnce(&[(u32, u32)]) -> T) -> T {
        if let Some(iv) = self.intervals.borrow().get(&cell) {
            return f(iv);
        }
        let mut iv = Vec::new();
        if self.graph.is_free(cell) {
            let mut times = self.scratch.borrow_mut();
            times.clear();
            self.res.reserved_times(cell, self.horizon, &mut times);
            let park = self.res.parked_from(cell);
            let mut cur = 0u32;
            for &r in times.iter() {
                if park.is_some_and(|p| r >= p) {
                    break;
                }
                if r > cur {
                    iv.push((cur, r - 1));
                }
                cur = cur.max(r + 1);
            }
            match park {
                Some(p) if p > cur => iv.push((cur, p - 1)),
                Some(_) => {}
                None => iv.push((cur, OPEN)),
            }
        }
        let out = f(&iv);
        self.intervals.borrow_mut().insert(cell, iv);
        out
    }

    /// The start state at `t = 0`, if `cell` is safe then.
    pub fn start(&self, cell: u32) -> Option<SippState> {
        self.with_intervals(cell, |iv| iv.iter().position(|&(s, _)| s == 0).map(|i| SippState { cell, interval: i as u32 }))
    }

    /// Earliest arrival in `(to, j)` from `from` (in interval ending `from_end`)
    /// when we are at `from` at tick `t`.
    fn arrive(&self, from: u32, from_end: u32, t: u32, to: u32, j: (u32, u32)) -> Option<u32> {
        let lo = (t + 1).max(j.0);
        let hi = j.1.min(from_end.saturating_add(1)).min(self.horizon);
        let mut tau = lo;
        while tau <= hi {
            if self.res.edge_free(from, to, tau - 1) {
                return Some(tau);
            }
            tau += 1;
        }
        None
    }

    /// Expand a solution into one cell per tick (waits included).
    pub fn cells_per_tick(&self, path: &[SippState]) -> Vec<u32> {
        let mut out = Vec::new();
        let Some(first) = path.first() else { return out };
        out.push(first.cell);
        let mut t = 0u32;
        for w in path.windows(2) {
            let from_end = self.with_intervals(w[0].cell, |iv| iv[w[0].interval as usize].1);
            let j = self.with_intervals(w[1].cell, |iv| iv[w[1].interval as usize]);
            let tau = self.arrive(w[0].cell, from_end, t, w[1].cell, j).expect("path transition must be feasible");
            out.extend(std::iter::repeat_n(w[0].cell, (tau - t - 1) as usize));
            out.push(w[1].cell);
            t = tau;
        }
        out
    }
}

impl<G: SpatialGraph + ?Sized, R: Reservations + ?Sized> Problem for SippProblem<'_, G, R> {
    type State = SippState;

    fn successors(&self, s: &SippState, out: &mut Vec<(SippState, Cost)>) {
        // SIPP needs the arrival time; without it, assume the earliest
        // possible one (the start of the interval).
        let t0 = self.with_intervals(s.cell, |iv| iv[s.interval as usize].0);
        self.successors_from(s, t0 as Cost * self.tick, out)
    }

    fn successors_from(&self, s: &SippState, g: Cost, out: &mut Vec<(SippState, Cost)>) {
        let t = g / self.tick;
        let from_end = self.with_intervals(s.cell, |iv| iv[s.interval as usize].1);
        let mut nbs = Vec::with_capacity(8);
        self.graph.for_each_neighbor(s.cell, |v, _| nbs.push(v));
        for v in nbs {
            self.with_intervals(v, |ivs| {
                for (j, &iv) in ivs.iter().enumerate() {
                    if iv.0 > from_end.saturating_add(1) {
                        break; // later intervals start too late to reach
                    }
                    if let Some(tau) = self.arrive(s.cell, from_end, t, v, iv) {
                        out.push((SippState { cell: v, interval: j as u32 }, (tau - t) as Cost * self.tick));
                    }
                }
            });
        }
    }

    fn heuristic(&self, s: &SippState) -> Cost {
        let d = self.dist[s.cell as usize];
        if d == INFINITE || self.goal_free_from == OPEN {
            return INFINITE;
        }
        // Distance only. It is consistent because every move takes at least
        // one tick. Do NOT add a time-aware term built from interval bounds
        // (e.g. `goal_free_from − interval_end`): that is admissible but
        // inconsistent, and since SIPP successors depend on the arrival time
        // (g), closing a state with a late g loses intervals that have closed
        // by then. That makes the search incomplete, which the regression test
        // `sipp_complete_where_tick_search_succeeds` caught.
        d.div_ceil(self.max_step) * self.tick
    }

    fn is_goal(&self, s: &SippState) -> bool {
        s.cell == self.goal && self.with_intervals(s.cell, |iv| iv[s.interval as usize].1 == OPEN)
    }
}
