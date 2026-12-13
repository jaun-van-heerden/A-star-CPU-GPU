//! Multi-agent path finding by prioritised planning [FR-13].
//!
//! Agents are planned one at a time in priority order (slice order). Each
//! agent plans in space-time around the reservations of all higher-priority
//! agents, then reserves its own path and parks at its goal. This is fast and
//! works well for fleets, but it is *incomplete*: a low-priority agent can be
//! boxed in. Conflict-Based Search (v2) will address completeness, reusing the
//! same core searcher as its low-level planner.
//!
//! [`find_conflicts`] is an independent verifier and does not trust the
//! planner.

use crate::spacetime::{ReservationTable, SpaceTimeProblem, StState};
use crate::spatial::SpatialGraph;
use lazystar::{Config, Searcher, Stats, Status};

/// An agent's task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Agent {
    /// Start cell (occupied at `t = 0`).
    pub start: u32,
    /// Goal cell (occupied forever on arrival).
    pub goal: u32,
}

/// Planner settings.
#[derive(Clone, Debug)]
pub struct MapfConfig {
    /// Latest time step any agent may use.
    pub horizon: u32,
    /// Separation in Chebyshev cells: agents stay ≥ `radius + 1` cells apart.
    /// Starts must already satisfy this.
    pub radius: u32,
    /// Per-agent search settings (eager evaluation suits reservation lookups).
    pub search: Config,
    /// While an agent plans, treat every *not yet planned* agent as parked at
    /// its start. This is sound (it only adds constraints) and stops early
    /// agents from boxing in later ones on a crowded start area. The cost is
    /// that a goal next to an unplanned agent's start becomes unreachable for
    /// now.
    pub reserve_unplanned_starts: bool,
}

impl Default for MapfConfig {
    fn default() -> Self {
        MapfConfig { horizon: 256, radius: 0, search: Config::default(), reserve_unplanned_starts: false }
    }
}

/// A successful multi-agent plan.
#[derive(Clone, Debug)]
pub struct MapfPlan {
    /// One cell per tick per agent, starting at `t = 0`. An agent stays at
    /// its last cell after its path ends.
    pub paths: Vec<Vec<u32>>,
    /// Per-agent search statistics.
    pub stats: Vec<Stats>,
}

impl MapfPlan {
    /// Sum over agents of path duration in ticks.
    pub fn sum_of_costs(&self) -> usize {
        self.paths.iter().map(|p| p.len().saturating_sub(1)).sum()
    }
    /// Longest path duration in ticks.
    pub fn makespan(&self) -> usize {
        self.paths.iter().map(|p| p.len().saturating_sub(1)).max().unwrap_or(0)
    }
}

/// Why prioritised planning failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapfError {
    /// Index of the agent that could not be planned.
    pub agent: usize,
    /// The search status for that agent.
    pub status: Status,
}

/// Plan all agents in priority order.
pub fn plan_prioritized<G: SpatialGraph + ?Sized>(graph: &G, agents: &[Agent], cfg: &MapfConfig) -> Result<MapfPlan, MapfError> {
    let mut rt = ReservationTable::new();
    let mut searcher = Searcher::new();
    let mut plan = MapfPlan { paths: Vec::with_capacity(agents.len()), stats: Vec::with_capacity(agents.len()) };
    for (i, a) in agents.iter().enumerate() {
        let sol = {
            let with_starts;
            let table = if cfg.reserve_unplanned_starts {
                let mut t = rt.clone();
                for later in &agents[i + 1..] {
                    t.reserve_path(graph, &[later.start], cfg.radius, true);
                }
                with_starts = t;
                &with_starts
            } else {
                &rt
            };
            let problem = SpaceTimeProblem::new(graph, table, a.start, a.goal, cfg.horizon);
            searcher.solve(&problem, StState { cell: a.start, t: 0 }, &cfg.search)
        };
        if !sol.found() {
            return Err(MapfError { agent: i, status: sol.status });
        }
        let cells: Vec<u32> = sol.path.iter().map(|s| s.cell).collect();
        rt.reserve_path(graph, &cells, cfg.radius, true);
        plan.paths.push(cells);
        plan.stats.push(sol.stats);
    }
    Ok(plan)
}

/// A violation found by [`find_conflicts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conflict {
    /// Agents `a` and `b` are closer than the separation at time `t`.
    Vertex {
        /// First agent.
        a: usize,
        /// Second agent.
        b: usize,
        /// Time step.
        t: usize,
    },
    /// Agents `a` and `b` swap cells between `t` and `t + 1`.
    Swap {
        /// First agent.
        a: usize,
        /// Second agent.
        b: usize,
        /// Time step.
        t: usize,
    },
}

/// Independently verify a plan: no two agents within `radius` (Chebyshev, via
/// the graph footprint) at any tick, and no head-on swaps. Agents remain at
/// their final cell forever. Returns every conflict found.
pub fn find_conflicts<G: SpatialGraph + ?Sized>(graph: &G, paths: &[Vec<u32>], radius: u32) -> Vec<Conflict> {
    let at = |p: &Vec<u32>, t: usize| p[t.min(p.len() - 1)];
    let horizon = paths.iter().map(Vec::len).max().unwrap_or(0);
    let mut conflicts = Vec::new();
    let mut fp = Vec::new();
    for t in 0..horizon {
        for a in 0..paths.len() {
            fp.clear();
            graph.footprint(at(&paths[a], t), radius, &mut fp);
            for b in a + 1..paths.len() {
                if fp.contains(&at(&paths[b], t)) {
                    conflicts.push(Conflict::Vertex { a, b, t });
                }
                if t + 1 < horizon {
                    let (a0, a1) = (at(&paths[a], t), at(&paths[a], t + 1));
                    let (b0, b1) = (at(&paths[b], t), at(&paths[b], t + 1));
                    if a0 != a1 && a0 == b1 && a1 == b0 {
                        conflicts.push(Conflict::Swap { a, b, t });
                    }
                }
            }
        }
    }
    conflicts
}
