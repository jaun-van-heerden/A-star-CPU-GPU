//! Lifelong multi-agent planning for AGV fleets (the warehouse setting of
//! lifelong MAPF): each agent receives a new random target as soon as it
//! arrives.
//!
//! Each tick:
//! 1. **Move:** every agent advances one cell along its plan, or waits.
//! 2. **Verify:** vertex and swap conflicts between agents are counted
//!    independently of the planner.
//! 3. **Replan:** agents that arrived get a new target, and agents without a
//!    plan retry. Each replanning agent searches in space-time against a
//!    reservation table rebuilt from every other agent's *remaining* plan,
//!    each parked at its end (as in prioritised planning). If the search
//!    fails, the agent waits in its cell and retries next tick. That is safe,
//!    because every other plan was made around it being parked there.
//!
//! Optional [`TurnPenalty`] makes turning cost extra, as it does in time for
//! a real differential-drive AGV.

use crate::grid2d::Grid2D;
use crate::smooth::TurnPenalty;
use crate::spacetime::{ReservationTable, SpaceTimeProblem, StState};
use crate::spatial::SpatialGraph;
use lazystar::{Config, Cost, Searcher};
use std::collections::VecDeque;

/// One AGV.
#[derive(Clone, Debug)]
pub struct FleetAgent {
    /// Current cell.
    pub pos: u32,
    /// Current target cell.
    pub target: u32,
    /// Planned cells from now on (`plan[0] == pos`).
    pub plan: VecDeque<u32>,
    /// Targets reached so far.
    pub deliveries: u32,
}

/// Fleet settings.
#[derive(Clone, Debug)]
pub struct FleetConfig {
    /// Planning horizon in ticks; 0 = automatic, `2 × (width + height)`.
    /// Targets further than the horizon are correctly pruned as
    /// unreachable, so a horizon too small for the floor makes robots wait
    /// forever (the old fixed default of 96 did this on a 128 × 96 floor).
    pub horizon: u32,
    /// Extra cost per change of heading (0 = off).
    pub turn_penalty: Cost,
    /// Per-agent search settings.
    pub search: Config,
}

impl Default for FleetConfig {
    fn default() -> Self {
        FleetConfig { horizon: 0, turn_penalty: 0, search: Config::default().with_max_expansions(200_000) }
    }
}

/// Running totals.
#[derive(Clone, Debug, Default)]
pub struct FleetStats {
    /// Ticks simulated.
    pub tick: u64,
    /// Targets reached.
    pub deliveries: u64,
    /// Searches run.
    pub replans: u64,
    /// Searches that found no plan (the agent waited).
    pub failed: u64,
    /// Search expansions in total.
    pub expansions: u64,
    /// Vertex or swap conflicts observed (must stay 0).
    pub conflicts: u64,
    /// Heading changes executed.
    pub turns: u64,
}

/// A lifelong fleet on a grid.
pub struct Fleet {
    /// The floor.
    pub graph: Grid2D,
    /// The agents.
    pub agents: Vec<FleetAgent>,
    /// Settings.
    pub cfg: FleetConfig,
    /// Running totals.
    pub stats: FleetStats,
    rng: u64,
    heading: Vec<Option<u8>>,
    plain: Searcher<StState>,
    turning: Searcher<(StState, u8)>,
}

impl Fleet {
    /// Place `n` agents on distinct free cells with distinct targets and plan
    /// them all.
    pub fn new(graph: Grid2D, n: usize, seed: u64, mut cfg: FleetConfig) -> Self {
        if cfg.horizon == 0 {
            cfg.horizon = 2 * (graph.width() + graph.height());
        }
        let mut f = Fleet {
            graph,
            agents: Vec::with_capacity(n),
            cfg,
            stats: FleetStats::default(),
            rng: seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1,
            heading: vec![None; n],
            plain: Searcher::new(),
            turning: Searcher::new(),
        };
        let free = (0..f.graph.num_cells() as u32).filter(|&c| f.graph.is_free(c)).count();
        let n = n.min(free / 2);
        for _ in 0..n {
            let pos = f.random_cell(|f, c| f.agents.iter().all(|a| a.pos != c && a.target != c));
            f.agents.push(FleetAgent { pos, target: pos, plan: VecDeque::from([pos]), deliveries: 0 });
        }
        f.heading.truncate(f.agents.len());
        for i in 0..f.agents.len() {
            f.new_target(i);
            f.replan(i);
        }
        f
    }

    fn rand(&mut self, n: u64) -> u64 {
        self.rng = self.rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.rng >> 33) % n.max(1)
    }

    fn random_cell(&mut self, ok: impl Fn(&Fleet, u32) -> bool) -> u32 {
        let n = self.graph.num_cells() as u64;
        loop {
            let c = self.rand(n) as u32;
            if self.graph.is_free(c) && ok(self, c) {
                return c;
            }
        }
    }

    fn new_target(&mut self, i: usize) {
        let me = self.agents[i].pos;
        self.agents[i].target = self.random_cell(|f, c| c != me && f.agents.iter().all(|a| a.target != c && a.pos != c));
    }

    /// Plan agent `i` around everyone else's remaining plans.
    fn replan(&mut self, i: usize) {
        let mut rt = ReservationTable::new();
        for (k, a) in self.agents.iter_mut().enumerate() {
            if k != i {
                rt.reserve_path(&self.graph, a.plan.make_contiguous(), 0, true);
            }
        }
        let (pos, target) = (self.agents[i].pos, self.agents[i].target);
        let problem = SpaceTimeProblem::new(&self.graph, &rt, pos, target, self.cfg.horizon);
        let start = StState { cell: pos, t: 0 };
        self.stats.replans += 1;
        let cells: Option<Vec<u32>> = if self.cfg.turn_penalty == 0 {
            let sol = self.plain.solve(&problem, start, &self.cfg.search);
            self.stats.expansions += sol.stats.expansions;
            sol.found().then(|| sol.path.iter().map(|s| s.cell).collect())
        } else {
            let g = &self.graph;
            let tp = TurnPenalty::new(&problem, 8, self.cfg.turn_penalty, |a: &StState, b: &StState| g.move_label(a.cell, b.cell));
            let h = self.heading[i].unwrap_or(crate::smooth::NO_HEADING);
            let sol = self.turning.solve(&tp, (start, h), &self.cfg.search);
            self.stats.expansions += sol.stats.expansions;
            sol.found().then(|| sol.path.iter().map(|(s, _)| s.cell).collect())
        };
        match cells {
            Some(c) => self.agents[i].plan = c.into(),
            None => {
                self.stats.failed += 1;
                self.agents[i].plan = VecDeque::from([pos]);
            }
        }
    }

    /// Advance one tick.
    pub fn step(&mut self) {
        let before: Vec<u32> = self.agents.iter().map(|a| a.pos).collect();
        for (i, a) in self.agents.iter_mut().enumerate() {
            if a.plan.len() > 1 {
                a.plan.pop_front();
            }
            let next = a.plan[0];
            if let Some(l) = self.graph.move_label(a.pos, next) {
                if self.heading[i].is_some_and(|h| h != l) {
                    self.stats.turns += 1;
                }
                self.heading[i] = Some(l);
            }
            a.pos = next;
        }
        // Independent verification.
        for x in 0..self.agents.len() {
            for y in x + 1..self.agents.len() {
                let (ax, ay) = (self.agents[x].pos, self.agents[y].pos);
                let swap = ax == before[y] && ay == before[x] && ax != ay;
                if ax == ay || swap {
                    self.stats.conflicts += 1;
                }
            }
        }
        self.stats.tick += 1;
        for i in 0..self.agents.len() {
            let done = self.agents[i].plan.len() == 1;
            if done && self.agents[i].pos == self.agents[i].target {
                self.agents[i].deliveries += 1;
                self.stats.deliveries += 1;
                self.new_target(i);
                self.replan(i);
            } else if done {
                self.replan(i); // earlier search failed: retry
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid2d::Connectivity;

    fn warehouse() -> Grid2D {
        let mut g = Grid2D::new(28, 16, Connectivity::Four);
        for y in (2..14).step_by(3) {
            for x in 3..25 {
                if x % 6 != 0 {
                    g.set_blocked(x, y, true);
                }
            }
        }
        g
    }

    #[test]
    fn lifelong_fleet_is_conflict_free_and_productive() {
        for turn_penalty in [0, 15] {
            let cfg = FleetConfig { turn_penalty, ..FleetConfig::default() };
            let mut f = Fleet::new(warehouse(), 24, 3, cfg);
            for _ in 0..300 {
                f.step();
            }
            assert_eq!(f.stats.conflicts, 0, "turn penalty {turn_penalty}");
            assert!(f.stats.deliveries > 100, "deliveries {}", f.stats.deliveries);
        }
    }

    #[test]
    fn default_horizon_fits_large_floors() {
        // Regression: a fixed 96-tick horizon made far targets unreachable on
        // big floors, so robots waited forever.
        let mut g = Grid2D::new(140, 12, Connectivity::Four);
        for x in (10..130).step_by(10) {
            for y in 0..10 {
                g.set_blocked(x, y, true);
            }
        }
        let mut f = Fleet::new(g, 6, 1, FleetConfig::default());
        for _ in 0..600 {
            f.step();
        }
        assert_eq!(f.stats.conflicts, 0);
        assert_eq!(f.stats.failed, 0, "no robot should be stranded by the horizon");
        assert!(f.stats.deliveries >= 6);
    }

    #[test]
    fn turn_penalty_reduces_turns() {
        let run = |tp| {
            let mut f = Fleet::new(warehouse(), 12, 9, FleetConfig { turn_penalty: tp, ..FleetConfig::default() });
            for _ in 0..400 {
                f.step();
            }
            (f.stats.turns as f64 / f.stats.deliveries.max(1) as f64, f.stats.conflicts)
        };
        let (plain, c0) = run(0);
        let (smooth, c1) = run(20);
        assert_eq!((c0, c1), (0, 0));
        assert!(smooth < plain, "turns per delivery: {smooth:.2} vs {plain:.2}");
    }
}
