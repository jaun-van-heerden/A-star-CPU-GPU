//! Space-time and multi-agent planning [FR-3, FR-12, FR-13, FR-15].

use lazystar::{Config, Searcher, Status};
use lazystar_domains::grid2d::{Connectivity, Grid2D};
use lazystar_domains::mapf::{find_conflicts, plan_prioritized, Agent, Conflict, MapfConfig};
use lazystar_domains::spacetime::{ReservationTable, SpaceTimeProblem, StState};
use lazystar_domains::spatial::{distance_field, SpatialGraph};
use lazystar_domains::voxel3d::Voxel3D;

fn plan_one(g: &Grid2D, rt: &ReservationTable, start: u32, goal: u32) -> (Status, Vec<u32>) {
    let p = SpaceTimeProblem::new(g, rt, start, goal, 100);
    let sol = Searcher::new().solve(&p, StState { cell: start, t: 0 }, &Config::default());
    (sol.status, sol.path.iter().map(|s| s.cell).collect())
}

#[test]
fn unconstrained_matches_static_distance() {
    let g = Grid2D::from_ascii(
        "
        ........
        .######.
        ........
        ",
        Connectivity::Four,
    );
    let rt = ReservationTable::new();
    let (s, goal) = (g.cell(0, 1), g.cell(7, 1));
    let (status, path) = plan_one(&g, &rt, s, goal);
    assert_eq!(status, Status::Found);
    assert_eq!((path.len() as u32 - 1) * 10, distance_field(&g, goal)[s as usize]);
}

#[test]
fn waits_for_crossing_agent() {
    // Agent A crosses the corridor junction; B must not collide with it.
    let g = Grid2D::from_ascii(
        "
        ##.##
        .....
        ##.##
        ",
        Connectivity::Four,
    );
    let mut rt = ReservationTable::new();
    let a = vec![g.cell(2, 0), g.cell(2, 1), g.cell(2, 2)];
    rt.reserve_path(&g, &a, 0, true);
    let (status, b) = plan_one(&g, &rt, g.cell(0, 1), g.cell(4, 1));
    assert_eq!(status, Status::Found);
    assert!(find_conflicts(&g, &[a, b], 0).is_empty());
}

#[test]
fn swap_is_rejected() {
    // A reserves moving right 1→2 at t=0; B moving 2→1 at t=0 would swap.
    let g = Grid2D::from_ascii(".....\n..#..", Connectivity::Four);
    let mut rt = ReservationTable::new();
    rt.reserve_path(&g, &[g.cell(1, 0), g.cell(2, 0)], 0, false);
    assert!(!rt.edge_free(g.cell(2, 0), g.cell(1, 0), 0));
    assert!(rt.edge_free(g.cell(2, 0), g.cell(3, 0), 0));
    let swap = vec![vec![1, 2], vec![2, 1]];
    assert_eq!(find_conflicts(&g, &swap, 0), vec![Conflict::Swap { a: 0, b: 1, t: 0 }]);
}

#[test]
fn goal_waits_for_safe_parking() {
    // FR-3: B's goal lies on A's path at t=4. B may only finish after A has
    // passed, otherwise A would collide with the parked B.
    let g = Grid2D::new(8, 2, Connectivity::Four);
    let mut rt = ReservationTable::new();
    let a: Vec<u32> = (0..8).map(|x| g.cell(x, 0)).collect();
    rt.reserve_path(&g, &a, 0, true);
    let goal = g.cell(4, 0);
    let p = SpaceTimeProblem::new(&g, &rt, g.cell(4, 1), goal, 50);
    assert_eq!(p.earliest_goal_time(), 5);
    let sol = Searcher::new().solve(&p, StState { cell: g.cell(4, 1), t: 0 }, &Config::default());
    assert!(sol.found());
    assert!(sol.path.last().unwrap().t >= 5);
    let b: Vec<u32> = sol.path.iter().map(|s| s.cell).collect();
    assert!(find_conflicts(&g, &[a, b], 0).is_empty());
}

#[test]
fn goal_parked_forever_is_unreachable() {
    let g = Grid2D::new(4, 1, Connectivity::Four);
    let mut rt = ReservationTable::new();
    rt.reserve_path(&g, &[g.cell(3, 0)], 0, true);
    let (status, _) = plan_one(&g, &rt, g.cell(0, 0), g.cell(3, 0));
    assert_eq!(status, Status::NoPath);
}

#[test]
fn horizon_pruning_terminates() {
    // Goal 30 steps away but horizon 10: heuristic prunes to NoPath quickly.
    let g = Grid2D::new(31, 1, Connectivity::Four);
    let rt = ReservationTable::new();
    let p = SpaceTimeProblem::new(&g, &rt, 0, g.cell(30, 0), 10);
    let sol = Searcher::new().solve(&p, StState { cell: 0, t: 0 }, &Config::default());
    assert_eq!(sol.status, Status::NoPath);
    assert!(sol.stats.expansions <= 1);
}

/// Warehouse: shelf rows with aisles; AGVs on the left travel to the right.
fn warehouse(w: u32, h: u32) -> Grid2D {
    let mut g = Grid2D::new(w, h, Connectivity::Four);
    for y in (2..h - 2).step_by(3) {
        for x in 4..w - 4 {
            if x % 8 != 0 {
                g.set_blocked(x, y, true);
            }
        }
    }
    g
}

#[test]
fn agv_fleet_conflict_free() {
    let g = warehouse(40, 24);
    let agents: Vec<Agent> = (0..20)
        .map(|i| Agent { start: g.cell(i % 2, i + 2), goal: g.cell(39 - (i % 2), 21 - i) })
        .collect();
    let plan = plan_prioritized(&g, &agents, &MapfConfig::default()).expect("fleet should plan");
    assert_eq!(find_conflicts(&g, &plan.paths, 0), vec![]);
    for (a, p) in agents.iter().zip(&plan.paths) {
        assert_eq!((p[0], *p.last().unwrap()), (a.start, a.goal));
        for w in p.windows(2) {
            assert!(w[0] == w[1] || g.distance_lower_bound(w[0], w[1]) == 10, "teleport");
        }
    }
}

#[test]
fn drone_swarm_conflict_free() {
    // FR-15: 3D, radius 1 (drones keep >= 2 voxels apart), pillars in the way.
    let mut v = Voxel3D::new(16, 16, 8);
    for (px, py) in [(5, 5), (10, 5), (5, 10), (10, 10), (8, 8)] {
        for z in 0..6 {
            v.set_blocked(px, py, z, true);
        }
    }
    let agents: Vec<Agent> = (0..8)
        .map(|i| Agent { start: v.cell(i * 2, 0, 0), goal: v.cell(15 - i * 2, 15, 7) })
        .collect();
    let cfg = MapfConfig { horizon: 120, radius: 1, ..MapfConfig::default() };
    let plan = plan_prioritized(&v, &agents, &cfg).expect("swarm should plan");
    assert_eq!(find_conflicts(&v, &plan.paths, 1), vec![]);
    // Radius-0 checking of the same plan must also be clean (weaker property).
    assert_eq!(find_conflicts(&v, &plan.paths, 0), vec![]);
}

#[test]
fn conflict_checker_detects_vertex_conflict() {
    let g = Grid2D::new(3, 1, Connectivity::Four);
    let paths = vec![vec![0, 1, 2], vec![2, 1, 0]];
    let c = find_conflicts(&g, &paths, 0);
    assert!(c.contains(&Conflict::Vertex { a: 0, b: 1, t: 1 }));
}

/// The same space-time problem with the heuristic zeroed (Dijkstra), used as
/// ground truth for optimality.
struct Blind<'a, P>(&'a P);
impl<P: lazystar::Problem> lazystar::Problem for Blind<'_, P> {
    type State = P::State;
    fn successors(&self, s: &P::State, out: &mut Vec<(P::State, lazystar::Cost)>) {
        self.0.successors(s, out)
    }
    fn heuristic(&self, _: &P::State) -> lazystar::Cost {
        0
    }
    fn is_goal(&self, s: &P::State) -> bool {
        self.0.is_goal(s)
    }
    fn vertex_valid(&self, s: &P::State) -> bool {
        self.0.vertex_valid(s)
    }
    fn edge_valid(&self, a: &P::State, b: &P::State) -> bool {
        self.0.edge_valid(a, b)
    }
}

#[test]
fn spacetime_heuristic_is_admissible() {
    // Plan a fleet agent by agent; at every step the A* cost under the
    // current reservations must equal blind Dijkstra's cost.
    let g = warehouse(30, 18);
    let agents: Vec<Agent> = (0..14u32)
        .map(|i| Agent { start: g.cell(i % 2, i + 2), goal: g.cell(29 - (i % 2), 15 - i) })
        .collect();
    let mut rt = ReservationTable::new();
    let mut s = Searcher::new();
    for a in &agents {
        let (path, cost) = {
            let p = SpaceTimeProblem::new(&g, &rt, a.start, a.goal, 120);
            let start = StState { cell: a.start, t: 0 };
            let fast = s.solve(&p, start, &Config::default());
            let truth = s.solve(&Blind(&p), start, &Config::default());
            assert_eq!(fast.status, truth.status);
            assert_eq!(fast.cost, truth.cost, "heuristic must be admissible");
            (fast.path.iter().map(|x| x.cell).collect::<Vec<_>>(), fast.cost)
        };
        assert!(cost > 0);
        rt.reserve_path(&g, &path, 0, true);
    }
}

#[test]
fn dynamic_reservations_match_static_and_remove_exactly() {
    use lazystar_domains::spacetime::{DynamicReservations, Reservations};
    let g = Grid2D::new(10, 10, Connectivity::Four);
    let mut seed = 5u64;
    let mut r = |n: u32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % n as u64) as u32
    };
    // Random walks as paths (overlaps allowed: counts must handle them).
    let paths: Vec<Vec<u32>> = (0..12)
        .map(|_| {
            let mut c = r(100);
            (0..r(15) + 1)
                .map(|_| {
                    let mut nb = vec![c];
                    g.for_each_neighbor(c, |m, _| nb.push(m));
                    c = nb[r(nb.len() as u32) as usize];
                    c
                })
                .collect()
        })
        .collect();
    let check = |a: &ReservationTable, b: &DynamicReservations| {
        for cell in 0..100 {
            assert_eq!(Reservations::free_after(a, cell), b.free_after(cell), "free_after {cell}");
            for t in 0..20 {
                assert_eq!(Reservations::vertex_free(a, cell, t), b.vertex_free(cell, t));
                for to in [cell.saturating_sub(1), cell + 1, cell.saturating_sub(10), cell + 10] {
                    assert_eq!(Reservations::edge_free(a, cell, to, t), b.edge_free(cell, to, t));
                }
            }
        }
    };
    let (mut stat, mut dynr) = (ReservationTable::new(), DynamicReservations::new());
    for (i, p) in paths.iter().enumerate() {
        stat.reserve_path(&g, p, i as u32 % 2, i % 3 == 0);
        dynr.add_path(&g, p, i as u32 % 2, i % 3 == 0);
    }
    check(&stat, &dynr);
    // Remove the second half; must equal a static table of the first half.
    for (i, p) in paths.iter().enumerate().skip(6) {
        dynr.remove_path(&g, p, i as u32 % 2, i % 3 == 0);
    }
    let mut half = ReservationTable::new();
    for (i, p) in paths.iter().enumerate().take(6) {
        half.reserve_path(&g, p, i as u32 % 2, i % 3 == 0);
    }
    check(&half, &dynr);
}

#[test]
fn sipp_matches_tick_based_search_exactly() {
    use lazystar_domains::sipp::SippProblem;
    use lazystar_domains::spacetime::{DynamicReservations, Reservations};
    let mut seed = 77u64;
    let mut r = |n: u32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % n as u64) as u32
    };
    let (mut checked, mut exp_tick, mut exp_sipp) = (0, 0u64, 0u64);
    for case in 0..120 {
        let (w, h) = (12 + r(10), 10 + r(8));
        let mut g = Grid2D::new(w, h, Connectivity::Four);
        for _ in 0..(w * h / 6) {
            g.set_blocked(r(w), r(h), true);
        }
        let free: Vec<u32> = (0..w * h).filter(|&c| g.is_free(c)).collect();
        // A crowd of other agents' random walks, some parked at their ends.
        let mut res = DynamicReservations::new();
        let mut stat = ReservationTable::new();
        for k in 0..(8 + r(20)) {
            let mut c = free[r(free.len() as u32) as usize];
            let walk: Vec<u32> = (0..(5 + r(30)))
                .map(|_| {
                    let mut nb = vec![c];
                    g.for_each_neighbor(c, |m, _| nb.push(m));
                    c = nb[r(nb.len() as u32) as usize];
                    c
                })
                .collect();
            let park = k % 4 == 0;
            res.add_path(&g, &walk, 0, park);
            stat.reserve_path(&g, &walk, 0, park);
        }
        let (start, goal) = (free[r(free.len() as u32) as usize], free[r(free.len() as u32) as usize]);
        let horizon = 4 * (w + h);
        let dist = distance_field(&g, goal);
        // Tick-based reference.
        let tick = SpaceTimeProblem::with_distance_field(&g, &res, goal, horizon, dist.clone());
        let a = Searcher::new().solve(&tick, StState { cell: start, t: 0 }, &Config::default());
        // SIPP over both reservation tables.
        for which in 0..2 {
            let (sol, cells) = if which == 0 {
                let p = SippProblem::new(&g, &res, goal, horizon, dist.clone());
                let Some(s0) = p.start(start) else {
                    assert_ne!(a.status, lazystar::Status::Found, "case {case}: SIPP says start unsafe");
                    continue;
                };
                let sol = Searcher::new().solve(&p, s0, &Config::default());
                let cells = p.cells_per_tick(&sol.path);
                (sol, cells)
            } else {
                let p = SippProblem::new(&g, &stat, goal, horizon, dist.clone());
                let Some(s0) = p.start(start) else { continue };
                let sol = Searcher::new().solve(&p, s0, &Config::default());
                let cells = p.cells_per_tick(&sol.path);
                (sol, cells)
            };
            assert_eq!(sol.found(), a.found(), "case {case}: status tick {:?} sipp {:?}", a.status, sol.status);
            if !a.found() {
                continue;
            }
            assert_eq!(sol.cost, a.cost, "case {case}: SIPP must be exactly as optimal");
            // The expanded path respects every reservation and parks safely.
            assert_eq!((cells[0], *cells.last().unwrap()), (start, goal));
            assert_eq!((cells.len() - 1) as u32 * 10, sol.cost);
            for (t, w) in cells.windows(2).enumerate() {
                assert!(res.vertex_free(w[1], t as u32 + 1), "case {case}: occupied at t={}", t + 1);
                assert!(w[0] == w[1] || res.edge_free(w[0], w[1], t as u32), "case {case}: swap at t={t}");
            }
            assert_eq!(res.free_after(goal).unwrap(), res.free_after(goal).unwrap().min(cells.len() as u32 - 1), "parks safely");
            if which == 0 {
                exp_tick += a.stats.expansions;
                exp_sipp += sol.stats.expansions;
                checked += 1;
            }
        }
    }
    assert!(checked > 60, "exercise solvable cases ({checked})");
    // Speed is not asserted here: on these lightly crowded grids SIPP
    // expands *more* states than the tick search (measured 3,781 vs 2,609),
    // because waits are rare. Its gain is in heavy congestion; see the spike
    // benchmark.
    let _ = (exp_tick, exp_sipp);
}
