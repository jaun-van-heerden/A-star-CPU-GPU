//! Benchmarks for NFR-1. Run with:
//!     cargo run --release --example bench [grid] [arm] [clutter] [agv] [drone]
//!
//! Every scenario is seeded and deterministic. Times are the best of N runs.

use lazystar::{Config, Cost, Problem, Searcher, Solution, Weight};
use lazystar_certify::{BoxTree, Certified, TreeConfig};
use lazystar_domains::arm::{ArmProblem, ArmSpec, Circle, Wall};
use lazystar_domains::grid2d::{Connectivity, Grid2D};
use lazystar_domains::mapf::{find_conflicts, plan_prioritized, Agent, MapfConfig};
use lazystar_domains::spatial::StaticPath;
use lazystar_domains::voxel3d::Voxel3D;
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// Same problem with dense indexing disabled (to measure the hashed path).
struct Hashed<P>(P);
impl<P: Problem> Problem for Hashed<P> {
    type State = P::State;
    fn successors(&self, s: &P::State, out: &mut Vec<(P::State, Cost)>) {
        self.0.successors(s, out)
    }
    fn heuristic(&self, s: &P::State) -> Cost {
        self.0.heuristic(s)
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

fn best_of<S: Copy + Eq + std::hash::Hash + std::fmt::Debug, P: Problem<State = S>>(
    reps: usize,
    p: &P,
    start: S,
    cfg: &Config,
) -> Solution<S> {
    let mut s = Searcher::new();
    let mut best: Option<Solution<S>> = None;
    for _ in 0..reps {
        let sol = s.solve(p, start, cfg);
        if best
            .as_ref()
            .is_none_or(|b| sol.stats.elapsed < b.stats.elapsed)
        {
            best = Some(sol);
        }
    }
    best.unwrap()
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn grid_bench() {
    println!("\n## 1. Engine throughput: static 8-connected grid, 25% obstacles\n");
    println!("| grid | index | time (ms) | expansions | Mexp/s | path cost |");
    println!("|---|---|---:|---:|---:|---:|");
    for n in [256u32, 1024, 2048] {
        let mut rng = Rng(42);
        let mut g = Grid2D::new(n, n, Connectivity::Eight);
        for y in 0..n {
            for x in 0..n {
                g.set_blocked(x, y, rng.below(100) < 25);
            }
        }
        g.set_blocked(0, 0, false);
        g.set_blocked(n - 1, n - 1, false);
        let p = StaticPath {
            graph: &g,
            goal: g.cell(n - 1, n - 1),
        };
        for (label, sol) in [
            ("dense", best_of(3, &p, 0, &Config::default())),
            (
                "hashed",
                best_of(
                    3,
                    &Hashed(StaticPath {
                        graph: &g,
                        goal: p.goal,
                    }),
                    0,
                    &Config::default(),
                ),
            ),
        ] {
            let st = &sol.stats;
            println!(
                "| {n}² | {label} | {:.1} | {} | {:.1} | {} |",
                ms(st.elapsed),
                st.expansions,
                st.expansions as f64 / st.elapsed.as_secs_f64() / 1e6,
                if sol.found() {
                    sol.cost.to_string()
                } else {
                    format!("{:?}", sol.status)
                }
            );
        }
    }
}

fn arm_spec<const D: usize>(lengths: [f64; D], res: u16) -> ArmSpec<D> {
    let mut spec = ArmSpec::new(lengths, res);
    let reach: f64 = lengths.iter().sum();
    let k = reach / 2.4; // scale the obstacle course to the arm's reach
    spec.circles.push(Circle {
        center: [1.2 * k, 1.0 * k],
        radius: 0.3 * k,
    });
    spec.circles.push(Circle {
        center: [-k, -1.1 * k],
        radius: 0.25 * k,
    });
    spec.circles.push(Circle {
        center: [1.6 * k, -0.2 * k],
        radius: 0.2 * k,
    });
    spec.walls.push(Wall {
        a: [-0.2 * k, 1.6 * k],
        b: [-1.6 * k, 0.6 * k],
        half_width: 0.05,
    });
    spec.walls.push(Wall {
        a: [0.6 * k, -k],
        b: [1.8 * k, -0.6 * k],
        half_width: 0.05,
    });
    spec
}

fn arm_case<const D: usize>(lengths: [f64; D], res: u16, queries: usize) {
    let base = ArmProblem::new(arm_spec(lengths, res), [0; D]);
    let mut seed = 2026u64;
    // Vertex-check cost on random configurations.
    let cfgs: Vec<[u16; D]> = (0..20_000)
        .map(|_| {
            let mut s = [0u16; D];
            for v in s.iter_mut() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = ((seed >> 33) % res as u64) as u16;
            }
            s
        })
        .collect();
    let t = Instant::now();
    let valid = cfgs.iter().filter(|c| base.vertex_valid(c)).count();
    let ns_check = t.elapsed().as_nanos() as f64 / cfgs.len() as f64;

    // Fixed query set; every policy gets the same queries and budget.
    let queries: Vec<([u16; D], [u16; D])> = (0..queries)
        .filter_map(|_| {
            Some((
                base.sample_valid(&mut seed, 10_000)?,
                base.sample_valid(&mut seed, 10_000)?,
            ))
        })
        .collect();
    let budget = 300_000;
    // (label, config, certification: 0 = off, 1 = cold tree per query, 2 = warm shared tree)
    let policies = [
        ("eager", Config::default(), 0),
        ("lazy", Config::lazy(), 0),
        ("lazy+cert cold", Config::lazy(), 1),
        ("lazy+cert warm", Config::lazy(), 2),
        ("lazy w=2", Config::lazy().with_weight(Weight::new(2, 1)), 0),
        (
            "lazy w=2 +cert warm",
            Config::lazy().with_weight(Weight::new(2, 1)),
            2,
        ),
        ("lazy w=5", Config::lazy().with_weight(Weight::new(5, 1)), 0),
        (
            "lazy w=5 +cert warm",
            Config::lazy().with_weight(Weight::new(5, 1)),
            2,
        ),
    ];
    let mut s = Searcher::new();
    for (label, cfg, cert) in policies {
        let cfg = cfg.with_max_expansions(budget);
        let mut warm: Option<BoxTree<D>> = None;
        let (mut solved, mut time, mut exp, mut checks, mut all_time) =
            (0u32, Duration::ZERO, 0u64, 0u64, Duration::ZERO);
        let (mut certified, mut requests, mut oracle) = (0u64, 0u64, 0u64);
        for &(a, b) in &queries {
            let mut p = base.clone();
            p.set_goal(b);
            let (sol, base_checks) = if cert == 0 {
                let sol = s.solve(&p, a, &cfg);
                let n = sol.stats.vertex_checks + sol.stats.edge_checks;
                (sol, n)
            } else {
                let tree = match (cert, warm.take()) {
                    (2, Some(t)) => t,
                    _ => BoxTree::for_domain(&p, TreeConfig::default()),
                };
                let calls0 = tree.classify_calls();
                let c = Certified::with_tree(&p, tree);
                let sol = s.solve(&c, a, &cfg);
                let st = c.stats();
                let tree = c.into_tree();
                oracle += tree.classify_calls() - calls0;
                let fallback = st.vertex_fallback + st.edge_fallback;
                let hits = st.vertex_certified + st.vertex_refuted + st.edge_certified;
                certified += hits;
                requests += hits + fallback;
                if cert == 2 {
                    warm = Some(tree);
                }
                (sol, fallback)
            };
            all_time += sol.stats.elapsed;
            if sol.found() {
                assert!(
                    p.verify_path(&sol.path, 2),
                    "path failed independent sweep check"
                );
                solved += 1;
                time += sol.stats.elapsed;
                exp += sol.stats.expansions;
                checks += base_checks;
            }
        }
        let n = solved.max(1) as f64;
        let q = queries.len() as f64;
        let cert_cols = if cert == 0 {
            "| – | – ".to_string()
        } else {
            format!(
                "| {:.0}% | {:.0} ",
                100.0 * certified as f64 / requests.max(1) as f64,
                oracle as f64 / q
            )
        };
        println!(
            "| {D} | {label} | {solved}/{} | {:.2} | {:.0} | {:.0} {cert_cols}| {:.1} |",
            queries.len(),
            ms(time) / n,
            exp as f64 / n,
            checks as f64 / n,
            ms(all_time) / q,
        );
    }
    println!(
        "| {D} | *ns per vertex check: {ns_check:.0}; free space: {:.0}%* | | | | | | | |",
        100.0 * valid as f64 / cfgs.len() as f64
    );
}

fn arm_bench() {
    println!(
        "\n## 2. Robot arm: 5° resolution, 3 discs + 2 walls, random valid start/goal pairs\n"
    );
    println!("Budget: 300k expansions per query. time / expansions / base checks are means over solved queries.");
    println!(
        "'base checks' = expensive geometry checks actually run (certified answers excluded)."
    );
    println!("'certified' = share of check requests answered by the box tree; 'oracle' = box classifications per query.");
    println!("'all (ms)' = mean over all queries including budget-outs. 'warm' reuses one tree across the query set.\n");
    println!("| links | policy | solved | time (ms) | expansions | base checks | certified | oracle | all (ms) |");
    println!("|---:|---|---:|---:|---:|---:|---:|---:|---:|");
    arm_case([1.0, 0.8, 0.6], 72, 20);
    arm_case([0.7, 0.6, 0.5, 0.4, 0.3], 72, 12);
    arm_case([0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25], 72, 8);
}

fn clutter_case<const D: usize>(l: [f64; D], obstacles: usize) {
    let mut spec = ArmSpec::new(l, 72);
    let reach: f64 = l.iter().sum();
    let mut seed = 99u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    // Point-cloud-like clutter: small discs in an annulus around the arm (ring of shelving).
    for _ in 0..obstacles {
        let (ang, rad) = (rnd() * std::f64::consts::TAU, reach * (0.75 + 0.6 * rnd()));
        spec.circles.push(Circle {
            center: [rad * ang.cos(), rad * ang.sin()],
            radius: 0.02,
        });
    }
    let base = ArmProblem::new(spec, [0; D]);
    let mut qseed = 7u64;
    let queries: Vec<_> = (0..10)
        .filter_map(|_| {
            Some((
                base.sample_valid(&mut qseed, 20000)?,
                base.sample_valid(&mut qseed, 20000)?,
            ))
        })
        .collect();
    let mut s = Searcher::new();
    let cfg = Config::lazy().with_max_expansions(150_000);
    let (mut t_plain, mut t_cert, mut solved) = (Duration::ZERO, Duration::ZERO, 0);
    let mut tree: Option<BoxTree<D>> = None;
    let mut share = (0u64, 0u64);
    for &(a, b) in &queries {
        let mut p = base.clone();
        p.set_goal(b);
        let x = s.solve(&p, a, &cfg);
        let c = Certified::with_tree(
            &p,
            tree.take()
                .unwrap_or_else(|| BoxTree::for_domain(&p, TreeConfig::default())),
        );
        let y = s.solve(&c, a, &cfg);
        assert_eq!(x.path, y.path);
        let st = c.stats();
        share.0 += st.vertex_certified + st.vertex_refuted + st.edge_certified;
        share.1 += st.vertex_fallback + st.edge_fallback;
        tree = Some(c.into_tree());
        t_plain += x.stats.elapsed;
        t_cert += y.stats.elapsed;
        solved += x.found() as u32;
    }
    println!(
        "| {D} | {obstacles} | {solved}/{} | {:.1} | {:.1} | {:.2}× | {:.0}% |",
        queries.len(),
        t_plain.as_secs_f64() * 1e3 / queries.len() as f64,
        t_cert.as_secs_f64() * 1e3 / queries.len() as f64,
        t_plain.as_secs_f64() / t_cert.as_secs_f64(),
        100.0 * share.0 as f64 / (share.0 + share.1) as f64
    );
}

fn clutter_bench() {
    println!("\n## 2b. Certified boxes on cluttered maps (where collision checks are expensive)\n");
    println!(
        "Small discs in a ring around the arm (point-cloud-like). Lazy A*, 150k expansion budget,"
    );
    println!("10 queries, one box tree reused across queries. Paths are asserted identical.\n");
    println!(
        "| links | obstacles | solved | lazy (ms) | lazy+cert warm (ms) | speedup | certified |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for m in [5, 100, 400, 1600] {
        clutter_case([1.0, 0.8, 0.6], m);
    }
    for m in [5, 100, 400, 1600] {
        clutter_case([0.7, 0.6, 0.5, 0.4, 0.3], m);
    }
}

fn warehouse(w: u32, h: u32) -> Grid2D {
    let mut g = Grid2D::new(w, h, Connectivity::Four);
    for y in (2..h - 2).step_by(3) {
        for x in 4..w - 4 {
            if x % 10 != 0 {
                g.set_blocked(x, y, true);
            }
        }
    }
    g
}

fn agv_bench() {
    println!("\n## 3. AGV fleet: warehouse with shelf rows, prioritised space-time planning\n");
    println!("| grid | agents | total (ms) | per agent (ms) | expansions | makespan | sum of costs | conflicts |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (w, h, n) in [(64u32, 48u32, 40usize), (128, 96, 80), (128, 96, 160)] {
        let g = warehouse(w, h);
        let agents: Vec<Agent> = (0..n as u32)
            .map(|i| {
                let row = 1 + (i / 2) % (h - 2);
                let col = (i % 2) + 2 * (i / (2 * (h - 2)));
                Agent {
                    start: g.cell(col, row),
                    goal: g.cell(w - 1 - col, h - 1 - row),
                }
            })
            .collect();
        let cfg = MapfConfig {
            horizon: 2 * (w + h),
            ..MapfConfig::default()
        };
        let t = Instant::now();
        match plan_prioritized(&g, &agents, &cfg) {
            Ok(plan) => {
                let el = t.elapsed();
                let exp: u64 = plan.stats.iter().map(|s| s.expansions).sum();
                let c = find_conflicts(&g, &plan.paths, 0).len();
                println!(
                    "| {w}×{h} | {n} | {:.1} | {:.2} | {exp} | {} | {} | {c} |",
                    ms(el),
                    ms(el) / n as f64,
                    plan.makespan(),
                    plan.sum_of_costs()
                );
            }
            Err(e) => println!(
                "| {w}×{h} | {n} | failed: agent {} {:?} | | | | | |",
                e.agent, e.status
            ),
        }
    }
}

fn drone_bench() {
    println!(
        "\n## 4. Drone swarm: 26-connected voxels, radius 1 (≥ 2 voxels apart), pillar field\n"
    );
    println!(
        "| volume | drones | total (ms) | per drone (ms) | expansions | makespan | conflicts |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (nx, ny, nz, n) in [
        (32u32, 32u32, 12u32, 16u32),
        (48, 48, 16, 24),
        (64, 64, 16, 32),
    ] {
        let mut v = Voxel3D::new(nx, ny, nz);
        let mut rng = Rng(7);
        for _ in 0..(nx * ny / 40) {
            let (px, py) = (
                4 + rng.below(nx as u64 - 8) as u32,
                4 + rng.below(ny as u64 - 8) as u32,
            );
            for z in 0..nz - 3 {
                v.set_blocked(px, py, z, true);
            }
        }
        let agents: Vec<Agent> = (0..n)
            .map(|i| Agent {
                start: v.cell(i * 2 % nx, 2 * (i * 2 / nx), 0),
                goal: v.cell(nx - 1 - i * 2 % nx, ny - 1 - 2 * (i * 2 / nx), nz - 1),
            })
            .collect();
        let cfg = MapfConfig {
            horizon: 3 * (nx + ny),
            radius: 1,
            ..MapfConfig::default()
        };
        let t = Instant::now();
        match plan_prioritized(&v, &agents, &cfg) {
            Ok(plan) => {
                let el = t.elapsed();
                let exp: u64 = plan.stats.iter().map(|s| s.expansions).sum();
                let c = find_conflicts(&v, &plan.paths, 1).len();
                println!(
                    "| {nx}×{ny}×{nz} | {n} | {:.1} | {:.2} | {exp} | {} | {c} |",
                    ms(el),
                    ms(el) / n as f64,
                    plan.makespan()
                );
            }
            Err(e) => println!(
                "| {nx}×{ny}×{nz} | {n} | failed: agent {} {:?} | | | | |",
                e.agent, e.status
            ),
        }
    }
}

fn main() {
    // Optional section filter: `bench grid arm agv drone` (default: all).
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = |name: &str| args.is_empty() || args.iter().any(|a| a == name);
    println!("# lazystar benchmark");
    if run("grid") {
        grid_bench();
    }
    if run("arm") {
        arm_bench();
    }
    if run("clutter") {
        clutter_bench();
    }
    if run("agv") {
        agv_bench();
    }
    if run("drone") {
        drone_bench();
    }
}
