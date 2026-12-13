//! Arm benchmark study: research recommendation #0 (benchmark hygiene).
//!
//!     cargo run --release --example arm_study -- [queries] [reference_cap] [threads]
//!
//! For each link count it draws `queries` random valid start/goal pairs
//! (fixed seed) and establishes ground truth *independently of the policies
//! under test*:
//!
//! * **Reference run:** optimal lazy A* with a large expansion cap, forward
//!   (start→goal) and, if that runs out, backward (goal→start; the arm graph
//!   is undirected with symmetric costs and edge checks).
//!   * Found: connected, with the true optimal cost.
//!   * Either side exhausts its reachable component: proven disconnected.
//!   * Both hit the cap: unknown.
//! * Each policy then runs with the normal 300k-expansion budget and is scored
//!   against that truth. A path found by any policy upgrades "unknown" to
//!   "connected".
//!
//! It also records the clearance of every configuration the search checks,
//! in units of the largest one-step displacement. That is the measured
//! ceiling on what clearance certificates can save (research item #10).
//!
//! Queries run on parallel threads (independent searches). Times are per
//! query, measured under the same concurrency for every policy.

use lazystar::{Config, Cost, Problem, Searcher, Status, Weight};
use lazystar_domains::arm::{ArmProblem, ArmSpec, ArmState, Circle, SubArmHeuristic, Wall};
use std::cell::RefCell;
use std::time::{Duration, Instant};

const BUDGET: u64 = 300_000;

fn course<const D: usize>(lengths: [f64; D]) -> ArmSpec<D> {
    let mut spec = ArmSpec::new(lengths, 72);
    let k = lengths.iter().sum::<f64>() / 2.4;
    spec.circles.push(Circle { center: [1.2 * k, 1.0 * k], radius: 0.3 * k });
    spec.circles.push(Circle { center: [-k, -1.1 * k], radius: 0.25 * k });
    spec.circles.push(Circle { center: [1.6 * k, -0.2 * k], radius: 0.2 * k });
    spec.walls.push(Wall { a: [-0.2 * k, 1.6 * k], b: [-1.6 * k, 0.6 * k], half_width: 0.05 });
    spec.walls.push(Wall { a: [0.6 * k, -k], b: [1.8 * k, -0.6 * k], half_width: 0.05 });
    spec
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Truth {
    /// Optimal cost when the reference found it; `None` if only a weighted
    /// policy found a path.
    Connected(Option<Cost>),
    Disconnected,
    Unknown,
}

#[derive(Clone, Debug)]
struct Run {
    status: Status,
    cost: Cost,
    time: Duration,
    expansions: u64,
    pushes: u64,
    pops: u64,
    stale: u64,
    checks: u64,
    /// Sub-arm states settled by the heuristic (0 for plain policies).
    aux: u64,
}

#[derive(Clone, Debug)]
struct QueryResult {
    truth: Truth,
    /// Forward reference expansions when it found a path (difficulty).
    reference_expansions: Option<u64>,
    /// `None` where a policy does not apply (sub-arm K must be < D).
    runs: Vec<Option<Run>>,
}

/// (name, config, sub-arm K: 0 = plain weighted Manhattan)
const POLICIES: [(&str, u8); 7] = [
    ("eager", 0),
    ("lazy", 0),
    ("lazy w=2", 0),
    ("lazy w=5", 0),
    ("lazy +sub2", 2),
    ("lazy +sub3", 3),
    ("lazy w=2 +sub3", 3),
];

fn policy(i: usize) -> Config {
    match i {
        0 => Config::default(),
        1 | 4 | 5 => Config::lazy(),
        2 | 6 => Config::lazy().with_weight(Weight::new(2, 1)),
        _ => Config::lazy().with_weight(Weight::new(5, 1)),
    }
    .with_max_expansions(BUDGET)
}

fn to_run<S>(sol: &lazystar::Solution<S>, time: Duration, aux: u64) -> Run {
    let st = &sol.stats;
    Run {
        status: sol.status,
        cost: sol.cost,
        time,
        expansions: st.expansions,
        pushes: st.pushes,
        pops: st.pops,
        stale: st.stale_pops,
        checks: st.vertex_checks + st.edge_checks,
        aux,
    }
}

/// Run with the sub-arm heuristic; time includes building the heuristic.
fn run_sub<const D: usize, const K: usize>(p: &ArmProblem<D>, a: ArmState<D>, cfg: &Config, s: &mut Searcher<ArmState<D>>) -> Option<Run> {
    if K >= D {
        return None;
    }
    let t = Instant::now();
    let guided = SubArmHeuristic::<D, K>::new(p, a);
    let sol = s.solve(&guided, a, cfg);
    let time = t.elapsed();
    if sol.found() {
        assert!(p.verify_path(&sol.path, 2), "sub-arm path failed independent sweep check");
    }
    Some(to_run(&sol, time, guided.sub_expansions()))
}

fn run_query<const D: usize>(base: &ArmProblem<D>, a: ArmState<D>, b: ArmState<D>, cap: u64, s: &mut Searcher<ArmState<D>>) -> QueryResult {
    let mut fwd = base.clone();
    fwd.set_goal(b);
    let rcfg = Config::lazy().with_max_expansions(cap);
    let f = s.solve(&fwd, a, &rcfg);
    let (mut truth, reference_expansions) = match f.status {
        Status::Found => (Truth::Connected(Some(f.cost)), Some(f.stats.expansions)),
        Status::NoPath => (Truth::Disconnected, None),
        _ => {
            let mut bwd = base.clone();
            bwd.set_goal(a);
            let r = s.solve(&bwd, b, &rcfg);
            match r.status {
                Status::Found => (Truth::Connected(Some(r.cost)), None),
                Status::NoPath => (Truth::Disconnected, None),
                _ => (Truth::Unknown, None),
            }
        }
    };
    let runs: Vec<Option<Run>> = POLICIES
        .iter()
        .enumerate()
        .map(|(i, &(_, k))| match k {
            0 => {
                let sol = s.solve(&fwd, a, &policy(i));
                if sol.found() {
                    assert!(fwd.verify_path(&sol.path, 2), "path failed independent sweep check");
                }
                Some(to_run(&sol, sol.stats.elapsed, 0))
            }
            2 => run_sub::<D, 2>(&fwd, a, &policy(i), s),
            _ => run_sub::<D, 3>(&fwd, a, &policy(i), s),
        })
        .collect();
    let any = |st: Status| runs.iter().flatten().any(|r| r.status == st);
    let found = any(Status::Found);
    let proved = any(Status::NoPath);
    assert!(!(found && proved), "one policy found a path while another proved none exists");
    assert!(!(found && truth == Truth::Disconnected), "a policy found a path in a reference-proven disconnected query");
    if truth == Truth::Unknown && found {
        truth = Truth::Connected(None);
    }
    // Every policy prunes only soundly, so any NoPath is a proof.
    if truth == Truth::Unknown && proved {
        truth = Truth::Disconnected;
    }
    if let Truth::Connected(Some(opt)) = truth {
        for (i, r) in runs.iter().enumerate() {
            if let Some(r) = r {
                if r.status == Status::Found && matches!(i, 0 | 1 | 4 | 5) {
                    assert_eq!(r.cost, opt, "optimal policy {} disagrees with reference", POLICIES[i].0);
                }
            }
        }
    }
    QueryResult { truth, reference_expansions, runs }
}

/// Records the clearance of every configuration the search vertex-checks.
struct Recorder<'a, const D: usize> {
    p: &'a ArmProblem<D>,
    clear: RefCell<Vec<f64>>,
    fold_or_limit: RefCell<u64>,
}
impl<const D: usize> Problem for Recorder<'_, D> {
    type State = ArmState<D>;
    fn successors(&self, s: &Self::State, o: &mut Vec<(Self::State, Cost)>) {
        self.p.successors(s, o)
    }
    fn heuristic(&self, s: &Self::State) -> Cost {
        self.p.heuristic(s)
    }
    fn is_goal(&self, s: &Self::State) -> bool {
        self.p.is_goal(s)
    }
    fn vertex_valid(&self, s: &Self::State) -> bool {
        let ok = self.p.vertex_valid(s);
        let c = self.p.clearance(s);
        if !ok && c > 0.0 {
            *self.fold_or_limit.borrow_mut() += 1;
        } else {
            self.clear.borrow_mut().push(c);
        }
        ok
    }
    fn edge_valid(&self, a: &Self::State, b: &Self::State) -> bool {
        self.p.edge_valid(a, b)
    }
}

fn pct(n: usize, d: usize) -> String {
    format!("{:.0}%", 100.0 * n as f64 / d.max(1) as f64)
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn study<const D: usize>(lengths: [f64; D], n: usize, cap: u64, threads: usize) {
    let base = ArmProblem::new(course(lengths), [0; D]);
    let mut seed = 2026u64 ^ D as u64;
    let queries: Vec<(ArmState<D>, ArmState<D>)> =
        (0..n).map(|_| (base.sample_valid(&mut seed, 100_000).unwrap(), base.sample_valid(&mut seed, 100_000).unwrap())).collect();

    let results: Vec<QueryResult> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (base, queries) = (&base, &queries);
                scope.spawn(move || {
                    let mut s = Searcher::new();
                    (t..queries.len())
                        .step_by(threads)
                        .map(|i| (i, run_query(base, queries[i].0, queries[i].1, cap, &mut s)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut all: Vec<(usize, QueryResult)> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|(i, _)| *i);
        all.into_iter().map(|(_, r)| r).collect()
    });

    // --- Classification ---------------------------------------------------
    let ref_conn = results.iter().filter(|r| matches!(r.truth, Truth::Connected(Some(_)))).count();
    let weighted_only = results.iter().filter(|r| r.truth == Truth::Connected(None)).count();
    let disc = results.iter().filter(|r| r.truth == Truth::Disconnected).count();
    let unknown = results.iter().filter(|r| r.truth == Truth::Unknown).count();
    let mut diff: Vec<f64> = results.iter().filter_map(|r| r.reference_expansions.map(|e| e as f64)).collect();
    println!("\n### {D} links ({n} queries, reference cap {cap} expansions per direction)\n");
    println!("| truth | queries | share |");
    println!("|---|---:|---:|");
    println!("| connected (reference found optimum) | {ref_conn} | {} |", pct(ref_conn, n));
    println!("| connected (only a weighted policy found a path) | {weighted_only} | {} |", pct(weighted_only, n));
    println!("| **proven disconnected** | {disc} | {} |", pct(disc, n));
    println!("| unknown (both directions hit the cap) | {unknown} | {} |", pct(unknown, n));
    if !diff.is_empty() {
        let (p50, p90, max) = (quantile(&mut diff, 0.5), quantile(&mut diff, 0.9), quantile(&mut diff, 1.0));
        println!(
            "\nOptimal-search difficulty of connected queries (forward reference expansions): median {p50:.0}, p90 {p90:.0}, max {max:.0}; within the {BUDGET} budget: {}.",
            pct(diff.iter().filter(|&&e| e <= BUDGET as f64).count(), diff.len())
        );
    }

    // --- Policies on connected queries -----------------------------------
    let connected: Vec<&QueryResult> = results.iter().filter(|r| matches!(r.truth, Truth::Connected(_))).collect();
    println!("\nPolicies on the {} connected queries (budget {BUDGET}):\n", connected.len());
    println!("| policy | solved | median ms | mean ms | median expansions | sub-arm states | pushes/exp | pops/exp | stale pops | checks/exp | mean cost/opt | max cost/opt |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (i, (name, _)) in POLICIES.iter().enumerate() {
        let runs: Vec<(&Run, Truth)> = connected.iter().filter_map(|q| q.runs[i].as_ref().map(|r| (r, q.truth))).collect();
        if runs.is_empty() {
            continue;
        }
        let solved: Vec<&(&Run, Truth)> = runs.iter().filter(|(r, _)| r.status == Status::Found).collect();
        let mut t: Vec<f64> = solved.iter().map(|(r, _)| r.time.as_secs_f64() * 1e3).collect();
        let mean_t = t.iter().sum::<f64>() / t.len().max(1) as f64;
        let mut e: Vec<f64> = solved.iter().map(|(r, _)| r.expansions as f64).collect();
        let (exp, push, pop, stale, chk) = runs.iter().fold((0u64, 0u64, 0u64, 0u64, 0u64), |a, (r, _)| {
            (a.0 + r.expansions, a.1 + r.pushes, a.2 + r.pops, a.3 + r.stale, a.4 + r.checks)
        });
        let ratios: Vec<f64> = solved
            .iter()
            .filter_map(|(r, t)| if let Truth::Connected(Some(opt)) = t { Some(r.cost as f64 / *opt as f64) } else { None })
            .collect();
        let mean_ratio = ratios.iter().sum::<f64>() / ratios.len().max(1) as f64;
        let max_ratio = ratios.iter().cloned().fold(f64::NAN, f64::max);
        let x = exp.max(1) as f64;
        let aux = runs.iter().map(|(r, _)| r.aux).sum::<u64>() as f64 / runs.len() as f64;
        println!(
            "| {name} | {}/{} | {:.1} | {:.1} | {:.0} | {} | {:.2} | {:.2} | {} | {:.2} | {:.3} | {:.3} |",
            solved.len(),
            runs.len(),
            median(&mut t),
            mean_t,
            median(&mut e),
            if aux > 0.0 { format!("{aux:.0}") } else { "–".into() },
            push as f64 / x,
            pop as f64 / x,
            pct(stale as usize, pop as usize),
            chk as f64 / x,
            mean_ratio,
            max_ratio
        );
    }

    // --- Disconnected queries ----------------------------------------------
    if disc > 0 {
        println!("\nPolicies on the {disc} proven-disconnected queries:\n");
        println!("| policy | proved NoPath within budget | mean ms (all) |");
        println!("|---|---:|---:|");
        for (i, (name, _)) in POLICIES.iter().enumerate() {
            let runs: Vec<&Run> = results.iter().filter(|r| r.truth == Truth::Disconnected).filter_map(|q| q.runs[i].as_ref()).collect();
            if runs.is_empty() {
                continue;
            }
            let proved = runs.iter().filter(|r| r.status == Status::NoPath).count();
            let mean = runs.iter().map(|r| r.time.as_secs_f64() * 1e3).sum::<f64>() / runs.len() as f64;
            println!("| {name} | {proved}/{} | {mean:.1} |", runs.len());
        }
    }

    // --- Clearance of checked configurations (optimal lazy) -----------------
    let step = base.max_step_displacement();
    let mut clear: Vec<f64> = Vec::new();
    let mut fold = 0u64;
    let mut s = Searcher::new();
    for (q, (a, b)) in results.iter().zip(&queries).filter(|(q, _)| matches!(q.truth, Truth::Connected(_))).take(20) {
        let _ = q;
        let mut p = base.clone();
        p.set_goal(*b);
        let rec = Recorder { p: &p, clear: RefCell::new(Vec::new()), fold_or_limit: RefCell::new(0) };
        s.solve(&rec, *a, &policy(1));
        clear.extend(rec.clear.into_inner());
        fold += rec.fold_or_limit.into_inner();
    }
    let total = clear.len() + fold as usize;
    let bins = [(f64::NEG_INFINITY, 0.0, "colliding (< 0)"), (0.0, 0.5, "0 – 0.5"), (0.5, 1.0, "0.5 – 1"), (1.0, 2.0, "1 – 2"), (2.0, 4.0, "2 – 4"), (4.0, f64::INFINITY, "≥ 4")];
    println!("\nClearance of vertex-checked configurations (optimal lazy, first 20 connected queries), in units of the largest one-step displacement ({step:.3}):\n");
    println!("| clearance / step | share of checks |");
    println!("|---|---:|");
    println!("| folded or outside limits | {} |", pct(fold as usize, total));
    for (lo, hi, label) in bins {
        let c = clear.iter().filter(|&&x| x / step >= lo && x / step < hi).count();
        println!("| {label} | {} |", pct(c, total));
    }
    let certifiable = clear.iter().filter(|&&x| x >= step).count();
    println!(
        "\n{} of checked configurations have clearance ≥ one step, so their whole one-step neighbourhood could be certified without further checks.",
        pct(certifiable, total)
    );
}

fn main() {
    let args: Vec<u64> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let n = *args.first().unwrap_or(&100) as usize;
    let cap = *args.get(1).unwrap_or(&1_500_000);
    let threads = *args.get(2).unwrap_or(&4) as usize;
    println!("# Arm study: what the 5–7 link failures actually are");
    println!("\n<!-- Generated by: cargo run --release --example arm_study -- {n} {cap} {threads} -->");
    println!("Obstacle course: 3 discs + 2 walls scaled to reach, 72 steps/joint (5°). {threads} threads.");
    study([1.0, 0.8, 0.6], n, cap, threads);
    study([0.7, 0.6, 0.5, 0.4, 0.3], n, cap, threads);
    study([0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25], n, cap, threads);
}
