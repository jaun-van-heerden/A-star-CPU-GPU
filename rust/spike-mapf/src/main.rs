//! SPIKE runner: `cargo run --release -p spike-mapf -- [seconds] [seeds]`
//!
//! Same instances, same per-run time limit, single thread, every solution
//! verified independently. A solver is skipped at larger agent counts once it
//! solves none of the seeds at a smaller count.

use spike_mapf::*;
use std::time::{Duration, Instant};

type Solver = fn(&Instance, Instant) -> Option<Paths>;

fn main() {
    let args: Vec<u64> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let limit = Duration::from_secs(*args.first().unwrap_or(&5));
    let seeds = *args.get(1).unwrap_or(&3);
    let solvers: [(&str, Solver); 8] = [
        ("PP (ours)", |i, d| solve_pp(i, false, d)),
        ("PP + start parking (ours)", |i, d| solve_pp(i, true, d)),
        ("PIBT", solve_pibt),
        ("LaCAM", solve_lacam),
        ("CBS", solve_cbs),
        // Anytime: runs to its budget, so its time column is the budget.
        ("LaCAM + LNS, 0.1 s (ours)", |i, d| solve_lacam_lns(i, d.min(Instant::now() + Duration::from_millis(100)))),
        ("LaCAM + LNS, 1 s (ours)", |i, d| solve_lacam_lns(i, d.min(Instant::now() + Duration::from_secs(1)))),
        ("LaCAM + LNS-SIPP, 1 s (ours)", |i, d| solve_lacam_lns_sipp(i, d.min(Instant::now() + Duration::from_secs(1)))),
    ];
    println!("# MAPF spike benchmark\n");
    println!("<!-- cargo run --release -p spike-mapf -- {} {seeds} -->", limit.as_secs());
    println!("Single thread, {} s limit per run, {seeds} seeds per row. Every solution is verified (start/goal, legal moves, no vertex or swap conflicts).", limit.as_secs());
    println!("SoC/LB = sum of costs ÷ sum of individual shortest paths (1.00 = no agent delayed). Times are medians over solved runs.\n");
    for (map_name, counts) in [
        ("empty-32-32", vec![10, 25, 50, 100, 200, 400]),
        ("random-32-32-20", vec![10, 25, 50, 100, 150, 200]),
        ("warehouse-64-40", vec![10, 25, 50, 100, 200, 400, 800]),
    ] {
        println!("\n## {map_name}\n");
        println!("| agents | solver | solved | median time | SoC / LB | makespan |");
        println!("|---:|---|---:|---:|---:|---:|");
        let mut dead = [false; 8];
        for &n in &counts {
            for (k, (name, solve)) in solvers.iter().enumerate() {
                if dead[k] {
                    println!("| {n} | {name} | skipped | | | |");
                    continue;
                }
                let (mut ok, mut times, mut ratio, mut mk) = (0, Vec::new(), 0.0, 0.0);
                for seed in 0..seeds {
                    let inst = instance(map_name, n, seed);
                    let t = Instant::now();
                    let sol = solve(&inst, t + limit);
                    let el = t.elapsed().as_secs_f64() * 1e3;
                    if let Some(p) = sol {
                        match verify(&inst, &p) {
                            Ok((soc, makespan)) => {
                                ok += 1;
                                times.push(el);
                                ratio += soc as f64 / soc_lower_bound(&inst).max(1) as f64;
                                mk += makespan as f64;
                            }
                            Err(e) => println!("| {n} | {name} | **INVALID: {e}** | | | |"),
                        }
                    }
                }
                if ok == 0 {
                    dead[k] = true;
                    println!("| {n} | {name} | 0/{seeds} | | | |");
                    continue;
                }
                times.sort_by(f64::total_cmp);
                let med = times[times.len() / 2];
                let t = if med < 10.0 { format!("{med:.2} ms") } else { format!("{med:.0} ms") };
                println!("| {n} | {name} | {ok}/{seeds} | {t} | {:.2} | {:.0} |", ratio / ok as f64, mk / ok as f64);
            }
        }
    }
}
