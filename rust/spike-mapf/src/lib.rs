#![allow(clippy::needless_range_loop)] // spike: index-heavy PIBT/LaCAM code
//! SPIKE: one-shot MAPF benchmark on identical instances.
//!
//! Solvers:
//! * **PP (ours)**: lazystar prioritised planning (space-time A* + reservations).
//! * **PP + start parking (ours)**: the same, with unplanned agents parked at
//!   their starts.
//! * **PIBT** (Okumura et al.): priority inheritance with backtracking, run
//!   until every agent arrives.
//! * **LaCAM** (Okumura 2023): complete search over joint configurations,
//!   with lazily added constraints and PIBT as the successor generator.
//! * **CBS** (Sharon et al. 2015): optimal sum-of-costs; the low level is
//!   lazystar's space-time A* with per-agent constraints.
//!
//! PIBT, LaCAM and CBS are compact spike implementations, not the authors'
//! tuned C++. Compare *scaling*, not absolute constants. Every solution is
//! checked by [`verify`], independently of the solver.

use lazystar::{Config, Cost, FxHashMap, Searcher, INFINITE};
use lazystar_domains::grid2d::{Connectivity, Grid2D};
use lazystar_domains::mapf::{find_conflicts, plan_prioritized, Agent, MapfConfig};
use lazystar_domains::sipp::SippProblem;
use lazystar_domains::spacetime::{DynamicReservations, ReservationTable, SpaceTimeProblem, StState};
use lazystar_domains::spatial::{distance_field, SpatialGraph};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::time::Instant;

/// One cell per tick per agent; agents stay at their last cell afterwards.
pub type Paths = Vec<Vec<u32>>;

const NONE: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// Instances
// ---------------------------------------------------------------------------

/// Deterministic LCG.
pub struct Rng(pub u64);
impl Rng {
    /// Uniform in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n.max(1)
    }
}

/// A map plus agents' starts and goals.
pub struct Instance {
    /// The map.
    pub g: Grid2D,
    /// Start cells.
    pub starts: Vec<u32>,
    /// Goal cells.
    pub goals: Vec<u32>,
}

/// Maps in the spirit of the MovingAI MAPF benchmark (generated here,
/// because the official files are not reachable from this session).
pub fn map(name: &str, seed: u64) -> Grid2D {
    match name {
        "empty-32-32" => Grid2D::new(32, 32, Connectivity::Four),
        "random-32-32-20" => {
            let mut g = Grid2D::new(32, 32, Connectivity::Four);
            let mut r = Rng(seed ^ 0x9e37);
            for y in 0..32 {
                for x in 0..32 {
                    g.set_blocked(x, y, r.below(100) < 20);
                }
            }
            g
        }
        _ => {
            // "warehouse-64-40": shelf rows with aisles.
            let (w, h) = (64, 40);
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
    }
}

/// Free cells in the largest connected component.
pub fn component(g: &Grid2D) -> Vec<u32> {
    let n = g.num_cells();
    let mut label = vec![u32::MAX; n];
    let mut best: Vec<u32> = Vec::new();
    for s in 0..n as u32 {
        if !g.is_free(s) || label[s as usize] != u32::MAX {
            continue;
        }
        let mut comp = vec![s];
        label[s as usize] = s;
        let mut i = 0;
        while i < comp.len() {
            let c = comp[i];
            i += 1;
            g.for_each_neighbor(c, |m, _| {
                if label[m as usize] == u32::MAX {
                    label[m as usize] = s;
                    comp.push(m);
                }
            });
        }
        if comp.len() > best.len() {
            best = comp;
        }
    }
    best
}

/// Random distinct starts and distinct goals in the largest component.
pub fn instance(map_name: &str, n: usize, seed: u64) -> Instance {
    let g = map(map_name, 1);
    let cells = component(&g);
    let mut r = Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) | 1);
    let mut pick = |taken: &mut Vec<bool>| loop {
        let c = cells[r.below(cells.len() as u64) as usize];
        if !taken[c as usize] {
            taken[c as usize] = true;
            return c;
        }
    };
    let (mut ts, mut tg) = (vec![false; g.num_cells()], vec![false; g.num_cells()]);
    let starts = (0..n).map(|_| pick(&mut ts)).collect();
    let goals = (0..n).map(|_| pick(&mut tg)).collect();
    Instance { g, starts, goals }
}

/// Sum of individual shortest-path lengths (steps): a lower bound on
/// sum-of-costs.
pub fn soc_lower_bound(inst: &Instance) -> usize {
    inst.goals.iter().zip(&inst.starts).map(|(&g, &s)| (distance_field(&inst.g, g)[s as usize] / 10) as usize).sum()
}

// ---------------------------------------------------------------------------
// Independent verification
// ---------------------------------------------------------------------------

/// `Ok((sum_of_costs, makespan))`, or a description of the first violation.
pub fn verify(inst: &Instance, paths: &Paths) -> Result<(usize, usize), String> {
    if paths.len() != inst.starts.len() {
        return Err("wrong number of paths".into());
    }
    for (i, p) in paths.iter().enumerate() {
        if p.first() != Some(&inst.starts[i]) || p.last() != Some(&inst.goals[i]) {
            return Err(format!("agent {i}: wrong start or goal"));
        }
        for w in p.windows(2) {
            let mut adjacent = w[0] == w[1];
            inst.g.for_each_neighbor(w[0], |m, _| adjacent |= m == w[1]);
            if !adjacent || !inst.g.is_free(w[1]) {
                return Err(format!("agent {i}: illegal move {} -> {}", w[0], w[1]));
            }
        }
    }
    let c = find_conflicts(&inst.g, paths, 0);
    if !c.is_empty() {
        return Err(format!("{} conflicts, first {:?}", c.len(), c[0]));
    }
    // Sum of costs: each agent's time until it reaches its goal for good.
    let soc = paths
        .iter()
        .zip(&inst.goals)
        .map(|(p, &g)| p.iter().rposition(|&c| c != g).map_or(0, |i| i + 1))
        .sum();
    let makespan = paths.iter().map(|p| p.len() - 1).max().unwrap_or(0);
    Ok((soc, makespan))
}

// ---------------------------------------------------------------------------
// Solvers
// ---------------------------------------------------------------------------

/// Prioritised planning (ours), with optional start parking.
pub fn solve_pp(inst: &Instance, park_starts: bool, deadline: Instant) -> Option<Paths> {
    let agents: Vec<Agent> = inst.starts.iter().zip(&inst.goals).map(|(&s, &g)| Agent { start: s, goal: g }).collect();
    let (w, h) = (inst.g.width(), inst.g.height());
    let cfg = MapfConfig {
        horizon: 4 * (w + h),
        radius: 0,
        search: Config::default().with_time_limit(deadline.saturating_duration_since(Instant::now())),
        reserve_unplanned_starts: park_starts,
    };
    plan_prioritized(&inst.g, &agents, &cfg).ok().map(|p| p.paths)
}

fn neighbours(g: &Grid2D, c: u32, out: &mut Vec<u32>) {
    out.clear();
    out.push(c);
    g.for_each_neighbor(c, |m, _| out.push(m));
}

/// PIBT one-step machinery shared by PIBT and LaCAM.
struct Pibt<'a> {
    g: &'a Grid2D,
    dist: &'a [Vec<Cost>],
    occ_now: Vec<u32>,
    occ_next: Vec<u32>,
    rng: Rng,
}

impl<'a> Pibt<'a> {
    fn new(g: &'a Grid2D, dist: &'a [Vec<Cost>]) -> Self {
        Pibt { g, dist, occ_now: vec![NONE; g.num_cells()], occ_next: vec![NONE; g.num_cells()], rng: Rng(12345) }
    }

    /// Fill `to` (entries already set are fixed) for agents in priority
    /// `order`. Returns false if a fixed entry is inconsistent.
    fn step(&mut self, from: &[u32], to: &mut [u32], order: &[usize]) -> bool {
        for (i, &c) in from.iter().enumerate() {
            self.occ_now[c as usize] = i as u32;
        }
        let mut ok = true;
        // Fixed (constrained) moves first: vertex and swap consistency.
        for i in 0..from.len() {
            if to[i] != NONE {
                if self.occ_next[to[i] as usize] != NONE {
                    ok = false;
                }
                self.occ_next[to[i] as usize] = i as u32;
            }
        }
        if ok {
            for i in 0..from.len() {
                if to[i] != NONE {
                    let k = self.occ_now[to[i] as usize];
                    if k != NONE && k as usize != i && to[k as usize] == from[i] {
                        ok = false;
                    }
                }
            }
        }
        if ok {
            // A constrained move into an occupied cell pushes the occupant
            // (priority inheritance from the constrained agent).
            for i in 0..from.len() {
                if to[i] != NONE {
                    let j = self.occ_now[to[i] as usize];
                    if j != NONE && j as usize != i && to[j as usize] == NONE {
                        self.pibt(j as usize, Some(i), from, to);
                    }
                }
            }
            for &i in order {
                if to[i] == NONE {
                    self.pibt(i, None, from, to);
                }
            }
            // Reject the successor if any constrained move was left blocked
            // (an occupant that could not move away), or anything else is
            // inconsistent: vertex conflicts and swaps.
            let mut taken = FxHashMap::default();
            for (i, &v) in to.iter().enumerate() {
                if taken.insert(v, i).is_some() {
                    ok = false;
                }
            }
            for i in 0..from.len() {
                let k = self.occ_now[to[i] as usize];
                if k != NONE && k as usize != i && to[k as usize] == from[i] && from[i] != to[i] {
                    ok = false;
                }
            }
        }
        for (i, &c) in from.iter().enumerate() {
            self.occ_now[c as usize] = NONE;
            if to[i] != NONE {
                self.occ_next[to[i] as usize] = NONE;
            }
        }
        ok
    }

    fn pibt(&mut self, i: usize, requester: Option<usize>, from: &[u32], to: &mut [u32]) -> bool {
        let cur = from[i];
        let mut cands = Vec::with_capacity(5);
        neighbours(self.g, cur, &mut cands);
        // Closer to goal first; random tie-break.
        let keyed: Vec<(Cost, u64, u32)> = cands.iter().map(|&v| (self.dist[i][v as usize], self.rng.below(1 << 20), v)).collect();
        let mut keyed = keyed;
        keyed.sort_unstable();
        for (_, _, v) in keyed {
            if self.occ_next[v as usize] != NONE {
                continue;
            }
            if let Some(j) = requester {
                if from[j] == v {
                    continue; // no swap with the agent pushing us
                }
            }
            let k = self.occ_now[v as usize];
            if k != NONE && k as usize != i && to[k as usize] == cur {
                continue; // k is already moving into our cell: swap
            }
            self.occ_next[v as usize] = i as u32;
            to[i] = v;
            if k != NONE && k as usize != i && to[k as usize] == NONE && !self.pibt(k as usize, Some(i), from, to) {
                continue;
            }
            return true;
        }
        self.occ_next[cur as usize] = i as u32;
        to[i] = cur;
        false
    }
}

fn distance_tables(inst: &Instance) -> Vec<Vec<Cost>> {
    inst.goals.iter().map(|&g| distance_field(&inst.g, g)).collect()
}

/// Dynamic PIBT priorities: +1 per tick away from the goal, reset (keeping
/// the fractional tie-breaker) on arrival.
fn update_priorities(p: &mut [f64], q: &[u32], goals: &[u32]) -> Vec<usize> {
    for i in 0..p.len() {
        p[i] = if q[i] == goals[i] { p[i] - p[i].floor() } else { p[i] + 1.0 };
    }
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    order
}

fn initial_priorities(inst: &Instance, dist: &[Vec<Cost>]) -> Vec<f64> {
    let max = inst.starts.iter().enumerate().map(|(i, &s)| dist[i][s as usize]).max().unwrap_or(1).max(1) as f64;
    inst.starts.iter().enumerate().map(|(i, &s)| dist[i][s as usize] as f64 / (max + 1.0)).collect()
}

/// PIBT run until all agents rest at their goals.
pub fn solve_pibt(inst: &Instance, deadline: Instant) -> Option<Paths> {
    let dist = distance_tables(inst);
    let n = inst.starts.len();
    let mut pibt = Pibt::new(&inst.g, &dist);
    let mut p = initial_priorities(inst, &dist);
    let mut q = inst.starts.clone();
    let mut hist = vec![q.clone()];
    let limit = 20 * (inst.g.width() + inst.g.height()) as usize;
    while q != inst.goals {
        if hist.len() > limit || Instant::now() > deadline {
            return None;
        }
        let order = update_priorities(&mut p, &q, &inst.goals);
        let mut to = vec![NONE; n];
        pibt.step(&q, &mut to, &order);
        q = to;
        hist.push(q.clone());
    }
    Some((0..n).map(|i| hist.iter().map(|c| c[i]).collect()).collect())
}

/// LaCAM: complete DFS over configurations with lazy constraints.
pub fn solve_lacam(inst: &Instance, deadline: Instant) -> Option<Paths> {
    struct Constraint {
        parent: u32,
        who: u32,
        at: u32,
        depth: u32,
    }
    struct HNode {
        q: Vec<u32>,
        parent: u32,
        order: Vec<usize>,
        prio: Vec<f64>,
        tree: VecDeque<u32>,
    }
    let dist = distance_tables(inst);
    let n = inst.starts.len();
    let mut pibt = Pibt::new(&inst.g, &dist);
    let mut cons: Vec<Constraint> = vec![Constraint { parent: NONE, who: NONE, at: NONE, depth: 0 }];
    let mut prio0 = initial_priorities(inst, &dist);
    let order0 = update_priorities(&mut prio0, &inst.starts, &inst.goals);
    let mut nodes = vec![HNode { q: inst.starts.clone(), parent: NONE, order: order0, prio: prio0, tree: VecDeque::from([0]) }];
    let mut seen: FxHashMap<Vec<u32>, u32> = FxHashMap::default();
    seen.insert(inst.starts.clone(), 0);
    let mut open = vec![0u32];
    let mut nb = Vec::new();
    let mut rng = Rng(99);
    let mut iter = 0u64;
    while let Some(&top) = open.last() {
        iter += 1;
        if iter & 63 == 0 && Instant::now() > deadline {
            return None;
        }
        let t = top as usize;
        if nodes[t].q == inst.goals {
            let mut chain = Vec::new();
            let mut cur = top;
            while cur != NONE {
                chain.push(cur);
                cur = nodes[cur as usize].parent;
            }
            chain.reverse();
            return Some((0..n).map(|i| chain.iter().map(|&c| nodes[c as usize].q[i]).collect()).collect());
        }
        let Some(c) = nodes[t].tree.pop_front() else {
            open.pop();
            continue;
        };
        // Lazily grow the constraint tree one agent deeper.
        let depth = cons[c as usize].depth as usize;
        if depth < n {
            let i = nodes[t].order[depth];
            neighbours(&inst.g, nodes[t].q[i], &mut nb);
            for k in (1..nb.len()).rev() {
                nb.swap(k, rng.below(k as u64 + 1) as usize);
            }
            for &v in &nb {
                cons.push(Constraint { parent: c, who: i as u32, at: v, depth: depth as u32 + 1 });
                nodes[t].tree.push_back(cons.len() as u32 - 1);
            }
        }
        // Successor via PIBT under the constraint chain.
        let mut to = vec![NONE; n];
        let mut k = c;
        while k != NONE && cons[k as usize].who != NONE {
            to[cons[k as usize].who as usize] = cons[k as usize].at;
            k = cons[k as usize].parent;
        }
        let (q, order) = (nodes[t].q.clone(), nodes[t].order.clone());
        if !pibt.step(&q, &mut to, &order) {
            continue;
        }
        if let Some(&existing) = seen.get(&to) {
            open.push(existing);
            continue;
        }
        let mut prio = nodes[t].prio.clone();
        let order = update_priorities(&mut prio, &to, &inst.goals);
        nodes.push(HNode { q: to.clone(), parent: top, order, prio, tree: VecDeque::from([0]) });
        let id = nodes.len() as u32 - 1;
        seen.insert(to, id);
        open.push(id);
    }
    None
}

/// CBS: optimal sum-of-costs.
pub fn solve_cbs(inst: &Instance, deadline: Instant) -> Option<Paths> {
    #[derive(Clone, Copy)]
    enum C {
        Vertex(u32, u32),
        Move(u32, u32, u32),
    }
    struct CtNode {
        cons: Vec<(usize, C)>,
        paths: Paths,
        cost: usize,
    }
    let n = inst.starts.len();
    let horizon0 = 4 * (inst.g.width() + inst.g.height());
    let mut searcher = Searcher::new();
    let low = |agent: usize, cons: &[(usize, C)], searcher: &mut Searcher<StState>| -> Option<Vec<u32>> {
        let mut rt = ReservationTable::new();
        let mut tmax = 0;
        for &(a, c) in cons {
            if a == agent {
                match c {
                    C::Vertex(v, t) => {
                        rt.reserve_vertex(v, t);
                        tmax = tmax.max(t);
                    }
                    C::Move(u, v, t) => {
                        rt.forbid_move(u, v, t);
                        tmax = tmax.max(t);
                    }
                }
            }
        }
        let p = SpaceTimeProblem::new(&inst.g, &rt, inst.starts[agent], inst.goals[agent], horizon0 + tmax);
        let left = deadline.saturating_duration_since(Instant::now());
        let sol = searcher.solve(&p, StState { cell: inst.starts[agent], t: 0 }, &Config::default().with_time_limit(left));
        sol.found().then(|| sol.path.iter().map(|s| s.cell).collect())
    };
    let soc = |paths: &Paths| paths.iter().map(|p| p.len() - 1).sum::<usize>();
    // Tie-break equal-cost CT nodes by remaining conflicts: on open maps,
    // equal-cost symmetric paths otherwise blow the tree up exponentially
    // while the cost never rises.
    let nconf = |paths: &Paths| find_conflicts(&inst.g, paths, 0).len();
    let mut root_paths = Vec::with_capacity(n);
    for a in 0..n {
        root_paths.push(low(a, &[], &mut searcher)?);
    }
    let mut nodes = vec![CtNode { cost: soc(&root_paths), cons: Vec::new(), paths: root_paths }];
    let mut open = BinaryHeap::new();
    open.push(Reverse((nodes[0].cost, nconf(&nodes[0].paths), 0usize)));
    let mut expanded = 0usize;
    while let Some(Reverse((_, _, id))) = open.pop() {
        expanded += 1;
        if Instant::now() > deadline {
            if std::env::var("CBS_DEBUG").is_ok() {
                eprintln!("CBS timeout after {expanded} CT nodes, open {}, best cost {}", open.len(), nodes[id].cost);
            }
            return None;
        }
        // First conflict in time.
        let paths = &nodes[id].paths;
        let at = |p: &Vec<u32>, t: usize| p[t.min(p.len() - 1)];
        let tmax = paths.iter().map(Vec::len).max().unwrap_or(0);
        let mut conflict = None;
        'scan: for t in 0..tmax {
            let mut where_at: FxHashMap<u32, usize> = FxHashMap::default();
            for (a, p) in paths.iter().enumerate() {
                if let Some(&b) = where_at.get(&at(p, t)) {
                    conflict = Some([(b, C::Vertex(at(p, t), t as u32)), (a, C::Vertex(at(p, t), t as u32))]);
                    break 'scan;
                }
                where_at.insert(at(p, t), a);
            }
            if t + 1 < tmax {
                let mut moves: FxHashMap<(u32, u32), usize> = FxHashMap::default();
                for (a, p) in paths.iter().enumerate() {
                    let (u, v) = (at(p, t), at(p, t + 1));
                    if u != v {
                        if let Some(&b) = moves.get(&(v, u)) {
                            conflict = Some([(b, C::Move(v, u, t as u32)), (a, C::Move(u, v, t as u32))]);
                            break 'scan;
                        }
                        moves.insert((u, v), a);
                    }
                }
            }
        }
        let Some(branches) = conflict else {
            return Some(nodes[id].paths.clone());
        };
        for (agent, c) in branches {
            let mut cons = nodes[id].cons.clone();
            cons.push((agent, c));
            if let Some(path) = low(agent, &cons, &mut searcher) {
                if std::env::var("CBS_DEBUG").is_ok() {
                    let at = |t: u32| path[(t as usize).min(path.len() - 1)];
                    for &(a, c) in cons.iter().filter(|(a, _)| *a == agent) {
                        let bad = match c {
                            C::Vertex(v, t) => at(t) == v,
                            C::Move(u, v, t) => at(t) == u && at(t + 1) == v,
                        };
                        assert!(!bad, "low level violated a constraint of agent {a}");
                    }
                    assert!(path != nodes[id].paths[agent], "replanned path unchanged");
                }
                let mut paths = nodes[id].paths.clone();
                paths[agent] = path;
                let cost = soc(&paths);
                let k = nconf(&paths);
                nodes.push(CtNode { cons, paths, cost });
                open.push(Reverse((cost, k, nodes.len() - 1)));
            }
        }
    }
    None
}

/// Arrival time: ticks until the agent reaches its goal for good.
fn arrival(p: &[u32], goal: u32) -> usize {
    p.iter().rposition(|&c| c != goal).map_or(0, |i| i + 1)
}

/// **LaCAM + LNS (ours)**: LaCAM for a fast complete first solution, then
/// Large Neighbourhood Search (Li et al. 2021) with lazystar's space-time A*
/// as the repair operator, until `deadline`.
///
/// Each iteration removes a neighbourhood of `k` agents (alternating: the
/// most-delayed agent plus agents crossing its path, or a random group),
/// replans them one by one in random order against everyone else's
/// reservations, and keeps the result only if the sum of costs drops.
/// Otherwise the old paths are restored exactly. Every intermediate state
/// is a valid solution.
pub fn solve_lacam_lns(inst: &Instance, deadline: Instant) -> Option<Paths> {
    lacam_lns(inst, deadline, false)
}

/// As [`solve_lacam_lns`], with SIPP as the repair planner.
pub fn solve_lacam_lns_sipp(inst: &Instance, deadline: Instant) -> Option<Paths> {
    lacam_lns(inst, deadline, true)
}

fn lacam_lns(inst: &Instance, deadline: Instant, use_sipp: bool) -> Option<Paths> {
    let n = inst.starts.len();
    let mut paths = solve_lacam(inst, deadline)?;
    // Trim each path at its final arrival (the agent then parks).
    for (i, p) in paths.iter_mut().enumerate() {
        p.truncate(arrival(p, inst.goals[i]) + 1);
    }
    let dist: Vec<Vec<Cost>> = distance_tables(inst);
    let lb: Vec<usize> = (0..n).map(|i| (dist[i][inst.starts[i] as usize] / 10) as usize).collect();
    let mut rt = DynamicReservations::new();
    for p in &paths {
        rt.add_path(&inst.g, p, 0, true);
    }
    let horizon = 4 * (inst.g.width() + inst.g.height());
    let mut searcher = Searcher::new();
    let mut sipp_searcher = Searcher::new();
    let mut rng = Rng(4242);
    let k = n.clamp(1, 8);
    let mut iter = 0u64;
    let mut stats = (0u64, 0u64, 0u64); // (iterations, accepted, failed repairs)
    let (mut t_select, mut t_repair, mut exp) = (0f64, 0f64, 0u64);
    while Instant::now() < deadline && n > 1 {
        iter += 1;
        stats.0 += 1;
        // --- neighbourhood ---
        let t_sel = Instant::now();
        let mut nbh: Vec<usize> = Vec::with_capacity(k);
        if iter.is_multiple_of(2) {
            // Most-delayed agent (sampled) plus agents that touch its path.
            let mut worst = rng.below(n as u64) as usize;
            for _ in 0..32 {
                let a = rng.below(n as u64) as usize;
                if paths[a].len() - 1 - lb[a] > paths[worst].len() - 1 - lb[worst] {
                    worst = a;
                }
            }
            nbh.push(worst);
            let cells: lazystar::FxHashSet<u32> = paths[worst].iter().copied().collect();
            let off = rng.below(n as u64) as usize;
            for j in (0..n).map(|x| (x + off) % n) {
                if nbh.len() == k {
                    break;
                }
                if j != worst && paths[j].iter().any(|c| cells.contains(c)) {
                    nbh.push(j);
                }
            }
        }
        while nbh.len() < k {
            let a = rng.below(n as u64) as usize;
            if !nbh.contains(&a) {
                nbh.push(a);
            }
        }
        for i in (1..nbh.len()).rev() {
            nbh.swap(i, rng.below(i as u64 + 1) as usize);
        }
        t_select += t_sel.elapsed().as_secs_f64();
        // --- repair ---
        let t_rep = Instant::now();
        let old: Vec<Vec<u32>> = nbh.iter().map(|&a| paths[a].clone()).collect();
        let old_cost: usize = old.iter().map(|p| p.len() - 1).sum();
        for p in &old {
            rt.remove_path(&inst.g, p, 0, true);
        }
        let mut new: Vec<Vec<u32>> = Vec::with_capacity(k);
        let mut ok = true;
        for &a in &nbh {
            let cfg = Config::default().with_max_expansions(200_000);
            let found: Option<Vec<u32>> = if use_sipp {
                let prob = SippProblem::new(&inst.g, &rt, inst.goals[a], horizon, dist[a].clone());
                prob.start(inst.starts[a]).and_then(|s0| {
                    let sol = sipp_searcher.solve(&prob, s0, &cfg);
                    exp += sol.stats.expansions;
                    sol.found().then(|| prob.cells_per_tick(&sol.path))
                })
            } else {
                let prob = SpaceTimeProblem::with_distance_field(&inst.g, &rt, inst.goals[a], horizon, dist[a].clone());
                let sol = searcher.solve(&prob, StState { cell: inst.starts[a], t: 0 }, &cfg);
                exp += sol.stats.expansions;
                sol.found().then(|| sol.path.iter().map(|s| s.cell).collect())
            };
            if found.is_none() && use_sipp && std::env::var("SIPP_CHECK").is_ok() {
                let prob = SpaceTimeProblem::with_distance_field(&inst.g, &rt, inst.goals[a], horizon, dist[a].clone());
                let sol = searcher.solve(&prob, StState { cell: inst.starts[a], t: 0 }, &Config::default().with_max_expansions(2_000_000));
                let sp = SippProblem::new(&inst.g, &rt, inst.goals[a], horizon, dist[a].clone());
                let why = match sp.start(inst.starts[a]) {
                    None => "no start interval".to_string(),
                    Some(s0) => {
                        let ss = sipp_searcher.solve(&sp, s0, &Config::default().with_max_expansions(2_000_000));
                        format!("sipp {:?} after {} exp", ss.status, ss.stats.expansions)
                    }
                };
                eprintln!("SIPP failed ({why}); tick search: {:?} after {} exp, cost {}", sol.status, sol.stats.expansions, sol.cost);
            }
            let Some(p) = found else {
                ok = false;
                stats.2 += 1;
                break;
            };
            rt.add_path(&inst.g, &p, 0, true);
            new.push(p);
        }
        let new_cost: usize = new.iter().map(|p| p.len() - 1).sum();
        t_repair += t_rep.elapsed().as_secs_f64();
        if ok && new_cost < old_cost {
            stats.1 += 1;
            for (j, &a) in nbh.iter().enumerate() {
                paths[a] = std::mem::take(&mut new[j]);
            }
        } else {
            for p in &new {
                rt.remove_path(&inst.g, p, 0, true);
            }
            for p in &old {
                rt.add_path(&inst.g, p, 0, true);
            }
        }
    }
    if std::env::var("LNS_DEBUG").is_ok() {
        eprintln!("LNS{} n={n}: {} iterations, {} accepted, {} failed | select {:.0} ms, repair {:.0} ms, {:.0} expansions per agent repair", if use_sipp { "-SIPP" } else { "" }, stats.0, stats.1, stats.2, t_select * 1e3, t_repair * 1e3, exp as f64 / (stats.0 * k as u64).max(1) as f64);
    }
    Some(paths)
}

/// Silence an unused-import lint for `INFINITE` (kept for readers: the
/// distance tables use it for unreachable cells).
pub const UNREACHABLE: Cost = INFINITE;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn every_solver_produces_verified_solutions() {
        for map_name in ["empty-32-32", "random-32-32-20", "warehouse-64-40"] {
            for seed in 0..3 {
                let inst = instance(map_name, 12, seed);
                let lb = soc_lower_bound(&inst);
                let dl = || Instant::now() + Duration::from_secs(10);
                let mut socs = Vec::new();
                for (name, sol) in [
                    ("pp", solve_pp(&inst, false, dl())),
                    ("pp+starts", solve_pp(&inst, true, dl())),
                    ("pibt", solve_pibt(&inst, dl())),
                    ("lacam", solve_lacam(&inst, dl())),
                    ("cbs", solve_cbs(&inst, dl())),
                    ("lacam+lns", solve_lacam_lns(&inst, Instant::now() + Duration::from_millis(300))),
                ] {
                    if let Some(p) = sol {
                        let (soc, _) = verify(&inst, &p).unwrap_or_else(|e| panic!("{name} on {map_name}/{seed}: {e}"));
                        assert!(soc >= lb, "{name}: soc {soc} below lower bound {lb}");
                        socs.push((name, soc));
                    } else {
                        // Plain CBS (no symmetry reasoning) can time out on open
                        // maps; LaCAM is complete and must solve these.
                        assert!(name != "lacam", "lacam must solve 12 agents");
                    }
                }
                // Whenever CBS solves, it is optimal: nobody beats it.
                if let Some(&(_, cbs)) = socs.iter().find(|(n, _)| *n == "cbs") {
                    assert!(socs.iter().all(|&(_, s)| s >= cbs), "{map_name}/{seed}: {socs:?}");
                }
            }
        }
    }
}

#[cfg(test)]
mod lns {
    use super::*;
    use std::time::Duration;

    #[test]
    fn lns_is_valid_and_never_worse_than_lacam() {
        for (map_name, n) in [("random-32-32-20", 100), ("warehouse-64-40", 300), ("empty-32-32", 200)] {
            for seed in 0..2 {
                let inst = instance(map_name, n, seed);
                let far = Instant::now() + Duration::from_secs(10);
                let base = solve_lacam(&inst, far).expect("lacam");
                let (base_soc, _) = verify(&inst, &base).unwrap();
                for f in [solve_lacam_lns, solve_lacam_lns_sipp] {
                    let lns = f(&inst, Instant::now() + Duration::from_millis(500)).expect("lns");
                    let (soc, _) = verify(&inst, &lns).unwrap_or_else(|e| panic!("{map_name}/{seed}: {e}"));
                    assert!(soc <= base_soc, "{map_name}/{seed}: LNS {soc} worse than LaCAM {base_soc}");
                    assert!(soc >= soc_lower_bound(&inst));
                }
            }
        }
    }
}

#[cfg(test)]
mod sipp_regression {
    use super::*;
    use std::time::Duration;

    /// SIPP must find a path, at the same cost, whenever the tick search does:
    /// one robot replanned against the rest of a congested LaCAM solution
    /// (the LNS repair situation where the inconsistent-heuristic bug showed).
    #[test]
    fn sipp_complete_where_tick_search_succeeds() {
        let inst = instance("warehouse-64-40", 800, 0);
        let mut paths = solve_lacam(&inst, Instant::now() + Duration::from_secs(10)).expect("lacam");
        for (i, p) in paths.iter_mut().enumerate() {
            p.truncate(arrival(p, inst.goals[i]) + 1);
        }
        let mut rt = DynamicReservations::new();
        for p in &paths {
            rt.add_path(&inst.g, p, 0, true);
        }
        let horizon = 4 * (inst.g.width() + inst.g.height());
        let (mut tick_s, mut sipp_s) = (Searcher::new(), Searcher::new());
        let mut both = 0;
        for a in (0..800).step_by(7) {
            rt.remove_path(&inst.g, &paths[a], 0, true);
            let dist = distance_field(&inst.g, inst.goals[a]);
            let cfg = Config::default().with_max_expansions(3_000_000);
            let tick = SpaceTimeProblem::with_distance_field(&inst.g, &rt, inst.goals[a], horizon, dist.clone());
            let t = tick_s.solve(&tick, StState { cell: inst.starts[a], t: 0 }, &cfg);
            let sp = SippProblem::new(&inst.g, &rt, inst.goals[a], horizon, dist);
            let s0 = sp.start(inst.starts[a]).expect("start is free at t = 0");
            let s = sipp_s.solve(&sp, s0, &cfg);
            if t.found() {
                assert!(s.found(), "agent {a}: SIPP {:?} but the tick search found cost {}", s.status, t.cost);
                assert_eq!(s.cost, t.cost, "agent {a}: SIPP must be as optimal");
                both += 1;
            }
            rt.add_path(&inst.g, &paths[a], 0, true);
        }
        assert!(both > 50, "exercise many repairs ({both})");
    }
}

#[cfg(test)]
mod regression {
    use super::*;
    use std::time::Duration;

    #[test]
    fn lacam_constrained_moves_never_collide() {
        // The spike benchmark's verifier caught vertex conflicts here: a
        // constrained move into an occupied cell whose occupant then stayed.
        for (n, seed) in [(150, 0), (150, 1), (150, 2), (200, 0), (200, 1), (200, 2)] {
            let inst = instance("random-32-32-20", n, seed);
            if let Some(p) = solve_lacam(&inst, Instant::now() + Duration::from_secs(5)) {
                verify(&inst, &p).unwrap_or_else(|e| panic!("n={n} seed={seed}: {e}"));
            }
        }
    }
}

#[cfg(test)]
mod lns_debug {
    use super::*;
    use std::time::Duration;
    #[test]
    #[ignore]
    fn lns_rates() {
        for (m, n) in [("warehouse-64-40", 100), ("warehouse-64-40", 200), ("warehouse-64-40", 400), ("warehouse-64-40", 800)] {
            let inst = instance(m, n, 0);
            let t = Instant::now();
            for sipp in [false, true] {
                let f = if sipp { solve_lacam_lns_sipp } else { solve_lacam_lns };
                let p = f(&inst, Instant::now() + Duration::from_secs(1)).unwrap();
                let (soc, _) = verify(&inst, &p).expect("valid");
                eprintln!("   ...{m} n={n} sipp={sipp}: SoC/LB {:.3}", soc as f64 / soc_lower_bound(&inst) as f64);
            }
            let _ = t;
        }
    }
}

#[cfg(test)]
mod debug {
    use super::*;
    use std::time::Duration;
    #[test]
    #[ignore]
    fn cbs_debug() {
        for map_name in ["empty-32-32", "random-32-32-20", "warehouse-64-40"] {
            for seed in 0..3 {
                let inst = instance(map_name, 12, seed);
                let t = Instant::now();
                let r = solve_cbs(&inst, Instant::now() + Duration::from_secs(3));
                println!("{map_name}/{seed}: {} in {:?} (lb {})", r.as_ref().map_or("FAIL".into(), |p| format!("{:?}", verify(&inst, p).map(|x| x.0))), t.elapsed(), soc_lower_bound(&inst));
            }
        }
    }
}
