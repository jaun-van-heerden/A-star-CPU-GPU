//! The A* / weighted-A* searcher with eager or lazy validity evaluation.
//! See `docs/DESIGN.md` §3.

use crate::nodemap::NodeMap;
use crate::problem::{Cost, Problem, INFINITE};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt::Debug;
use std::hash::Hash;
use std::time::Duration;

/// Monotonic clock. `wasm32-unknown-unknown` has none (`std::time::Instant`
/// panics there), so on that target time reads as zero: `Stats::elapsed` is
/// 0 and `time_limit` never trips. The host measures time instead [NFR-6].
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct Instant;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
impl Instant {
    fn now() -> Self {
        Instant
    }
    fn elapsed(&self) -> Duration {
        Duration::ZERO
    }
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
impl std::ops::Add<Duration> for Instant {
    type Output = Option<Instant>;
    /// No clock, so no deadline can ever be reached.
    fn add(self, _: Duration) -> Option<Instant> {
        None
    }
}

const NONE: u32 = u32::MAX;
const UNKNOWN: u8 = 0;
const VALID: u8 = 1;
const INVALID: u8 = 2;

/// When validity checks run [FR-6].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Evaluation {
    /// Check vertex + edge when a successor is generated. Best for cheap
    /// checks (grids, reservation tables): keeps the open list small.
    #[default]
    Eager,
    /// Check vertex + edge only when a node is popped for expansion. Best for
    /// expensive checks (arm geometry): nodes that are never expanded are
    /// never checked.
    Lazy,
}

/// Heuristic inflation `w = num/den ≥ 1` (weighted A*). The returned cost is
/// at most `w ×` optimal [FR-4]. Exact rational arithmetic (ADR-002).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight {
    num: u32,
    den: u32,
}

impl Weight {
    /// `w = 1`: optimal A*.
    pub const OPTIMAL: Weight = Weight { num: 1, den: 1 };

    /// `w = num / den`. Panics unless `num ≥ den > 0` and both `≤ 65535`.
    pub fn new(num: u32, den: u32) -> Self {
        assert!(den > 0 && num >= den, "weight must be >= 1");
        assert!(num <= u16::MAX as u32 && den <= u16::MAX as u32, "weight terms must fit in u16");
        Weight { num, den }
    }

    /// Nearest weight with denominator 1000.
    pub fn from_f64(w: f64) -> Self {
        assert!(w.is_finite() && w >= 1.0, "weight must be a finite value >= 1");
        Weight::new(((w * 1000.0).round() as u32).max(1000), 1000)
    }

    /// The weight as a float.
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl Default for Weight {
    fn default() -> Self {
        Weight::OPTIMAL
    }
}

/// Per-query search configuration.
#[derive(Clone, Debug, Default)]
pub struct Config {
    /// Eager or lazy validity checking.
    pub evaluation: Evaluation,
    /// Heuristic weight (`Weight::OPTIMAL` for optimal search).
    pub weight: Weight,
    /// Stop with [`Status::ExpansionLimit`] after this many expansions.
    pub max_expansions: Option<u64>,
    /// Stop with [`Status::TimeLimit`] after this long (ignored on
    /// `wasm32-unknown-unknown`, which has no clock). The clock is read
    /// every 256 expansions, so a query that finishes within its first 256
    /// expansions may succeed even with a zero limit (bounded overshoot).
    pub time_limit: Option<Duration>,
}

impl Config {
    /// Default configuration with lazy evaluation.
    pub fn lazy() -> Self {
        Config { evaluation: Evaluation::Lazy, ..Config::default() }
    }
    /// Builder: set the heuristic weight.
    pub fn with_weight(mut self, weight: Weight) -> Self {
        self.weight = weight;
        self
    }
    /// Builder: set the expansion limit.
    pub fn with_max_expansions(mut self, n: u64) -> Self {
        self.max_expansions = Some(n);
        self
    }
    /// Builder: set the time limit.
    pub fn with_time_limit(mut self, d: Duration) -> Self {
        self.time_limit = Some(d);
        self
    }
}

/// How a query ended [FR-7].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// A path was found (optimal, or within the weight bound).
    Found,
    /// The reachable valid space was exhausted without reaching a goal.
    NoPath,
    /// The start state failed its vertex check.
    InvalidStart,
    /// `max_expansions` was reached.
    ExpansionLimit,
    /// `time_limit` was reached.
    TimeLimit,
}

/// Search instrumentation [FR-9].
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Nodes closed (popped and accepted).
    pub expansions: u64,
    /// Successors produced by `Problem::successors`.
    pub generated: u64,
    /// Entries pushed onto the open list.
    pub pushes: u64,
    /// Entries popped and discarded (closed or superseded).
    pub stale_pops: u64,
    /// Every open-list pop: expansions + stale pops + lazy candidates whose
    /// edge check failed.
    pub pops: u64,
    /// Calls to `Problem::vertex_valid`.
    pub vertex_checks: u64,
    /// Calls to `Problem::edge_valid`.
    pub edge_checks: u64,
    /// Largest open-list size.
    pub peak_open: usize,
    /// Wall-clock time of the query.
    pub elapsed: Duration,
}

/// Result of a query.
#[derive(Clone, Debug)]
pub struct Solution<S> {
    /// How the search ended.
    pub status: Status,
    /// Start-to-goal states (empty unless `status == Found`).
    pub path: Vec<S>,
    /// Path cost (0 unless `status == Found`).
    pub cost: Cost,
    /// Instrumentation.
    pub stats: Stats,
}

impl<S> Solution<S> {
    /// `status == Found`.
    pub fn found(&self) -> bool {
        self.status == Status::Found
    }
}

struct Node<S> {
    state: S,
    /// Eager: best known g. Lazy: best candidate g until closed, then exact.
    g: Cost,
    /// Heuristic, computed once at interning.
    h: Cost,
    parent: u32,
    closed: bool,
    vertex: u8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Entry {
    f: u64,
    g: Cost,
    node: u32,
    parent: u32,
}

impl Ord for Entry {
    /// `BinaryHeap` pops the greatest element. Greatest = lowest f, then
    /// highest g, then lowest ids: a total, deterministic order [FR-8].
    #[inline]
    fn cmp(&self, o: &Self) -> Ordering {
        o.f.cmp(&self.f)
            .then(self.g.cmp(&o.g))
            .then(o.node.cmp(&self.node))
            .then(o.parent.cmp(&self.parent))
    }
}

impl PartialOrd for Entry {
    #[inline]
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Reusable search context. Keeps its node arena, index and open list
/// allocated between queries [FR-10, NFR-2].
pub struct Searcher<S> {
    nodes: Vec<Node<S>>,
    map: NodeMap<S>,
    open: BinaryHeap<Entry>,
    succ: Vec<(S, Cost)>,
}

impl<S: Copy + Eq + Hash + Debug> Default for Searcher<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// One-shot convenience wrapper around [`Searcher::solve`].
pub fn solve<P: Problem + ?Sized>(problem: &P, start: P::State, cfg: &Config) -> Solution<P::State> {
    Searcher::new().solve(problem, start, cfg)
}

impl<S: Copy + Eq + Hash + Debug> Searcher<S> {
    /// Empty searcher.
    pub fn new() -> Self {
        Searcher { nodes: Vec::new(), map: NodeMap::new(), open: BinaryHeap::new(), succ: Vec::new() }
    }

    /// Run one query from `start`.
    pub fn solve<P: Problem<State = S> + ?Sized>(&mut self, problem: &P, start: S, cfg: &Config) -> Solution<S> {
        let t0 = Instant::now();
        self.nodes.clear();
        self.open.clear();
        self.map.reset(problem.dense_capacity());

        let mut succ = std::mem::take(&mut self.succ);
        let mut stats = Stats::default();
        let (status, goal) = self.run(problem, start, cfg, t0, &mut succ, &mut stats);
        self.succ = succ;

        let mut path = Vec::new();
        let mut cost = 0;
        if let Some(goal) = goal {
            cost = self.nodes[goal as usize].g;
            let mut cur = goal;
            while cur != NONE {
                let n = &self.nodes[cur as usize];
                path.push(n.state);
                cur = n.parent;
            }
            path.reverse();
        }
        stats.elapsed = t0.elapsed();
        Solution { status, path, cost, stats }
    }

    #[inline]
    fn intern<P: Problem<State = S> + ?Sized>(&mut self, p: &P, s: S) -> u32 {
        let next = self.nodes.len() as u32;
        let (id, inserted) = self.map.get_or_insert(&s, || p.dense_index(&s), next);
        if inserted {
            let h = p.heuristic(&s);
            self.nodes.push(Node { state: s, g: INFINITE, h, parent: NONE, closed: false, vertex: UNKNOWN });
        }
        id
    }

    /// Cached vertex check: `Problem::vertex_valid` runs at most once per node.
    #[inline]
    fn vertex_ok<P: Problem<State = S> + ?Sized>(&mut self, p: &P, id: u32, stats: &mut Stats) -> bool {
        let n = &mut self.nodes[id as usize];
        match n.vertex {
            VALID => true,
            INVALID => false,
            _ => {
                stats.vertex_checks += 1;
                let ok = p.vertex_valid(&n.state);
                n.vertex = if ok { VALID } else { INVALID };
                ok
            }
        }
    }

    #[inline]
    fn push(&mut self, e: Entry, stats: &mut Stats) {
        self.open.push(e);
        stats.pushes += 1;
        stats.peak_open = stats.peak_open.max(self.open.len());
    }

    fn run<P: Problem<State = S> + ?Sized>(
        &mut self,
        problem: &P,
        start: S,
        cfg: &Config,
        t0: Instant,
        succ: &mut Vec<(S, Cost)>,
        stats: &mut Stats,
    ) -> (Status, Option<u32>) {
        let lazy = cfg.evaluation == Evaluation::Lazy;
        let (wn, wd) = (cfg.weight.num as u64, cfg.weight.den as u64);
        let max_exp = cfg.max_expansions.unwrap_or(u64::MAX);
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        let deadline = cfg.time_limit.map(|d| t0 + d);
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let deadline: Option<Instant> = cfg.time_limit.and_then(|d| t0 + d);

        let start_id = self.intern(problem, start);
        // An invalid start is an input error, not "no path": always check it.
        if !self.vertex_ok(problem, start_id, stats) {
            return (Status::InvalidStart, None);
        }
        let h0 = self.nodes[start_id as usize].h;
        if h0 == INFINITE {
            return (Status::NoPath, None);
        }
        self.nodes[start_id as usize].g = 0;
        self.push(Entry { f: h0 as u64 * wn, g: 0, node: start_id, parent: NONE }, stats);

        while let Some(e) = self.open.pop() {
            stats.pops += 1;
            let id = e.node as usize;
            {
                let n = &self.nodes[id];
                if n.closed || (!lazy && e.g != n.g) {
                    stats.stale_pops += 1;
                    continue;
                }
            }
            if lazy {
                if !self.vertex_ok(problem, e.node, stats) {
                    stats.stale_pops += 1;
                    continue;
                }
                if e.parent != NONE {
                    stats.edge_checks += 1;
                    let from = self.nodes[e.parent as usize].state;
                    if !problem.edge_valid(&from, &self.nodes[id].state) {
                        continue; // another candidate parent may still be valid
                    }
                }
            }

            let node = &mut self.nodes[id];
            node.closed = true;
            node.g = e.g;
            node.parent = e.parent;
            let state = node.state;
            stats.expansions += 1;

            if problem.is_goal(&state) {
                return (Status::Found, Some(e.node));
            }
            if stats.expansions >= max_exp {
                return (Status::ExpansionLimit, None);
            }
            if let Some(dl) = deadline {
                if stats.expansions & 255 == 0 && Instant::now() >= dl {
                    return (Status::TimeLimit, None);
                }
            }

            succ.clear();
            problem.successors_from(&state, e.g, succ);
            stats.generated += succ.len() as u64;
            for &(s2, c) in succ.iter() {
                let g2 = e.g.saturating_add(c);
                let id2 = self.intern(problem, s2);
                let n2 = &self.nodes[id2 as usize];
                if n2.closed || n2.h == INFINITE || n2.vertex == INVALID {
                    continue;
                }
                if lazy {
                    // Keep every candidate: the cheapest may fail its edge check.
                    if g2 < n2.g {
                        self.nodes[id2 as usize].g = g2;
                    }
                } else {
                    if g2 >= n2.g {
                        continue;
                    }
                    if !self.vertex_ok(problem, id2, stats) {
                        continue;
                    }
                    stats.edge_checks += 1;
                    if !problem.edge_valid(&state, &s2) {
                        continue;
                    }
                    let n2 = &mut self.nodes[id2 as usize];
                    n2.g = g2;
                    n2.parent = e.node;
                }
                let h = self.nodes[id2 as usize].h;
                self.push(Entry { f: g2 as u64 * wd + h as u64 * wn, g: g2, node: id2, parent: e.node }, stats);
            }
        }
        (Status::NoPath, None)
    }
}

// ---------------------------------------------------------------------------
// Verification tests [NFR-5]
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::FxHashMap;
    use std::cell::RefCell;
    use std::collections::BinaryHeap;
    use std::cmp::Reverse;

    /// Deterministic LCG so tests need no dependencies.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    type P2 = (i16, i16);

    /// 8-connected grid with blocked cells and pseudo-randomly invalid edges.
    /// Counts every validity call so FR-6 can be asserted.
    struct TestGrid {
        w: i16,
        h: i16,
        blocked: Vec<bool>,
        bad_edge_salt: u64,
        bad_edge_pct: u64,
        goal: P2,
        dense: bool,
        vcalls: RefCell<FxHashMap<P2, u32>>,
        ecalls: RefCell<FxHashMap<(P2, P2), u32>>,
    }

    impl TestGrid {
        fn random(rng: &mut Rng, w: i16, h: i16, density: u64, bad_edge_pct: u64) -> Self {
            let blocked = (0..w as usize * h as usize).map(|_| rng.below(100) < density).collect();
            TestGrid {
                w,
                h,
                blocked,
                bad_edge_salt: rng.next(),
                bad_edge_pct,
                goal: (w - 1, h - 1),
                dense: false,
                vcalls: RefCell::default(),
                ecalls: RefCell::default(),
            }
        }
        fn inside(&self, p: P2) -> bool {
            p.0 >= 0 && p.1 >= 0 && p.0 < self.w && p.1 < self.h
        }
        fn free(&self, p: P2) -> bool {
            self.inside(p) && !self.blocked[p.1 as usize * self.w as usize + p.0 as usize]
        }
        fn edge_ok(&self, a: P2, b: P2) -> bool {
            // Symmetric pseudo-random edge validity.
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let mut x = self.bad_edge_salt
                ^ ((lo.0 as u64) << 48 | (lo.1 as u64 & 0xffff) << 32 | (hi.0 as u64 & 0xffff) << 16 | hi.1 as u64 & 0xffff);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            x % 100 >= self.bad_edge_pct
        }
        fn raw_successors(&self, s: P2, out: &mut Vec<(P2, Cost)>) {
            for dx in -1i16..=1 {
                for dy in -1i16..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let n = (s.0 + dx, s.1 + dy);
                    if self.inside(n) {
                        out.push((n, if dx != 0 && dy != 0 { 14 } else { 10 }));
                    }
                }
            }
        }
        /// Ground truth: plain Dijkstra over valid vertices and edges.
        fn dijkstra(&self, start: P2) -> Option<Cost> {
            if !self.free(start) {
                return None;
            }
            let mut dist: FxHashMap<P2, Cost> = FxHashMap::default();
            let mut pq = BinaryHeap::new();
            dist.insert(start, 0);
            pq.push(Reverse((0, start)));
            let mut buf = Vec::new();
            while let Some(Reverse((d, s))) = pq.pop() {
                if dist.get(&s).is_some_and(|&b| d > b) {
                    continue;
                }
                if s == self.goal {
                    return Some(d);
                }
                buf.clear();
                self.raw_successors(s, &mut buf);
                for &(n, c) in &buf {
                    if self.free(n) && self.edge_ok(s, n) {
                        let nd = d + c;
                        if dist.get(&n).is_none_or(|&b| nd < b) {
                            dist.insert(n, nd);
                            pq.push(Reverse((nd, n)));
                        }
                    }
                }
            }
            None
        }
        fn reset_counts(&self) {
            self.vcalls.borrow_mut().clear();
            self.ecalls.borrow_mut().clear();
        }
    }

    impl Problem for TestGrid {
        type State = P2;
        fn successors(&self, s: &P2, out: &mut Vec<(P2, Cost)>) {
            self.raw_successors(*s, out)
        }
        fn heuristic(&self, s: &P2) -> Cost {
            let dx = (self.goal.0 - s.0).unsigned_abs() as Cost;
            let dy = (self.goal.1 - s.1).unsigned_abs() as Cost;
            14 * dx.min(dy) + 10 * (dx.max(dy) - dx.min(dy))
        }
        fn is_goal(&self, s: &P2) -> bool {
            *s == self.goal
        }
        fn vertex_valid(&self, s: &P2) -> bool {
            *self.vcalls.borrow_mut().entry(*s).or_default() += 1;
            self.free(*s)
        }
        fn edge_valid(&self, a: &P2, b: &P2) -> bool {
            *self.ecalls.borrow_mut().entry((*a, *b)).or_default() += 1;
            self.edge_ok(*a, *b)
        }
        fn dense_capacity(&self) -> Option<usize> {
            self.dense.then(|| self.w as usize * self.h as usize)
        }
        fn dense_index(&self, s: &P2) -> usize {
            s.1 as usize * self.w as usize + s.0 as usize
        }
    }

    fn eager() -> Config {
        Config::default()
    }

    /// Path is connected via generated successors, valid, and its cost matches.
    fn check_path(g: &TestGrid, sol: &Solution<P2>) {
        assert_eq!(sol.path.first(), Some(&(0, 0)));
        assert_eq!(sol.path.last(), Some(&g.goal));
        let mut cost = 0;
        let mut buf = Vec::new();
        for w in sol.path.windows(2) {
            assert!(g.free(w[1]) && g.edge_ok(w[0], w[1]), "invalid step {:?}", w);
            buf.clear();
            g.raw_successors(w[0], &mut buf);
            cost += buf.iter().find(|(n, _)| *n == w[1]).expect("not a successor").1;
        }
        assert_eq!(cost, sol.cost);
    }

    #[test]
    fn optimal_matches_dijkstra() {
        // FR-2, FR-4, FR-5, NFR-5: eager and lazy are both optimal, including
        // with randomly invalid edges.
        let mut rng = Rng(7);
        let mut found = 0;
        for _ in 0..300 {
            let mut g = TestGrid::random(&mut rng, 24, 18, 25, 15);
            g.blocked[0] = false;
            let truth = g.dijkstra((0, 0));
            for cfg in [eager(), Config::lazy()] {
                let sol = solve(&g, (0, 0), &cfg);
                match truth {
                    Some(c) => {
                        assert_eq!(sol.status, Status::Found, "{:?}", cfg.evaluation);
                        assert_eq!(sol.cost, c, "{:?}", cfg.evaluation);
                        check_path(&g, &sol);
                        found += 1;
                    }
                    None => assert_eq!(sol.status, Status::NoPath),
                }
            }
        }
        assert!(found > 200, "test should exercise many solvable instances ({found})");
    }

    #[test]
    fn weighted_within_bound() {
        // FR-4: cost <= w * optimal for several weights; usually fewer expansions.
        let mut rng = Rng(11);
        let (mut exp_opt, mut exp_w) = (0, 0);
        for _ in 0..200 {
            let mut g = TestGrid::random(&mut rng, 40, 40, 30, 0);
            g.blocked[0] = false;
            let Some(opt) = g.dijkstra((0, 0)) else { continue };
            exp_opt += solve(&g, (0, 0), &eager()).stats.expansions;
            for (num, den) in [(5, 4), (3, 2), (2, 1), (5, 1)] {
                for base in [eager(), Config::lazy()] {
                    let is_eager = base.evaluation == Evaluation::Eager;
                    let sol = solve(&g, (0, 0), &base.with_weight(Weight::new(num, den)));
                    assert!(sol.found());
                    assert!(sol.cost as u64 * den as u64 <= opt as u64 * num as u64, "w={num}/{den}");
                    check_path(&g, &sol);
                    if (num, den) == (2, 1) && is_eager {
                        exp_w += sol.stats.expansions;
                    }
                }
            }
        }
        assert!(exp_w < exp_opt, "w=2 should expand less ({exp_w} vs {exp_opt})");
    }

    #[test]
    fn checks_at_most_once() {
        // FR-6: every vertex and edge check runs at most once per query.
        let mut rng = Rng(3);
        for _ in 0..100 {
            let mut g = TestGrid::random(&mut rng, 30, 30, 25, 20);
            g.blocked[0] = false;
            for cfg in [eager(), Config::lazy()] {
                g.reset_counts();
                let sol = solve(&g, (0, 0), &cfg);
                assert!(g.vcalls.borrow().values().all(|&c| c == 1), "{:?}", cfg.evaluation);
                assert!(g.ecalls.borrow().values().all(|&c| c == 1), "{:?}", cfg.evaluation);
                assert_eq!(sol.stats.vertex_checks, g.vcalls.borrow().len() as u64);
                assert_eq!(sol.stats.edge_checks, g.ecalls.borrow().len() as u64);
            }
        }
    }

    #[test]
    fn lazy_checks_fewer() {
        // The point of laziness: fewer validity checks in aggregate.
        let mut rng = Rng(5);
        let (mut e, mut l) = (0u64, 0u64);
        for _ in 0..100 {
            let mut g = TestGrid::random(&mut rng, 50, 50, 20, 5);
            g.blocked[0] = false;
            let se = solve(&g, (0, 0), &eager()).stats;
            let sl = solve(&g, (0, 0), &Config::lazy()).stats;
            e += se.vertex_checks + se.edge_checks;
            l += sl.vertex_checks + sl.edge_checks;
        }
        assert!(l < e, "lazy {l} vs eager {e}");
    }

    #[test]
    fn lazy_recovers_from_invalid_cheapest_edge() {
        // FR-6: if the cheapest edge into a node is invalid, lazy search must
        // fall back to the next-best parent and stay optimal.
        // 0 -1-> 1 -1-> 3 (edge 1->3 invalid); 0 -5-> 2 -1-> 3; goal 3.
        struct G;
        impl Problem for G {
            type State = u8;
            fn successors(&self, s: &u8, out: &mut Vec<(u8, Cost)>) {
                match s {
                    0 => out.extend([(1, 1), (2, 5)]),
                    1 => out.push((3, 1)),
                    2 => out.push((3, 1)),
                    _ => {}
                }
            }
            fn heuristic(&self, _: &u8) -> Cost {
                0
            }
            fn is_goal(&self, s: &u8) -> bool {
                *s == 3
            }
            fn edge_valid(&self, a: &u8, b: &u8) -> bool {
                !(*a == 1 && *b == 3)
            }
        }
        for cfg in [eager(), Config::lazy()] {
            let sol = solve(&G, 0, &cfg);
            assert_eq!(sol.path, vec![0, 2, 3]);
            assert_eq!(sol.cost, 6);
        }
    }

    #[test]
    fn pop_accounting() {
        // FR-9: pops = expansions + stale + failed lazy edges; eager has no
        // failed-edge pops, so the identity is exact there.
        let mut rng = Rng(23);
        for _ in 0..30 {
            let mut g = TestGrid::random(&mut rng, 30, 30, 25, 15);
            g.blocked[0] = false;
            let e = solve(&g, (0, 0), &eager()).stats;
            assert_eq!(e.pops, e.expansions + e.stale_pops);
            let l = solve(&g, (0, 0), &Config::lazy()).stats;
            assert!(l.pops >= l.expansions + l.stale_pops);
            assert!(l.pops <= l.pushes);
        }
    }

    #[test]
    fn deterministic() {
        // FR-8.
        let mut rng = Rng(9);
        let mut g = TestGrid::random(&mut rng, 60, 60, 20, 5);
        g.blocked[0] = false;
        for cfg in [eager(), Config::lazy()] {
            let a = solve(&g, (0, 0), &cfg);
            let b = solve(&g, (0, 0), &cfg);
            assert_eq!(a.path, b.path);
            assert_eq!(
                (a.stats.expansions, a.stats.pushes, a.stats.vertex_checks),
                (b.stats.expansions, b.stats.pushes, b.stats.vertex_checks)
            );
        }
    }

    #[test]
    fn limits_and_statuses() {
        // FR-7.
        let mut rng = Rng(1);
        let mut g = TestGrid::random(&mut rng, 100, 100, 0, 0);
        assert_eq!(solve(&g, (0, 0), &eager().with_max_expansions(5)).status, Status::ExpansionLimit);
        g.blocked[0] = true;
        assert_eq!(solve(&g, (0, 0), &eager()).status, Status::InvalidStart);
        g.blocked[0] = false;
        // Wall off the goal corner.
        for p in [(98, 99), (98, 98), (99, 98)] {
            g.blocked[p.1 as usize * 100 + p.0 as usize] = true;
        }
        for cfg in [eager(), Config::lazy()] {
            let sol = solve(&g, (0, 0), &cfg);
            assert_eq!(sol.status, Status::NoPath);
            assert!(sol.path.is_empty());
            // Exhausting ~10k cells takes far more than 256 expansions, so a
            // zero time limit must trip.
            let timed = solve(&g, (0, 0), &cfg.clone().with_time_limit(Duration::ZERO));
            assert_eq!(timed.status, Status::TimeLimit);
            assert_eq!(timed.stats.expansions, 256);
        }
    }

    #[test]
    fn infinite_heuristic_prunes() {
        // FR-4b: states with h = INFINITE are never expanded.
        struct G;
        impl Problem for G {
            type State = i32;
            fn successors(&self, s: &i32, out: &mut Vec<(i32, Cost)>) {
                out.extend([(s + 1, 1), (s - 1, 1)]);
            }
            fn heuristic(&self, s: &i32) -> Cost {
                if *s < 0 { INFINITE } else { (5 - s).unsigned_abs() }
            }
            fn is_goal(&self, s: &i32) -> bool {
                *s == 5
            }
        }
        let sol = solve(&G, 0, &eager());
        assert_eq!(sol.path, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(sol.stats.expansions, 6);
    }

    #[test]
    fn dense_matches_hashed() {
        // FR-11.
        let mut rng = Rng(13);
        for _ in 0..50 {
            let mut g = TestGrid::random(&mut rng, 32, 32, 25, 10);
            g.blocked[0] = false;
            for cfg in [eager(), Config::lazy()] {
                g.dense = false;
                let a = solve(&g, (0, 0), &cfg);
                g.dense = true;
                let b = solve(&g, (0, 0), &cfg);
                assert_eq!(a.path, b.path);
                assert_eq!(a.stats.expansions, b.stats.expansions);
            }
        }
    }

    #[test]
    fn searcher_reuse() {
        // FR-10: one searcher across many queries, switching index modes,
        // gives the same answers as fresh searchers.
        let mut rng = Rng(17);
        let mut s = Searcher::new();
        for i in 0..60 {
            let mut g = TestGrid::random(&mut rng, 28, 28, 25, 10);
            g.blocked[0] = false;
            g.dense = i % 3 == 0;
            let cfg = if i % 2 == 0 { eager() } else { Config::lazy() };
            let reused = s.solve(&g, (0, 0), &cfg);
            let fresh = solve(&g, (0, 0), &cfg);
            assert_eq!(reused.status, fresh.status);
            assert_eq!(reused.path, fresh.path);
        }
    }

    #[test]
    fn weight_construction() {
        assert_eq!(Weight::from_f64(1.5), Weight::new(1500, 1000));
        assert_eq!(Weight::from_f64(1.0).as_f64(), 1.0);
    }
}
