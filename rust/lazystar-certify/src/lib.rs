//! # lazystar-certify
//!
//! A dimension-generic certified-box index that answers validity checks for
//! whole regions of a state space at once. See `docs/DESIGN.md` §6.
//!
//! A domain implements [`BoxDomain<D>`]: it maps states to points in a
//! `D`-dimensional integer box and provides a *conservative* region oracle.
//! [`Certified`] wraps that domain as an ordinary [`Problem`]. The `lazystar`
//! core is unaware of any of this [FR-16].
//!
//! * The [`BoxTree`] splits one axis at a time (k-d style), so branching stays
//!   at 2 for any `D` and boxes can be anisotropic (ADR-010).
//! * The tree refines lazily, only where queries land, within a minimum
//!   volume and a node budget [FR-20].
//! * Answers are identical to the base problem's, so paths are too [FR-18].
//!
//! ```
//! use lazystar::{solve, Config, Cost, Problem};
//! use lazystar_certify::{BoxDomain, Certified, Region, TreeConfig};
//!
//! /// 1-D corridor 0..=99 with cells 40..=49 blocked.
//! struct Corridor;
//! impl Problem for Corridor {
//!     type State = i32;
//!     fn successors(&self, s: &i32, out: &mut Vec<(i32, Cost)>) {
//!         out.extend([(s + 1, 1), (s - 1, 1)].into_iter().filter(|(n, _)| (0..100).contains(n)));
//!     }
//!     fn heuristic(&self, s: &i32) -> Cost { (30 - s).unsigned_abs() }
//!     fn is_goal(&self, s: &i32) -> bool { *s == 30 }
//!     fn vertex_valid(&self, s: &i32) -> bool { !(40..=49).contains(s) }
//! }
//! impl BoxDomain<1> for Corridor {
//!     fn coords(&self, s: &i32) -> Option<[i32; 1]> { Some([*s]) }
//!     fn root(&self) -> ([i32; 1], [i32; 1]) { ([0], [99]) }
//!     fn classify(&self, lo: &[i32; 1], hi: &[i32; 1]) -> Region {
//!         if hi[0] < 40 || lo[0] > 49 { Region::Free }
//!         else if lo[0] >= 40 && hi[0] <= 49 { Region::Blocked }
//!         else { Region::Mixed }
//!     }
//! }
//!
//! let cert = Certified::new(&Corridor, TreeConfig::default());
//! let sol = solve(&cert, 0, &Config::lazy());
//! assert_eq!(sol.cost, 30);
//! assert!(cert.stats().vertex_certified > 0);
//! ```
#![forbid(unsafe_code)]
#![warn(missing_docs)]

use lazystar::{Cost, Problem};
use std::cell::{Ref, RefCell};

/// Result of classifying a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    /// Every point of the continuous closed box is valid.
    Free,
    /// Every grid point in the box is invalid.
    Blocked,
    /// Neither can be guaranteed, including "don't know".
    Mixed,
}

/// A problem whose states are points in a `D`-dimensional integer box,
/// with a conservative region oracle [FR-17].
pub trait BoxDomain<const D: usize>: Problem {
    /// Grid coordinates of `state`, or `None` if it is outside the index
    /// (it then always falls back to the base checks).
    fn coords(&self, state: &Self::State) -> Option<[i32; D]>;

    /// Inclusive bounds of the indexed region.
    fn root(&self) -> ([i32; D], [i32; D]);

    /// Classify the closed box `[lo, hi]` (inclusive, `lo ≤ hi`).
    ///
    /// **Must be conservative.** Return [`Region::Free`] only if every point
    /// of the *continuous* box is valid, so that straight motions inside it
    /// are valid too. Return [`Region::Blocked`] only if every grid point is
    /// invalid. Otherwise return [`Region::Mixed`].
    fn classify(&self, lo: &[i32; D], hi: &[i32; D]) -> Region;

    /// Axis to split a mixed box on. Default: the longest side. Domains
    /// should return the axis whose width hurts certification most.
    fn split_axis(&self, lo: &[i32; D], hi: &[i32; D]) -> usize {
        longest_axis(lo, hi).unwrap_or(0)
    }
}

/// Longest splittable axis (width > 1 grid point), if any.
fn longest_axis<const D: usize>(lo: &[i32; D], hi: &[i32; D]) -> Option<usize> {
    (0..D)
        .filter(|&j| hi[j] > lo[j])
        .max_by_key(|&j| (hi[j] - lo[j], usize::MAX - j))
}

/// Tree refinement limits [FR-20].
#[derive(Clone, Copy, Debug)]
pub struct TreeConfig {
    /// Do not split boxes holding fewer than `2 × min_volume` grid points.
    /// Classifying a tiny box costs about as much as checking its points.
    pub min_volume: f64,
    /// Hard cap on tree nodes (memory bound).
    pub max_nodes: usize,
}

impl Default for TreeConfig {
    fn default() -> Self {
        TreeConfig {
            min_volume: 16.0,
            max_nodes: 1 << 20,
        }
    }
}

const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
struct Node<const D: usize> {
    lo: [i32; D],
    hi: [i32; D],
    /// `None` until first visited.
    region: Option<Region>,
    /// First of two children (`NONE` for a leaf).
    child: u32,
    axis: u8,
    /// Left child holds `[lo, split]` on `axis`; the right holds `[split+1, hi]`.
    split: i32,
}

/// Lazily refined k-d tree of classified boxes over a `D`-dimensional grid.
///
/// It depends only on the environment (the oracle), not on start or goal, so
/// it can be reused across queries.
#[derive(Clone, Debug)]
pub struct BoxTree<const D: usize> {
    nodes: Vec<Node<D>>,
    cfg: TreeConfig,
    classify_calls: u64,
}

/// Grid points in `[lo, hi]` (as `f64`: 72^10 overflows `u64`).
fn volume<const D: usize>(lo: &[i32; D], hi: &[i32; D]) -> f64 {
    (0..D).map(|j| (hi[j] - lo[j] + 1) as f64).product()
}

fn inside<const D: usize>(lo: &[i32; D], hi: &[i32; D], p: &[i32; D]) -> bool {
    (0..D).all(|j| lo[j] <= p[j] && p[j] <= hi[j])
}

impl<const D: usize> BoxTree<D> {
    /// Unclassified tree over `[lo, hi]`.
    pub fn new(lo: [i32; D], hi: [i32; D], cfg: TreeConfig) -> Self {
        assert!(
            (0..D).all(|j| lo[j] <= hi[j]),
            "root box must satisfy lo <= hi"
        );
        assert!(cfg.max_nodes >= 1);
        BoxTree {
            nodes: vec![Node {
                lo,
                hi,
                region: None,
                child: NONE,
                axis: 0,
                split: 0,
            }],
            cfg,
            classify_calls: 0,
        }
    }

    /// Tree over a domain's root box.
    pub fn for_domain<B: BoxDomain<D> + ?Sized>(domain: &B, cfg: TreeConfig) -> Self {
        let (lo, hi) = domain.root();
        Self::new(lo, hi, cfg)
    }

    /// Nodes allocated so far.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Oracle calls made so far.
    pub fn classify_calls(&self) -> u64 {
        self.classify_calls
    }

    /// Find the leaf containing `p`, classifying and splitting lazily.
    /// Returns its region (`Mixed` means undecided at the finest permitted
    /// resolution) and node id, or `None` if `p` is outside the root.
    pub fn locate<B: BoxDomain<D> + ?Sized>(
        &mut self,
        domain: &B,
        p: &[i32; D],
    ) -> Option<(Region, u32)> {
        if !inside(&self.nodes[0].lo, &self.nodes[0].hi, p) {
            return None;
        }
        let mut n = 0usize;
        loop {
            let region = match self.nodes[n].region {
                Some(r) => r,
                None => {
                    let r = domain.classify(&self.nodes[n].lo, &self.nodes[n].hi);
                    self.classify_calls += 1;
                    self.nodes[n].region = Some(r);
                    r
                }
            };
            if region != Region::Mixed {
                return Some((region, n as u32));
            }
            if self.nodes[n].child == NONE && !self.try_split(domain, n) {
                return Some((Region::Mixed, n as u32));
            }
            let node = &self.nodes[n];
            n = node.child as usize + (p[node.axis as usize] > node.split) as usize;
        }
    }

    fn try_split<B: BoxDomain<D> + ?Sized>(&mut self, domain: &B, n: usize) -> bool {
        let (lo, hi) = (self.nodes[n].lo, self.nodes[n].hi);
        if volume(&lo, &hi) < 2.0 * self.cfg.min_volume || self.nodes.len() + 2 > self.cfg.max_nodes
        {
            return false;
        }
        let mut axis = domain.split_axis(&lo, &hi);
        if axis >= D || hi[axis] <= lo[axis] {
            match longest_axis(&lo, &hi) {
                Some(j) => axis = j,
                None => return false,
            }
        }
        let split = lo[axis] + (hi[axis] - lo[axis]) / 2;
        let (mut left_hi, mut right_lo) = (hi, lo);
        left_hi[axis] = split;
        right_lo[axis] = split + 1;
        let child = self.nodes.len() as u32;
        self.nodes.push(Node {
            lo,
            hi: left_hi,
            region: None,
            child: NONE,
            axis: 0,
            split: 0,
        });
        self.nodes.push(Node {
            lo: right_lo,
            hi,
            region: None,
            child: NONE,
            axis: 0,
            split: 0,
        });
        let node = &mut self.nodes[n];
        node.child = child;
        node.axis = axis as u8;
        node.split = split;
        true
    }

    /// Whether `p` lies inside node `leaf`'s box.
    pub fn leaf_contains(&self, leaf: u32, p: &[i32; D]) -> bool {
        let n = &self.nodes[leaf as usize];
        inside(&n.lo, &n.hi, p)
    }

    /// Grid points covered by leaves, as `(free, blocked, undecided)`. Parts
    /// of the space never visited count as undecided.
    pub fn coverage(&self) -> (f64, f64, f64) {
        let (mut free, mut blocked, mut undecided) = (0.0, 0.0, 0.0);
        for n in self.nodes.iter().filter(|n| n.child == NONE) {
            let v = volume(&n.lo, &n.hi);
            match n.region {
                Some(Region::Free) => free += v,
                Some(Region::Blocked) => blocked += v,
                _ => undecided += v,
            }
        }
        (free, blocked, undecided)
    }
}

/// Certification counters [FR-21].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CertStats {
    /// Vertex checks answered "valid" by a `Free` box.
    pub vertex_certified: u64,
    /// Vertex checks answered "invalid" by a `Blocked` box.
    pub vertex_refuted: u64,
    /// Vertex checks passed to the base problem.
    pub vertex_fallback: u64,
    /// Edge checks answered "valid" inside a single `Free` box.
    pub edge_certified: u64,
    /// Edge checks passed to the base problem.
    pub edge_fallback: u64,
}

/// Any [`BoxDomain`], with validity answered from certified boxes where
/// possible. It is itself a [`Problem`], so the searcher is unchanged.
pub struct Certified<'a, P: ?Sized, const D: usize> {
    base: &'a P,
    tree: RefCell<BoxTree<D>>,
    stats: RefCell<CertStats>,
}

impl<'a, P: BoxDomain<D> + ?Sized, const D: usize> Certified<'a, P, D> {
    /// Wrap `base` with a fresh tree.
    pub fn new(base: &'a P, cfg: TreeConfig) -> Self {
        Self::with_tree(base, BoxTree::for_domain(base, cfg))
    }

    /// Wrap `base` reusing a tree built over the same environment, for
    /// example from an earlier query with a different goal.
    pub fn with_tree(base: &'a P, tree: BoxTree<D>) -> Self {
        debug_assert_eq!(
            base.root(),
            (tree.nodes[0].lo, tree.nodes[0].hi),
            "tree built for a different root box"
        );
        Certified {
            base,
            tree: RefCell::new(tree),
            stats: RefCell::default(),
        }
    }

    /// Recover the tree for reuse.
    pub fn into_tree(self) -> BoxTree<D> {
        self.tree.into_inner()
    }

    /// The wrapped problem.
    pub fn base(&self) -> &'a P {
        self.base
    }

    /// Counters since construction.
    pub fn stats(&self) -> CertStats {
        self.stats.borrow().clone()
    }

    /// Read access to the tree.
    pub fn tree(&self) -> Ref<'_, BoxTree<D>> {
        self.tree.borrow()
    }

    #[inline]
    fn locate(&self, s: &P::State) -> Option<(Region, u32, [i32; D])> {
        let p = self.base.coords(s)?;
        let (r, leaf) = self.tree.borrow_mut().locate(self.base, &p)?;
        Some((r, leaf, p))
    }
}

impl<P: BoxDomain<D> + ?Sized, const D: usize> Problem for Certified<'_, P, D> {
    type State = P::State;

    #[inline]
    fn successors(&self, s: &Self::State, out: &mut Vec<(Self::State, Cost)>) {
        self.base.successors(s, out)
    }
    #[inline]
    fn successors_from(&self, s: &Self::State, g: Cost, out: &mut Vec<(Self::State, Cost)>) {
        self.base.successors_from(s, g, out)
    }
    #[inline]
    fn heuristic(&self, s: &Self::State) -> Cost {
        self.base.heuristic(s)
    }
    #[inline]
    fn is_goal(&self, s: &Self::State) -> bool {
        self.base.is_goal(s)
    }

    fn vertex_valid(&self, s: &Self::State) -> bool {
        match self.locate(s) {
            Some((Region::Free, ..)) => {
                self.stats.borrow_mut().vertex_certified += 1;
                true
            }
            Some((Region::Blocked, ..)) => {
                self.stats.borrow_mut().vertex_refuted += 1;
                false
            }
            _ => {
                self.stats.borrow_mut().vertex_fallback += 1;
                self.base.vertex_valid(s)
            }
        }
    }

    fn edge_valid(&self, from: &Self::State, to: &Self::State) -> bool {
        // Both endpoints in one Free box: the box is convex and certified over
        // its continuum, so the motion between them is valid [FR-19].
        if let (Some((Region::Free, leaf, _)), Some(q)) = (self.locate(from), self.base.coords(to))
        {
            if self.tree.borrow().leaf_contains(leaf, &q) {
                self.stats.borrow_mut().edge_certified += 1;
                return true;
            }
        }
        self.stats.borrow_mut().edge_fallback += 1;
        self.base.edge_valid(from, to)
    }

    #[inline]
    fn dense_capacity(&self) -> Option<usize> {
        self.base.dense_capacity()
    }
    #[inline]
    fn dense_index(&self, s: &Self::State) -> usize {
        self.base.dense_index(s)
    }
}

// ---------------------------------------------------------------------------
// Generality tests: a synthetic D-dimensional domain (no robot code) [FR-16].
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use lazystar::{solve, Config, Searcher};
    use std::cell::Cell;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn i(&mut self, n: i32) -> i32 {
            (self.f() * n as f64) as i32
        }
    }

    /// `n^D` grid with hyperball obstacles; axis moves; exact continuous
    /// validity; counts base checks.
    struct Balls<const D: usize> {
        n: i32,
        balls: Vec<([f64; D], f64)>,
        goal: [i32; D],
        vchecks: Cell<u64>,
        echecks: Cell<u64>,
    }

    impl<const D: usize> Balls<D> {
        fn random(rng: &mut Rng, n: i32, count: usize, rmax: f64) -> Self {
            let balls = (0..count)
                .map(|_| {
                    (
                        std::array::from_fn(|_| rng.f() * n as f64),
                        0.5 + rng.f() * rmax,
                    )
                })
                .collect();
            Balls {
                n,
                balls,
                goal: [0; D],
                vchecks: Cell::new(0),
                echecks: Cell::new(0),
            }
        }
        fn point_ok(&self, p: [f64; D]) -> bool {
            self.balls
                .iter()
                .all(|(c, r)| (0..D).map(|j| (p[j] - c[j]).powi(2)).sum::<f64>() >= r * r)
        }
        fn random_valid(&self, rng: &mut Rng) -> [i32; D] {
            loop {
                let p: [i32; D] = std::array::from_fn(|_| rng.i(self.n));
                if self.point_ok(p.map(f64::from)) {
                    return p;
                }
            }
        }
    }

    impl<const D: usize> Problem for Balls<D> {
        type State = [i32; D];
        fn successors(&self, s: &[i32; D], out: &mut Vec<([i32; D], Cost)>) {
            for j in 0..D {
                for d in [-1, 1] {
                    let mut t = *s;
                    t[j] += d;
                    if (0..self.n).contains(&t[j]) {
                        out.push((t, 1));
                    }
                }
            }
        }
        fn heuristic(&self, s: &[i32; D]) -> Cost {
            (0..D).map(|j| s[j].abs_diff(self.goal[j])).sum()
        }
        fn is_goal(&self, s: &[i32; D]) -> bool {
            *s == self.goal
        }
        fn vertex_valid(&self, s: &[i32; D]) -> bool {
            self.vchecks.set(self.vchecks.get() + 1);
            self.point_ok(s.map(f64::from))
        }
        fn edge_valid(&self, a: &[i32; D], b: &[i32; D]) -> bool {
            self.echecks.set(self.echecks.get() + 1);
            // Exact segment-ball clearance.
            self.balls.iter().all(|(c, r)| {
                let (a, b) = (a.map(f64::from), b.map(f64::from));
                let ab: Vec<f64> = (0..D).map(|j| b[j] - a[j]).collect();
                let l2: f64 = ab.iter().map(|x| x * x).sum();
                let t = ((0..D).map(|j| (c[j] - a[j]) * ab[j]).sum::<f64>() / l2).clamp(0.0, 1.0);
                (0..D)
                    .map(|j| (a[j] + t * ab[j] - c[j]).powi(2))
                    .sum::<f64>()
                    >= r * r
            })
        }
    }

    impl<const D: usize> BoxDomain<D> for Balls<D> {
        fn coords(&self, s: &[i32; D]) -> Option<[i32; D]> {
            Some(*s)
        }
        fn root(&self) -> ([i32; D], [i32; D]) {
            ([0; D], [self.n - 1; D])
        }
        fn classify(&self, lo: &[i32; D], hi: &[i32; D]) -> Region {
            let mut free = true;
            for (c, r) in &self.balls {
                let near: f64 = (0..D)
                    .map(|j| (c[j].clamp(lo[j] as f64, hi[j] as f64) - c[j]).powi(2))
                    .sum();
                let far: f64 = (0..D)
                    .map(|j| {
                        (c[j] - lo[j] as f64)
                            .abs()
                            .max((c[j] - hi[j] as f64).abs())
                            .powi(2)
                    })
                    .sum();
                if far < r * r {
                    return Region::Blocked; // whole box inside the ball
                }
                if near < r * r {
                    free = false;
                }
            }
            if free {
                Region::Free
            } else {
                Region::Mixed
            }
        }
    }

    fn identical<const D: usize>(seed: u64, n: i32, balls: usize, rmax: f64, cases: usize) {
        let mut rng = Rng(seed);
        let mut certified = 0;
        for _ in 0..cases {
            let mut dom = Balls::<D>::random(&mut rng, n, balls, rmax);
            let start = dom.random_valid(&mut rng);
            dom.goal = dom.random_valid(&mut rng);
            for cfg in [Config::default(), Config::lazy()] {
                dom.vchecks.set(0);
                dom.echecks.set(0);
                let base = solve(&dom, start, &cfg);
                let base_checks = dom.vchecks.get() + dom.echecks.get();
                dom.vchecks.set(0);
                dom.echecks.set(0);
                let cert = Certified::new(
                    &dom,
                    TreeConfig {
                        min_volume: 4.0,
                        ..TreeConfig::default()
                    },
                );
                let c = solve(&cert, start, &cfg);
                assert_eq!(
                    (base.status, base.cost, &base.path),
                    (c.status, c.cost, &c.path),
                    "D={D}"
                );
                assert!(
                    dom.vchecks.get() + dom.echecks.get() <= base_checks,
                    "certification never adds base checks"
                );
                let st = cert.stats();
                certified += st.vertex_certified + st.edge_certified;
            }
        }
        assert!(certified > 0, "D={D}: certification should fire");
    }

    #[test]
    fn identical_results() {
        // FR-16, FR-18 at several dimensions.
        identical::<2>(1, 40, 12, 5.0, 30);
        identical::<3>(2, 16, 10, 3.0, 30);
        identical::<4>(3, 9, 8, 2.0, 20);
    }

    #[test]
    fn wrapper_never_contradicts_base() {
        // FR-17: probe every answer the wrapper gives against the base.
        let mut rng = Rng(9);
        for _ in 0..20 {
            let dom = Balls::<3>::random(&mut rng, 14, 9, 3.0);
            let cert = Certified::new(
                &dom,
                TreeConfig {
                    min_volume: 2.0,
                    ..TreeConfig::default()
                },
            );
            let mut buf = Vec::new();
            for _ in 0..400 {
                let p: [i32; 3] = std::array::from_fn(|_| rng.i(14));
                assert_eq!(cert.vertex_valid(&p), dom.vertex_valid(&p), "vertex {p:?}");
                buf.clear();
                dom.successors(&p, &mut buf);
                for &(q, _) in &buf {
                    if dom.vertex_valid(&p) && dom.vertex_valid(&q) {
                        assert_eq!(
                            cert.edge_valid(&p, &q),
                            dom.edge_valid(&p, &q),
                            "edge {p:?}->{q:?}"
                        );
                    }
                }
            }
            let st = cert.stats();
            assert!(st.vertex_certified > 0 && st.vertex_fallback > 0);
        }
    }

    #[test]
    fn budget_respected() {
        // FR-20: a tiny node budget caps memory and stays correct.
        let mut rng = Rng(4);
        let mut dom = Balls::<2>::random(&mut rng, 64, 20, 6.0);
        let start = dom.random_valid(&mut rng);
        dom.goal = dom.random_valid(&mut rng);
        let base = solve(&dom, start, &Config::lazy());
        for max_nodes in [1, 3, 15, 63] {
            let cert = Certified::new(
                &dom,
                TreeConfig {
                    min_volume: 1.0,
                    max_nodes,
                },
            );
            let c = solve(&cert, start, &Config::lazy());
            assert_eq!(c.path, base.path);
            assert!(cert.tree().node_count() <= max_nodes);
        }
    }

    #[test]
    fn tree_reuse_across_queries() {
        // FR-20: the tree depends only on the environment.
        let mut rng = Rng(12);
        let mut dom = Balls::<3>::random(&mut rng, 16, 10, 3.0);
        let mut tree = BoxTree::for_domain(&dom, TreeConfig::default());
        let mut searcher = Searcher::new();
        let start = dom.random_valid(&mut rng);
        dom.goal = dom.random_valid(&mut rng);
        let first = {
            let cert = Certified::with_tree(&dom, tree);
            let sol = searcher.solve(&cert, start, &Config::lazy());
            tree = cert.into_tree();
            sol
        };
        let calls = tree.classify_calls();
        let cert = Certified::with_tree(&dom, tree);
        let again = searcher.solve(&cert, start, &Config::lazy());
        assert_eq!(first.path, again.path);
        assert_eq!(
            cert.tree().classify_calls(),
            calls,
            "a repeated query needs no new oracle calls"
        );
        let (free, _, _) = cert.tree().coverage();
        assert!(free > 0.0);
    }

    #[test]
    fn longest_axis_tie_break_is_deterministic() {
        assert_eq!(longest_axis(&[0, 0, 0], &[3, 7, 7]), Some(1));
        assert_eq!(longest_axis(&[0, 0], &[0, 0]), None);
    }
}
