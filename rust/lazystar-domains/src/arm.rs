//! N-link planar robot arm [FR-14].
//!
//! * State: `[u16; D]` joint indices; `D` is a const generic.
//! * Angle convention (same as `robot_arm/arm.py`):
//!   `θᵢ = step·Σₖ≤ᵢ idxₖ − i·π`, so `idxᵢ` (i ≥ 1) is the interior angle
//!   between link `i` and link `i−1`; `idx = resolution/2` is straight.
//! * Links are capsules of radius `link_radius`. Every test is distance-based,
//!   so collinear overlap and zero-size obstacles are detected.
//! * Edges (one joint ±1 step) are checked for swept motion by subdivision.
//!   See `docs/DESIGN.md` §5.
//!
//! Recommended policy: [`lazystar::Evaluation::Lazy`].

use lazystar::{Cost, Problem, INFINITE};
use lazystar_certify::{BoxDomain, Region};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f64::consts::{PI, TAU};

/// Joint-index configuration.
pub type ArmState<const D: usize> = [u16; D];

/// Disc obstacle. `radius` may be 0 (a point).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    /// Centre.
    pub center: [f64; 2],
    /// Radius (≥ 0).
    pub radius: f64,
}

/// Thick line-segment obstacle. `a == b` gives a disc; `half_width` may be 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wall {
    /// First endpoint.
    pub a: [f64; 2],
    /// Second endpoint.
    pub b: [f64; 2],
    /// Half thickness (≥ 0).
    pub half_width: f64,
}

/// Arm geometry, limits, costs and environment.
#[derive(Clone, Debug)]
pub struct ArmSpec<const D: usize> {
    /// Link lengths, base first.
    pub lengths: [f64; D],
    /// Capsule radius of every link (> 0). Also sets edge-sampling density.
    pub link_radius: f64,
    /// Discrete steps per revolution (even, ≥ 4).
    pub resolution: u16,
    /// Inclusive index range per joint; ignored where `wrap` is set.
    pub limits: [(u16, u16); D],
    /// Joint rotates continuously (index wraps from `resolution−1` to 0).
    pub wrap: [bool; D],
    /// Cost of moving each joint by one step.
    pub weights: [Cost; D],
    /// Minimum interior angle between adjacent links (radians).
    pub fold_limit: f64,
    /// Base position.
    pub base: [f64; 2],
    /// Disc obstacles.
    pub circles: Vec<Circle>,
    /// Wall obstacles.
    pub walls: Vec<Wall>,
}

impl<const D: usize> ArmSpec<D> {
    /// Defaults: link radius 0.05, wrapping joints, uniform weight 10, 15° fold
    /// limit, base at the origin, no obstacles.
    pub fn new(lengths: [f64; D], resolution: u16) -> Self {
        ArmSpec {
            lengths,
            link_radius: 0.05,
            resolution,
            limits: [(0, resolution.saturating_sub(1)); D],
            wrap: [true; D],
            weights: [10; D],
            fold_limit: 15f64.to_radians(),
            base: [0.0, 0.0],
            circles: Vec::new(),
            walls: Vec::new(),
        }
    }

    /// Weight each joint by its reach (total link length from that joint to the
    /// tip), so moving the base, which sweeps the most space, costs the most.
    pub fn with_reach_weights(mut self) -> Self {
        for j in 0..D {
            let reach: f64 = self.lengths[j..].iter().sum();
            self.weights[j] = ((10.0 * reach).round() as Cost).max(1);
        }
        self
    }
}

/// Planning problem for one goal configuration.
#[derive(Clone, Debug)]
pub struct ArmProblem<const D: usize> {
    spec: ArmSpec<D>,
    goal: ArmState<D>,
    step: f64,
    half: i64,
    /// `[cos, sin]` of `k·step` for `k in 0..resolution`.
    trig: Vec<[f64; 2]>,
    /// Edge subdivisions per joint.
    samples: [u32; D],
    /// Total link length from each joint to the tip.
    reach: [f64; D],
}

// ---- 2D geometry ----------------------------------------------------------

#[inline(always)]
fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline(always)]
fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline(always)]
fn cross3(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Squared distance from point `p` to segment `ab` (degenerate segments ok).
#[inline]
pub(crate) fn pt_seg_d2(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = sub(b, a);
    let ap = sub(p, a);
    let l2 = dot(ab, ab);
    let t = if l2 > 0.0 {
        (dot(ap, ab) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let d = [ap[0] - t * ab[0], ap[1] - t * ab[1]];
    dot(d, d)
}

/// Squared distance between segments `p1p2` and `q1q2`. Collinear overlaps
/// and touching endpoints give 0 through the endpoint distances.
#[inline]
pub(crate) fn seg_seg_d2(p1: [f64; 2], p2: [f64; 2], q1: [f64; 2], q2: [f64; 2]) -> f64 {
    let d1 = cross3(q1, q2, p1);
    let d2 = cross3(q1, q2, p2);
    let d3 = cross3(p1, p2, q1);
    let d4 = cross3(p1, p2, q2);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return 0.0; // proper crossing
    }
    pt_seg_d2(p1, q1, q2)
        .min(pt_seg_d2(p2, q1, q2))
        .min(pt_seg_d2(q1, p1, p2))
        .min(pt_seg_d2(q2, p1, p2))
}

impl<const D: usize> ArmProblem<D> {
    /// Build a problem. Panics on an inconsistent spec.
    pub fn new(spec: ArmSpec<D>, goal: ArmState<D>) -> Self {
        assert!(D >= 1, "need at least one link");
        assert!(
            spec.resolution >= 4 && spec.resolution.is_multiple_of(2),
            "resolution must be even and >= 4"
        );
        assert!(spec.link_radius > 0.0, "link_radius must be > 0");
        for j in 0..D {
            let (lo, hi) = spec.limits[j];
            assert!(
                lo <= hi && hi < spec.resolution,
                "joint {j}: bad limits {lo}..={hi}"
            );
            assert!(spec.lengths[j] > 0.0, "joint {j}: length must be > 0");
        }
        let res = spec.resolution as usize;
        let step = TAU / res as f64;
        let trig = (0..res)
            .map(|k| {
                let (s, c) = (k as f64 * step).sin_cos();
                [c, s]
            })
            .collect();
        let mut samples = [1u32; D];
        for (j, n) in samples.iter_mut().enumerate() {
            // Any point moves at most reach·step per joint step; subdivide so
            // each sub-step moves it at most link_radius.
            let reach: f64 = spec.lengths[j..].iter().sum();
            *n = ((reach * step / spec.link_radius).ceil() as u32).max(1);
        }
        let half = spec.resolution as i64 / 2;
        let reach = std::array::from_fn(|j| spec.lengths[j..].iter().sum());
        ArmProblem {
            spec,
            goal,
            step,
            half,
            trig,
            samples,
            reach,
        }
    }

    /// The spec.
    pub fn spec(&self) -> &ArmSpec<D> {
        &self.spec
    }
    /// The goal.
    pub fn goal(&self) -> ArmState<D> {
        self.goal
    }
    /// Change the goal (reuses tables).
    pub fn set_goal(&mut self, goal: ArmState<D>) {
        self.goal = goal;
    }
    /// Edge subdivisions used for each joint.
    pub fn edge_samples(&self) -> [u32; D] {
        self.samples
    }

    #[inline]
    fn in_limits(&self, s: &ArmState<D>) -> bool {
        (0..D).all(|j| {
            s[j] < self.spec.resolution
                && (self.spec.wrap[j]
                    || (s[j] >= self.spec.limits[j].0 && s[j] <= self.spec.limits[j].1))
        })
    }

    /// World-frame link directions for an integer configuration (table lookup).
    #[inline]
    fn dirs_idx(&self, s: &ArmState<D>) -> [[f64; 2]; D] {
        let res = self.spec.resolution as i64;
        let mut dirs = [[0.0; 2]; D];
        let mut acc = 0i64;
        for i in 0..D {
            acc += s[i] as i64;
            dirs[i] = self.trig[(acc - i as i64 * self.half).rem_euclid(res) as usize];
        }
        dirs
    }

    /// World-frame link directions for fractional joint indices.
    #[inline]
    fn dirs_f(&self, a: &[f64; D]) -> [[f64; 2]; D] {
        let mut dirs = [[0.0; 2]; D];
        let mut acc = 0.0;
        for i in 0..D {
            acc += a[i];
            let (s, c) = (acc * self.step - i as f64 * PI).sin_cos();
            dirs[i] = [c, s];
        }
        dirs
    }

    /// Joint positions, base first, tip last.
    pub fn joint_points(&self, s: &ArmState<D>) -> Vec<[f64; 2]> {
        let dirs = self.dirs_idx(s);
        let mut pts = Vec::with_capacity(D + 1);
        let mut p = self.spec.base;
        pts.push(p);
        for (d, len) in dirs.iter().zip(self.spec.lengths) {
            p = [p[0] + len * d[0], p[1] + len * d[1]];
            pts.push(p);
        }
        pts
    }

    /// Core collision test given link directions and (fractional) joint
    /// indices. Ordered cheapest → most expensive.
    #[inline]
    fn collides(&self, dirs: &[[f64; 2]; D], idx: &[f64; D]) -> bool {
        let sp = &self.spec;
        // 1. Fold: adjacent links closer than the fold limit.
        for &a in idx.iter().skip(1) {
            let ang = (a * self.step).rem_euclid(TAU);
            if ang < sp.fold_limit || ang > TAU - sp.fold_limit {
                return true;
            }
        }
        !self.clear(dirs, &[0.0; D])
    }

    /// Whether every link, with its capsule radius inflated by `margin[i]`,
    /// clears all obstacles and every non-adjacent link. With zero margins
    /// this is the configuration check; with interval-FK margins it is the box
    /// certificate. One routine serves both, so they cannot drift apart.
    #[inline]
    fn clear(&self, dirs: &[[f64; 2]; D], margin: &[f64; D]) -> bool {
        let sp = &self.spec;
        // Joint positions (stack arrays; link i runs a[i] → b[i]).
        let mut a = [[0.0; 2]; D];
        let mut b = [[0.0; 2]; D];
        let mut p = sp.base;
        for i in 0..D {
            a[i] = p;
            p = [
                p[0] + sp.lengths[i] * dirs[i][0],
                p[1] + sp.lengths[i] * dirs[i][1],
            ];
            b[i] = p;
        }
        let r = sp.link_radius;
        // 2. Obstacles: every link, including the first.
        for c in &sp.circles {
            for i in 0..D {
                let lim = r + c.radius + margin[i];
                if pt_seg_d2(c.center, a[i], b[i]) < lim * lim {
                    return false;
                }
            }
        }
        for w in &sp.walls {
            for i in 0..D {
                let lim = r + w.half_width + margin[i];
                if seg_seg_d2(a[i], b[i], w.a, w.b) < lim * lim {
                    return false;
                }
            }
        }
        // 3. Self-collision between non-adjacent capsules.
        for i in 0..D {
            for j in i + 2..D {
                let lim = 2.0 * r + margin[i] + margin[j];
                if seg_seg_d2(a[i], b[i], a[j], b[j]) < lim * lim {
                    return false;
                }
            }
        }
        true
    }

    /// Continuous configuration check at fractional joint indices (for
    /// trajectory checking and for testing the box certificate).
    pub fn valid_at(&self, idx: &[f64; D]) -> bool {
        let sp = &self.spec;
        let in_limits = (0..D).all(|j| {
            sp.wrap[j] || (idx[j] >= sp.limits[j].0 as f64 && idx[j] <= sp.limits[j].1 as f64)
        });
        in_limits && !self.collides(&self.dirs_f(idx), idx)
    }

    /// Signed clearance of an integer configuration: the smallest gap
    /// (capsule surface to obstacle surface, or between non-adjacent
    /// capsules), negative if colliding. Fold limits are not included.
    /// `f64::INFINITY` when nothing can be hit.
    pub fn clearance(&self, s: &ArmState<D>) -> f64 {
        let sp = &self.spec;
        let dirs = self.dirs_idx(s);
        let (mut a, mut b) = ([[0.0; 2]; D], [[0.0; 2]; D]);
        let mut p = sp.base;
        for i in 0..D {
            a[i] = p;
            p = [p[0] + sp.lengths[i] * dirs[i][0], p[1] + sp.lengths[i] * dirs[i][1]];
            b[i] = p;
        }
        let r = sp.link_radius;
        let mut c = f64::INFINITY;
        for i in 0..D {
            for o in &sp.circles {
                c = c.min(pt_seg_d2(o.center, a[i], b[i]).sqrt() - r - o.radius);
            }
            for w in &sp.walls {
                c = c.min(seg_seg_d2(a[i], b[i], w.a, w.b).sqrt() - r - w.half_width);
            }
            for j in i + 2..D {
                c = c.min(seg_seg_d2(a[i], b[i], a[j], b[j]).sqrt() - 2.0 * r);
            }
        }
        c
    }

    /// Largest distance any point of the arm moves in one joint step
    /// (`step × reach of joint 0`).
    pub fn max_step_displacement(&self) -> f64 {
        self.step * self.reach[0]
    }

    /// Interval-FK box certificate. See `docs/DESIGN.md` §6.
    fn classify_box(&self, lo: &[i32; D], hi: &[i32; D]) -> Region {
        let sp = &self.spec;
        let res = sp.resolution as i32;
        for j in 0..D {
            let (l, h) = if sp.wrap[j] {
                (0, res - 1)
            } else {
                (sp.limits[j].0 as i32, sp.limits[j].1 as i32)
            };
            if lo[j] < l || hi[j] > h {
                return Region::Mixed; // outside the indexed range: no claim
            }
        }
        // Fold limit on interior-angle intervals [lo·step, hi·step] ⊂ [0, 2π).
        let (f, step) = (sp.fold_limit, self.step);
        let interval = |i: usize| (lo[i] as f64 * step, hi[i] as f64 * step);
        if (1..D).any(|i| {
            let (a0, a1) = interval(i);
            a1 < f || a0 > TAU - f
        }) {
            return Region::Blocked; // every configuration in the box is folded
        }
        if (1..D).any(|i| {
            let (a0, a1) = interval(i);
            a0 < f || a1 > TAU - f
        }) {
            return Region::Mixed;
        }
        // Centre configuration and per-link deviation bounds Eᵢ.
        let c: [f64; D] = std::array::from_fn(|k| (lo[k] + hi[k]) as f64 / 2.0);
        let mut margin = [0.0; D];
        let (mut alpha, mut e) = (0.0, 0.0);
        for i in 0..D {
            alpha += step * (hi[i] - lo[i]) as f64 / 2.0; // max |Θᵢ − Θᵢᶜ|
            e += sp.lengths[i] * alpha; // max displacement of any point on link i
            margin[i] = e;
        }
        if self.clear(&self.dirs_f(&c), &margin) {
            Region::Free
        } else {
            Region::Mixed
        }
    }

    #[inline]
    fn collides_idx(&self, s: &ArmState<D>) -> bool {
        let idx = s.map(|v| v as f64);
        self.collides(&self.dirs_idx(s), &idx)
    }

    /// **Sound** swept-motion check for `from → to` (one joint `j`, one step),
    /// used by planning.
    ///
    /// The step is cut into `n` sub-intervals. The centre of each is checked
    /// with every link inflated by the furthest any of its points can move
    /// within half a sub-interval. For link `i ≥ j` that is
    /// `step/(2n) · (L_j + … + L_i)`; links before `j` do not move. So every
    /// intermediate configuration is covered: a pass proves the whole motion
    /// collision-free. It may reject a valid motion that passes within that
    /// margin (at most `r/2`), which is conservative, never unsound.
    fn edge_certified(&self, from: &ArmState<D>, to: &ArmState<D>) -> bool {
        let Some(j) = (0..D).find(|&j| from[j] != to[j]) else {
            return true;
        };
        debug_assert!((j + 1..D).all(|k| from[k] == to[k]), "edges move one joint");
        let n = self.samples[j];
        let dir = if (from[j] + 1) % self.spec.resolution == to[j] { 1.0 } else { -1.0 };
        let half = self.step / (2.0 * n as f64);
        let mut margin = [0.0; D];
        let mut arm = 0.0;
        for (m, len) in margin[j..].iter_mut().zip(&self.spec.lengths[j..]) {
            arm += len;
            *m = half * arm;
        }
        let mut a = from.map(|v| v as f64);
        let base = a[j];
        for k in 0..n {
            a[j] = base + dir * (k as f64 + 0.5) / n as f64;
            if self.folded(&a) || !self.clear(&self.dirs_f(&a), &margin) {
                return false;
            }
        }
        true
    }

    /// Whether any interior angle (fractional indices) is inside the fold zone.
    #[inline]
    fn folded(&self, idx: &[f64; D]) -> bool {
        idx.iter().skip(1).any(|&a| {
            let ang = (a * self.step).rem_euclid(TAU);
            ang < self.spec.fold_limit || ang > TAU - self.spec.fold_limit
        })
    }

    /// Necessary-condition swept check for verification: `n − 1` evenly
    /// spaced intermediate configurations, each checked with no inflation.
    /// Independent of [`edge_certified`](Self::edge_certified); a failure
    /// here means a real collision at that point.
    fn edge_ok(&self, from: &ArmState<D>, to: &ArmState<D>, n: u32) -> bool {
        let Some(j) = (0..D).find(|&j| from[j] != to[j]) else {
            return true;
        };
        debug_assert!((j + 1..D).all(|k| from[k] == to[k]), "edges move one joint");
        let res = self.spec.resolution;
        let dir = if (from[j] + 1) % res == to[j] {
            1.0
        } else {
            -1.0
        };
        let mut a = from.map(|v| v as f64);
        let base = a[j];
        for k in 1..n {
            a[j] = base + dir * k as f64 / n as f64;
            if self.collides(&self.dirs_f(&a), &a) {
                return false;
            }
        }
        true
    }

    /// Independently re-verify a path: endpoints, joint limits, every vertex
    /// and every edge with `oversample ×` the planning subdivision.
    pub fn verify_path(&self, path: &[ArmState<D>], oversample: u32) -> bool {
        if path.is_empty() || !self.vertex_valid(&path[0]) {
            return false;
        }
        path.windows(2).all(|w| {
            let moved: Vec<usize> = (0..D).filter(|&j| w[0][j] != w[1][j]).collect();
            moved.len() == 1
                && self.vertex_valid(&w[1])
                && self.edge_ok(&w[0], &w[1], self.samples[moved[0]] * oversample.max(1))
        })
    }

    /// Draw a random valid configuration (deterministic for a given `seed`).
    pub fn sample_valid(&self, seed: &mut u64, tries: u32) -> Option<ArmState<D>> {
        for _ in 0..tries {
            let mut s = [0u16; D];
            for (j, v) in s.iter_mut().enumerate() {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let (lo, hi) = if self.spec.wrap[j] {
                    (0, self.spec.resolution - 1)
                } else {
                    self.spec.limits[j]
                };
                *v = lo + ((*seed >> 33) % (hi - lo + 1) as u64) as u16;
            }
            if self.vertex_valid(&s) {
                return Some(s);
            }
        }
        None
    }
}

impl<const D: usize> ArmProblem<D> {
    /// The **relaxed sub-arm**: the first `K` links with the same base,
    /// obstacles, radius, fold limit, joint limits and weights.
    ///
    /// Every constraint of the sub-arm is a constraint of this arm, so any
    /// valid configuration or motion here projects to a valid one there.
    /// For motions this holds only because the sub-arm **inherits this
    /// arm's edge sub-interval counts**: its own reach would give fewer
    /// sub-intervals and larger margins, so it could reject a motion this
    /// arm accepts. That would break the relaxation and make the sub-arm
    /// heuristic inadmissible.
    pub fn sub_arm<const K: usize>(&self) -> ArmProblem<K> {
        assert!((1..=D).contains(&K), "sub-arm needs 1 <= K <= D");
        let sp = &self.spec;
        let spec = ArmSpec {
            lengths: std::array::from_fn(|i| sp.lengths[i]),
            link_radius: sp.link_radius,
            resolution: sp.resolution,
            limits: std::array::from_fn(|i| sp.limits[i]),
            wrap: std::array::from_fn(|i| sp.wrap[i]),
            weights: std::array::from_fn(|i| sp.weights[i]),
            fold_limit: sp.fold_limit,
            base: sp.base,
            circles: sp.circles.clone(),
            walls: sp.walls.clone(),
        };
        let mut sub = ArmProblem::new(spec, std::array::from_fn(|i| self.goal[i]));
        sub.samples = std::array::from_fn(|i| self.samples[i]);
        sub
    }

    /// Label of a single-joint move for [`TurnPenalty`](crate::smooth::TurnPenalty):
    /// `2·joint + (0 increasing, 1 decreasing)`. Use `labels = 2·D`.
    pub fn move_label(&self, from: &ArmState<D>, to: &ArmState<D>) -> Option<u8> {
        let j = (0..D).find(|&j| from[j] != to[j])?;
        let up = (from[j] + 1) % self.spec.resolution == to[j];
        Some((2 * j + usize::from(!up)) as u8)
    }

    /// **Sound** check of the straight joint-space motion `a → b`. Any
    /// number of joints may move; wrapping joints take the short way round.
    ///
    /// The motion is cut into `n` pieces. Each piece lies inside a box
    /// around its centre with half-widths `|Δⱼ|/(2n)`, so the centre is
    /// checked with interval-FK margins (as for certified boxes). Interior
    /// angles must clear the fold zone over each whole piece. Joint limits
    /// hold because both endpoints are within them and the motion is linear.
    pub fn segment_valid(&self, a: &[f64; D], b: &[f64; D]) -> bool {
        let sp = &self.spec;
        let res = sp.resolution as f64;
        let delta: [f64; D] = std::array::from_fn(|j| {
            let d = b[j] - a[j];
            if sp.wrap[j] {
                d - res * (d / res).round()
            } else {
                d
            }
        });
        let in_limits = |x: &[f64; D]| (0..D).all(|j| sp.wrap[j] || (x[j] >= sp.limits[j].0 as f64 && x[j] <= sp.limits[j].1 as f64));
        if !in_limits(a) || !in_limits(b) {
            return false;
        }
        // Tip displacement bound for the whole motion → number of pieces.
        let mut alpha = 0.0;
        let mut total = 0.0;
        for (d, len) in delta.iter().zip(sp.lengths) {
            alpha += self.step * d.abs();
            total += len * alpha;
        }
        let n = ((total / sp.link_radius).ceil() as usize).max(1);
        let mut margin = [0.0; D];
        let (mut alpha, mut e) = (0.0, 0.0);
        for ((m, d), len) in margin.iter_mut().zip(&delta).zip(sp.lengths) {
            alpha += self.step * d.abs() / (2.0 * n as f64);
            e += len * alpha;
            *m = e;
        }
        for k in 0..n {
            let t = (k as f64 + 0.5) / n as f64;
            let c: [f64; D] = std::array::from_fn(|j| a[j] + delta[j] * t);
            let folded = (1..D).any(|i| {
                let ang = (c[i] * self.step).rem_euclid(TAU);
                let half = self.step * delta[i].abs() / (2.0 * n as f64);
                ang - half < sp.fold_limit || ang + half > TAU - sp.fold_limit
            });
            if folded || !self.clear(&self.dirs_f(&c), &margin) {
                return false;
            }
        }
        true
    }

    /// Greedy **shortcut smoothing**: from each waypoint, jump to the
    /// furthest later waypoint reachable by a [`segment_valid`] straight
    /// motion (exponential then binary search, so O(n log n) checks). A
    /// planned single step is always kept as a fallback, because the
    /// planner already certified it. Every output segment is collision-free.
    ///
    /// [`segment_valid`]: Self::segment_valid
    pub fn shortcut(&self, path: &[ArmState<D>]) -> Vec<[f64; D]> {
        let pts: Vec<[f64; D]> = path.iter().map(|s| s.map(f64::from)).collect();
        if pts.len() < 3 {
            return pts;
        }
        let mut out = vec![pts[0]];
        let mut i = 0;
        while i < pts.len() - 1 {
            let last = pts.len() - 1;
            let ok = |j: usize| j == i + 1 || self.segment_valid(&pts[i], &pts[j]);
            // Exponential probe for a failing distance, then binary search
            // the largest passing one (validity is not monotone, so this is
            // a heuristic choice; every accepted segment is still checked).
            let mut good = i + 1;
            let mut step = 1;
            while good < last {
                let j = (i + 2 * step).min(last);
                if ok(j) {
                    good = j;
                    step *= 2;
                } else {
                    let (mut lo, mut hi) = (good, j);
                    while hi - lo > 1 {
                        let mid = (lo + hi) / 2;
                        if ok(mid) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    good = lo;
                    break;
                }
            }
            out.push(pts[good]);
            i = good;
        }
        out
    }
}

/// A lower bound on sub-arm cost from a state to a fixed target.
trait LowerBound<const K: usize> {
    fn bound(&mut self, x: &[u16; K]) -> Cost;
    /// States settled so far, including any inner levels.
    fn work(&self) -> u64;
}

/// Tuning switches for the sub-arm heuristic. Every combination gives
/// identical distances (tested against brute-force Dijkstra).
///
/// Measured medians on solved 5-/7-link queries: early-out only 14.5/21.2 ms;
/// with lazy edges **9.2/14.9 ms** (the default); adding the hierarchy
/// 10.2/14.8 ms, so it is off by default. The pre-optimisation baseline was
/// 196/39 ms.
#[derive(Clone, Copy, Debug)]
pub struct SubArmOptions {
    /// Guide each level's backward search with the exact distance of the
    /// next-smaller sub-arm (Hierarchical A*, Holte et al. 1996) instead of
    /// weighted Manhattan.
    pub hierarchical: bool,
    /// Check backward-search edges when popped rather than when generated.
    pub lazy_edges: bool,
}

impl Default for SubArmOptions {
    fn default() -> Self {
        SubArmOptions { hierarchical: false, lazy_edges: true }
    }
}

const NO_PARENT: u32 = u32::MAX;

/// Backward-search entry: `(f, larger g first, node, parent)`.
type OpenEntry = (Cost, Reverse<Cost>, u32, u32);

/// Reverse Resumable A* over a sub-arm state space (dense index): exact
/// cost to `root` (the sub-arm's goal), computed on demand, with the
/// backward search aimed at `target`.
struct SubArmDistance<const K: usize> {
    sub: ArmProblem<K>,
    res: usize,
    target: [u16; K],
    guide: Option<Box<dyn LowerBound<K>>>,
    lazy_edges: bool,
    g: Vec<Cost>,
    closed: Vec<bool>,
    /// 0 = unknown, 1 = valid, 2 = invalid (sub-arm vertex check).
    vertex: Vec<u8>,
    open: BinaryHeap<Reverse<OpenEntry>>,
    buf: Vec<([u16; K], Cost)>,
    expansions: u64,
}

impl<const K: usize> SubArmDistance<K> {
    fn new(sub: ArmProblem<K>, target: [u16; K], guide: Option<Box<dyn LowerBound<K>>>, lazy_edges: bool) -> Self {
        let res = sub.spec.resolution as usize;
        let n = res.pow(K as u32);
        let mut d = SubArmDistance {
            sub,
            res,
            target,
            guide,
            lazy_edges,
            g: vec![INFINITE; n],
            closed: vec![false; n],
            vertex: vec![0; n],
            open: BinaryHeap::new(),
            buf: Vec::with_capacity(2 * K),
            expansions: 0,
        };
        let root = d.sub.goal;
        let ri = d.index(&root);
        if d.vertex_ok(ri, &root) {
            let h = d.guide_h(&root);
            if h != INFINITE {
                d.g[ri] = 0;
                d.open.push(Reverse((h, Reverse(0), ri as u32, NO_PARENT)));
            }
        }
        d
    }

    #[inline]
    fn index(&self, s: &[u16; K]) -> usize {
        s.iter().rev().fold(0, |acc, &v| acc * self.res + v as usize)
    }

    #[inline]
    fn decode(&self, mut i: usize) -> [u16; K] {
        std::array::from_fn(|_| {
            let v = (i % self.res) as u16;
            i /= self.res;
            v
        })
    }

    /// Cached sub-arm vertex check.
    #[inline]
    fn vertex_ok(&mut self, i: usize, s: &[u16; K]) -> bool {
        if self.vertex[i] == 0 {
            self.vertex[i] = if self.sub.vertex_valid(s) { 1 } else { 2 };
        }
        self.vertex[i] == 1
    }

    /// Consistent lower bound on the cost from `s` to `target`.
    #[inline]
    fn guide_h(&mut self, s: &[u16; K]) -> Cost {
        if let Some(g) = self.guide.as_mut() {
            return g.bound(s);
        }
        let sp = &self.sub.spec;
        (0..K)
            .map(|j| {
                let d = s[j].abs_diff(self.target[j]);
                let d = if sp.wrap[j] { d.min(sp.resolution - d) } else { d };
                sp.weights[j] * d as Cost
            })
            .sum()
    }

    /// Exact cost from `s` to the root (`INFINITE` if unreachable).
    fn distance(&mut self, s: &[u16; K]) -> Cost {
        let want = self.index(s);
        if self.closed[want] {
            return self.g[want];
        }
        // Early outs. Both avoid resuming the search for an answer that
        // would otherwise only come from exhausting it:
        //  * invalid for the sub-arm => invalid for any longer arm;
        //  * disconnected from the target in the next-smaller relaxation
        //    => unreachable from the forward search's start (such states
        //    can never be on a path the forward search uses).
        if !self.vertex_ok(want, s) || (self.guide.is_some() && self.guide_h(s) == INFINITE) {
            return INFINITE;
        }
        while let Some(Reverse((_, Reverse(gc), c, parent))) = self.open.pop() {
            let c = c as usize;
            if self.closed[c] {
                continue;
            }
            let cs = self.decode(c);
            if self.lazy_edges {
                // Candidate entry: validate on pop. The edge check is
                // symmetric, so parent -> c certifies the forward c -> parent.
                if !self.vertex_ok(c, &cs) || (parent != NO_PARENT && !self.sub.edge_valid(&self.decode(parent as usize), &cs)) {
                    continue;
                }
            } else if gc > self.g[c] {
                continue;
            }
            self.closed[c] = true;
            self.g[c] = gc;
            self.expansions += 1;
            let mut buf = std::mem::take(&mut self.buf);
            buf.clear();
            self.sub.successors(&cs, &mut buf);
            for &(n, w) in &buf {
                let ni = self.index(&n);
                let ng = gc + w;
                if self.closed[ni] || self.vertex[ni] == 2 {
                    continue;
                }
                if self.lazy_edges {
                    // Keep every candidate: the cheapest may fail its check.
                    self.g[ni] = self.g[ni].min(ng);
                } else {
                    if ng >= self.g[ni] || !self.vertex_ok(ni, &n) || !self.sub.edge_valid(&cs, &n) {
                        continue;
                    }
                    self.g[ni] = ng;
                }
                let h = self.guide_h(&n);
                if h != INFINITE {
                    self.open.push(Reverse((ng + h, Reverse(ng), ni as u32, c as u32)));
                }
            }
            self.buf = buf;
            if c == want {
                return gc;
            }
        }
        INFINITE
    }
}

impl<const K: usize> LowerBound<K> for SubArmDistance<K> {
    fn bound(&mut self, x: &[u16; K]) -> Cost {
        self.distance(x)
    }
    fn work(&self) -> u64 {
        self.expansions + self.guide.as_ref().map_or(0, |g| g.work())
    }
}

/// `J`-link exact distance plus weighted Manhattan for joints `J..K`: a
/// consistent lower bound on `K`-link cost to `target` (the projection
/// argument again, one level down).
struct Projected<const K: usize, const J: usize> {
    inner: SubArmDistance<J>,
    target: [u16; K],
    weights: [Cost; K],
    wrap: [bool; K],
    res: u16,
}

impl<const K: usize, const J: usize> Projected<K, J> {
    fn new<const D: usize>(full: &ArmProblem<D>, root: &[u16; K], target: &[u16; K], opts: SubArmOptions) -> Self {
        // Distance *to the target*, with its own search aimed back at root.
        let inner = distance_field::<D, J>(full, std::array::from_fn(|i| target[i]), std::array::from_fn(|i| root[i]), opts);
        let sp = &full.spec;
        Projected {
            inner,
            target: *target,
            weights: std::array::from_fn(|i| sp.weights[i]),
            wrap: std::array::from_fn(|i| sp.wrap[i]),
            res: sp.resolution,
        }
    }
}

impl<const K: usize, const J: usize> LowerBound<K> for Projected<K, J> {
    fn bound(&mut self, x: &[u16; K]) -> Cost {
        let d = self.inner.distance(&std::array::from_fn(|i| x[i]));
        if d == INFINITE {
            return INFINITE;
        }
        d + (J..K)
            .map(|j| {
                let d = x[j].abs_diff(self.target[j]);
                let d = if self.wrap[j] { d.min(self.res - d) } else { d };
                self.weights[j] * d as Cost
            })
            .sum::<Cost>()
    }
    fn work(&self) -> u64 {
        self.inner.work()
    }
}

/// Exact `K`-link distance-to-`root` field over `full`'s relaxation, with its
/// backward search aimed at `target` and guided by the `K−1` level.
fn distance_field<const D: usize, const K: usize>(full: &ArmProblem<D>, root: [u16; K], target: [u16; K], opts: SubArmOptions) -> SubArmDistance<K> {
    let mut sub = full.sub_arm::<K>();
    sub.set_goal(root);
    let guide: Option<Box<dyn LowerBound<K>>> = match (opts.hierarchical, K) {
        (true, 2) => Some(Box::new(Projected::<K, 1>::new(full, &root, &target, opts))),
        (true, 3) => Some(Box::new(Projected::<K, 2>::new(full, &root, &target, opts))),
        _ => None,
    };
    SubArmDistance::new(sub, target, guide, opts.lazy_edges)
}

/// An arm problem guided by the **sub-arm additive heuristic**:
///
/// `h(s) = d_K(s[..K]) + Σ_{j ≥ K} wⱼ·|Δⱼ|`
///
/// where `d_K` is the exact cost-to-go of the relaxed `K`-link sub-arm
/// ([`ArmProblem::sub_arm`]), computed lazily by Reverse Resumable A*.
///
/// * **Admissible:** any full path projects to a valid sub-arm path plus
///   moves of the remaining joints, each costing at least their weighted
///   Manhattan distance.
/// * **Consistent:** a valid move on joint `j < K` is a valid sub-arm move of
///   cost `wⱼ` (triangle inequality on `d_K`); a move on `j ≥ K` changes the
///   second term by at most `wⱼ`.
/// * **Never weaker than** the plain weighted Manhattan heuristic.
/// * `d_K = ∞` **proves** the query impossible, and those states are pruned.
///
/// The sub-arm space is indexed densely (`resolution^K` entries), so `K` is
/// capped at `resolution^K ≤ 2²⁴`. With 72 steps per joint that means K ≤ 3.
pub struct SubArmHeuristic<'a, const D: usize, const K: usize> {
    full: &'a ArmProblem<D>,
    dist: RefCell<SubArmDistance<K>>,
}

impl<'a, const D: usize, const K: usize> SubArmHeuristic<'a, D, K> {
    /// Guide the search from `start` to `full`'s goal.
    pub fn new(full: &'a ArmProblem<D>, start: ArmState<D>) -> Self {
        Self::with_options(full, start, SubArmOptions::default())
    }

    /// As [`new`](Self::new), with explicit tuning switches.
    pub fn with_options(full: &'a ArmProblem<D>, start: ArmState<D>, opts: SubArmOptions) -> Self {
        assert!(K >= 1 && K < D, "need 1 <= K < D");
        assert!((full.spec.resolution as usize).checked_pow(K as u32).is_some_and(|n| n <= 1 << 24), "resolution^K too large for a dense sub-arm index");
        let dist = distance_field::<D, K>(full, std::array::from_fn(|i| full.goal[i]), std::array::from_fn(|i| start[i]), opts);
        SubArmHeuristic { full, dist: RefCell::new(dist) }
    }

    /// Sub-arm states settled so far, across all hierarchy levels (work done
    /// by the heuristic).
    pub fn sub_expansions(&self) -> u64 {
        self.dist.borrow().work()
    }

    /// Exact sub-arm cost-to-go of `s`'s first `K` joints.
    pub fn sub_distance(&self, s: &ArmState<D>) -> Cost {
        self.dist.borrow_mut().distance(&std::array::from_fn(|i| s[i]))
    }
}

impl<const D: usize, const K: usize> Problem for SubArmHeuristic<'_, D, K> {
    type State = ArmState<D>;

    #[inline]
    fn successors(&self, s: &ArmState<D>, out: &mut Vec<(ArmState<D>, Cost)>) {
        self.full.successors(s, out)
    }

    fn heuristic(&self, s: &ArmState<D>) -> Cost {
        let d = self.sub_distance(s);
        if d == INFINITE {
            return INFINITE;
        }
        let sp = &self.full.spec;
        let rest: Cost = (K..D)
            .map(|j| {
                let d = s[j].abs_diff(self.full.goal[j]);
                let d = if sp.wrap[j] { d.min(sp.resolution - d) } else { d };
                sp.weights[j] * d as Cost
            })
            .sum();
        d + rest
    }

    #[inline]
    fn is_goal(&self, s: &ArmState<D>) -> bool {
        self.full.is_goal(s)
    }
    #[inline]
    fn vertex_valid(&self, s: &ArmState<D>) -> bool {
        self.full.vertex_valid(s)
    }
    #[inline]
    fn edge_valid(&self, a: &ArmState<D>, b: &ArmState<D>) -> bool {
        self.full.edge_valid(a, b)
    }
}

/// Certified-box acceleration (interval forward kinematics) [FR-17].
impl<const D: usize> BoxDomain<D> for ArmProblem<D> {
    #[inline]
    fn coords(&self, s: &ArmState<D>) -> Option<[i32; D]> {
        Some(s.map(|v| v as i32))
    }

    fn root(&self) -> ([i32; D], [i32; D]) {
        let sp = &self.spec;
        let lo = std::array::from_fn(|j| if sp.wrap[j] { 0 } else { sp.limits[j].0 as i32 });
        let hi = std::array::from_fn(|j| {
            if sp.wrap[j] {
                sp.resolution as i32 - 1
            } else {
                sp.limits[j].1 as i32
            }
        });
        (lo, hi)
    }

    fn classify(&self, lo: &[i32; D], hi: &[i32; D]) -> Region {
        self.classify_box(lo, hi)
    }

    /// Split the joint contributing most to the tip's deviation bound:
    /// argmax of width × reach.
    fn split_axis(&self, lo: &[i32; D], hi: &[i32; D]) -> usize {
        let mut best = (0usize, -1.0f64);
        for j in 0..D {
            let score = (hi[j] - lo[j]) as f64 * self.reach[j];
            if hi[j] > lo[j] && score > best.1 {
                best = (j, score);
            }
        }
        best.0
    }
}

impl<const D: usize> Problem for ArmProblem<D> {
    type State = ArmState<D>;

    /// Axis-only moves: one joint ±1 step (ADR-007).
    #[inline]
    fn successors(&self, s: &ArmState<D>, out: &mut Vec<(ArmState<D>, Cost)>) {
        let res = self.spec.resolution;
        for j in 0..D {
            let w = self.spec.weights[j];
            if self.spec.wrap[j] {
                for v in [(s[j] + 1) % res, (s[j] + res - 1) % res] {
                    let mut n = *s;
                    n[j] = v;
                    out.push((n, w));
                }
            } else {
                let (lo, hi) = self.spec.limits[j];
                if s[j] < hi {
                    let mut n = *s;
                    n[j] += 1;
                    out.push((n, w));
                }
                if s[j] > lo {
                    let mut n = *s;
                    n[j] -= 1;
                    out.push((n, w));
                }
            }
        }
    }

    /// `Σ weightⱼ · |Δⱼ|` (wrap-aware): admissible and consistent for
    /// axis-only moves.
    #[inline]
    fn heuristic(&self, s: &ArmState<D>) -> Cost {
        let res = self.spec.resolution;
        let mut h = 0;
        for (j, (&v, &g)) in s.iter().zip(&self.goal).enumerate() {
            let d = v.abs_diff(g);
            let d = if self.spec.wrap[j] { d.min(res - d) } else { d };
            h += self.spec.weights[j] * d as Cost;
        }
        h
    }

    #[inline]
    fn is_goal(&self, s: &ArmState<D>) -> bool {
        *s == self.goal
    }

    #[inline]
    fn vertex_valid(&self, s: &ArmState<D>) -> bool {
        self.in_limits(s) && !self.collides_idx(s)
    }

    /// Sound swept-motion check (see `edge_certified`).
    #[inline]
    fn edge_valid(&self, from: &ArmState<D>, to: &ArmState<D>) -> bool {
        self.edge_certified(from, to)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_distance() {
        assert_eq!(seg_seg_d2([0., 0.], [2., 0.], [1., -1.], [1., 1.]), 0.0); // crossing
        assert_eq!(seg_seg_d2([0., 0.], [2., 0.], [1., 0.], [3., 0.]), 0.0); // collinear overlap
        assert!((seg_seg_d2([0., 0.], [1., 0.], [0., 1.], [1., 1.]) - 1.0).abs() < 1e-12); // parallel
        assert!((pt_seg_d2([5., 5.], [5., 5.], [5., 5.])).abs() < 1e-12); // degenerate
        assert!((pt_seg_d2([3., 4.], [0., 0.], [0., 0.]) - 25.0).abs() < 1e-12);
    }
}
