//! Robot-arm domain [FR-14], including regression tests for the defects
//! found in the Python implementation (REQUIREMENTS.md §7).

use lazystar::{Config, Problem, Searcher, Weight};
use lazystar_domains::arm::{ArmProblem, ArmSpec, Circle, Wall};

const RES: u16 = 72; // 5° steps
const STRAIGHT: u16 = RES / 2;

fn spec3() -> ArmSpec<3> {
    ArmSpec::new([1.0, 0.8, 0.6], RES)
}

#[test]
fn straight_arm_is_valid_and_points_along_base_angle() {
    let p = ArmProblem::new(spec3(), [0, STRAIGHT, STRAIGHT]);
    assert!(p.vertex_valid(&[0, STRAIGHT, STRAIGHT]));
    let tip = *p.joint_points(&[0, STRAIGHT, STRAIGHT]).last().unwrap();
    assert!((tip[0] - 2.4).abs() < 1e-9 && tip[1].abs() < 1e-9);
}

#[test]
fn folded_link_is_rejected() {
    // Python defect: (0, 0, x) folds link 1 back onto link 0 and was accepted.
    let p = ArmProblem::new(spec3(), [0, STRAIGHT, STRAIGHT]);
    assert!(!p.vertex_valid(&[0, 0, STRAIGHT]));
    assert!(!p.vertex_valid(&[0, 1, STRAIGHT])); // 5° < 15° fold limit
    assert!(!p.vertex_valid(&[0, RES - 1, STRAIGHT])); // 355°, folded the other way
    assert!(p.vertex_valid(&[0, 4, STRAIGHT])); // 20° is allowed (no overlap: lengths differ)
}

#[test]
fn non_adjacent_self_collision_detected() {
    // A tight "Z" that brings link 2 back across link 0.
    let mut spec = ArmSpec::new([1.0, 1.0, 1.0], RES);
    spec.fold_limit = 1f64.to_radians();
    let p = ArmProblem::new(spec, [0; 3]);
    assert!(!p.vertex_valid(&[0, 6, 6])); // 30° interior angles: link 2 crosses link 0
    assert!(p.vertex_valid(&[0, 18, 54])); // 90° then 270°: zig-zag, no contact
}

#[test]
fn point_obstacle_detected() {
    // Python defect: degenerate segment obstacles were invisible to CCW.
    let mut spec = spec3();
    spec.walls.push(Wall {
        a: [0.5, 0.0],
        b: [0.5, 0.0],
        half_width: 0.0,
    });
    spec.circles.push(Circle {
        center: [0.0, 1.5],
        radius: 0.0,
    });
    let p = ArmProblem::new(spec, [0; 3]);
    assert!(!p.vertex_valid(&[0, STRAIGHT, STRAIGHT])); // link 0 passes through (0.5, 0)
    assert!(!p.vertex_valid(&[RES / 4, STRAIGHT, STRAIGHT])); // pointing up, through (0, 1.5)
    assert!(p.vertex_valid(&[RES / 8, STRAIGHT, STRAIGHT]));
}

#[test]
fn first_link_is_checked_against_obstacles() {
    // Python defect: obstacles were skipped for link 0.
    let mut spec = spec3();
    spec.circles.push(Circle {
        center: [0.3, 0.0],
        radius: 0.05,
    });
    let p = ArmProblem::new(spec, [0; 3]);
    assert!(!p.vertex_valid(&[0, STRAIGHT, STRAIGHT]));
}

#[test]
fn swept_edge_through_thin_obstacle_detected() {
    // Python defect: only end states were checked. A 1-link arm with coarse
    // 45° steps; a thin post sits at 22.5°, between two valid states.
    let mut spec = ArmSpec::new([1.0], 8);
    spec.link_radius = 0.02;
    let a = 22.5f64.to_radians();
    spec.circles.push(Circle {
        center: [0.8 * a.cos(), 0.8 * a.sin()],
        radius: 0.01,
    });
    let p = ArmProblem::new(spec, [1]);
    assert!(
        p.vertex_valid(&[0]) && p.vertex_valid(&[1]),
        "both endpoints are clear"
    );
    assert!(!p.edge_valid(&[0], &[1]), "the swept motion hits the post");
    // So the planner must go the long way round.
    let sol = Searcher::new().solve(&p, [0], &Config::lazy());
    assert!(sol.found());
    assert_eq!(sol.path, vec![[0], [7], [6], [5], [4], [3], [2], [1]]);
}

#[test]
fn wrap_and_limits() {
    let mut spec = spec3();
    spec.wrap = [true, false, false];
    spec.limits[1] = (10, 62);
    let p = ArmProblem::new(spec, [0; 3]);
    let mut out = Vec::new();
    p.successors(&[0, 10, STRAIGHT], &mut out);
    let states: Vec<_> = out.iter().map(|(s, _)| *s).collect();
    assert!(states.contains(&[RES - 1, 10, STRAIGHT])); // joint 0 wraps
    assert!(!states.iter().any(|s| s[1] == 9)); // joint 1 respects its limit
    assert!(!p.vertex_valid(&[0, 5, STRAIGHT]));
    // Wrap-aware heuristic: 0 → 71 is one step.
    let p2 = ArmProblem::new(spec3(), [RES - 1, STRAIGHT, STRAIGHT]);
    assert_eq!(p2.heuristic(&[0, STRAIGHT, STRAIGHT]), 10);
}

fn obstacle_course<const D: usize>(lengths: [f64; D]) -> ArmSpec<D> {
    let mut spec = ArmSpec::new(lengths, RES);
    spec.circles.push(Circle {
        center: [1.2, 1.0],
        radius: 0.3,
    });
    spec.circles.push(Circle {
        center: [-1.0, -1.1],
        radius: 0.25,
    });
    spec.walls.push(Wall {
        a: [-0.2, 1.6],
        b: [-1.6, 0.6],
        half_width: 0.05,
    });
    spec.walls.push(Wall {
        a: [0.6, -1.0],
        b: [1.8, -0.6],
        half_width: 0.05,
    });
    spec
}

#[test]
fn lazy_and_eager_agree_and_paths_verify() {
    let mut seed = 99u64;
    let mut checked = 0;
    for _ in 0..12 {
        let base = ArmProblem::new(obstacle_course([1.0, 0.8, 0.6]), [0; 3]);
        let (Some(start), Some(goal)) = (
            base.sample_valid(&mut seed, 1000),
            base.sample_valid(&mut seed, 1000),
        ) else {
            continue;
        };
        let p = ArmProblem::new(obstacle_course([1.0, 0.8, 0.6]), goal);
        let mut s = Searcher::new();
        let e = s.solve(&p, start, &Config::default());
        let l = s.solve(&p, start, &Config::lazy());
        assert_eq!(e.status, l.status);
        if e.found() {
            assert_eq!(e.cost, l.cost, "both optimal");
            assert!(
                p.verify_path(&l.path, 4),
                "path must survive 4× finer sweep check"
            );
            assert!(
                l.stats.vertex_checks + l.stats.edge_checks
                    < e.stats.vertex_checks + e.stats.edge_checks
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 5,
        "exercise enough solvable instances ({checked})"
    );
}

#[test]
fn weighted_arm_within_bound_five_links() {
    let mut seed = 7u64;
    let base = ArmProblem::new(obstacle_course([0.7, 0.6, 0.5, 0.4, 0.3]), [0; 5]);
    let start = base.sample_valid(&mut seed, 5000).unwrap();
    let goal = base.sample_valid(&mut seed, 5000).unwrap();
    let p = ArmProblem::new(obstacle_course([0.7, 0.6, 0.5, 0.4, 0.3]), goal);
    let mut s = Searcher::new();
    let opt = s.solve(&p, start, &Config::lazy());
    let w = s.solve(&p, start, &Config::lazy().with_weight(Weight::new(3, 2)));
    assert!(opt.found() && w.found());
    assert!(w.cost * 2 <= opt.cost * 3);
    assert!(w.stats.expansions <= opt.stats.expansions);
    assert!(p.verify_path(&w.path, 2));
}

#[test]
fn reach_weights_penalise_base() {
    let spec = ArmSpec::new([1.0, 0.8, 0.6], RES).with_reach_weights();
    assert_eq!(spec.weights, [24, 14, 6]);
}

// ---- Certified-box acceleration [FR-17, FR-18] ------------------------------

use lazystar_certify::{BoxDomain, Certified, Region, TreeConfig};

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

fn soundness<const D: usize>(lengths: [f64; D], seed: u64) -> (usize, usize) {
    let p = ArmProblem::new(obstacle_course(lengths), [0; D]);
    let res = RES as i32;
    let mut rng = Rng(seed);
    let (mut free, mut blocked) = (0, 0);
    for _ in 0..3000 {
        // Random anisotropic box, narrower on base joints (where certificates live).
        let c: [i32; D] = std::array::from_fn(|_| rng.i(res));
        let k = 1 + rng.i(6);
        let lo: [i32; D] = std::array::from_fn(|j| (c[j] - rng.i(k * (j as i32 + 1))).max(0));
        let hi: [i32; D] = std::array::from_fn(|j| (c[j] + rng.i(k * (j as i32 + 1))).min(res - 1));
        let pick = |rng: &mut Rng| -> [u16; D] {
            std::array::from_fn(|j| (lo[j] + rng.i(hi[j] - lo[j] + 1)) as u16)
        };
        match p.classify(&lo, &hi) {
            Region::Free => {
                free += 1;
                for _ in 0..200 {
                    let s = pick(&mut rng);
                    assert!(
                        p.vertex_valid(&s),
                        "Free box {lo:?}..{hi:?} has invalid grid point {s:?}"
                    );
                    // A continuous point anywhere in the box.
                    let x: [f64; D] =
                        std::array::from_fn(|j| lo[j] as f64 + rng.f() * (hi[j] - lo[j]) as f64);
                    assert!(
                        p.valid_at(&x),
                        "Free box {lo:?}..{hi:?} has invalid continuous point {x:?}"
                    );
                    // An axis edge inside the box.
                    let j = rng.i(D as i32) as usize;
                    if (s[j] as i32) < hi[j] {
                        let mut t = s;
                        t[j] += 1;
                        assert!(
                            p.edge_valid(&s, &t),
                            "Free box {lo:?}..{hi:?} has invalid edge"
                        );
                    }
                }
            }
            Region::Blocked => {
                blocked += 1;
                for _ in 0..100 {
                    assert!(
                        !p.vertex_valid(&pick(&mut rng)),
                        "Blocked box has a valid grid point"
                    );
                }
            }
            Region::Mixed => {}
        }
    }
    (free, blocked)
}

#[test]
fn box_oracle_is_sound() {
    let (f3, b3) = soundness([1.0, 0.8, 0.6], 1);
    let (f5, b5) = soundness([0.7, 0.6, 0.5, 0.4, 0.3], 2);
    // Random boxes rarely certify at 5 links (certificates are narrow in high D);
    // each Free box found is still probed 600 times.
    assert!(
        f3 > 50 && f5 > 5,
        "test must exercise Free boxes ({f3}, {f5})"
    );
    assert!(b3 + b5 > 10, "and some Blocked boxes ({b3}, {b5})");
}

fn identical_search<const D: usize>(lengths: [f64; D], seed: u64, queries: usize) {
    let base = ArmProblem::new(obstacle_course(lengths), [0; D]);
    let mut tree = lazystar_certify::BoxTree::for_domain(&base, TreeConfig::default());
    let mut s = Searcher::new();
    let mut seed = seed;
    let mut certified = 0;
    for _ in 0..queries {
        let (Some(a), Some(b)) = (
            base.sample_valid(&mut seed, 5000),
            base.sample_valid(&mut seed, 5000),
        ) else {
            continue;
        };
        let mut p = base.clone();
        p.set_goal(b);
        for cfg in [Config::default(), Config::lazy()] {
            let cfg = cfg.with_max_expansions(200_000);
            let plain = s.solve(&p, a, &cfg);
            let cert = Certified::with_tree(&p, tree);
            let c = s.solve(&cert, a, &cfg);
            let st = cert.stats();
            certified += st.vertex_certified + st.edge_certified;
            tree = cert.into_tree();
            assert_eq!(
                (plain.status, plain.cost, &plain.path),
                (c.status, c.cost, &c.path)
            );
        }
    }
    assert!(certified > 0);
}

#[test]
fn certified_search_identical() {
    // FR-18: same paths and costs, reusing one tree across queries.
    identical_search([1.0, 0.8, 0.6], 3, 8);
    identical_search([0.7, 0.6, 0.5, 0.4, 0.3], 4, 4);
}

#[test]
fn clearance_agrees_with_collision_check() {
    // Positive clearance (and no fold) <=> valid; negative => invalid.
    let p = ArmProblem::new(obstacle_course([1.0, 0.8, 0.6]), [0; 3]);
    let mut seed = 31u64;
    let mut both = 0;
    for _ in 0..5000 {
        let s = [0, 1, 2].map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % RES as u64) as u16
        });
        let folded = s[1..].iter().any(|&v| (v as f64 * 5.0) < 15.0 || (v as f64 * 5.0) > 345.0);
        let c = p.clearance(&s);
        if folded || c.abs() < 1e-9 {
            continue;
        }
        assert_eq!(p.vertex_valid(&s), c > 0.0, "{s:?} clearance {c}");
        both += 1;
    }
    assert!(both > 3000);
}

#[test]
fn edge_check_is_sound_against_dense_sampling() {
    // Broad soundness sweep: the certified check must never accept an edge
    // that 64-fold dense sampling rejects, and its conservatism must stay
    // rare. (Random edges seldom hit the shallow-penetration case; the
    // targeted regression is `shallow_penetration_between_samples_is_rejected`.)
    for (seed, lengths) in [(1u64, vec![1.0, 0.8, 0.6]), (2, vec![0.7, 0.6, 0.5, 0.4, 0.3])] {
        let mut rng = Rng(seed);
        let (mut accepted, mut rejected_valid) = (0, 0);
        macro_rules! run {
            ($d:literal) => {{
                let l: [f64; $d] = lengths.clone().try_into().unwrap();
                let p = ArmProblem::new(obstacle_course(l), [0; $d]);
                for _ in 0..30_000 {
                    let s: [u16; $d] = std::array::from_fn(|_| rng.i(RES as i32) as u16);
                    let j = rng.i($d) as usize;
                    let mut t = s;
                    t[j] = (s[j] + 1) % RES;
                    if !(p.vertex_valid(&s) && p.vertex_valid(&t)) {
                        continue;
                    }
                    let dense = (1..64).all(|k| {
                        let mut x = s.map(|v| v as f64);
                        x[j] += k as f64 / 64.0;
                        p.valid_at(&x)
                    });
                    if p.edge_valid(&s, &t) {
                        accepted += 1;
                        assert!(dense, "certified edge {s:?} -> {t:?} collides between samples");
                    } else if dense {
                        rejected_valid += 1; // conservative margin: allowed
                    }
                }
            }};
        }
        if lengths.len() == 3 { run!(3) } else { run!(5) }
        assert!(accepted > 1000, "exercise many edges ({accepted})");
        // Conservatism should be rare, not the norm.
        assert!(rejected_valid * 10 < accepted, "too conservative: {rejected_valid} of {accepted}");
    }
}

#[test]
fn shallow_penetration_between_samples_is_rejected() {
    // Constructed counterexample to the old sampled edge check. 1 link,
    // 45° steps, r = 0.1, so 8 sub-samples per step at 5.625° spacing.
    // A point obstacle sits 0.09 beyond the tip at 2.8125°, exactly midway
    // between the first two samples: the swept link comes within 0.09 < r
    // (a collision), yet at both neighbouring samples the gap is ~0.104 > r.
    let mut spec = ArmSpec::new([1.0], 8);
    spec.link_radius = 0.1;
    let mid = (45.0f64 / 16.0).to_radians();
    spec.circles.push(Circle { center: [1.09 * mid.cos(), 1.09 * mid.sin()], radius: 0.0 });
    let p = ArmProblem::new(spec, [1]);
    assert_eq!(p.edge_samples(), [8]);
    assert!(p.vertex_valid(&[0]) && p.vertex_valid(&[1]), "endpoints are clear");
    assert!(!p.valid_at(&[0.0625]), "the intermediate configuration collides");
    assert!(p.valid_at(&[0.0]) && p.valid_at(&[0.125]), "both neighbouring samples look clear");
    assert!(!p.edge_valid(&[0], &[1]), "the certified edge check must reject the motion");
}

// ---- Sub-arm additive heuristic ----------------------------------------------

use lazystar::{Status, INFINITE};
use lazystar_domains::arm::SubArmHeuristic;

#[test]
fn sub_arm_is_a_relaxation() {
    // Full-arm validity must imply sub-arm validity, for vertices and for
    // motions of the sub-arm's joints (which relies on inherited edge
    // sub-interval counts).
    let p = ArmProblem::new(obstacle_course([0.7, 0.6, 0.5, 0.4, 0.3]), [0; 5]);
    let (s2, s3) = (p.sub_arm::<2>(), p.sub_arm::<3>());
    let mut rng = Rng(41);
    let (mut verts, mut edges) = (0, 0);
    for _ in 0..40_000 {
        let s: [u16; 5] = std::array::from_fn(|_| rng.i(RES as i32) as u16);
        if !p.vertex_valid(&s) {
            continue;
        }
        verts += 1;
        assert!(s2.vertex_valid(&[s[0], s[1]]) && s3.vertex_valid(&[s[0], s[1], s[2]]));
        let j = rng.i(3) as usize;
        let mut t = s;
        t[j] = (s[j] + 1) % RES;
        if p.vertex_valid(&t) && p.edge_valid(&s, &t) {
            edges += 1;
            assert!(s3.edge_valid(&[s[0], s[1], s[2]], &[t[0], t[1], t[2]]), "sub-arm rejected a valid full motion");
            if j < 2 {
                assert!(s2.edge_valid(&[s[0], s[1]], &[t[0], t[1]]));
            }
        }
    }
    assert!(verts > 5000 && edges > 2000, "({verts}, {edges})");
}

fn sub_arm_check<const K: usize>(seed: u64) -> (u64, u64) {
    let base = ArmProblem::new(obstacle_course([0.8, 0.7, 0.6, 0.5]), [0; 4]);
    let mut seed = seed;
    let mut s = Searcher::new();
    let (mut plain_exp, mut sub_exp, mut compared) = (0, 0, 0);
    for _ in 0..12 {
        let (Some(a), Some(b)) = (base.sample_valid(&mut seed, 9999), base.sample_valid(&mut seed, 9999)) else { continue };
        let mut p = base.clone();
        p.set_goal(b);
        let guided = SubArmHeuristic::<4, K>::new(&p, a);
        // Dominance and consistency on random valid edges near the query.
        let mut rng = Rng(seed);
        for _ in 0..300 {
            let x: [u16; 4] = std::array::from_fn(|_| rng.i(RES as i32) as u16);
            if !p.vertex_valid(&x) {
                continue;
            }
            let hx = guided.heuristic(&x);
            assert!(hx >= p.heuristic(&x), "must dominate weighted Manhattan");
            let mut out = Vec::new();
            p.successors(&x, &mut out);
            for (y, c) in out {
                if hx != INFINITE && p.vertex_valid(&y) && p.edge_valid(&x, &y) {
                    let hy = guided.heuristic(&y);
                    assert!(hy != INFINITE && hx <= c + hy, "inconsistent: h(x)={hx} > {c} + h(y)={hy}");
                }
            }
        }
        let cfg = Config::lazy().with_max_expansions(400_000);
        let plain = s.solve(&p, a, &cfg);
        let sub = s.solve(&guided, a, &cfg);
        if plain.status == Status::Found && sub.status == Status::Found {
            assert_eq!(plain.cost, sub.cost, "both optimal");
            assert!(p.verify_path(&sub.path, 2));
            plain_exp += plain.stats.expansions;
            sub_exp += sub.stats.expansions;
            compared += 1;
        }
        if plain.status == Status::Found {
            assert_eq!(sub.status, Status::Found, "sub-arm search must not lose a path");
        }
        if sub.status == Status::NoPath {
            assert_ne!(plain.status, Status::Found, "sub-arm NoPath must be a real proof");
        }
    }
    assert!(compared >= 4, "exercise solvable queries ({compared})");
    (plain_exp, sub_exp)
}

#[test]
fn sub_arm_heuristic_is_admissible_consistent_and_stronger() {
    let (p2, s2) = sub_arm_check::<2>(5);
    let (p3, s3) = sub_arm_check::<3>(5);
    assert_eq!(p2, p3, "same queries, so plain search must be identical (determinism)");
    assert!(s2 <= p2 && s3 <= s2, "expansions: plain {p2}, K=2 {s2}, K=3 {s3}");
}

#[test]
fn sub_arm_proves_impossible_queries_instantly() {
    // Point posts at 90° and 270°, 0.5 from the base, trap link 0 in one
    // half-plane. Going from 0° to 180° is impossible. Plain A* must
    // exhaust the whole reachable component to prove it; the K = 1
    // heuristic proves it before the first expansion.
    let mut spec = ArmSpec::new([1.0, 0.8, 0.6], RES);
    spec.circles.push(Circle { center: [0.0, 0.5], radius: 0.0 });
    spec.circles.push(Circle { center: [0.0, -0.5], radius: 0.0 });
    let (start, goal) = ([0, STRAIGHT, STRAIGHT], [RES / 2, STRAIGHT, STRAIGHT]);
    let p = ArmProblem::new(spec, goal);
    assert!(p.vertex_valid(&start) && p.vertex_valid(&goal));
    let mut s = Searcher::new();
    let plain = s.solve(&p, start, &Config::lazy());
    let guided = SubArmHeuristic::<3, 1>::new(&p, start);
    let sub = s.solve(&guided, start, &Config::lazy());
    assert_eq!(plain.status, Status::NoPath);
    assert_eq!(sub.status, Status::NoPath);
    assert_eq!(sub.stats.expansions, 0);
    assert!(plain.stats.expansions > 10_000, "plain search had to exhaust ({})", plain.stats.expansions);
}

// ---- Cheaper sub-arm heuristic: exactness under every option ------------------

use lazystar::Cost;
use lazystar_domains::arm::SubArmOptions;

/// Brute-force Dijkstra over the whole sub-arm space (dense, 72^K).
fn sub_dijkstra<const K: usize>(sub: &ArmProblem<K>, root: [u16; K]) -> Vec<Cost> {
    use std::cmp::Reverse;
    let res = RES as usize;
    let idx = |s: &[u16; K]| s.iter().rev().fold(0usize, |a, &v| a * res + v as usize);
    let mut dist = vec![INFINITE; res.pow(K as u32)];
    if !sub.vertex_valid(&root) {
        return dist;
    }
    let mut pq = std::collections::BinaryHeap::new();
    dist[idx(&root)] = 0;
    pq.push(Reverse((0, root)));
    let mut buf = Vec::new();
    while let Some(Reverse((d, s))) = pq.pop() {
        if d > dist[idx(&s)] {
            continue;
        }
        buf.clear();
        sub.successors(&s, &mut buf);
        for &(n, w) in &buf {
            if d + w < dist[idx(&n)] && sub.vertex_valid(&n) && sub.edge_valid(&s, &n) {
                dist[idx(&n)] = d + w;
                pq.push(Reverse((d + w, n)));
            }
        }
    }
    dist
}

fn exact_for<const K: usize>(p: &ArmProblem<4>, start: [u16; 4]) {
    let res = RES as usize;
    let idx = |s: &[u16; K]| s.iter().rev().fold(0usize, |a, &v| a * res + v as usize);
    let sub = p.sub_arm::<K>();
    let to_goal = sub_dijkstra::<K>(&sub, std::array::from_fn(|i| p.goal()[i]));
    let from_start = sub_dijkstra::<K>(&sub, std::array::from_fn(|i| start[i]));
    let mut rng = Rng(77 + K as u64);
    let probes: Vec<[u16; 4]> = (0..4000).map(|_| std::array::from_fn(|_| rng.i(RES as i32) as u16)).collect();
    for hierarchical in [false, true] {
        for lazy_edges in [false, true] {
            let h = SubArmHeuristic::<4, K>::with_options(p, start, SubArmOptions { hierarchical, lazy_edges });
            let (mut exact, mut pruned) = (0, 0);
            for s in &probes {
                let x: [u16; K] = std::array::from_fn(|i| s[i]);
                let (got, truth) = (h.sub_distance(s), to_goal[idx(&x)]);
                if from_start[idx(&x)] != INFINITE {
                    assert_eq!(got, truth, "K={K} h={hierarchical} lazy={lazy_edges} at {x:?}");
                    exact += 1;
                } else {
                    // Unreachable from the start: never on a forward path, so
                    // the early-out may answer INFINITE; any finite answer
                    // must still be exact.
                    assert!(got == truth || got == INFINITE);
                    pruned += 1;
                }
            }
            assert!(exact > 500, "exercise reachable states ({exact}, {pruned})");
        }
    }
}

#[test]
fn sub_arm_distances_exact_under_all_options() {
    let base = ArmProblem::new(obstacle_course([0.8, 0.7, 0.6, 0.5]), [0; 4]);
    let mut seed = 19u64;
    let (start, goal) = (base.sample_valid(&mut seed, 9999).unwrap(), base.sample_valid(&mut seed, 9999).unwrap());
    let mut p = base.clone();
    p.set_goal(goal);
    exact_for::<2>(&p, start);
    exact_for::<3>(&p, start);
}

// ---- Smoothness: turn penalty and shortcut smoothing --------------------------

use lazystar_domains::smooth::{count_turns, TurnPenalty};

#[test]
fn segment_check_is_sound_for_multi_joint_motions() {
    // Every accepted straight segment must survive dense uninflated sampling.
    let p = ArmProblem::new(obstacle_course([0.7, 0.6, 0.5, 0.4, 0.3]), [0; 5]);
    let mut rng = Rng(5);
    let (mut accepted, mut tried) = (0, 0);
    for _ in 0..4000 {
        let a: [u16; 5] = std::array::from_fn(|_| rng.i(RES as i32) as u16);
        if !p.vertex_valid(&a) {
            continue;
        }
        let b: [u16; 5] = std::array::from_fn(|j| ((a[j] as i32 + rng.i(13) - 6).rem_euclid(RES as i32)) as u16);
        if !p.vertex_valid(&b) {
            continue;
        }
        tried += 1;
        let (fa, fb) = (a.map(f64::from), b.map(f64::from));
        if p.segment_valid(&fa, &fb) {
            accepted += 1;
            for k in 1..200 {
                let t = k as f64 / 200.0;
                let x: [f64; 5] = std::array::from_fn(|j| {
                    let mut d = fb[j] - fa[j];
                    d -= RES as f64 * (d / RES as f64).round();
                    fa[j] + d * t
                });
                assert!(p.valid_at(&x), "accepted segment {a:?} -> {b:?} collides at t={t}");
            }
        }
    }
    assert!(accepted > 100 && accepted < tried, "({accepted} of {tried})");
}

#[test]
fn shortcut_keeps_paths_valid_and_cuts_segments() {
    let base = ArmProblem::new(obstacle_course([1.0, 0.8, 0.6]), [0; 3]);
    let mut seed = 23u64;
    let (mut before, mut after) = (0, 0);
    for _ in 0..10 {
        let (a, b) = (base.sample_valid(&mut seed, 9999).unwrap(), base.sample_valid(&mut seed, 9999).unwrap());
        let mut p = base.clone();
        p.set_goal(b);
        let sol = Searcher::new().solve(&p, a, &Config::lazy());
        if !sol.found() {
            continue;
        }
        let smooth = p.shortcut(&sol.path);
        assert_eq!(smooth.first(), Some(&a.map(f64::from)));
        assert_eq!(smooth.last(), Some(&b.map(f64::from)));
        for w in smooth.windows(2) {
            let single = w[0].iter().zip(&w[1]).filter(|(x, y)| x != y).count() == 1;
            assert!(single || p.segment_valid(&w[0], &w[1]), "unchecked shortcut segment");
        }
        before += sol.path.len() - 1;
        after += smooth.len() - 1;
    }
    assert!(after * 3 < before, "shortcutting should remove most segments ({after} of {before})");
}

#[test]
fn turn_penalty_is_optimal_for_its_cost_and_reduces_turns() {
    let base = ArmProblem::new(obstacle_course([1.0, 0.8, 0.6]), [0; 3]);
    let mut seed = 29u64;
    let (mut turns_plain, mut turns_smooth, mut n) = (0, 0, 0);
    for _ in 0..8 {
        let (a, b) = (base.sample_valid(&mut seed, 9999).unwrap(), base.sample_valid(&mut seed, 9999).unwrap());
        let mut p = base.clone();
        p.set_goal(b);
        let plain = Searcher::new().solve(&p, a, &Config::lazy());
        if !plain.found() {
            continue;
        }
        let label = |x: &[u16; 3], y: &[u16; 3]| p.move_label(x, y);
        let penalty = 15;
        let tp = TurnPenalty::new(&p, 6, penalty, label);
        let smooth = Searcher::new().solve(&tp, tp.start(a), &Config::lazy());
        assert!(smooth.found());
        let spath: Vec<[u16; 3]> = smooth.path.iter().map(|s| s.0).collect();
        let (tp_plain, tp_smooth) = (count_turns(&plain.path, label), count_turns(&spath, label));
        // Optimal for (cost + penalty·turns): never worse than the plain path
        // scored the same way, and never shorter than the plain optimum.
        let score = |cost: u32, turns: usize| cost + penalty * turns as u32;
        assert_eq!(smooth.cost, score(smooth.cost - penalty * tp_smooth as u32, tp_smooth));
        assert!(smooth.cost <= score(plain.cost, tp_plain));
        assert!(smooth.cost - penalty * tp_smooth as u32 >= plain.cost);
        assert!(p.verify_path(&spath, 2));
        turns_plain += tp_plain;
        turns_smooth += tp_smooth;
        n += 1;
    }
    assert!(n >= 5 && turns_smooth * 2 < turns_plain, "turns {turns_smooth} vs {turns_plain}");
}
