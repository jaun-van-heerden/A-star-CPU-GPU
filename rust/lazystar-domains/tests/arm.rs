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
