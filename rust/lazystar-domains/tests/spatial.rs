//! Static grid / voxel planning cross-checked against an exact distance field.

use lazystar::{solve, Config, Status};
use lazystar_domains::grid2d::{Connectivity, Grid2D};
use lazystar_domains::spatial::{distance_field, SpatialGraph, StaticPath};
use lazystar_domains::voxel3d::Voxel3D;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

#[test]
fn grid_optimal_vs_distance_field() {
    let mut rng = Rng(21);
    let mut solved = 0;
    for conn in [Connectivity::Four, Connectivity::Eight] {
        for _ in 0..150 {
            let mut g = Grid2D::new(30, 20, conn);
            for y in 0..20 {
                for x in 0..30 {
                    g.set_blocked(x, y, rng.below(100) < 28);
                }
            }
            g.set_blocked(0, 0, false);
            let goal = g.cell(29, 19);
            let truth = distance_field(&g, goal)[0];
            let sol = solve(&StaticPath { graph: &g, goal }, 0, &Config::default());
            if truth == lazystar::INFINITE {
                assert_eq!(sol.status, Status::NoPath);
            } else {
                assert_eq!(sol.cost, truth, "{conn:?}");
                solved += 1;
            }
        }
    }
    assert!(solved > 100);
}

#[test]
fn grid_from_ascii_and_no_corner_cutting() {
    let g = Grid2D::from_ascii(
        "
        ..#
        .#.
        ...
        ",
        Connectivity::Eight,
    );
    assert_eq!((g.width(), g.height()), (3, 3));
    let mut nb = Vec::new();
    g.for_each_neighbor(g.cell(0, 0), |c, _| nb.push(c));
    // (1,1) is blocked; the diagonal past it is not allowed.
    assert_eq!(nb, vec![g.cell(1, 0), g.cell(0, 1)]);
    let sol = solve(&StaticPath { graph: &g, goal: g.cell(2, 2) }, g.cell(0, 0), &Config::default());
    assert_eq!(sol.cost, 40);
}

#[test]
fn voxel_optimal_vs_distance_field() {
    let mut rng = Rng(5);
    let mut solved = 0;
    for _ in 0..40 {
        let mut v = Voxel3D::new(10, 9, 8);
        for z in 0..8 {
            for y in 0..9 {
                for x in 0..10 {
                    v.set_blocked(x, y, z, rng.below(100) < 25);
                }
            }
        }
        v.set_blocked(0, 0, 0, false);
        let goal = v.cell(9, 8, 7);
        let truth = distance_field(&v, goal)[0];
        let sol = solve(&StaticPath { graph: &v, goal }, 0, &Config::default());
        if truth != lazystar::INFINITE {
            assert_eq!(sol.cost, truth);
            solved += 1;
        }
    }
    assert!(solved > 20);
}

#[test]
fn voxel_neighbourhood_is_symmetric() {
    let mut v = Voxel3D::new(5, 5, 5);
    v.set_blocked(2, 2, 2, true);
    v.set_blocked(1, 2, 3, true);
    for c in 0..v.num_cells() as u32 {
        v.for_each_neighbor(c, |n, w| {
            let mut back = None;
            v.for_each_neighbor(n, |m, w2| {
                if m == c {
                    back = Some(w2)
                }
            });
            assert_eq!(back, Some(w), "{c} -> {n}");
        });
    }
}

#[test]
fn resumable_distance_is_exact_and_lazy() {
    use lazystar_domains::spatial::ResumableDistance;
    let mut rng = Rng(77);
    let mut g = Grid2D::new(60, 60, Connectivity::Eight);
    for y in 0..60 {
        for x in 0..60 {
            g.set_blocked(x, y, rng.below(100) < 25);
        }
    }
    let (goal, start) = (g.cell(59, 59), g.cell(0, 0));
    g.set_blocked(59, 59, false);
    g.set_blocked(0, 0, false);
    let full = distance_field(&g, goal);
    let mut rra = ResumableDistance::new(&g, goal, start);
    // Querying only the start touches a fraction of the map...
    assert_eq!(rra.distance(&g, start), full[start as usize]);
    let after_start = rra.expansions();
    assert!(after_start < g.num_cells() as u64);
    // ...and arbitrary later queries (resumed) are still exact.
    for c in (0..g.num_cells() as u32).step_by(7) {
        assert_eq!(rra.distance(&g, c), full[c as usize], "cell {c}");
    }
}
