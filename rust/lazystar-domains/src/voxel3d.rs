//! 3D voxel volume (drone airspace).

use crate::spatial::SpatialGraph;
use lazystar::Cost;

/// Axis move cost (fixed-point ×10).
pub const AXIS: Cost = 10;
/// Face-diagonal move cost (≈ 10·√2).
pub const FACE: Cost = 14;
/// Corner-diagonal move cost (≈ 10·√3, rounded down so the octile bound
/// stays admissible).
pub const CORNER: Cost = 17;

/// 26-connected voxel grid. Cell id = `(z * ny + y) * nx + x`.
#[derive(Clone, Debug)]
pub struct Voxel3D {
    nx: u32,
    ny: u32,
    nz: u32,
    blocked: Vec<bool>,
    /// The 26 neighbour offsets with their costs.
    offsets: Vec<([i64; 3], Cost)>,
}

impl Voxel3D {
    /// All-free volume.
    pub fn new(nx: u32, ny: u32, nz: u32) -> Self {
        assert!(nx > 0 && ny > 0 && nz > 0);
        let mut offsets = Vec::with_capacity(26);
        for dz in -1i64..=1 {
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let k = (dx != 0) as u32 + (dy != 0) as u32 + (dz != 0) as u32;
                    if k > 0 {
                        offsets.push(([dx, dy, dz], [0, AXIS, FACE, CORNER][k as usize]));
                    }
                }
            }
        }
        Voxel3D { nx, ny, nz, blocked: vec![false; (nx * ny * nz) as usize], offsets }
    }
    /// Dimensions.
    pub fn dims(&self) -> (u32, u32, u32) {
        (self.nx, self.ny, self.nz)
    }
    /// Cell id of `(x, y, z)`.
    #[inline]
    pub fn cell(&self, x: u32, y: u32, z: u32) -> u32 {
        debug_assert!(x < self.nx && y < self.ny && z < self.nz);
        (z * self.ny + y) * self.nx + x
    }
    /// `(x, y, z)` of a cell id.
    #[inline]
    pub fn coords(&self, c: u32) -> (u32, u32, u32) {
        (c % self.nx, (c / self.nx) % self.ny, c / (self.nx * self.ny))
    }
    /// Block or free a voxel.
    pub fn set_blocked(&mut self, x: u32, y: u32, z: u32, blocked: bool) {
        let c = self.cell(x, y, z) as usize;
        self.blocked[c] = blocked;
    }
    #[inline]
    fn free_xyz(&self, p: [i64; 3]) -> bool {
        p[0] >= 0
            && p[1] >= 0
            && p[2] >= 0
            && p[0] < self.nx as i64
            && p[1] < self.ny as i64
            && p[2] < self.nz as i64
            && !self.blocked[((p[2] * self.ny as i64 + p[1]) * self.nx as i64 + p[0]) as usize]
    }
}

impl SpatialGraph for Voxel3D {
    fn num_cells(&self) -> usize {
        self.blocked.len()
    }

    #[inline]
    fn is_free(&self, cell: u32) -> bool {
        !self.blocked[cell as usize]
    }

    #[inline]
    fn for_each_neighbor<F: FnMut(u32, Cost)>(&self, cell: u32, mut f: F) {
        if self.blocked[cell as usize] {
            return; // blocked cells have no edges (keeps the graph symmetric)
        }
        let (x, y, z) = self.coords(cell);
        let p = [x as i64, y as i64, z as i64];
        'next: for &(d, cost) in &self.offsets {
            let q = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
            if !self.free_xyz(q) {
                continue;
            }
            // No corner cutting: every axis-aligned intermediate voxel spanned
            // by a diagonal move must be free.
            if cost != AXIS {
                for (mx, my, mz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)] {
                    let m = [d[0] * mx, d[1] * my, d[2] * mz];
                    if m != [0, 0, 0] && m != d && !self.free_xyz([p[0] + m[0], p[1] + m[1], p[2] + m[2]]) {
                        continue 'next;
                    }
                }
            }
            f(((q[2] * self.ny as i64 + q[1]) * self.nx as i64 + q[0]) as u32, cost);
        }
    }

    fn wait_cost(&self) -> Cost {
        AXIS
    }

    fn min_tick_cost(&self) -> Cost {
        AXIS
    }

    fn max_step_cost(&self) -> Cost {
        CORNER
    }

    fn footprint(&self, cell: u32, radius: u32, out: &mut Vec<u32>) {
        let (x, y, z) = self.coords(cell);
        let r = radius as i64;
        let rng = |c: u32, n: u32| (c as i64 - r).max(0)..=(c as i64 + r).min(n as i64 - 1);
        for zz in rng(z, self.nz) {
            for yy in rng(y, self.ny) {
                for xx in rng(x, self.nx) {
                    out.push(((zz * self.ny as i64 + yy) * self.nx as i64 + xx) as u32);
                }
            }
        }
    }

    #[inline]
    fn distance_lower_bound(&self, a: u32, b: u32) -> Cost {
        let (ax, ay, az) = self.coords(a);
        let (bx, by, bz) = self.coords(b);
        let mut d = [ax.abs_diff(bx), ay.abs_diff(by), az.abs_diff(bz)];
        d.sort_unstable();
        // 3D octile distance: corner moves, then face moves, then axis moves.
        CORNER * d[0] + FACE * (d[1] - d[0]) + AXIS * (d[2] - d[1])
    }
}
