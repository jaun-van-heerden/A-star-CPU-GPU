//! 2D occupancy grid (AGV warehouse floors).

use crate::spatial::SpatialGraph;
use lazystar::Cost;

/// Cost of a straight move (fixed-point ×10).
pub const STRAIGHT: Cost = 10;
/// Cost of a diagonal move (≈ 10·√2).
pub const DIAGONAL: Cost = 14;

/// Neighbourhood.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connectivity {
    /// N/E/S/W.
    Four,
    /// Plus diagonals; corner cutting is not allowed.
    Eight,
}

/// Row-major occupancy grid. Cell id = `y * width + x`.
#[derive(Clone, Debug)]
pub struct Grid2D {
    width: u32,
    height: u32,
    blocked: Vec<bool>,
    conn: Connectivity,
}

impl Grid2D {
    /// All-free grid.
    pub fn new(width: u32, height: u32, conn: Connectivity) -> Self {
        assert!(width > 0 && height > 0);
        Grid2D { width, height, blocked: vec![false; (width * height) as usize], conn }
    }

    /// Parse rows of text: `#` or `@` = blocked, anything else = free.
    /// Leading/trailing blank lines and indentation are ignored.
    pub fn from_ascii(text: &str, conn: Connectivity) -> Self {
        let rows: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let height = rows.len() as u32;
        let width = rows.iter().map(|r| r.chars().count()).max().unwrap_or(0) as u32;
        let mut g = Grid2D::new(width, height, conn);
        for (y, row) in rows.iter().enumerate() {
            for (x, ch) in row.chars().enumerate() {
                if ch == '#' || ch == '@' {
                    g.set_blocked(x as u32, y as u32, true);
                }
            }
        }
        g
    }

    /// Width in cells.
    pub fn width(&self) -> u32 {
        self.width
    }
    /// Height in cells.
    pub fn height(&self) -> u32 {
        self.height
    }
    /// Cell id of `(x, y)`.
    #[inline]
    pub fn cell(&self, x: u32, y: u32) -> u32 {
        debug_assert!(x < self.width && y < self.height);
        y * self.width + x
    }
    /// `(x, y)` of a cell id.
    #[inline]
    pub fn coords(&self, cell: u32) -> (u32, u32) {
        (cell % self.width, cell / self.width)
    }
    /// Block or free a cell.
    pub fn set_blocked(&mut self, x: u32, y: u32, blocked: bool) {
        let c = self.cell(x, y) as usize;
        self.blocked[c] = blocked;
    }
    /// Compass label of a move for [`TurnPenalty`](crate::smooth::TurnPenalty)
    /// (`0..8`, E then counter-clockwise); `None` for waiting. Use `labels = 8`.
    pub fn move_label(&self, from: u32, to: u32) -> Option<u8> {
        if from == to {
            return None;
        }
        let (a, b) = (self.coords(from), self.coords(to));
        let dx = (b.0 as i64 - a.0 as i64).signum();
        let dy = (b.1 as i64 - a.1 as i64).signum();
        const DIRS: [(i64, i64); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
        DIRS.iter().position(|&d| d == (dx, dy)).map(|i| i as u8)
    }

    #[inline]
    fn free_xy(&self, x: i64, y: i64) -> bool {
        x >= 0 && y >= 0 && x < self.width as i64 && y < self.height as i64 && !self.blocked[(y * self.width as i64 + x) as usize]
    }
}

impl SpatialGraph for Grid2D {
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
        let (x, y) = self.coords(cell);
        let (x, y) = (x as i64, y as i64);
        const ORTHO: [(i64, i64); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        const DIAG: [(i64, i64); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
        for (dx, dy) in ORTHO {
            if self.free_xy(x + dx, y + dy) {
                f(((y + dy) * self.width as i64 + x + dx) as u32, STRAIGHT);
            }
        }
        if self.conn == Connectivity::Eight {
            for (dx, dy) in DIAG {
                // No corner cutting: both orthogonal cells must be free.
                if self.free_xy(x + dx, y + dy) && self.free_xy(x + dx, y) && self.free_xy(x, y + dy) {
                    f(((y + dy) * self.width as i64 + x + dx) as u32, DIAGONAL);
                }
            }
        }
    }

    fn wait_cost(&self) -> Cost {
        STRAIGHT
    }

    fn min_tick_cost(&self) -> Cost {
        STRAIGHT
    }

    fn max_step_cost(&self) -> Cost {
        match self.conn {
            Connectivity::Four => STRAIGHT,
            Connectivity::Eight => DIAGONAL,
        }
    }

    fn footprint(&self, cell: u32, radius: u32, out: &mut Vec<u32>) {
        let (x, y) = self.coords(cell);
        let r = radius as i64;
        for yy in (y as i64 - r).max(0)..=(y as i64 + r).min(self.height as i64 - 1) {
            for xx in (x as i64 - r).max(0)..=(x as i64 + r).min(self.width as i64 - 1) {
                out.push((yy * self.width as i64 + xx) as u32);
            }
        }
    }

    #[inline]
    fn distance_lower_bound(&self, a: u32, b: u32) -> Cost {
        let (ax, ay) = self.coords(a);
        let (bx, by) = self.coords(b);
        let dx = ax.abs_diff(bx);
        let dy = ay.abs_diff(by);
        match self.conn {
            Connectivity::Four => STRAIGHT * (dx + dy),
            Connectivity::Eight => DIAGONAL * dx.min(dy) + STRAIGHT * (dx.max(dy) - dx.min(dy)),
        }
    }
}
