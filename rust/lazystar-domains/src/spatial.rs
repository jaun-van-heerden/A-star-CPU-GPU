//! Spatial graphs: the shared substrate of the AGV (2D) and drone (3D)
//! domains.

use lazystar::{Cost, Problem, INFINITE};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// A finite, undirected, weighted graph of cells.
pub trait SpatialGraph {
    /// Number of cells; cell ids are `0..num_cells()`.
    fn num_cells(&self) -> usize;
    /// Whether `cell` is traversable.
    fn is_free(&self, cell: u32) -> bool;
    /// Call `f(neighbour, cost)` for every free neighbour of `cell`.
    /// Must be symmetric: `b ∈ N(a)` with cost `c` iff `a ∈ N(b)` with cost `c`.
    /// Callback style, so callers need no scratch buffer [NFR-2].
    fn for_each_neighbor<F: FnMut(u32, Cost)>(&self, cell: u32, f: F);
    /// Cost of waiting in place for one tick (space-time planning).
    fn wait_cost(&self) -> Cost;
    /// Largest cost of a single move (used to bound steps-to-goal).
    fn max_step_cost(&self) -> Cost;
    /// Smallest cost of a single tick, moving or waiting (used to bound the
    /// cost of time that must pass).
    fn min_tick_cost(&self) -> Cost;
    /// Push every cell within Chebyshev distance `radius` of `cell`
    /// (including `cell`, free or not). Used for agent separation.
    fn footprint(&self, cell: u32, radius: u32, out: &mut Vec<u32>);
    /// Admissible, consistent lower bound on travel cost from `a` to `b`.
    fn distance_lower_bound(&self, a: u32, b: u32) -> Cost;
}

/// Exact travel cost from every cell to `goal`, by backward Dijkstra
/// ([`INFINITE`] where unreachable). Graphs are symmetric, so this is also
/// cost-to-go.
pub fn distance_field<G: SpatialGraph + ?Sized>(graph: &G, goal: u32) -> Vec<Cost> {
    let mut dist = vec![INFINITE; graph.num_cells()];
    if !graph.is_free(goal) {
        return dist;
    }
    let mut pq = BinaryHeap::new();
    dist[goal as usize] = 0;
    pq.push(Reverse((0, goal)));
    while let Some(Reverse((d, c))) = pq.pop() {
        if d > dist[c as usize] {
            continue;
        }
        graph.for_each_neighbor(c, |n, w| {
            let nd = d + w;
            if nd < dist[n as usize] {
                dist[n as usize] = nd;
                pq.push(Reverse((nd, n)));
            }
        });
    }
    dist
}

/// Reverse Resumable A* (Silver 2005): exact cost-to-`goal`, computed lazily.
///
/// A backward A* runs from `goal` towards `target` (normally the agent's
/// start), guided by [`SpatialGraph::distance_lower_bound`]. Querying a cell
/// that is not yet settled resumes the search until it is. The heuristic is
/// consistent, so every settled distance is exact whichever cell was asked
/// for. Only the region the forward search actually touches is computed,
/// unlike [`distance_field`], which settles every cell.
#[derive(Clone, Debug)]
pub struct ResumableDistance {
    target: u32,
    g: Vec<Cost>,
    closed: Vec<bool>,
    open: BinaryHeap<Reverse<(Cost, Cost, u32)>>,
    expansions: u64,
}

impl ResumableDistance {
    /// Start a backward search from `goal`, aimed at `target`.
    pub fn new<G: SpatialGraph + ?Sized>(graph: &G, goal: u32, target: u32) -> Self {
        let n = graph.num_cells();
        let mut r = ResumableDistance { target, g: vec![INFINITE; n], closed: vec![false; n], open: BinaryHeap::new(), expansions: 0 };
        if graph.is_free(goal) {
            r.g[goal as usize] = 0;
            r.open.push(Reverse((graph.distance_lower_bound(goal, target), 0, goal)));
        }
        r
    }

    /// Exact travel cost from `cell` to the goal ([`INFINITE`] if unreachable).
    pub fn distance<G: SpatialGraph + ?Sized>(&mut self, graph: &G, cell: u32) -> Cost {
        if self.closed[cell as usize] {
            return self.g[cell as usize];
        }
        let ResumableDistance { target, g, closed, open, expansions } = self;
        while let Some(Reverse((_, gc, c))) = open.pop() {
            if closed[c as usize] || gc > g[c as usize] {
                continue;
            }
            closed[c as usize] = true;
            *expansions += 1;
            graph.for_each_neighbor(c, |n, w| {
                let ng = gc + w;
                if ng < g[n as usize] {
                    g[n as usize] = ng;
                    open.push(Reverse((ng + graph.distance_lower_bound(n, *target), ng, n)));
                }
            });
            if c == cell {
                return gc;
            }
        }
        INFINITE
    }

    /// Cells settled so far (work done).
    pub fn expansions(&self) -> u64 {
        self.expansions
    }
}

/// Single-agent shortest path on a spatial graph, with no time dimension.
pub struct StaticPath<'a, G: ?Sized> {
    /// The graph.
    pub graph: &'a G,
    /// Goal cell.
    pub goal: u32,
}

impl<G: SpatialGraph + ?Sized> Problem for StaticPath<'_, G> {
    type State = u32;

    #[inline]
    fn successors(&self, s: &u32, out: &mut Vec<(u32, Cost)>) {
        self.graph.for_each_neighbor(*s, |n, c| out.push((n, c)))
    }
    #[inline]
    fn heuristic(&self, s: &u32) -> Cost {
        self.graph.distance_lower_bound(*s, self.goal)
    }
    #[inline]
    fn is_goal(&self, s: &u32) -> bool {
        *s == self.goal
    }
    #[inline]
    fn vertex_valid(&self, s: &u32) -> bool {
        self.graph.is_free(*s)
    }
    #[inline]
    fn dense_capacity(&self) -> Option<usize> {
        Some(self.graph.num_cells())
    }
    #[inline]
    fn dense_index(&self, s: &u32) -> usize {
        *s as usize
    }
}
