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
