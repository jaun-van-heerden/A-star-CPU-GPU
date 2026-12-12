//! Where does the sub-arm heuristic's time go? (temporary probe)
use lazystar::{Config, Cost, Problem, Searcher};
use lazystar_domains::arm::{ArmProblem, ArmSpec, ArmState, Circle, SubArmHeuristic, SubArmOptions, Wall};
use std::cell::Cell;
use std::time::Instant;

fn course<const D: usize>(lengths: [f64; D]) -> ArmSpec<D> {
    let mut spec = ArmSpec::new(lengths, 72);
    let k = lengths.iter().sum::<f64>() / 2.4;
    spec.circles.push(Circle { center: [1.2 * k, 1.0 * k], radius: 0.3 * k });
    spec.circles.push(Circle { center: [-k, -1.1 * k], radius: 0.25 * k });
    spec.circles.push(Circle { center: [1.6 * k, -0.2 * k], radius: 0.2 * k });
    spec.walls.push(Wall { a: [-0.2 * k, 1.6 * k], b: [-1.6 * k, 0.6 * k], half_width: 0.05 });
    spec.walls.push(Wall { a: [0.6 * k, -k], b: [1.8 * k, -0.6 * k], half_width: 0.05 });
    spec
}

/// Counts heuristic queries whose first K joints are invalid in the sub-arm.
struct Count<'a, const D: usize, const K: usize> { h: &'a SubArmHeuristic<'a, D, K>, sub: ArmProblem<K>, queries: Cell<u64>, invalid: Cell<u64> }
impl<const D: usize, const K: usize> Problem for Count<'_, D, K> {
    type State = ArmState<D>;
    fn successors(&self, s: &Self::State, o: &mut Vec<(Self::State, Cost)>) { self.h.successors(s, o) }
    fn heuristic(&self, s: &Self::State) -> Cost {
        self.queries.set(self.queries.get() + 1);
        if !self.sub.vertex_valid(&std::array::from_fn(|i| s[i])) { self.invalid.set(self.invalid.get() + 1); }
        self.h.heuristic(s)
    }
    fn is_goal(&self, s: &Self::State) -> bool { self.h.is_goal(s) }
    fn vertex_valid(&self, s: &Self::State) -> bool { self.h.vertex_valid(s) }
    fn edge_valid(&self, a: &Self::State, b: &Self::State) -> bool { self.h.edge_valid(a, b) }
}

fn run<const D: usize>(l: [f64; D], n: usize, opts: SubArmOptions) {
    let base = ArmProblem::new(course(l), [0; D]);
    let mut seed = 2026u64 ^ D as u64;
    let qs: Vec<_> = (0..n).map(|_| (base.sample_valid(&mut seed, 100_000).unwrap(), base.sample_valid(&mut seed, 100_000).unwrap())).collect();
    let mut s = Searcher::new();
    let (mut t, mut sub, mut q, mut inv, mut solved) = (0.0, 0u64, 0u64, 0u64, 0);
    for &(a, b) in &qs {
        let mut p = base.clone(); p.set_goal(b);
        let t0 = Instant::now();
        let h = SubArmHeuristic::<D, 3>::with_options(&p, a, opts);
        let c = Count { h: &h, sub: p.sub_arm::<3>(), queries: Cell::new(0), invalid: Cell::new(0) };
        let sol = s.solve(&c, a, &Config::lazy().with_max_expansions(300_000));
        t += t0.elapsed().as_secs_f64() * 1e3;
        sub += h.sub_expansions(); q += c.queries.get(); inv += c.invalid.get(); solved += sol.found() as u32;
    }
    let n = n as f64;
    println!("D={D} hier={} lazy={}: solved", opts.hierarchical, opts.lazy_edges); print!("   solved {solved}/{} | mean {:.1} ms | sub-arm states {:.0} | h queries {:.0} | of which sub-invalid {:.0} ({:.0}%)",
        qs.len(), t / n, sub as f64 / n, q as f64 / n, inv as f64 / n, 100.0 * inv as f64 / q.max(1) as f64);
}
fn main() {
    for (h, l) in [(false, false), (false, true), (true, false), (true, true)] {
        let o = SubArmOptions { hierarchical: h, lazy_edges: l };
        run([0.7, 0.6, 0.5, 0.4, 0.3], 24, o);
        run([0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25], 24, o);
    }
}
