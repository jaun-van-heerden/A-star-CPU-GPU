# lazystar

A generic A* engine with lazy validity evaluation, written in Rust. It comes
with domains for robot arms, AGV fleets (space-time) and drone swarms.

* [Requirements](docs/REQUIREMENTS.md): the domain analysis, plus FR/NFR IDs and how each is verified
* [Design](docs/DESIGN.md): architecture, the algorithm, and the ADRs
* [Benchmark results](bench/RESULTS.md)
* **Interactive demo** (`demo/`): the real engine compiled to WebAssembly (`lazystar-wasm`, no extra dependencies), with three tabs. *Robot arm*: lazy search, sub-arm heuristics, turn penalty and shortcut smoothing. *AGV fleet*: lifelong space-time planning. *Drone swarm*: 3D formation flight with separation. Build with `demo/build.sh`, then serve `demo/`.
* [Arm study](bench/ARM_STUDY.md): ground-truth classification of 300 arm queries (connected, disconnected or unknown)
* [Research survey](docs/RESEARCH.md): the literature behind the roadmap, with prioritised recommendations

```
lazystar/            core engine: Problem trait + Searcher (0 deps, no unsafe)
lazystar-certify/    optional, dimension-generic certified-box index (any Problem, any D)
lazystar-domains/    arm, grid2d, voxel3d, spacetime, mapf
  examples/bench.rs  benchmarks (NFR-1)
  tests/             domain verification
bench/py_compare.py  Python baseline for the arm collision check
```

## Quick start

```rust
use lazystar::{Config, Searcher};
use lazystar_domains::arm::{ArmProblem, ArmSpec, Circle};

let mut spec = ArmSpec::new([1.0, 0.8, 0.6], 72);          // 3 links, 5° steps
spec.circles.push(Circle { center: [1.2, 1.0], radius: 0.3 });
let problem = ArmProblem::new(spec, [10, 30, 40]);         // goal
let sol = Searcher::new().solve(&problem, [50, 36, 36], &Config::lazy());
```

To add a new domain, implement `lazystar::Problem`. To add a new space-time
substrate (a road graph, a hex grid, and so on), implement
`spatial::SpatialGraph`; space-time planning and MAPF then work unchanged.

```sh
cargo test                                   # 46 tests
cargo run --release --example bench          # all benchmark sections
cargo run --release --example bench arm agv  # selected sections only
python3 bench/py_compare.py                  # Python baseline (from the repo root: rust/bench/...)
```

## Verification status (v1)

| Requirement | Status | Evidence |
|---|---|---|
| FR-1 to FR-11 (core) | ✅ | 11 unit tests, including optimality vs brute-force Dijkstra on 300 random grids with random invalid edges, the at-most-once check counts, and lazy recovery from an invalid cheapest edge |
| FR-12/13/15 (space-time, MAPF, drones) | ✅ | 10 tests, including an independent conflict checker and heuristic admissibility vs blind Dijkstra |
| FR-14 (arm) | ✅ | 11 tests, including regressions for every Python defect in REQUIREMENTS §7 |
| NFR-1 throughput ≥ 1 M exp/s | ✅ | 4.7–5.8 M exp/s on grids up to 2048² |
| NFR-1 arm check ≥ 20× Python | ✅ | 90–340 ns vs 16–27 µs per check (**80–180×**), while doing more work |
| NFR-3 zero deps, no unsafe | ✅ | `lazystar/Cargo.toml`, `#![forbid(unsafe_code)]` |
| FR-16 to FR-21 (certified boxes) | ✅ | Core unchanged (`git diff` of `lazystar/` is empty). Generic tests at D = 2, 3, 4 on a synthetic domain. The arm oracle was probed at 600 points per `Free` box. Paths are identical with and without certification. |
| NFR-7 certification overhead | ⚠️ measured | 5–38% slower on sparse maps, 1.0–1.3× faster on cluttered maps (see `bench/RESULTS.md` §2, §2b) |

## What the benchmarks taught us

1. **Laziness scales with dimension.** At 3 links, lazy saves about 12% of
   checks. At 7 links, it saves 5× the checks and runs 4× faster.
2. **The space-time heuristic must understand time.** Adding a waiting lower
   bound cut AGV expansions 200×.
3. **Measure before optimising.** For drones, 95% of the time was the
   heuristic's precomputation, not the search. Lazy RRA* fixed it.
4. **High-D arms are limited by the heuristic, not the engine.** Optimal search
   solves only 2 of 12 random 5-link queries within 300 k expansions. Weighted
   A* gets to 5 of 12. This is the main open problem; see the roadmap.
7. **The sub-arm heuristic is the biggest high-D win so far.** Exact
   distances for the first K = 3 links, plus weighted Manhattan for the
   rest, let optimal search solve 60% more 5- and 7-link queries. With
   w = 2 it solves 91–92% of connected queries at about 1.04× optimal
   cost, beating w = 5 on both count and path quality. Its own sub-arm
   search is now the main cost (arm study).
6. **Benchmark hygiene changes the story.** On 300 classified queries (arm
   study), 70% of 5-link and 38% of 7-link queries are connected. Optimal
   lazy A* solves about half of those, and w = 5 solves about 90%. A* spends
   its checks at the obstacle boundary (0% certifiable at 7 links), so
   clearance certificates are dropped for arms. The study also caught an
   unsound swept-edge check, now fixed and proven conservative.
5. **Native collision checks are no longer the bottleneck.** Profiling shows
   64–81% of arm search time goes to the open list and hash map. Certified
   boxes (a general D-dimensional index) are sound and transparent, but they
   only pay on cluttered maps (up to 1.3×), because they can only remove
   check time.

## Roadmap (v2 candidates)

* **High-D arm search:** a better heuristic. The certified-box graph can
  provide a coarse plan or distance field, and bidirectional search and
  coarse-to-fine resolution are options. Plus a `NoPath` vs budget-out
  breakdown to tell disconnected C-space apart from search difficulty.
* **Search bookkeeping** (the measured bottleneck): a bucket/radix queue for
  small integer `f` values, and fewer duplicate lazy entries.
* **Obstacle index (ESDF/BVH):** makes check and oracle cost independent of
  obstacle count.
* **CBS** for optimal and complete MAPF. It reuses this core as the low-level
  planner.
* **Anytime (ARA\*) and incremental (D\* Lite)** search, for replanning on board.
* **PyO3 bindings**, so the existing Python animators can drive the Rust solver.
* **3D spatial arm** domain.
