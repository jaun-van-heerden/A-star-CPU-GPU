# lazystar — Requirements

Status: v1 baseline · Owner: project maintainers

## 1. Purpose

Replace the separate per-domain Python planners with a single general-purpose
graph-search engine. That engine is A* over arbitrary discrete state spaces,
with lazy validity evaluation. The same engine has to serve:

| Domain | Example | State |
|---|---|---|
| Serial-link robot arm | 3–10 joint planar arm | joint index vector `[u16; D]` |
| AGV fleet | warehouse robots on a grid | `(cell, t)` (space-time) |
| Drone swarm | UAVs in a voxelised volume | `(voxel, t)` (space-time) |

## 2. Stakeholder goals

| ID | Goal |
|---|---|
| G1 | One search engine. Domains only describe their problem; they never fork the algorithm. |
| G2 | Correctness first: never return a path that violates a constraint the domain declared. |
| G3 | Predictable resource use, suitable for an onboard or real-time planner. |
| G4 | At least an order of magnitude faster than the current Python implementation. |

## 3. Domain analysis (drives the requirements)

| Property | Robot arm | AGV (space-time) | Drone swarm |
|---|---|---|---|
| Dimensionality | D joints (3–10+) | 2D + time | 3D + time |
| Branching factor | 2·D (axis moves) | 5 (4 moves + wait) | 27 (26 moves + wait) |
| Edge cost | non-uniform (per-joint weight) | uniform | 1 / √2 / √3 |
| **Validity cost** | **expensive** (FK + geometry) | cheap (table lookup) | cheap |
| Edge validity | swept motion between states | swap conflicts | swap / separation |
| Goal | one state | a cell, at any safe time | a voxel, at any safe time |
| Heuristic | weighted joint distance | exact static distance field | exact static distance field |
| State space | astronomically large, sparse | bounded × horizon | bounded × horizon |
| Best index | hash map | dense array | dense array |
| Multi-agent | no | yes | yes |

Consequences:

* The engine cannot assume a grid, a cost model, a goal shape or a heuristic. All
  of these are supplied by the domain.
* Validity cost varies by more than 1000× between domains, so *when* validity is
  evaluated must be a configuration choice.
* Bounded and unbounded state spaces need different node-index structures.

## 4. Functional requirements

| ID | Requirement | Verified by |
|---|---|---|
| FR-1 | The state is any `Copy + Eq + Hash` type. No heap allocation per state. | compile-time (trait bounds) |
| FR-2 | The domain supplies successors and a non-negative integer cost per edge. | `core::optimal_matches_dijkstra` |
| FR-3 | The goal is a predicate on the state, not a single state. | `spacetime::goal_waits_for_safe_parking` |
| FR-4 | The domain supplies the heuristic. With an admissible heuristic the result is optimal. With weight `w ≥ 1` the cost is `≤ w × optimal`. | `core::optimal_matches_dijkstra`, `core::weighted_within_bound` |
| FR-4b | A heuristic value of `INFINITE` marks a dead end, which is pruned. | `core::infinite_heuristic_prunes` |
| FR-5 | Validity is separate from successor generation: a **vertex** check and an **edge** check, either of which may be expensive. | `core::*` (random invalid edges) |
| FR-6 | The evaluation policy is selectable: **Eager** (check when generated) or **Lazy** (check when popped). In both, each vertex and each edge is checked **at most once** per query. | `core::checks_at_most_once`, `core::lazy_recovers_from_invalid_cheapest_edge` |
| FR-7 | Termination controls: a maximum expansion count and an optional time limit. The result reports `Found`, `NoPath`, `InvalidStart`, `ExpansionLimit` or `TimeLimit`. | `core::limits_and_statuses` |
| FR-8 | Deterministic: the same inputs give the same path and the same statistics. | `core::deterministic` |
| FR-9 | Statistics: expansions, generated nodes, pushes, stale pops, vertex checks, edge checks, peak open-list size, elapsed time. | `core::*` |
| FR-10 | A `Searcher` can be reused across queries without reallocating. | `core::searcher_reuse` |
| FR-11 | Bounded domains may opt into dense indexing with O(1) reset. | `core::dense_matches_hashed` |
| FR-12 | Space-time support: a wait action, a time horizon, vertex and swap (edge) reservations, and safe parking at the goal. | `spacetime::*` |
| FR-13 | Multi-agent prioritised planning built on FR-12, with an independent conflict checker. | `mapf::*` |
| FR-14 | Arm domain: N-link planar arm with capsule links; circle and wall obstacles of any size (including zero); joint limits; a fold limit for adjacent links; checking of swept motion between states; joint wrap-around; per-joint cost weights. | `arm::*` |
| FR-15 | 3D voxel domain: 26-connected with no corner cutting, and a configurable separation radius between agents. | `mapf::drone_swarm_conflict_free` |

### 4.1 Certified-region acceleration (v1.1)

Motivation: the dominant cost in high-D arm search is repeated validity
checking, and free space compresses well into axis-aligned boxes stretched
per axis. Measured upper bound: a median of 195 grid states per free box at
5 links and 585 at 7 links. Boxes of equal width per axis compress to 1, so
boxes must be anisotropic.

| ID | Requirement | Verified by |
|---|---|---|
| FR-16 | The core search crate is unchanged. Certification is a separate, domain-agnostic layer that works for **any dimension `D`** and any `Problem` whose states map to integer points in a `D`-box. | `git diff` of `lazystar/` is empty; `certify::*` tests at D = 2, 3, 4 on a synthetic domain |
| FR-17 | **Soundness.** A region the oracle declares `Free` must make every point of the *continuous* closed box valid. A region declared `Blocked` must make every grid point in the box invalid. The wrapper never contradicts the base problem. | `certify::wrapper_never_contradicts_base`, `arm::box_oracle_is_sound` |
| FR-18 | **Transparency.** Wrapping a problem changes neither the path nor the cost, under either evaluation policy. | `certify::identical_results`, `arm::certified_search_identical` |
| FR-19 | An edge is certified only when both endpoints lie in the same `Free` box. Boxes are convex, so the swept motion stays inside. Every other edge falls back to the base check. | `certify::*` |
| FR-20 | The tree refines lazily, only where queried. It has a minimum box volume and a node budget, so memory stays bounded. It can be reused across queries in the same environment. | `certify::budget_respected`, benchmark |
| FR-21 | Instrumentation reports vertices and edges certified, refuted and passed to the fallback, plus oracle calls and node count. | benchmark |

## 5. Non-functional requirements

| ID | Requirement | Verified by |
|---|---|---|
| NFR-1 | ≥ 1 M expansions/s single-threaded on a cheap-validity grid domain. The arm validity check must be ≥ 20× faster than the Python `ArmConfiguration.self_intersect`. | `examples/bench.rs`, `bench/py_compare.py` |
| NFR-2 | After warm-up, the inner loop allocates only when growing (amortised). Searcher buffers are retained across queries. | design review, FR-10 test |
| NFR-3 | The core crate has **no dependencies** and uses no `unsafe`. | `Cargo.toml`, `#![forbid(unsafe_code)]` |
| NFR-4 | Memory is O(nodes generated). Each node record is ≤ 24 bytes plus the state. | design review |
| NFR-5 | Optimality is cross-checked against brute-force Dijkstra on randomised instances. Every FR has at least one test. | test suite |
| NFR-6 | Stable Rust only, with no OS-specific code, so it can be cross-compiled for embedded Linux. | CI build |
| NFR-7 | The certification layer has no dependency other than the core, and uses no `unsafe`. When nothing certifies, its overhead must be measured and reported. | `Cargo.toml`, benchmark |

## 6. Out of scope for v1 (planned for later versions)

| Item | Reason / plan |
|---|---|
| Conflict-Based Search (optimal MAPF) | v2. It reuses the core as the low-level planner, with constraints expressed through `vertex_valid` / `edge_valid`. |
| Anytime search (ARA*) and incremental replanning (D* Lite) | v2. These need node reopening and edge-change notifications. |
| Spatial (3D) arm, kinodynamic constraints | v2 domain modules. The core is unaffected. |
| Python bindings (PyO3) | v2, so the existing animators can drive the Rust solver. |
| GPU / batched validity | Deferred. With native checks costing about 100 ns, batching is not yet the bottleneck. Revisit with profiling data. |
| Continuous planners (RRT, PRM) | A different algorithm family. |

## 7. Defects in the Python implementation that v1 must not repeat

| Python defect | Requirement that prevents it |
|---|---|
| A link folded back onto its parent is accepted (adjacent links are never tested; strict CCW misses collinear overlap) | FR-14 fold limit, plus distance-based checks |
| Motion between grid states is never checked | FR-14 swept-edge check |
| Point obstacles cannot be detected by the CCW test | FR-14 distance-based check with radius ≥ 0 |
| `3^D − 1` diagonal neighbourhood explodes at high D | Domain chooses its moves (arm uses 2·D) |
| Validity checks are repeated, or are evaluated for nodes that are never expanded | FR-6 |
