# lazystar — Design

Traces to [REQUIREMENTS.md](REQUIREMENTS.md). Requirement IDs appear in brackets.

## 1. Architecture

```
┌──────────────────────────── lazystar-domains ─────────────────────────────┐
│  arm::ArmProblem<D>        spacetime::SpaceTimeProblem<G>   mapf::*        │
│        │                         │                            │            │
│        │              spatial::SpatialGraph ◄── grid2d::Grid2D             │
│        │                         ▲            └── voxel3d::Voxel3D         │
└────────┼─────────────────────────┼─────────────────────────────────────────┘
         │ implements              │ implements
┌────────▼─────────────────────────▼──────── lazystar (core, 0 deps) ────────┐
│  trait Problem      Searcher<S> ── NodeMap (hashed | dense)                │
│                                 ── BinaryHeap<Entry>  ── Vec<Node<S>>      │
└────────────────────────────────────────────────────────────────────────────┘
```

* **Core (`lazystar`)** knows nothing about geometry, time or agents. It has no
  dependencies and no `unsafe` code [NFR-3].
* **Domains** implement `Problem`. The two space-time domains (AGV and drone)
  differ only in their `SpatialGraph` implementation. Adding a new space-time
  domain, such as a road network or a hex grid, means implementing that one
  trait.

## 2. The `Problem` contract [FR-1 … FR-5, FR-11]

```rust
pub trait Problem {
    type State: Copy + Eq + Hash + Debug;
    fn successors(&self, s: &State, out: &mut Vec<(State, Cost)>); // cheap, no validity
    fn heuristic(&self, s: &State) -> Cost;                          // INFINITE = prune
    fn is_goal(&self, s: &State) -> bool;
    fn vertex_valid(&self, s: &State) -> bool { true }               // may be expensive
    fn edge_valid(&self, from: &State, to: &State) -> bool { true }  // may be expensive
    fn dense_capacity(&self) -> Option<usize> { None }               // opt-in dense index
    fn dense_index(&self, s: &State) -> usize { unreachable!() }
}
```

`successors` writes into a buffer owned by the caller, so no iterator objects or
boxed closures are created per expansion [NFR-2].

## 3. Search algorithm

### Data structures [NFR-4]

| Structure | Contents |
|---|---|
| `nodes: Vec<Node<S>>` | `state, g, h, parent: u32, closed: bool, vertex: u8` (unknown / valid / invalid). Nodes are referenced by `u32` index, not by pointer. |
| `map: NodeMap<S>` | Maps a state to its node index. **Hashed**: an `FxHashMap` (FxHash is roughly 5× faster than SipHash for small keys; states come from the planner, so DoS resistance is irrelevant). **Dense**: `Vec<(generation, id)>`. A reset just increments the generation, so it is O(1) [FR-11]. |
| `open: BinaryHeap<Entry>` | `Entry { f: u64, g, node, parent }` |

The heuristic is computed once per node, when the node is first interned. The
vertex-validity result is stored in the node, so every vertex is checked at most
once without a separate cache [FR-6].

### Ordering and tie-breaking [FR-8]

Entries are ordered by lowest `f`, then highest `g`, then lowest node id, then
lowest parent id. Preferring the higher `g` breaks the large plateaus of
equal-`f` nodes that uniform-cost domains produce. The order is total, so
results are reproducible.

### Weighted A* [FR-4]

The weight is a rational `num/den`, and keys are computed as
`f = g·den + h·num` in `u64`. This is exact integer arithmetic, with no
floating-point ties or rounding. Closed nodes are never reopened. With a
consistent heuristic, this still guarantees a cost of at most `w × optimal`.

### Eager vs lazy evaluation [FR-6]

```
pop entry e (node n, candidate parent p, candidate cost g)
  skip if n is closed
  EAGER: skip if e.g != n.g (stale entry)
  LAZY:  check vertex(n) (cached); check edge(p → n); skip entry if either fails
  close n with (g, p); return if goal
  for each successor s with cost c:
      intern s; skip if closed, h(s) = INFINITE, or s is known invalid
      EAGER: skip unless g + c < s.g; check vertex(s), then edge(n → s);
             set s.g and s.parent; push
      LAZY:  push one candidate entry (g + c, parent n). Nothing is checked yet.
```

* **Eager** suits cheap checks such as grids and reservation tables. The open list
  stays small because one live entry per node is enough.
* **Lazy** suits expensive checks such as arm geometry. Only nodes that are
  actually popped get checked. A node can hold several candidate entries, and if
  the cheapest candidate's edge turns out invalid, the next cheapest is used.
  This keeps the search optimal: the first *valid* candidate popped has minimal
  `f` among valid candidates, by the usual A* argument. This is the core idea of
  Lazy Weighted A* (Cohen, Phillips & Likhachev 2014).
* Each edge `(u → v)` is evaluated only when `u` is expanded (eager), or when the
  unique `(v, parent = u)` entry is popped (lazy). Either way, it is evaluated at
  most once.

### Termination [FR-7]

The expansion limit is checked on every expansion. The time limit is checked
every 256 expansions, so the clock is read rarely and the overshoot stays
bounded. The start state is always validated, and an invalid start returns
`InvalidStart`. That is an input error, not "no path".

## 4. Space-time domains [FR-12, FR-13, FR-15]

* `State = { cell: u32, t: u32 }`. Successors are a wait plus each spatial
  neighbour at `t + 1`. Nothing is generated past the horizon.
* **Heuristic:** `h = max(d(cell), (T_goal − t) · min_tick_cost)`.
  * `d(cell)` is the exact static cost-to-go, computed **lazily** by Reverse
    Resumable A* (backward A* from the goal towards the agent's start, resumed
    on demand). It replaced a full backward Dijkstra per agent, which
    profiling showed was 95% of drone planning time; the change made drones
    2.2–2.7× faster with identical expansion counts.
  * The time term covers waiting. If parking at the goal only becomes safe at
    `T_goal`, at least that many ticks must still be paid for. Without it, A*
    flooded the whole cell × time volume before accepting a wait. Adding it
    cut AGV expansions 200× (874 k → 4.3 k for 40 agents).
  * Both terms are consistent, so their max is consistent. The test
    `spacetime_heuristic_is_admissible` checks this against blind Dijkstra.
  * States that cannot reach the goal before the horizon get `INFINITE`,
    which prunes them [FR-4b].
* **ReservationTable:**
  * vertex reservations: `(cell, t)`
  * edge reservations: `(from, to, t)`, used to reject swaps
  * parking: `cell → t₀`, meaning occupied forever from `t₀`
* **Footprint:** a reservation is inflated by the agent's separation radius `r`,
  in Chebyshev cells. So agents keep at least `r + 1` cells apart. Drones use
  `r ≥ 1`; AGVs typically use `r = 0`.
* **Goal predicate:** `cell == goal && t > latest reservation of the goal
  cell`. Parking at the goal can therefore never block an agent that was
  planned earlier [FR-3]. Reservations are already inflated by the radius,
  so the planning agent is always tested as a single cell. Inflating on both
  sides would demand `2r + 1` spacing (an early bug the drone test caught).
* **Dense indexing:** `t · cells + cell`, used when the capacity is ≤ 2²²
  slots (32 MiB). Larger problems are hashed, so memory stays predictable
  [G3]. The limit is configurable with `with_dense_limit`.
* **Prioritised planning:** agents are planned in priority order with one reused
  `Searcher`. Each finished path is reserved, with the agent parking at its goal.
  This is fast but incomplete. CBS (v2) addresses completeness.
  `find_conflicts` is an independent verifier and is used by the tests.
* **Unplanned starts (opt-in, `reserve_unplanned_starts`):** while an agent
  plans, agents not yet planned are treated as parked at their starts. This
  is sound because it only adds constraints. On the drone demo it took ring,
  sphere and helix flights from failing at 48–64 drones to planning in about
  40 ms with no repairs. The flip side is that a goal next to an unplanned
  agent's start becomes unreachable. The swarm therefore repairs the order:
  first it promotes the blocking agent, then the stuck one, and after 12
  repairs it falls back to plain prioritised planning. With that, 36 of 36
  formation transitions plan for up to 64 drones.

## 5. Arm domain [FR-14]

* `State = [u16; D]`. `D` is a const generic, so the state is a fixed-size `Copy`
  value with no heap allocation [FR-1].
* **Angle convention**, the same as `robot_arm/arm.py`:
  `θᵢ = step · Σₖ≤ᵢ idxₖ − i·π`. So `idxᵢ` (for `i ≥ 1`) is the interior angle
  between link `i` and link `i−1`, and `idx = res/2` means the arm is straight.
* **Vertex check:** joint limits; then the fold limit for adjacent links; then
  capsule distance between every pair of non-adjacent links (`< 2r`); then
  link-to-circle and link-to-wall distances. Every link is checked, including
  the first. All tests are **distance-based**, so collinear overlap and
  zero-size obstacles are detected. Integer configurations use a precomputed
  sin/cos table.
* **Moves:** axis-only (one joint ±1) with cost `weightⱼ`. The heuristic is
  `Σ weightⱼ · |Δⱼ|`, using wrap-aware distance for joints that wrap. It is
  admissible and consistent.
* **Edge check (swept motion), provably sound since v1.2.** Joint `j`
  rotating by one step is cut into `n = ⌈Rⱼ · step / r⌉` sub-intervals. The
  centre of each is checked with link `i ≥ j` inflated by
  `step/(2n) · (Lⱼ + … + Lᵢ)`, the furthest any point of that link can move
  within half a sub-interval. Every intermediate configuration is therefore
  covered, and a pass *proves* the motion collision-free. The cost is
  conservatism: a motion passing within that margin (at most `r/2`) of an
  obstacle is rejected.
  * *History:* v1 checked the `n − 1` sample points with no inflation. It
    claimed only to "detect obstacles within r/2", which means collisions
    penetrating less than `r/2` between samples were missed. The 100-query
    arm study caught a returned 5-link path that collided between samples.
    The constructed regression `shallow_penetration_between_samples_is_rejected`
    fails against the v1 check and passes against the fix.
  * `verify_path` keeps the old uninflated dense sampling as an independent
    *necessary* condition. If it ever fails, there is a real collision.
* **Recommended policy:** Lazy. It saves 5× the checks at 7 links.
* **Correction from profiling (v1.1):** the v1 assumption that arm checks
  dominate search time is false for native code. Lazy search spends
  **64–81% of its time on bookkeeping** (open-list heap, state hash map) and
  only 19–36% on validity checks. Each check costs 140–330 ns, and lazy mode
  makes 3–9 heap pushes per expansion. Faster checks therefore have a hard
  ceiling (about 1.2× at 5–7 links). The next levers are the open list and the
  heuristic.

## 6. Certification layer (`lazystar-certify`) [FR-16 … FR-21]

### Layering

```
lazystar  ←  lazystar-certify  ←  lazystar-domains
(search)     (D-dim box tree,     (implements BoxDomain for the arm:
              Certified<P>)        interval kinematics)
```

The core is untouched. `Certified<P, D>` is just another `Problem`. It wraps
any `P: BoxDomain<D>` and answers `vertex_valid` / `edge_valid` from
certified boxes where it can, delegating to `P` everywhere else.

### Contract a domain implements

```rust
pub trait BoxDomain<const D: usize>: Problem {
    fn coords(&self, s: &State) -> Option<[i32; D]>;   // state → grid point
    fn root(&self) -> ([i32; D], [i32; D]);             // inclusive bounds
    fn classify(&self, lo: &[i32; D], hi: &[i32; D]) -> Region; // Free | Blocked | Mixed
    fn split_axis(&self, lo, hi) -> usize { longest side }      // optional
}
```

`classify` must be **conservative** [FR-17]:
* `Free`: every point of the *continuous* closed box `[lo, hi]` is valid.
* `Blocked`: every grid point in the box is invalid.
* `Mixed`: anything else, including "don't know".

### The tree (k-d style, lazily refined) [FR-20]

* Splits are binary, on one axis at a time, chosen by `split_axis`. Branching
  is 2 for any `D`. A 2^D-way orthtree would branch 128 ways at `D = 7`, and
  its equal-width boxes measured a median of one state per free box.
* Nodes live in a `u32`-indexed arena. Classification happens on first
  visit. A `Mixed` node splits only when a query descends into it, so the
  tree grows where the search goes.
* Refinement stops below `min_volume` grid points (classifying a tiny box
  costs as much as checking its points) or at `max_nodes`. Below that, the
  wrapper falls back to the base check.
* The tree depends only on the environment, not on start or goal, so it can
  be reused across queries (`Certified::with_tree` / `into_tree`).

### Answering checks

* **Vertex:** locate the point's leaf. `Free` → valid, `Blocked` → invalid,
  otherwise use the base check.
* **Edge:** valid if both endpoints are in the same `Free` leaf. That box is
  convex and certified over its continuum, so the swept motion stays inside
  [FR-19]. Otherwise use the base check.
* Validity answers are identical to the base problem's, and the search order
  is unchanged, so paths are identical too [FR-18].

### Arm oracle: interval forward kinematics

For a box of joint indices with centre `c` and half-widths `h`:

* World angle `Θₘ` deviates from the centre by at most `αₘ = step·Σₖ≤ₘ hₖ`.
  Since `|u(Θ) − u(Θc)| ≤ |Θ − Θc|` (a chord is no longer than its arc),
  every point of link `i` stays within `Eᵢ = Σₘ≤ᵢ Lₘ·αₘ` of the
  corresponding point on the centre-configuration link.
* So the box is `Free` if the centre configuration clears every obstacle
  by `r + rₒ + Eᵢ`, and every non-adjacent link pair by `2r + Eᵢ + Eⱼ`.
  Each interior-angle interval must also lie within the fold limits, and the
  box must lie within the joint limits.
* It is `Blocked` if some interior-angle interval lies entirely inside the
  fold zone.
* The cost is one FK evaluation plus distance tests, about one vertex check.
* `split_axis` picks the joint `j` that maximises `(hiⱼ − loⱼ)·Rⱼ`, where
  `Rⱼ` is the reach from joint `j` to the tip. That is the joint
  contributing most to the error bound at the tip, which yields exactly the
  anisotropic boxes the measurement favoured.

### Measured outcome (v1.1)

* **Correct:** sound on every `Free` box probed, and paths identical in every
  test and benchmark query.
* **Certification rate:** 20–30% of check requests in the standard
  obstacle course, up to 57% in open space.
* **Speed:**
  * Standard course (5 obstacles): **5–38% slower**. Checks are a minority of
    search time, and tree descent costs more than the checks it saves.
  * Cluttered maps (100–1600 obstacles): **1.23–1.32× faster** at 3 links and
    **1.0–1.1×** at 5 links. The oracle's cost also grows with obstacle count,
    and bookkeeping still dominates at 5 links.
* **Verdict:** keep the layer (it is general, sound and transparent) as an
  opt-in for expensive-check domains, such as 3D arms with mesh collision or
  dense point clouds. Its larger potential is as a **coarse plan for the
  heuristic** (DESIGN backlog), not as a check cache.

## 7. Architecture decision records

| ADR | Decision | Alternatives rejected | Rationale |
|---|---|---|---|
| 001 | Core has zero dependencies, including its own FxHash | `rustc-hash`, `ahash`, `hashbrown` | Reproducible offline builds; small audit surface for embedded use. |
| 002 | `Cost = u32` fixed-point; `f` is a `u64` | Generic numeric cost; `f64` with `total_cmp` | Exact and deterministic comparisons, cheaper heap keys, no NaN. Domains scale real costs (for example ×10 for grids). |
| 003 | Validity is split into vertex and edge checks, and the policy is chosen per query | Validity inside `successors` | This is what makes laziness possible. Space-time swap conflicts and swept arm motion are both edge properties. |
| 004 | Goal is a predicate | A single goal state | Space-time goals are "a cell, at any safe time". |
| 005 | Nodes are referenced by `u32` index into an arena | `Rc` / `Box` pointers | Cache-friendly, half the size of a pointer, trivially resettable. Limits a query to 4.29 B nodes. |
| 006 | A domain opts into dense indexing | Always hashed | Grids and space-time avoid hashing entirely, and the reset is O(1). |
| 007 | The arm uses axis-only moves | `3^D − 1` diagonal moves (the Python version) | Linear rather than exponential fan-out, and the heuristic stays admissible. Multi-joint motion can be recovered by post-smoothing (v2). |
| 008 | No batched or GPU validity in v1 | Batch interface on `Problem` | YAGNI: native checks cost 100–300 ns and are only 19–36% of search time (measured in v1.1). |
| 009 | Certification is a separate crate, applied as a `Problem` wrapper | Region queries built into `Problem`, or a core feature flag | Keeps the core general and minimal [FR-16]. Any domain opts in by implementing one trait. |
| 010 | k-d binary splits with a domain-chosen axis | 2^D-way orthtree (quadtree/octree generalised) | Branching stays constant in `D`, and boxes can be anisotropic. Measured: equal-width boxes compress to 1 state at 5–7 links, reach-scaled boxes to 195–585. |
| 011 | Certify edges only inside a single `Free` box | Certify edges across adjacent `Free` boxes | Integer boxes leave continuous gaps (`hi`, `hi + 1`) between neighbours. The simplest sound rule comes first; measure what is lost. |
