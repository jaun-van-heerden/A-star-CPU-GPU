# MAPF spike: results

Branch `spike/mapf-benchmark`. Raw generated output is below the findings.
Reproduce with `cargo run --release -p spike-mapf -- 5 3`.

**Caveats.**
* PIBT, LaCAM and CBS are compact spike implementations, not the authors'
  tuned C++. Compare *scaling and quality*, not absolute speed.
* The maps are generated analogues of the MovingAI benchmark maps. The
  official files were not reachable from this session.
* CBS has only a cheap tie-break: no symmetry reasoning, no
  conflict-avoidance table and no cardinal conflicts. Modern CBS variants
  scale further.
* 3 seeds per row, so success rates are coarse.

## Findings

| | Largest size solved (3/3) | Time at that size | SoC / LB (1.00 = nobody delayed) | Guarantee |
|---|---|---|---|---|
| **CBS** | 10 agents (25 on the warehouse) | ≈1–7 ms | **1.00** (optimal) | optimal |
| **PP (ours)** | 100 on the empty map (2/3 at 200); 100 on random (but only 2/3 at 50); 200 on the warehouse | 3–25 ms | **1.01–1.27** | none |
| **PP + start parking (ours)** | 25 on the empty map, 10 on the warehouse; never 3/3 on random | ≈1 ms | 1.01–1.12 | none |
| **PIBT** | 400 (empty), 800 (warehouse); unreliable on random from 25 | 13–63 ms | 1.05–3.65 | none |
| **LaCAM** | **every row**: 400 (empty), 200 (random), 800 (warehouse) | 8–60 ms | 1.05–3.65 | complete |

1. **Scale: LaCAM wins clearly.** It solves every instance up to 800 agents
   in under about 60 ms. Where plain PIBT gets stuck on the cluttered random
   map, LaCAM still solves 3/3, which is its completeness at work. Ours
   stops at 100–200 agents.
2. **Quality: ours wins wherever it succeeds.** At 200 agents on the
   warehouse, PP's SoC/LB is 1.27 against 1.56 for PIBT and LaCAM. At 800
   agents LaCAM reaches 3.65. Its first solution is fast but poor, which is
   exactly what LaCAM* (anytime refinement) is meant to fix.
3. **Optimality: only CBS, and only small.** CBS matches the lower bound
   but times out from about 25–50 agents. Even at 12 agents on an open map
   it can explode on equal-cost symmetric conflicts; the spike confirmed
   that is not a low-level bug.
4. **Start parking hurts one-shot planning without repair.** It fails from
   about 25–100 agents, worse than plain PP. In the drone demo it only paid
   off together with the blocker-promotion repair loop.
5. **The independent verifier caught a real bug.** The first LaCAM version
   produced 3 colliding solutions. It is fixed, with a regression test.

## Implications for lazystar

* **For real-time fleets of hundreds or more:** adopt LaCAM, then LaCAM* so
  path quality improves in the background within a time budget.
* **Keep PP** for small-to-medium fleets where path quality matters most,
  and as a polishing step: replanning agents one at a time around a LaCAM
  solution is a natural repair in the MAPF-LNS style.
* **Optimal solutions** need CBS with the modern enhancements (CBSH-style
  heuristics, symmetry reasoning) or EECBS, and remain a small-fleet tool.

## Phase 1: LaCAM + LNS with our planner as the repair step

LaCAM gives a fast, complete first solution. Large Neighbourhood Search
(Li et al. 2021) then improves it: each iteration removes 8 robots (the
most-delayed robot plus robots crossing its path, alternating with random
groups), replans them with our space-time A* against everyone else, and
keeps the change only if the sum of costs drops. Paths are removed through
`DynamicReservations`. Every intermediate state is a valid solution.

| SoC / LB (1.00 = nobody delayed) | PP (ours) | LaCAM | **LaCAM + LNS, 0.1 s** | **LaCAM + LNS, 1 s** |
|---|---:|---:|---:|---:|
| empty, 100 | 1.15 | 1.27 | 1.01 | **1.00** |
| empty, 200 | 1.23 (2/3) | 1.48 | 1.12 | **1.03** |
| empty, 400 | fails | 1.95 | 1.92 | **1.63** |
| random, 100 | 1.26 | 1.47 | 1.26 | **1.13** |
| random, 150 | fails | 1.77 | 1.57 | **1.28** |
| random, 200 | fails | 2.15 | 2.11 | **1.61** |
| warehouse, 200 | 1.27 | 1.56 | 1.38 | **1.12** |
| warehouse, 400 | fails | 2.07 | 2.05 | **1.72** |
| warehouse, 800 | fails | 3.65 | 3.65 | **3.63** |

* **The hypothesis holds up to about 200 robots.** LaCAM + LNS solves every
  instance, as LaCAM does, and within 1 s beats our original planner's
  quality everywhere it was compared. Typically it is within 0–13% of the
  lower bound.
* **Above that, the improvement is starved of iterations.** On the
  warehouse in 1 s:

  | robots | iterations | accepted | expansions per robot repair |
  |---:|---:|---:|---:|
  | 100 | 2,870 | 3% | 125 |
  | 200 | 704 | 36% | 534 |
  | 400 | 160 | **86%** | 2,404 |
  | 800 | 27 | 56% | **14,322** |

  Repairs take 85–99% of LNS time, and choosing neighbourhoods is
  negligible. The engine sustains about 3.7 M expansions/s throughout. What
  explodes is the number of *waiting* states a repaired robot has to
  explore in crowded space-time. At 400 robots, 86% of iterations improve
  the solution, so iteration count, not search quality, is the limit.

### Next steps, ordered by the measurements

1. **Safe-interval planning (SIPP) for repairs:** one state per safe
   interval instead of per tick. This targets the 14k-expansion repairs
   directly.
2. **Parallel LNS:** repair neighbourhoods that share no robots or space
   concurrently on different cores.
3. **Better first solutions at high density:** LaCAM* refinement, or seed
   LNS from PP where PP succeeds.
4. **Adaptive neighbourhood choice** (ALNS): weight the selection rules by
   how often each one leads to an accepted repair.

## Phase 2: SIPP as the repair planner

Safe Interval Path Planning (Phillips & Likhachev 2011), now in
`lazystar-domains::sipp`. A state is `(cell, safe interval)`, so a wait of
any length is one edge. It needed one backward-compatible core hook:
`Problem::successors_from(state, g)` gives successor generation the arrival
time.

**Correctness**
* Equal optimal cost to the tick search on 120 random crowded grids.
* Complete and equally optimal on congested 800-robot repairs.
* A bug was found and fixed. A time-aware heuristic built from interval
  ends was admissible but *inconsistent*, and because SIPP successors
  depend on g, that made SIPP incomplete: 7 repairs returned "no path"
  where the tick search found one. The heuristic is now distance-only, and
  a regression test fails on the old version.

**Effect inside LNS** (warehouse, 1 s)

| robots | expansions per repair, tick → SIPP | iterations, tick → SIPP |
|---:|---:|---:|
| 400 | 2,515 → 950 | 234 → 256 |
| 800 | 14,561 → **2,693** | 39 → 72 |

**Quality, full benchmark** (SoC / LB, LNS 1 s; tick repair → SIPP repair)
* empty 400: 1.61 → **1.51**
* random 150: 1.28 → **1.22**
* random 200: 1.58 → **1.41**
* warehouse 400: 1.72 → **1.61**
* warehouse 800: 3.63 → 3.61
* Equal elsewhere (lighter crowds).

**What limits it now:** each SIPP expansion is about 3× as expensive,
because every repair rebuilds the safe intervals of every cell it touches,
although an iteration changes only about 8 paths.

**Next steps**
* A persistent interval cache, invalidated only for cells whose
  reservations changed.
* Parallel LNS.
* A better first solution at 800 robots.

---

# MAPF spike benchmark

<!-- cargo run --release -p spike-mapf -- 5 3 -->
Single thread, 5 s limit per run, 3 seeds per row. Every solution is verified (start/goal, legal moves, no vertex or swap conflicts).
SoC/LB = sum of costs ÷ sum of individual shortest paths (1.00 = no agent delayed). Times are medians over solved runs.


## empty-32-32

| agents | solver | solved | median time | SoC / LB | makespan |
|---:|---|---:|---:|---:|---:|
| 10 | PP (ours) | 3/3 | 0.44 ms | 1.01 | 38 |
| 10 | PP + start parking (ours) | 3/3 | 0.43 ms | 1.01 | 38 |
| 10 | PIBT | 3/3 | 0.27 ms | 1.00 | 38 |
| 10 | LaCAM | 3/3 | 0.27 ms | 1.00 | 38 |
| 10 | CBS | 3/3 | 1.15 ms | 1.00 | 38 |
| 10 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.00 | 38 |
| 10 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 38 |
| 10 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 38 |
| 25 | PP (ours) | 3/3 | 0.58 ms | 1.06 | 38 |
| 25 | PP + start parking (ours) | 3/3 | 0.61 ms | 1.07 | 38 |
| 25 | PIBT | 3/3 | 0.63 ms | 1.09 | 38 |
| 25 | LaCAM | 3/3 | 0.63 ms | 1.09 | 38 |
| 25 | CBS | 2/3 | 5.97 ms | 1.00 | 38 |
| 25 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.00 | 38 |
| 25 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 38 |
| 25 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 38 |
| 50 | PP (ours) | 3/3 | 1.20 ms | 1.07 | 47 |
| 50 | PP + start parking (ours) | 1/3 | 1.40 ms | 1.12 | 49 |
| 50 | PIBT | 3/3 | 1.30 ms | 1.16 | 47 |
| 50 | LaCAM | 3/3 | 1.32 ms | 1.16 | 47 |
| 50 | CBS | 1/3 | 29 ms | 1.00 | 44 |
| 50 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.00 | 47 |
| 50 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 47 |
| 50 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 47 |
| 100 | PP (ours) | 3/3 | 2.60 ms | 1.15 | 47 |
| 100 | PP + start parking (ours) | 0/3 | | | |
| 100 | PIBT | 3/3 | 2.62 ms | 1.27 | 48 |
| 100 | LaCAM | 3/3 | 2.67 ms | 1.27 | 48 |
| 100 | CBS | 0/3 | | | |
| 100 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.01 | 47 |
| 100 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 47 |
| 100 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.01 | 47 |
| 200 | PP (ours) | 2/3 | 5.89 ms | 1.23 | 48 |
| 200 | PP + start parking (ours) | skipped | | | |
| 200 | PIBT | 3/3 | 5.29 ms | 1.48 | 50 |
| 200 | LaCAM | 3/3 | 5.49 ms | 1.48 | 50 |
| 200 | CBS | skipped | | | |
| 200 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.12 | 50 |
| 200 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.03 | 50 |
| 200 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.04 | 50 |
| 400 | PP (ours) | 0/3 | | | |
| 400 | PP + start parking (ours) | skipped | | | |
| 400 | PIBT | 3/3 | 11 ms | 1.95 | 57 |
| 400 | LaCAM | 3/3 | 12 ms | 1.95 | 57 |
| 400 | CBS | skipped | | | |
| 400 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 109 ms | 1.92 | 57 |
| 400 | LaCAM + LNS, 1 s (ours) | 3/3 | 1014 ms | 1.61 | 56 |
| 400 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.51 | 56 |

## random-32-32-20

| agents | solver | solved | median time | SoC / LB | makespan |
|---:|---|---:|---:|---:|---:|
| 10 | PP (ours) | 3/3 | 0.39 ms | 1.06 | 35 |
| 10 | PP + start parking (ours) | 2/3 | 0.39 ms | 1.08 | 34 |
| 10 | PIBT | 3/3 | 0.32 ms | 1.06 | 35 |
| 10 | LaCAM | 3/3 | 0.34 ms | 1.06 | 35 |
| 10 | CBS | 3/3 | 0.65 ms | 1.02 | 35 |
| 10 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.02 | 35 |
| 10 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.02 | 35 |
| 10 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.02 | 35 |
| 25 | PP (ours) | 3/3 | 0.70 ms | 1.09 | 45 |
| 25 | PP + start parking (ours) | 2/3 | 0.68 ms | 1.12 | 44 |
| 25 | PIBT | 2/3 | 0.81 ms | 1.18 | 44 |
| 25 | LaCAM | 3/3 | 0.82 ms | 1.23 | 48 |
| 25 | CBS | 1/3 | 7.92 ms | 1.01 | 49 |
| 25 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.02 | 45 |
| 25 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.02 | 45 |
| 25 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.02 | 45 |
| 50 | PP (ours) | 2/3 | 1.50 ms | 1.12 | 45 |
| 50 | PP + start parking (ours) | 1/3 | 1.92 ms | 1.17 | 48 |
| 50 | PIBT | 3/3 | 1.66 ms | 1.25 | 48 |
| 50 | LaCAM | 3/3 | 1.66 ms | 1.25 | 48 |
| 50 | CBS | 0/3 | | | |
| 50 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.04 | 49 |
| 50 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.03 | 48 |
| 50 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.03 | 47 |
| 100 | PP (ours) | 3/3 | 4.27 ms | 1.26 | 55 |
| 100 | PP + start parking (ours) | 0/3 | | | |
| 100 | PIBT | 2/3 | 3.92 ms | 1.47 | 56 |
| 100 | LaCAM | 3/3 | 3.43 ms | 1.47 | 56 |
| 100 | CBS | skipped | | | |
| 100 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 121 ms | 1.25 | 53 |
| 100 | LaCAM + LNS, 1 s (ours) | 3/3 | 1016 ms | 1.13 | 53 |
| 100 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.12 | 55 |
| 150 | PP (ours) | 0/3 | | | |
| 150 | PP + start parking (ours) | skipped | | | |
| 150 | PIBT | 1/3 | 5.33 ms | 1.77 | 64 |
| 150 | LaCAM | 3/3 | 5.61 ms | 1.77 | 74 |
| 150 | CBS | skipped | | | |
| 150 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.55 | 64 |
| 150 | LaCAM + LNS, 1 s (ours) | 3/3 | 1013 ms | 1.28 | 55 |
| 150 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.22 | 57 |
| 200 | PP (ours) | skipped | | | |
| 200 | PP + start parking (ours) | skipped | | | |
| 200 | PIBT | 2/3 | 7.44 ms | 2.19 | 78 |
| 200 | LaCAM | 3/3 | 7.75 ms | 2.15 | 85 |
| 200 | CBS | skipped | | | |
| 200 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 101 ms | 2.11 | 84 |
| 200 | LaCAM + LNS, 1 s (ours) | 3/3 | 1008 ms | 1.58 | 61 |
| 200 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.41 | 64 |

## warehouse-64-40

| agents | solver | solved | median time | SoC / LB | makespan |
|---:|---|---:|---:|---:|---:|
| 10 | PP (ours) | 3/3 | 1.34 ms | 1.01 | 72 |
| 10 | PP + start parking (ours) | 3/3 | 0.80 ms | 1.01 | 72 |
| 10 | PIBT | 3/3 | 0.64 ms | 1.05 | 72 |
| 10 | LaCAM | 3/3 | 0.57 ms | 1.05 | 72 |
| 10 | CBS | 3/3 | 1.08 ms | 1.00 | 72 |
| 10 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.00 | 72 |
| 10 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 72 |
| 10 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 72 |
| 25 | PP (ours) | 3/3 | 2.20 ms | 1.05 | 71 |
| 25 | PP + start parking (ours) | 1/3 | 1.78 ms | 1.02 | 83 |
| 25 | PIBT | 3/3 | 1.38 ms | 1.11 | 71 |
| 25 | LaCAM | 3/3 | 1.46 ms | 1.11 | 71 |
| 25 | CBS | 3/3 | 6.59 ms | 1.00 | 71 |
| 25 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.00 | 71 |
| 25 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 71 |
| 25 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.00 | 71 |
| 50 | PP (ours) | 3/3 | 2.90 ms | 1.09 | 81 |
| 50 | PP + start parking (ours) | 2/3 | 3.12 ms | 1.08 | 83 |
| 50 | PIBT | 3/3 | 2.85 ms | 1.17 | 81 |
| 50 | LaCAM | 3/3 | 2.85 ms | 1.17 | 81 |
| 50 | CBS | 0/3 | | | |
| 50 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.01 | 81 |
| 50 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.01 | 81 |
| 50 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.01 | 81 |
| 100 | PP (ours) | 3/3 | 6.29 ms | 1.13 | 79 |
| 100 | PP + start parking (ours) | 0/3 | | | |
| 100 | PIBT | 3/3 | 5.76 ms | 1.32 | 79 |
| 100 | LaCAM | 3/3 | 5.87 ms | 1.32 | 79 |
| 100 | CBS | skipped | | | |
| 100 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 100 ms | 1.04 | 79 |
| 100 | LaCAM + LNS, 1 s (ours) | 3/3 | 1000 ms | 1.02 | 79 |
| 100 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1000 ms | 1.02 | 79 |
| 200 | PP (ours) | 3/3 | 26 ms | 1.27 | 88 |
| 200 | PP + start parking (ours) | skipped | | | |
| 200 | PIBT | 3/3 | 12 ms | 1.56 | 89 |
| 200 | LaCAM | 3/3 | 12 ms | 1.56 | 89 |
| 200 | CBS | skipped | | | |
| 200 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 101 ms | 1.38 | 89 |
| 200 | LaCAM + LNS, 1 s (ours) | 3/3 | 1001 ms | 1.11 | 88 |
| 200 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1001 ms | 1.12 | 88 |
| 400 | PP (ours) | 0/3 | | | |
| 400 | PP + start parking (ours) | skipped | | | |
| 400 | PIBT | 3/3 | 26 ms | 2.07 | 116 |
| 400 | LaCAM | 3/3 | 27 ms | 2.07 | 116 |
| 400 | CBS | skipped | | | |
| 400 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 137 ms | 2.05 | 116 |
| 400 | LaCAM + LNS, 1 s (ours) | 3/3 | 1035 ms | 1.72 | 105 |
| 400 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1001 ms | 1.61 | 103 |
| 800 | PP (ours) | skipped | | | |
| 800 | PP + start parking (ours) | skipped | | | |
| 800 | PIBT | 3/3 | 61 ms | 3.65 | 205 |
| 800 | LaCAM | 3/3 | 61 ms | 3.65 | 205 |
| 800 | CBS | skipped | | | |
| 800 | LaCAM + LNS, 0.1 s (ours) | 3/3 | 117 ms | 3.65 | 205 |
| 800 | LaCAM + LNS, 1 s (ours) | 3/3 | 1024 ms | 3.63 | 204 |
| 800 | LaCAM + LNS-SIPP, 1 s (ours) | 3/3 | 1009 ms | 3.61 | 204 |
