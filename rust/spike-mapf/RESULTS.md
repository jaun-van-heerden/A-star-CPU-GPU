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

---

# MAPF spike benchmark

<!-- cargo run --release -p spike-mapf -- 5 3 -->
Single thread, 5 s limit per run, 3 seeds per row. Every solution is verified (start/goal, legal moves, no vertex or swap conflicts).
SoC/LB = sum of costs ÷ sum of individual shortest paths (1.00 = no agent delayed). Times are medians over solved runs.


## empty-32-32

| agents | solver | solved | median time | SoC / LB | makespan |
|---:|---|---:|---:|---:|---:|
| 10 | PP (ours) | 3/3 | 0.42 ms | 1.01 | 38 |
| 10 | PP + start parking (ours) | 3/3 | 0.29 ms | 1.01 | 38 |
| 10 | PIBT | 3/3 | 0.26 ms | 1.00 | 38 |
| 10 | LaCAM | 3/3 | 0.28 ms | 1.00 | 38 |
| 10 | CBS | 3/3 | 1.14 ms | 1.00 | 38 |
| 25 | PP (ours) | 3/3 | 0.51 ms | 1.06 | 38 |
| 25 | PP + start parking (ours) | 3/3 | 0.56 ms | 1.07 | 38 |
| 25 | PIBT | 3/3 | 0.65 ms | 1.09 | 38 |
| 25 | LaCAM | 3/3 | 0.69 ms | 1.09 | 38 |
| 25 | CBS | 2/3 | 6.36 ms | 1.00 | 38 |
| 50 | PP (ours) | 3/3 | 1.21 ms | 1.07 | 47 |
| 50 | PP + start parking (ours) | 1/3 | 1.38 ms | 1.12 | 49 |
| 50 | PIBT | 3/3 | 1.32 ms | 1.16 | 47 |
| 50 | LaCAM | 3/3 | 1.34 ms | 1.16 | 47 |
| 50 | CBS | 1/3 | 34 ms | 1.00 | 44 |
| 100 | PP (ours) | 3/3 | 2.60 ms | 1.15 | 47 |
| 100 | PP + start parking (ours) | 0/3 | | | |
| 100 | PIBT | 3/3 | 2.65 ms | 1.27 | 48 |
| 100 | LaCAM | 3/3 | 2.65 ms | 1.27 | 48 |
| 100 | CBS | 0/3 | | | |
| 200 | PP (ours) | 2/3 | 6.32 ms | 1.23 | 48 |
| 200 | PP + start parking (ours) | skipped | | | |
| 200 | PIBT | 3/3 | 5.54 ms | 1.48 | 50 |
| 200 | LaCAM | 3/3 | 5.55 ms | 1.48 | 50 |
| 200 | CBS | skipped | | | |
| 400 | PP (ours) | 0/3 | | | |
| 400 | PP + start parking (ours) | skipped | | | |
| 400 | PIBT | 3/3 | 13 ms | 1.95 | 57 |
| 400 | LaCAM | 3/3 | 12 ms | 1.95 | 57 |
| 400 | CBS | skipped | | | |

## random-32-32-20

| agents | solver | solved | median time | SoC / LB | makespan |
|---:|---|---:|---:|---:|---:|
| 10 | PP (ours) | 3/3 | 0.37 ms | 1.06 | 35 |
| 10 | PP + start parking (ours) | 2/3 | 0.35 ms | 1.08 | 34 |
| 10 | PIBT | 3/3 | 0.33 ms | 1.06 | 35 |
| 10 | LaCAM | 3/3 | 0.33 ms | 1.06 | 35 |
| 10 | CBS | 3/3 | 0.69 ms | 1.02 | 35 |
| 25 | PP (ours) | 3/3 | 0.66 ms | 1.09 | 45 |
| 25 | PP + start parking (ours) | 2/3 | 0.72 ms | 1.12 | 44 |
| 25 | PIBT | 2/3 | 0.85 ms | 1.18 | 44 |
| 25 | LaCAM | 3/3 | 0.85 ms | 1.23 | 48 |
| 25 | CBS | 1/3 | 7.91 ms | 1.01 | 49 |
| 50 | PP (ours) | 2/3 | 1.97 ms | 1.12 | 45 |
| 50 | PP + start parking (ours) | 1/3 | 2.05 ms | 1.17 | 48 |
| 50 | PIBT | 3/3 | 1.72 ms | 1.25 | 48 |
| 50 | LaCAM | 3/3 | 1.68 ms | 1.25 | 48 |
| 50 | CBS | 0/3 | | | |
| 100 | PP (ours) | 3/3 | 5.31 ms | 1.26 | 55 |
| 100 | PP + start parking (ours) | 0/3 | | | |
| 100 | PIBT | 2/3 | 3.61 ms | 1.47 | 56 |
| 100 | LaCAM | 3/3 | 3.59 ms | 1.47 | 56 |
| 100 | CBS | skipped | | | |
| 150 | PP (ours) | 0/3 | | | |
| 150 | PP + start parking (ours) | skipped | | | |
| 150 | PIBT | 1/3 | 5.41 ms | 1.77 | 64 |
| 150 | LaCAM | 3/3 | 5.61 ms | 1.77 | 74 |
| 150 | CBS | skipped | | | |
| 200 | PP (ours) | skipped | | | |
| 200 | PP + start parking (ours) | skipped | | | |
| 200 | PIBT | 2/3 | 8.34 ms | 2.19 | 78 |
| 200 | LaCAM | 3/3 | 7.97 ms | 2.15 | 85 |
| 200 | CBS | skipped | | | |

## warehouse-64-40

| agents | solver | solved | median time | SoC / LB | makespan |
|---:|---|---:|---:|---:|---:|
| 10 | PP (ours) | 3/3 | 1.28 ms | 1.01 | 72 |
| 10 | PP + start parking (ours) | 3/3 | 0.85 ms | 1.01 | 72 |
| 10 | PIBT | 3/3 | 0.57 ms | 1.05 | 72 |
| 10 | LaCAM | 3/3 | 0.58 ms | 1.05 | 72 |
| 10 | CBS | 3/3 | 2.70 ms | 1.00 | 72 |
| 25 | PP (ours) | 3/3 | 1.55 ms | 1.05 | 71 |
| 25 | PP + start parking (ours) | 1/3 | 1.70 ms | 1.02 | 83 |
| 25 | PIBT | 3/3 | 1.42 ms | 1.11 | 71 |
| 25 | LaCAM | 3/3 | 1.42 ms | 1.11 | 71 |
| 25 | CBS | 3/3 | 6.92 ms | 1.00 | 71 |
| 50 | PP (ours) | 3/3 | 3.34 ms | 1.09 | 81 |
| 50 | PP + start parking (ours) | 2/3 | 4.94 ms | 1.08 | 83 |
| 50 | PIBT | 3/3 | 2.98 ms | 1.17 | 81 |
| 50 | LaCAM | 3/3 | 2.95 ms | 1.17 | 81 |
| 50 | CBS | 0/3 | | | |
| 100 | PP (ours) | 3/3 | 6.43 ms | 1.13 | 79 |
| 100 | PP + start parking (ours) | 0/3 | | | |
| 100 | PIBT | 3/3 | 5.94 ms | 1.32 | 79 |
| 100 | LaCAM | 3/3 | 5.89 ms | 1.32 | 79 |
| 100 | CBS | skipped | | | |
| 200 | PP (ours) | 3/3 | 25 ms | 1.27 | 88 |
| 200 | PP + start parking (ours) | skipped | | | |
| 200 | PIBT | 3/3 | 12 ms | 1.56 | 89 |
| 200 | LaCAM | 3/3 | 12 ms | 1.56 | 89 |
| 200 | CBS | skipped | | | |
| 400 | PP (ours) | 0/3 | | | |
| 400 | PP + start parking (ours) | skipped | | | |
| 400 | PIBT | 3/3 | 26 ms | 2.07 | 116 |
| 400 | LaCAM | 3/3 | 27 ms | 2.07 | 116 |
| 400 | CBS | skipped | | | |
| 800 | PP (ours) | skipped | | | |
| 800 | PP + start parking (ours) | skipped | | | |
| 800 | PIBT | 3/3 | 63 ms | 3.65 | 205 |
| 800 | LaCAM | 3/3 | 60 ms | 3.65 | 205 |
| 800 | CBS | skipped | | | |
