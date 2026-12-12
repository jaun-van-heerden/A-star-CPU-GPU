# MAPF and Space-Time Single-Agent Planning: Survey for lazystar (AGV grids, 3D drone voxels with separation radius)

Method note: this session could run web searches, but it could NOT fetch full papers. arxiv.org and ar5iv were outside the session's allowed network hosts, so every fetch failed. Claims marked **[S]** were checked against search-result snippets of the primary source or its official listing this session. Claims marked **[T]** come from my training knowledge of the primary paper and were not re-checked this session. The links on [T] items point to the canonical landing page or DOI as I recall it. The report writer should treat [T] numbers as needing a spot-check before publication. To verify them, allow arxiv.org in the session network settings.

---

## 1. Complexity: what is hard, what is easy

### Takeaway
Feasibility of classic MAPF on graphs (unit moves, one agent per vertex) can be decided in polynomial time, and a solution can be built in polynomial time. Optimising makespan or sum-of-costs is NP-hard, even on planar graphs and even with only two groups of interchangeable agents. Continuous-geometry variants with movable rectangles (the warehouseman's problem) are PSPACE-hard. So complete-but-suboptimal solvers can be fast, while optimal solvers are exponential in the worst case.

### Cited Findings
- Kornhauser, Miller and Spirakis (FOCS 1984) solve the "pebble motion on graphs" problem. With k pebbles on an n-vertex graph, feasibility is decidable in polynomial time, and a plan of O(n^3) moves exists and can be constructed when the instance is solvable. This is the classical basis for "MAPF feasibility is polynomial" **[T]** — [Kornhauser, Miller, Spirakis 1984, FOCS](https://doi.org/10.1109/SFCS.1984.715921)
- Yu and LaValle (AAAI 2013) consider three objectives: total arrival time (sum-of-costs), makespan and total distance. These objectives have a pairwise Pareto structure and cannot be optimised simultaneously. All of them are intractable to compute. The makespan NP-hardness proof reduces from 3-SAT and holds even with only two groups of interchangeable robots **[S]** — [Yu & LaValle 2013, AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/8541)
- The extended version proves NP-hardness for four objectives, including makespan and maximum distance. A companion paper gives complete ILP-based algorithms for each objective, and its exact makespan method handles robot-to-vertex ratios up to 100% **[S]** — [Yu & LaValle, arXiv 1507.03289](https://arxiv.org/pdf/1507.03289); [arXiv 1507.03290](https://arxiv.org/pdf/1507.03290)
- Yu shows the optimal path problems stay NP-complete when the graph is planar **[S]** — [Yu, "Intractability of Optimal Multi-Robot Path Planning on Planar Graphs", arXiv 1504.02072 / RA-L 2016](https://arxiv.org/pdf/1504.02072)
- Surynek (AAAI 2010) gave an earlier proof that the optimisation (makespan) variant of multi-robot path planning on graphs is NP-hard, by reduction from SAT **[T]** — [Surynek 2010, AAAI "An Optimization Variant of Multi-Robot Path Planning Is Intractable"](https://ojs.aaai.org/index.php/AAAI/article/view/7564)
- Hopcroft, Schwartz and Sharir (IJRR 1984) prove that coordinated motion planning of many independent rectangles in a rectangular box (the "warehouseman's problem") is PSPACE-hard. This makes continuous multi-body planning PSPACE-hard. Hearn and Demaine later gave PSPACE-completeness results for sliding-block puzzles via nondeterministic constraint logic **[T]** — [Hopcroft, Schwartz, Sharir 1984, IJRR](https://doi.org/10.1177/027836498400300405)
- The Stern et al. (SoCS 2019) definitions paper standardises the conflict types: vertex, edge (swap), following, cycle and "swapping" conflicts. It also defines the objectives (sum-of-costs, makespan) and the target behaviours (stay-at-target vs disappear-at-target). Which conflicts are forbidden changes the problem definition **[T]** — [Stern et al. 2019, SoCS, arXiv 1906.08291](https://arxiv.org/abs/1906.08291)

### Inferences
- lazystar's prioritised planning (PP) gives up completeness, but completeness is not inherently expensive. Push-and-swap and push-and-rotate, PIBT on biconnected graphs, and LaCAM are complete or near-complete and polynomial or very fast in practice. The expensive part is optimality.
- The "separation radius" variant (large agents, see Section 4) enlarges the set of conflicts and does not change the hardness class. The polynomial-feasibility result of Kornhauser et al. does not carry over directly to agents that occupy multiple cells. I know of no published polynomial feasibility result for large agents.

### Gaps
- I did not verify the exact PSPACE-completeness statements for discrete MAPF variants, for example with general agent shapes or a "no-wait" constraint. Treat the continuous warehouseman result as the canonical PSPACE citation.
- I did not verify whether Surynek's AAAI 2010 page has the URL ID guessed above.

---

## 2. Optimal and bounded-suboptimal solvers (CBS family, ICTS, M*, BCP, PBS, LNS)

### Takeaway
CBS and its descendants dominate optimal and bounded-suboptimal MAPF on grids:
- CBS → ICBS → CBSH/WDG → CBSH2-RTC for optimal solving.
- ECBS → EECBS for w-bounded solving.

Two-level search fits lazystar's design well. The high level branches on conflicts. The low level is a single-agent space-time search with extra vertex/edge constraints, which lazystar's `vertex_valid`/`edge_valid` hooks can express. PBS (incomplete, suboptimal) and MAPF-LNS/LNS2 (anytime, incomplete) are the pragmatic large-scale options in the same "repeated single-agent replanning" style.

### Cited Findings
**CBS (Sharon, Stern, Felner, Sturtevant, AIJ 2015)** **[T]** — [AIJ 219:40–66, doi 10.1016/j.artint.2014.11.006](https://doi.org/10.1016/j.artint.2014.11.006)
- The high level is best-first search on a constraint tree (CT). Each node holds one path per agent plus a constraint set. The algorithm picks a conflict (a_i, a_j, v, t) and creates two children that add the constraints (a_i, v, t) and (a_j, v, t). Only the constrained agent is replanned.
- Edge (swap) conflicts become edge constraints (a, u, v, t).
- Optimal for sum-of-costs. It is complete for solvable instances, but it does not terminate on unsolvable instances unless an upper bound is added.
- The low level must be optimal: space-time A* honouring the constraints, with ties broken toward fewer conflicts with other agents' paths, which in practice uses a conflict-avoidance table.

**ICBS / Improved CBS (Boyarski, Felner, Stern, Sharon, Tolpin, Betzalel, Shimony, IJCAI 2015)** **[T]** — [IJCAI 2015](https://www.ijcai.org/Proceedings/15/Papers/110.pdf)
- Prioritising conflicts: cardinal before semi-cardinal before non-cardinal. Detecting cardinality needs MDDs (multi-valued decision diagrams of all optimal paths) for each agent.
- Bypassing: adopt a child with the same cost and fewer conflicts.
- Meta-agent CBS (MA-CBS) merges agents that conflict often.

**Disjoint splitting** (Li, Harabor, Stuckey, Felner, Ma, Koenig, ICAPS 2019) **[T]** — [ICAPS 2019](https://ojs.aaai.org/index.php/ICAPS/article/view/3487)
- One child gets a positive constraint (agent a must be at v at t) and the other a negative constraint.
- A positive constraint becomes a negative constraint for every other agent.
- The low level must support "must visit (v, t)" landmarks, for example by splitting the search into segments.

**CBSH (Felner, Li, Boyarski, Ma, Cohen, Kumar, Koenig, ICAPS 2018)** **[T]** — [ICAPS 2018](https://ojs.aaai.org/index.php/ICAPS/article/view/13883)
- Adds an admissible high-level heuristic: a minimum vertex cover of the cardinal conflict graph (CG).

**Improved heuristics (Li, Felner, Boyarski, Ma, Koenig, IJCAI 2019)** **[T]** — [IJCAI 2019](https://www.ijcai.org/proceedings/2019/63)
- DG heuristic: pairwise dependency graph, where two agents are dependent if their joint MDD shows a cost increase.
- WDG heuristic: weighted dependency graph, solving 2-agent sub-MAPFs with CBS to get edge weights. The heuristic is the minimum weighted vertex cover.
- WDG gives large node-count reductions over CG.

**Symmetry reasoning (Li, Harabor, Stuckey, Ma, Gange, Koenig, AIJ 301, 2021)** **[S]** — [arXiv 2103.07116](https://arxiv.org/pdf/2103.07116); [author PDF](https://www.cs.sfu.ca/~hangma/pub/aij21.pdf)
- Covers rectangle, target and corridor symmetries.
- CBS search trees shrink by up to four orders of magnitude, and scalability rises up to 30×.
- The resulting CBSH-RTC resolves most two-agent collisions in a single branching step.
- Rectangle, target and corridor conflicts make up about 70% of the conflicts expanded on many maps.
- Earlier versions appeared at AAAI 2019 (rectangle) and ICAPS 2020 (target, corridor).

**Low-level requirements of symmetry reasoning** **[T]**
- Rectangle reasoning needs barrier constraints: a set of (v, t) pairs along a rectangle edge, of which the agent must avoid all.
- Target reasoning needs length constraints, "path length ≥ t" or "≤ t". These are expressible as a goal predicate that requires the goal at time ≥ t, plus a constraint that the agent never occupies the goal at time ≥ t.
- Corridor reasoning needs range constraints: the agent cannot be at v during [t1, t2].
- SIPP handles range constraints naturally.

**ECBS (Barer, Sharon, Stern, Felner, SoCS 2014)** **[T]** — [SoCS 2014](https://ojs.aaai.org/index.php/SOCS/article/view/18315)
- Focal search runs at both levels with suboptimality bound w.
- The low level is focal A*. FOCAL contains nodes with f ≤ w·f_min. Nodes are ordered by a secondary heuristic: the number of conflicts with other agents' current paths.
- The low level returns its f_min as a lower bound LB_i. The high level keeps nodes with cost ≤ w·Σ LB_i in its own FOCAL list, ordered by the number of conflicts.
- Guarantee: solution cost ≤ w·C*. Complete for solvable instances.

**EECBS (Li, Ruml, Koenig, AAAI 2021)** **[S]** — [arXiv 2010.01367](https://arxiv.org/abs/2010.01367v2); [NSF PAR copy](https://par.nsf.gov/biblio/10296523)
- Replaces the high-level focal search with Explicit Estimation Search (EES). The high level uses an inadmissible heuristic that is learned online.
- Adds bypassing, prioritised conflicts and symmetry reasoning.
- Reported to be significantly faster than ECBS, BCP-7 and eMDD-SAT. The snippet's experiment used random-32-32-20 with 45 to 150 agents.
- Bound: w-suboptimal, with focal search kept at the low level **[S]**.

**PBS, Priority-Based Search (Ma, Harabor, Stuckey, Li, Koenig, AAAI 2019)** **[T]** — [arXiv 1812.06356](https://arxiv.org/abs/1812.06356)
- A high-level depth-first search over a partial priority ordering. At each conflict it branches on "a_i ≺ a_j" vs "a_j ≺ a_i".
- Replans with a priority-respecting space-time A* that treats higher-priority paths as dynamic obstacles. This matches lazystar's existing reservation-table A*.
- Incomplete and suboptimal, but much more scalable than CBS on dense instances. RHCR uses it as a windowed solver.

**ICTS (Sharon, Stern, Goldenberg, Felner, AIJ 2013)** **[T]** — [doi 10.1016/j.artint.2012.11.006](https://doi.org/10.1016/j.artint.2012.11.006)
- The high level searches over cost vectors in an increasing-cost tree.
- The low level builds MDDs of all paths of exactly cost c_i and checks the joint MDDs for a conflict-free combination.
- Optimal and complete.
- Requires an "enumerate all paths of cost c" low level, which a single-path A* does not provide.

**M\* (Wagner & Choset, AIJ 2015)** **[T]** — [doi 10.1016/j.artint.2014.11.001](https://doi.org/10.1016/j.artint.2014.11.001)
- Subdimensional expansion: each agent follows its individual optimal policy, and the search grows the joint state space only for colliding agents, using collision sets and backpropagation.
- Optimal and complete. The inflated-heuristic variant (inflated M*) is ε-suboptimal.
- Needs per-agent optimal policies, i.e. backward Dijkstra or RRA* distance fields. lazystar already computes these.

**BCP, branch-and-cut-and-price (Lam, Le Bodic, Harabor, Stuckey, IJCAI 2019; Computers & OR 2022)** **[T]** — [IJCAI 2019](https://www.ijcai.org/proceedings/2019/185)
- Column generation over paths. The pricing problem is a single-agent space-time shortest path with dual-value edge costs, i.e. A* on a time-expanded graph with non-uniform costs.
- Adds cuts for conflicts.
- Optimal. Strong on hard, smaller instances; less suited to hundreds of agents.

**MAPF-LNS (Li, Chen, Harabor, Stuckey, Koenig, IJCAI 2021)** **[T]** — [IJCAI 2021](https://www.ijcai.org/proceedings/2021/568)
- Anytime. Starts from a feasible solution, for example from PP. It repeatedly picks a neighbourhood of agents and replans them, often with PP, keeping the result if sum-of-costs improves.
- Neighbourhood heuristics: agent-based, map-based (around intersections) and random, chosen adaptively.
- No optimality guarantee. Quality improves over time.

**MAPF-LNS2 (Li, Chen, Harabor, Stuckey, Koenig, AAAI 2022)** **[S]** — [AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/21266)
- Starts from colliding paths and repeatedly replans subsets of colliding agents to minimise collisions.
- Low level: SIPPS, a SIPP variant that minimises collisions with soft obstacles and then path length.
- Solves 80% of the random-scenario instances with the largest numbers of agents in the MAPF benchmark within 5 minutes.
- Much faster than PP with random restarts, EECBS and PPS.
- When it fails, it usually leaves only a few collisions.

### Inferences
- PBS is the smallest step beyond lazystar's current PP. It reuses the same low-level search exactly, adding only a DFS over orderings plus replanning of lower-priority dependants. It often fixes the "some agents struggle" failure mode seen on the 160-AGV, 128×96 case.
- LNS2 matches lazystar's current state best: PP plus reservations already exist. LNS2 needs a soft-obstacle mode in which the low level penalises collisions instead of forbidding them, i.e. a lexicographic cost (collisions, length). This is ideal for expressing "inflated separation" as a soft cost.
- CBS-family solvers need constraints that are per-agent, per-node and change often. lazystar's validity-check hooks express them, but performance will depend on fast constraint lookup (a hash keyed by (cell, t)) and on reusing RRA* heuristics across CT nodes. The static heuristic stays admissible under added constraints.

### Gaps
- Concrete EECBS scale numbers at w = 1.2 (e.g., "hundreds to ~1000 agents on MovingAI maps") were not confirmed in snippets.
- I could not fetch exact CBS, ICBS or CBSH table numbers.
- The ECBS SoCS OJS article ID and the CBSH ICAPS 2018 URL ID were given from memory.

---

## 3. Scalable and complete-ish solvers: PIBT, LaCAM/LaCAM*, push-and-swap/rotate, WHCA*

### Takeaway
PIBT and LaCAM are configuration-level solvers. They plan all agents one timestep at a time and use only precomputed per-agent distance tables, with no per-agent A*. They are the current scale champions: hundreds to thousands of agents in seconds or less.

Their guarantees differ:
- LaCAM is complete.
- LaCAM* is complete and eventually optimal (anytime).
- PIBT alone guarantees reachability only on biconnected graphs.

WHCA* is the classical windowed, incomplete variant of what lazystar does now.

### Cited Findings
**PIBT (Okumura, Machida, Défago, Tamura, IJCAI 2019; AIJ 2022)** **[S]** — [arXiv 1901.11282](https://arxiv.org/abs/1901.11282v5); [IJCAI 2019](https://ijcai.org/proceedings/2019/76)
- Each timestep, agents pick their next vertex in priority order.
- A lower-priority agent that blocks a higher-priority one inherits its priority. Backtracking prevents deadlock.
- Every agent reaches its destination in finite time on biconnected graphs (every adjacent pair of vertices lies on a cycle of length ≥ 3).
- Returns acceptable solutions with hundreds or more agents, orders of magnitude faster than established MAPF solvers.
- Requires only per-agent distance-to-goal tables. Priorities increase with time since the goal was last reached.

**LaCAM (Okumura, AAAI 2023)** **[S]** — [AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/view/26377)
- Two-level search. Each high-level node is a configuration of all agents. The low level lazily generates constraints ("agent i goes to v next"), and PIBT generates a successor configuration consistent with them.
- Complete: returns a solution or reports non-existence.
- Comparable to or better than state-of-the-art suboptimal solvers in success rate, runtime and sum-of-costs.

**LaCAM\* (Okumura, IJCAI 2023)** **[S]** — [IJCAI 2023 pp. 243–251](https://ijcai.org/proceedings/2023/28)
- Anytime version that eventually converges to optimal for accumulated transition costs (Theorem 1).
- Solved 99% of MovingAI benchmark instances with up to about 1,000 agents within 10 s on a desktop PC.
- Improves successor generation for faster initial solutions.

**Engineering LaCAM\* (Okumura, AAMAS 2024)** **[S]** — [AAMAS 2024 p1501](https://aamas.csc.liv.ac.uk/Proceedings/aamas2024/pdfs/p1501.pdf); [code: Kei18/lacam3](https://github.com/Kei18/lacam3/wiki)
- Engineering techniques include PIBT with swap, Monte-Carlo configuration generation, dynamic guidance, iterative refinement and multi-threading **[T, from training memory of the paper]**.
- About 30% average cost reduction on random-32-32-20 with 409 agents **[S]**.
- A 2026 critique says guidance precomputation can take dozens of seconds on large instances **[S, secondary]**.
- Follow-up: "Real-Time LaCAM" (2025) provides real-time operation with completeness guarantees **[S]** — [arXiv 2504.06091](https://arxiv.org/html/2504.06091v2)

**Push-and-swap (Luna & Bekris, IJCAI 2011)** **[T]** — [IJCAI 2011](https://www.ijcai.org/Proceedings/11/Papers/059.pdf)
- Two macro-operators: push (move toward goal, pushing others aside) and swap (exchange two agents at a vertex of degree ≥ 3).
- Polynomial time. Claimed complete for graphs with at least two empty vertices, later shown incomplete in some cases.

**Push-and-rotate (de Wilde, ter Mors, Witteveen, JAIR 2014)** **[T]** — [JAIR 51](https://doi.org/10.1613/jair.4447)
- Fixes push-and-swap's completeness: complete for instances with at least two unoccupied vertices.
- Solution quality is poor, with very long plans.

**WHCA\* (Silver, AIIDE 2005)** **[S]** (via the RHCR paper) and **[T]** — [Silver 2005, AIIDE](https://ojs.aaai.org/index.php/AIIDE/article/view/18726)
- Cooperative A* (sequential space-time A* with a reservation table) is exactly lazystar's current PP. Silver's Hierarchical CA* uses a true-distance heuristic (via RRA*, the origin of the RRA* lazystar uses). Windowed HCA* plans only w steps ahead and rotates priorities.
- Incomplete and suboptimal.

### Inferences
- lazystar's heuristic machinery is already exactly HCA*: RRA* plus a space-time reservation table. The literature's ceiling for this approach is well known: incomplete, with failures in dense corridors.
- For scale and completeness on AGV grids, LaCAM(*) is the strongest choice. Its main input is a per-agent exact distance field, which RRA* already supplies (it can be fully expanded to a table). It does not use a Problem-trait single-agent search at all, so it would be a sibling solver next to the A* engine rather than a client of it.
- LaCAM/PIBT assume unit-size agents on a graph with vertex and swap conflicts. Drones with a separation radius > 1 voxel break PIBT's one-agent-per-vertex model. PIBT would need a "neighbourhood occupancy" check, so completeness proofs would no longer apply.

### Gaps
- The often-quoted "LaCAM solves 10,000 agents in seconds" was NOT confirmed this session. Snippets for LaCAM* mention up to about 1,000 agents. The 10k figure may come from the LaCAM AAAI paper's warehouse experiments or Okumura's talks; it needs checking.
- Exact PIBT runtimes (ms per step) were not confirmed.

---

## 4. Space-time single-agent techniques: SIPP, continuous time, k-robustness, large agents, lifelong, 3D drones

### Takeaway
SIPP is the key low-level upgrade for lazystar. It collapses (cell, t) states into (cell, safe interval) states. It is optimal and complete when waiting is unrestricted, and it is the low level used by CCBS, MAPF-LNS2 (SIPPS) and many PP and CBS implementations. k-robust and large-agent MAPF formalise separation radii as extended conflict definitions. RHCR and WPPL (windowed plus PIBT/LNS) are the state of the art for lifelong warehouses. Hönig et al. show that ECBS on a roadmap followed by safe-corridor trajectory optimisation scales to hundreds of quadrotors.

### Cited Findings
**SIPP (Phillips & Likhachev, ICRA 2011)** **[T]** — [doi 10.1109/ICRA.2011.5980306](https://doi.org/10.1109/ICRA.2011.5980306)
- A state is (configuration, safe interval), where a safe interval is a maximal contiguous collision-free time interval for that configuration.
- A successor is generated at the earliest arrival time within each safe interval of the neighbour.
- Optimality and completeness are proven with respect to the time-discretised search when waiting is allowed: arriving earliest dominates.
- The number of states depends on the number of intervals, not on the time horizon. This yields large speedups over (cell, t) A* when dynamic obstacles are sparse.
- Known caveats: in weighted or focal variants, or with kinodynamic constraints, the earliest-arrival dominance argument can break. Correct bounded-suboptimal SIPP needs duplicate states, e.g. Yakovlev, Andreychuk and Stern (ICAPS 2020) "Revisiting bounded-suboptimal safe interval path planning" **[T]** — [ICAPS 2020](https://ojs.aaai.org/index.php/ICAPS/article/view/6687)

**CCBS (Andreychuk, Yakovlev, Atzmon, Stern, IJCAI 2019)** **[S]** — [arXiv 1901.05506](https://arxiv.org/pdf/1901.05506); [IJCAI 2019](https://ijcai.org/proceedings/2019/6)
- Combines CBS with a customised SIPP low level.
- The first MAPF algorithm to handle non-unit action durations, continuous time, non-grid domains and agents with volume while remaining optimal and complete. It is slower than grid solvers.

**Improved CCBS (AAAI 2021)** **[S]** — [AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/17338)
- Adds prioritised conflicts, disjoint splitting and high-level heuristics, sometimes solving almost twice as many agents.
- An AIJ 2022 journal version "Multi-agent pathfinding with continuous time" exists **[T]**. Not confirmed in search.

**k-robust MAPF (Atzmon, Stern, Felner, Wagner, Barták, Zhou, SoCS 2018; JAIR 2020)** **[T]** — [JAIR 67 (2020)](https://doi.org/10.1613/jair.1.11734)
- A plan is k-robust if it remains conflict-free when any agent is delayed by up to k steps.
- Conflict definition: a_i at v at t and a_j at v at t' with |t − t'| ≤ k.
- k-robust CBS adds range constraints (agent cannot be at v during [t, t+k]).
- Also covers p-robust (probabilistic) variants.

**Large agents (Li, Surynek, Felner, Ma, Kumar, Koenig, AAAI 2019)** **[T]** — [AAAI 2019](https://doi.org/10.1609/aaai.v33i01.33017627)
- Agents occupy several cells. Conflicts are defined geometrically, as an overlap of the occupied sets.
- MC-CBS (multi-constraint CBS) adds sets of constraints per branch, e.g. blocking all cells that would overlap, so that CBS does not need many symmetric branches.
- Optimal and complete.

**Relevance of large-agent and k-robust results to lazystar** (inference)
- lazystar's "reservations inflated by separation radius" is the PP analogue of large-agent conflicts.
- In CBS, inflation should go into conflict detection plus multi-constraints, not into duplicating constraints per agent.

**RHCR (Li, Tinka, Kiesel, Durham, Kumar, Koenig, AAAI 2021)** **[S]** — [AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/17344); [code](https://www.github.com/Jiaoyang-Li/RHCR)
- Lifelong MAPF is split into windowed MAPF problems, re-solved every h steps with window w ≥ h. Collisions beyond w are ignored.
- Windowed solvers supported: WHCA*, ECBS, PBS.
- High-quality solutions for up to 1,000 agents, about 38.9% of the empty cells, on a simulated warehouse.
- Not complete, not optimal.

**WPPL (Jiang, Zhang, Veerapaneni, Li, 2024)** **[S]** — [arXiv 2404.16162](https://arxiv.org/html/2404.16162v1)
- Winner of the 2023 League of Robot Runners, which was sponsored by Amazon Robotics.
- PIBT builds an initial windowed plan, and windowed MAPF-LNS refines it. The LNS is parallelised by asynchronously replanning agent groups and checking them sequentially.
- Scores of about 1.0 on most LoRR instances (e.g., Sortation with 10,000 agents scored 0.997).
- Limitations: congestion and myopia, suggesting traffic guidance as a future direction.

**Hönig, Preiss, Kumar, Sukhatme, Ayanian, "Trajectory Planning for Quadrotor Swarms" (T-RO 2018)** **[S]** — [author PDF](https://act.usc.edu/publications/Hoenig_TRO2018.pdf)
- Three stages:
  1. Roadmap generation.
  2. Discrete planning with ECBS (an ECBS/C variant with generalised conflicts on roadmaps).
  3. Continuous refinement: per-robot trajectory optimisation inside safe corridors, sequences of convex polyhedra, with piecewise Bézier curves.
- Downwash is modelled as an axis-aligned ellipsoid (taller vertically). This is an anisotropic separation radius.
- "Hundreds of quadrotors" in obstacle-rich environments within minutes.
- The ISAR 2017 precursor (Preiss et al.) reports up to 200 robots in simulation and 32 real quadrotors **[S]** — [Preiss ISAR 2017](https://act.usc.edu/publications/Preiss_ISAR2017.pdf)

### Inferences
- For lazystar's 32 drones in 64×64×16 at 476 ms, the bottleneck is likely (voxel, t) state blowup in sparse 3D space with long horizons. SIPP should reduce expansions substantially, since 3D voxel space is mostly free and safe intervals are few and long.
- Hönig et al. support using a conflict definition based on ellipsoidal (anisotropic) separation for drones, i.e. larger vertical clearance for downwash. lazystar's inflation radius should become an anisotropic shape (rx, ry, rz).
- A separation radius in a voxel grid also implies edge-sweep conflicts: two agents moving past each other diagonally can violate separation mid-edge. CCBS-style continuous checks or swept-volume checks in `edge_valid` cover this.

### Gaps
- I could not verify the CCBS AIJ 2022 journal details.
- I could not verify the exact Hönig T-RO experiment counts (journal version).
- I found no peer-reviewed benchmark of SIPP vs (cell, t) A* specifically for 3D voxel swarms. The speedup claim for 3D is an inference.

---

## 5. Benchmarks and competitions

### Takeaway
The MovingAI MAPF benchmark (Stern et al. 2019) is the standard: grid maps with 25 "random" and 25 "even" scenarios each, adding agents incrementally up to about 1,000 or more on large maps. The League of Robot Runners (2023, 2024) is the lifelong, warehouse-style benchmark, with thousands to 10,000 agents and per-step time limits. The 2023 winner was a PIBT+LNS hybrid (WPPL).

### Cited Findings
**MovingAI MAPF benchmark (Stern et al., SoCS 2019)** **[T]** — [arXiv 1906.08291](https://arxiv.org/abs/1906.08291); [movingai.com/benchmarks/mapf](https://movingai.com/benchmarks/mapf.html)
- 33 grid maps: empty, random, rooms, mazes, city (Berlin/Boston/Paris 256×256), game (DAO/DA), warehouse.
- Each map has 25 random plus 25 even scenarios. Instances are formed by taking the first k agents.
- Typical maps include random-32-32-20, warehouse-10-20-10-2-1, den520d and lak303d.

**Scale reported on MovingAI** **[S]**
- LaCAM*: 99% of instances solved in 10 s (≤ ~1,000 agents).
- MAPF-LNS2: 80% of the largest random-scenario instances solved in 5 min.
- Engineering LaCAM*: random-32-32-20 with 409 agents, about 30% cost reduction.
- Sources: [IJCAI 2023](https://ijcai.org/proceedings/2023/28); [AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/21266); [AAMAS 2024](https://aamas.csc.liv.ac.uk/Proceedings/aamas2024/pdfs/p1501.pdf)

**League of Robot Runners 2023** **[S]** — [Shadoks note](https://pageperso.lis-lab.fr/guilherme.fonseca/lrr23.pdf); [WPPL paper](https://arxiv.org/html/2404.16162v1)
- Ten lifelong MAPF instances.
- The Shadoks team (Gonzalez-Lorenzo & da Fonseca) found the best solution on 6 of 10 main-round instances.
- WPPL is described as the overall winning solution.
- Instances included City (3,000 agents), Game (4,000), Sortation (10,000) and Random (800).

**League of Robot Runners 2024** **[S, weak]** — [news report](https://www1.ru/en/news/2025/03/23/rossiiskie-ucenye-oderzali-pobedu-na-mezdunarodnom-konkurse-po-robototexnike.amp.html)
- A secondary news report says an HSE University team won first place in all categories of the 2024 edition. It is unverified and dated inconsistently.

### Inferences
- lazystar's test sizes are small relative to the benchmark: 64×48 with 40 agents, 128×96 with 160 agents. The 160-agent, 128×96 case (about 1.3% density) should be trivial for PIBT/LaCAM. Struggling at 512k expansions points to PP ordering issues rather than inherent difficulty.
- lazystar should evaluate on MovingAI maps (random-32-32-20, warehouse, den520d) to compare against published success-rate curves.

### Gaps
- I found no official LoRR 2023/2024 leaderboard page. The time-per-step limit and the 2024 winner's method are not documented here.
- I found no standard 3D drone MAPF benchmark in the literature searched.

---

## 6. What each algorithm needs from the low-level planner (mapping onto lazystar's Problem trait)

### Takeaway
Most MAPF frameworks reduce to five low-level capabilities:
1. Negative vertex/edge constraints, already expressible via `vertex_valid`/`edge_valid`.
2. Range/interval constraints, best handled with SIPP states.
3. Positive (landmark) constraints and goal-time/length constraints.
4. Focal or bounded-suboptimal search with a secondary "number of conflicts" heuristic.
5. Soft-obstacle (collision-minimising) lexicographic costs.

PIBT/LaCAM need none of these. They need only distance tables.

### Cited Findings (per algorithm; sources as in Sections 2–4)

| Algorithm | Guarantee | Low-level needs |
|---|---|---|
| CBS / ICBS | Optimal (SoC), complete if solvable | Optimal space-time A* with (v,t) and (u,v,t) negative constraints; conflict-avoidance-table tie-breaking; MDDs for cardinality (ICBS) **[T]** [AIJ 2015](https://doi.org/10.1016/j.artint.2014.11.006) |
| CBS + disjoint splitting | Optimal | Positive constraints (must be at v at t) → landmark-segmented search **[T]** [ICAPS 2019](https://ojs.aaai.org/index.php/ICAPS/article/view/3487) |
| CBSH / WDG | Optimal | MDDs per agent; 2-agent sub-solves for WDG **[T]** [IJCAI 2019](https://www.ijcai.org/proceedings/2019/63) |
| CBSH-RTC (symmetry) | Optimal | Barrier constraints (rectangle), range constraints (corridor), path-length constraints on goal arrival (target) **[S]** [AIJ 2021](https://arxiv.org/pdf/2103.07116) |
| ECBS | w-suboptimal, complete if solvable | Focal A* returning (path, f_min lower bound); secondary heuristic = #conflicts with other paths **[T]** [SoCS 2014](https://ojs.aaai.org/index.php/SOCS/article/view/18315) |
| EECBS | w-suboptimal | Same focal low level; high level uses EES + online-learned heuristic **[S]** [arXiv 2010.01367](https://arxiv.org/abs/2010.01367v2) |
| PBS | Incomplete, suboptimal | Plain reservation-respecting space-time A* (= current lazystar PP low level) **[T]** [arXiv 1812.06356](https://arxiv.org/abs/1812.06356) |
| ICTS | Optimal, complete | "All paths of exact cost c" (MDD construction), not single-path A* **[T]** [AIJ 2013](https://doi.org/10.1016/j.artint.2012.11.006) |
| M* | Optimal (ε-subopt inflated), complete | Per-agent optimal policies (backward distance fields) + joint-space search **[T]** [AIJ 2015](https://doi.org/10.1016/j.artint.2014.11.001) |
| BCP | Optimal | Pricing = shortest path with dual-modified edge costs on time-expanded graph **[T]** [IJCAI 2019](https://www.ijcai.org/proceedings/2019/185) |
| MAPF-LNS | Anytime, no guarantee | PP replanning of subsets (current low level) **[T]** [IJCAI 2021](https://www.ijcai.org/proceedings/2021/568) |
| MAPF-LNS2 | Incomplete, anytime repair | SIPPS: SIPP with soft obstacles, lexicographic (collisions, length) **[S]** [AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/21266) |
| PIBT | Reachability on biconnected graphs | Distance-to-goal tables only **[S]** [arXiv 1901.11282](https://arxiv.org/abs/1901.11282v5) |
| LaCAM / LaCAM* | Complete / complete + eventually optimal | Distance tables + PIBT successor generator; no single-agent search **[S]** [AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/view/26377), [IJCAI 2023](https://ijcai.org/proceedings/2023/28) |
| CCBS | Optimal, complete (continuous time) | Continuous-time SIPP with geometric collision intervals **[S]** [IJCAI 2019](https://ijcai.org/proceedings/2019/6) |
| k-robust CBS | Optimal k-robust | Range constraints [t, t+k] **[T]** [JAIR 2020](https://doi.org/10.1613/jair.1.11734) |
| MC-CBS (large agents) | Optimal, complete | Sets of vertex constraints per branch (geometric overlap) **[T]** [AAAI 2019](https://doi.org/10.1609/aaai.v33i01.33017627) |
| ECBS + corridors (drones) | w-subopt discrete + safe continuous | Roadmap focal search with generalised (shape-based) conflicts **[S]** [T-RO 2018](https://act.usc.edu/publications/Hoenig_TRO2018.pdf) |

### Inferences
- **Already supported:** negative vertex/edge constraints (`vertex_valid`, `edge_valid`), goal predicate with time (target constraints), admissible RRA* heuristic (unchanged under constraints).
- **Missing:**
  - (a) A focal or bounded-suboptimal open list with a pluggable secondary key, needed for ECBS, EECBS and Hönig-style drone planning. It must also return f_min as a lower bound.
  - (b) A safe-interval state representation, needed for SIPP, CCBS and SIPPS. Range constraints map to "unsafe interval" lists per cell.
  - (c) Soft constraints: a cost or penalty hook such as `edge_penalty`/`vertex_penalty` instead of only boolean validity, needed for LNS2 and conflict-avoidance tie-breaking.
  - (d) Positive or landmark constraints, needed for disjoint splitting. Optional.
- **Heuristic note:** the "waiting lower bound" part of lazystar's max-heuristic, i.e. the earliest time the goal is free of future reservations, is a form of target reasoning. Under CBS length constraints it can also tighten the heuristic.

### Gaps
- I found no published guidance specific to generic Problem-trait engines. The mapping above is my synthesis.

---

## 7. Recommended roadmap for lazystar

### Takeaway
Upgrade in stages, ordered by cost and benefit:
1. SIPP state space in the low level.
2. PBS and/or LNS2-style repair on top of the existing PP.
3. A LaCAM(*) sibling solver for completeness and scale on unit-size AGVs.
4. A focal low level enabling ECBS/EECBS for bounded-suboptimal guarantees, including for drones with anisotropic separation.

CBSH2-RTC-level optimal solving should come last and only if optimality is a product requirement.

### Cited Findings (supporting evidence for prioritisation)
- PP plus random restarts is beaten by LNS2, which repairs colliding paths with SIPPS and solves 80% of the largest benchmark instances in 5 min **[S]** — [AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/21266)
- LaCAM* solves 99% of benchmark instances (≤ ~1k agents) in 10 s and is complete and eventually optimal **[S]** — [IJCAI 2023](https://ijcai.org/proceedings/2023/28)
- The 2023 lifelong warehouse competition was won by a PIBT plus windowed-LNS hybrid **[S]** — [WPPL](https://arxiv.org/html/2404.16162v1)
- RHCR with PBS or ECBS handles 1,000-agent warehouses **[S]** — [AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/17344)
- ECBS plus safe corridors handles hundreds of quadrotors with downwash-aware (ellipsoidal) separation **[S]** — [T-RO 2018](https://act.usc.edu/publications/Hoenig_TRO2018.pdf)
- Symmetry reasoning gives up to 4 orders of magnitude smaller CBS trees **[S]** — [AIJ 2021](https://arxiv.org/pdf/2103.07116)

### Inferences (roadmap)
1. **SIPP low level (P0).**
   - Add a SIPP mode in which `successors` produce (cell, interval) states and the reservation table becomes per-cell sorted unsafe intervals, inflated by the separation radius.
   - Keep optimality with unbounded waits. With focal search, use duplicate-state SIPP (Yakovlev et al. 2020) to keep the bound valid.
   - Expected impact: the biggest win on 3D drones (long free intervals) and on the 512k-expansion struggling agents.
2. **Soft-cost hook plus LNS2 repair (P1).**
   - Add a penalty or lexicographic-cost option to the Problem trait.
   - Implement MAPF-LNS2: initial PP with soft collisions, then repeatedly replan colliding subsets.
   - Then implement MAPF-LNS for anytime sum-of-costs improvement.
   - Low risk, since it reuses PP.
3. **PBS (P1, cheap).**
   - A DFS over pairwise priorities that reuses the existing low level. It fixes ordering-induced failures of fixed-order PP.
4. **LaCAM / LaCAM\* sibling solver for AGVs (P2).**
   - Implement PIBT plus LaCAM over full distance tables. RRA* can be run to exhaustion per goal, or with BFS on a unit grid.
   - Gives completeness and thousands of agents. Use it as a fallback when PP or LNS fails, or as the primary solver for lifelong, RHCR-style operation (windowed PIBT plus LNS, as in WPPL).
   - Large-agent separation needs a footprint-occupancy generalisation of PIBT's vertex check, and the guarantees no longer hold.
5. **Focal low level plus ECBS → EECBS (P2).**
   - Add a FOCAL list with a secondary key (conflict count via a conflict-avoidance table) and return f_min.
   - Build CBS around the Problem trait using constraint sets checked in `vertex_valid`/`edge_valid`. For separation radii, use geometric conflict detection plus multi-constraints (MC-CBS) to avoid symmetric branching. For drones, use anisotropic (ellipsoidal) footprints and swept-edge checks.
   - EECBS gives w-bounded guarantees at hundreds of agents.
6. **Optimal CBS extras (P3, optional).**
   - Prioritised conflicts via MDDs, WDG heuristic, rectangle/corridor/target reasoning, disjoint splitting.
   - Only if provable optimality is needed.
7. **Evaluation (throughout).**
   - Adopt MovingAI scenarios: random-32-32-20, warehouse-10-20-10-2-1, den520d, at increasing agent counts.
   - For lifelong AGVs, use LoRR-style throughput metrics.
   - Report success rate vs agents at fixed time limits, as the papers do.

### Gaps
- No source directly compares these options on 3D voxel swarms with separation radii. Priorities for the drone case are extrapolated from 2D evidence and from Hönig et al. (2018).
