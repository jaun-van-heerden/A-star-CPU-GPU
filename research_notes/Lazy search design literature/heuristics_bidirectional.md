# Heuristic design for high-dimensional state spaces and bidirectional heuristic search theory

Scope note: this session could run web searches but could not fetch full texts. arxiv.org and webdocs.cs.ualberta.ca do not resolve in this sandbox, so the full PDFs of MM, NBS, Eckerle et al. and the differential-heuristic papers could not be opened. Claims marked **[verified]** come from the search results' abstracts and summaries of the primary source. Claims marked **[background]** are standard textbook or literature facts. They are cited to the primary source but were not re-checked against the full text this session, and the report writer should treat their exact numbers with care. Inferences for lazystar are kept in the "Inferences" subsections.

Recap of the target domain (from the assignment):
- N-link planar arm, 3–10 joints, 72 steps per joint, axis-only (4-connected-style) moves, per-joint weights w_i.
- Current heuristic: h_M(q) = Σ_i w_i·|Δq_i|, with wrap-around on the joint circle where applicable.
- 22–49% of configurations are free.
- Optimal A* solves 2 of 12 five-link queries within 300k expansions.
- There is also a certified-free-box k-d tree built with interval forward kinematics.

---

## 1. Abstraction heuristics (PDBs, additive/disjoint PDBs, max, hierarchical A*, homomorphisms, cost partitioning, merge-and-shrink): which apply to robot joint spaces?

### Takeaway
An abstraction heuristic (exact distance in a homomorphic image of the state space) is always admissible and consistent. Several of them can be combined:
- by **max**, always;
- by **sum**, only when each operator's cost is split across the abstractions so the shares add up to at most its real cost (disjoint PDBs or cost partitioning).

For a serial arm there is a natural homomorphism: **project onto the proximal sub-arm (joints 1..k) and delete the distal links**. Any collision-free full configuration projects to a collision-free sub-arm configuration, so the projection preserves edges. A per-query backward Dijkstra over 72^k cells, which charges only joints 1..k, can be **added** to the weighted Manhattan term for joints k+1..N, and the sum stays admissible and consistent. This is the most directly applicable "big win" family. The certified-free-box tree is only admissible as an abstraction if it is used as an **over-approximation** of free space (every box not certified-colliding), not as the certified-free under-approximation.

### Cited Findings
- **Pattern databases (Culberson & Schaeffer 1998, *Computational Intelligence* 14(3)).**
  - A PDB stores the exact cost of solving an abstracted subproblem for every abstract state. It is built by a backward breadth-first search (or Dijkstra) from the abstract goal.
  - Abstract distance is admissible because every concrete path maps to an abstract path that costs no more. It is consistent because each abstract edge costs at most the concrete edge it comes from.
  - PDBs are goal-specific. They only give heuristics for a single goal state, which is why they fit arbitrary start/goal problems poorly. [verified, as stated in Sturtevant et al. 2009] — [IJCAI 2009 proceedings](https://ijcai.org/proceedings/2009/107)
- **Additive / disjoint PDBs (Korf & Felner 2002, AIJ 134; Felner, Korf & Hanan 2004, JAIR 22:279–318).**
  - The problem is partitioned into disjoint subproblems whose solution costs "can be summed without overestimating the original cost".
  - A second method chooses the partition dynamically for each state.
  - The sliding-tile puzzle is the main testbed. A 7-8 static partition gives an optimal 15-puzzle solver with significantly reduced running time (secondary summary). [verified] — [JAIR record](https://jair.org/index.php/jair/article/view/10391); [arXiv 1107.0050](https://arxiv.org/pdf/1107.0050)
  - Condition for additivity: each operator's cost must be counted in at most one PDB. In the tile puzzle, a PDB counts only moves of its own tiles. [background] — [JAIR](https://jair.org/index.php/jair/article/view/10391)
  - Reported 15/24-puzzle node counts: not retrieved this session (see Gaps).
- **General theory of additive abstractions (Yang, Culberson, Holte, Zahavi, Felner 2008, JAIR 32).**
  - Formal conditions under which the sum of abstraction heuristics is admissible and consistent.
  - The core condition is that each abstraction has its own cost function and, for every concrete operator, the abstract costs sum to at most the concrete cost. [background] — [arXiv 1111.0067 "A General Theory of Additive State Space Abstractions"](https://ar5iv.arxiv.org/html/1111.0067)
- **Cost partitioning (Katz & Domshlak 2008/2010; Seipp & Helmert).** If cost functions c_1..c_m satisfy Σ_i c_i(o) ≤ c(o) for every operator o, then Σ_i h_i^{c_i} is admissible. This is the planning generalisation of disjoint PDBs. [background]
  - **Saturated cost partitioning (Seipp, Keller & Helmert, JAIR 67:129–167, 2020).** Each heuristic in turn takes only the costs it needs, and the remainder is passed on. The order of heuristics matters, and the authors find good orders by greedy search and hill climbing. [verified] — [JAIR 2020](https://jair.org/index.php/jair/article/download/11673/26557/22832); [edoc.unibas.ch](https://edoc.unibas.ch/78717)
  - Saturated cost partitioning dominates greedy landmark heuristics. It is "much faster to compute" than optimal (LP-based) cost partitioning, which is "often prohibitively expensive". [verified] — [AAAI 2017 "Narrowing the Gap…"](https://ojs.aaai.org/index.php/AAAI/article/view/11022)
- **Max over PDBs.** The max of admissible heuristics is admissible, and the max of consistent heuristics is consistent. Holte et al. (2004/2006, "Multiple pattern databases", ICAPS / AIJ) report that many smaller PDBs combined with max often beat one large PDB of the same total memory. [background]
- **Hierarchical A* (Holte, Perez, Zimmer & MacDonald, AAAI-96, pp. 530–535).**
  - It uses **homomorphism abstractions**, computes abstract distances on demand by searching a hierarchy of abstract spaces, and caches results so the same abstract states are not re-expanded in successive searches.
  - It targets **Valtorta's barrier**: with embedding abstractions searched on demand, A* using the abstraction heuristic cannot expand fewer *total* nodes (base plus abstract) than blind search.
  - Result: Hierarchical A* expanded roughly **6× fewer states** than the original A* with abstraction and **broke Valtorta's barrier in about half** of the testbeds. [verified] — [AAAI-96 page](https://aaai.org/papers/079-aaai96-079-hierarchical-a-searching-abstraction-hierarchies-efficiently/); [TR-95-18](https://webdocs.cs.ualberta.ca/~holte/Publications/tr-95-18.abstract.pdf)
  - This is the same idea as Silver's Reverse Resumable A*: compute abstract goal-distances lazily and resumably, and cache them. The AGV result in the assignment is an instance of it.
- **Merge-and-shrink (Helmert, Haslum, Hoffmann & Nissim, JACM 61(3), 2014).**
  - It builds a factored abstraction by repeatedly taking the synchronised product of two abstractions (merge) and then reducing the size by grouping abstract states (shrink).
  - Bisimulation-based shrinking can give perfect heuristics in some domains. It generalises PDBs, which are the special case of merging only and projecting onto a variable subset.
  - Admissible and consistent. [background; full paper not retrieved this session]

### Inferences
- **Sub-arm projection PDB (main recommendation).** Let φ_k(q) = (q_1..q_k), the first k joints from the base. Delete links k+1..N from collision checking.
  - Why it preserves edges: if the full arm at q is free of obstacle and self-collision, the sub-arm at φ_k(q) is also free, because removing links can only remove collision pairs.
  - A move on joint j ≤ k maps to a move in the abstract space. A move on joint j > k maps to a self-loop.
  - So φ_k is a homomorphism, and exact weighted distance in the k-D abstract grid, d_k, is admissible and consistent.
  - **Additive version:** charge joints 1..k inside the PDB and joints k+1..N with weighted Manhattan, h(q) = d_k(φ_k(q), φ_k(goal)) + Σ_{i>k} w_i|Δq_i|. This is a valid cost partition: each operator's cost goes to exactly one component. It therefore dominates the current h_M, because d_k ≥ Σ_{i≤k} w_i|Δq_i|.
  - Size and cost: 72^3 = 373,248 cells and 72^4 ≈ 26.9M cells, built per query (goal-specific) by backward Dijkstra, or lazily with RRA*. Collision checks in the abstract space are for a shorter arm, so they are cheaper.
  - It captures the dominant cause of detours, which is the proximal links sweeping through obstacles. It ignores distal-link collisions, so it is weakest when the end-effector region is cluttered.
- **Distal sub-arm abstractions.** These do not project cleanly, because distal link poses depend on the proximal joints.
  - A sound alternative is a "relative" abstraction over (q_{k+1}..q_N) that keeps only self-collision among the distal links. It is admissible, but probably weak.
  - Another option is a max over several proximal-prefix PDBs with different k and different cost partitions, for example PDB over {1,2,3} plus Manhattan on the rest, max'd with PDB over {1,2} plus Manhattan on the rest. [inference]
- **Certified-free-box k-d tree.**
  - Certified-free boxes **under-approximate** free space, so shortest paths restricted to them are upper bounds. Used as a heuristic they are inadmissible. They are still useful as an inadmissible heuristic in MHA* or EES (Sections 3–4), or as an E-graph.
  - For an **admissible** coarse abstraction, take the abstract states to be all leaves *not certified colliding*, which over-approximates free space. Use edge costs equal to the minimum weighted L1 gap between adjacent boxes, which is 0 for touching boxes, plus a box-to-box weighted L1 lower bound.
  - Dijkstra from the goal's box then gives an admissible and consistent heuristic, a form of hierarchical A* or homomorphic abstraction. Interval FK can certify colliding boxes as well as free ones, so this needs only a three-valued tree (free / colliding / unknown). [inference]
- Valtorta's barrier warns that an abstraction computed on demand per query must be much smaller than the base space or heavily cached. For a 5-link arm, 72^3 abstract cells against the 300k base expansions observed today is the right order of magnitude. A 72^4 table is not, unless it is built lazily or reused across queries with the same goal. [inference]

### Gaps
- Exact node counts for the additive PDBs on the 15- and 24-puzzles (Korf & Felner 2002; Felner et al. 2004) were not retrieved, because full-text fetch was blocked.
- No published work was found that applies PDBs or additive abstractions over joint subsets to manipulators. The sub-arm PDB above is an inference, not a published result.
- Merge-and-shrink primary-source details were not retrieved this session.

---

## 2. Differential heuristics / ALT landmarks and FastMap: admissible embeddings

### Takeaway
Differential heuristics (DH) store true distances from a few pivots p:
- h(a,b) = max_p |d(a,p) − d(b,p)|.
- By the triangle inequality this is admissible and consistent in undirected graphs.
- They work for arbitrary start/goal pairs, and the original paper reported **6–14× speedups** over traditional heuristics on explicit graphs.

FastMap produces an L1 embedding with similar guarantees, and DH and FastMap complement each other. Both need a full single-source search per pivot over the *entire* state space. That is infeasible at full resolution for ≥5 joints (72^5 ≈ 1.9×10^9 states), so for the arm they apply only on a coarse abstraction (sub-arm grid or box tree).

### Cited Findings
- **Sturtevant, Felner, Barer, Schaeffer & Burch, "Memory-Based Heuristics for Explicit State Spaces," IJCAI 2009, pp. 609–614.**
  - Introduces "true distance heuristics", which store true distances between pairs of states.
  - The differential heuristic is h(a,b) = max over canonical states s of |d(a,s) − d(b,s)|.
  - Experiments report a **6–14 fold** search-speed improvement over traditional heuristics.
  - Motivation: arbitrary start/goal problems such as GPS routing, where goal-specific PDBs do not apply. [verified] — [IJCAI 2009](https://ijcai.org/proceedings/2009/107); [DBLP](https://dblp.uni-trier.de/rec/conf/ijcai/SturtevantFBSB09.html)
- **Compressed DH (Goldenberg, Sturtevant, Felner & Schaeffer, AAAI 2011).** Improves the performance and memory usage of DH. [verified] — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/7823)
- **ALT (Goldberg & Harrelson, SODA 2005, "Computing the shortest path: A* search meets graph theory").**
  - Uses landmarks L and the triangle inequality, h(v) = max_L max(d(L,t) − d(L,v), d(v,L) − d(t,L)). The two terms make it valid for directed graphs.
  - The heuristic is feasible (consistent) and is used in bidirectional A* on road networks.
  - Landmark selection matters: "farthest" and "avoid" strategies outperform random choice. [background]
- **FastMap (Cohen, Uras, Jahangiri, Arunasalam, Koenig & Kumar, IJCAI 2018, "The FastMap Algorithm for Shortest Path Computations").**
  - Near-linear-time preprocessing that builds an explicit Euclidean/L1 embedding. The heuristic between any two nodes is then a closed-form computation.
  - It "produces admissible and consistent heuristics".
  - With equal memory, A* using FastMap runs as fast as or faster than A* using DH.
  - DH and FastMap have complementary strengths and can be combined (by max). [verified] — [IJCAI 2018](https://www.ijcai.org/proceedings/2018/198); [arXiv 1706.02792](https://arxiv.org/pdf/1706.02792)
- **Mashayekhi, Atzmon & Sturtevant, AAAI 2023.**
  - "As an admissible heuristic, FastMap is not as strong as previously suggested".
  - Combining FastMap with differential-heuristic ideas significantly improves it. [verified] — [AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/view/26469)

### Inferences
- Memory and time: DH costs O(|pivots| × |V|) memory and one Dijkstra per pivot.
  - For a 3-link arm, 72^3 = 373k states per pivot, which is trivial.
  - For a 5-link arm, 1.9e9 states per pivot, roughly 4 GB at 16-bit, plus the cost of computing it. That is impractical.
  - For 7 or more links, it is impossible at full resolution.
- DH or FastMap on the **abstract** graph (proximal sub-arm grid, or the box tree's over-approximation graph) stays admissible for the base space. The reason is that d_abstract ≤ d_base and DH on the abstract graph lower-bounds d_abstract.
- DH fits multi-query settings, because it is goal-independent and can be reused for any start/goal in a fixed environment. A per-query PDB is cheaper when there is one goal per environment. [inference]
- The arm's state graph is undirected (reversible moves, symmetric weights), so the simple DH formula applies directly. [inference]

### Gaps
- No published use of DH, ALT or FastMap on manipulator C-space grids was found.

---

## 3. Robot-specific heuristics: workspace BFS, MHA*, E-graphs, adaptive dimensionality, learned heuristics

### Takeaway
The Likhachev-group manipulation planners solve 7-DOF arms with **inadmissible but informative** heuristics:
- a 3-D workspace BFS distance for the end-effector;
- combined with weighted A* or ARA* (bounded suboptimal);
- or with **Multi-Heuristic A*** (MHA*), which uses arbitrarily inadmissible heuristics while one consistent "anchor" heuristic keeps a w1·w2 suboptimality bound.

Two further techniques also give bounded-suboptimal speedups:
- E-graphs, which reuse earlier solution paths;
- adaptive dimensionality, which plans in high dimensions only where needed.

SAIL learns heuristics that minimise *search effort* rather than estimation error. None of these is admissible, so they suit lazystar's weighted or anytime modes.

### Cited Findings
- **Cohen, Chitta & Likhachev, "Search-based Planning for Manipulation with Motion Primitives," ICRA 2010.**
  - Efficiency comes from informative, fast-to-compute heuristics, small motion primitives, and ARA*. [verified] — [CMU RI](https://www.ri.cmu.edu/publications/search-based-planning-for-manipulation-with-motion-primitives); [IEEE](https://ieeexplore.ieee.org/document/5509685/footnotes)
  - Follow-ups: adaptive motion primitives (ICRA 2011), and "Single- and Dual-Arm Motion Planning with Heuristic Search" (IJRR 2014). [verified] — [ICRA 2011 PDF](https://www.cs.cmu.edu/~maxim/files/armplanwithadaptmprim_icra11.pdf); [CMU RI IJRR](https://ri.cmu.edu/?p=109491)
  - The heuristic is a **3-D breadth-first search over workspace voxels**, from the goal end-effector position, around obstacles. It guides the C-space search but "forgoes information about the robot's reachability", so it can mislead. [verified, via a citing paper] — [arXiv 2107.02829](https://arxiv.org/pdf/2107.02829)
- **Multi-Heuristic A* (Aine, Swaminathan, Narayanan, Hwang & Likhachev, RSS 2014; IJRR 35(1–3):224–243, 2016).**
  - Takes multiple arbitrarily inadmissible heuristics plus one consistent anchor heuristic.
  - It is complete and bounded suboptimal.
  - Two variants: IMHA*, with an independent g per queue, and SMHA*, with a shared g.
  - Reported bound: cost ≤ w1·w2·C*, where w1 inflates the anchor and w2 bounds how far an inadmissible queue may lag the anchor.
  - SMHA* expands each state at most twice. [verified via abstract and secondary summaries; theorem text not read] — [CMU RI](https://www.ri.cmu.edu/publications/multi-heuristic-a-2); [RSS X](https://m.roboticsproceedings.org/rss10/p56.html)
- **E-Graphs (Phillips, Cohen, Chitta & Likhachev, RSS 2012).**
  - Builds an experience graph from earlier plans and biases weighted A* toward it with an inflation ε_E ≥ 1.
  - Complete, and bounded suboptimal with respect to the original graph.
  - "Significant speedups over planning from scratch", particularly for single-arm and dual-arm mobile manipulation. [verified] — [RSS VIII](https://roboticsproceedings.org/rss08/p43.html); [CMU RI](https://www.ri.cmu.edu/publications/e-graphs-bootstrapping-planning-with-experience-graphs)
  - Background on the E-graph heuristic: it is computed over the graph of experience edges, with ordinary moves charged at ε_E times the base heuristic. The suboptimality bound is ε·ε_E. [background]
- **Adaptive dimensionality.**
  - Gochev, Cohen, Butzke, Safonova & Likhachev, SoCS 2011: plans in a low-dimensional space and introduces high-dimensional regions only where needed. This "often reduces drastically the size of the state-space". Experiments included a 7-DOF PR2 arm and were "substantially faster" than state-of-the-art planners, but the abstract gives no factor. [verified] — [SoCS 2011](https://ojs.aaai.org/index.php/SOCS/article/view/18204)
  - Incremental version, ICAPS 2013: up to **5× speedup** on 3-D (x, y, θ) planning with full-body collision checking. [verified] — [CMU RI](https://www.ri.cmu.edu/publications/incremental-planning-with-adaptive-dimensionality)
- **SAIL, "Learning Heuristic Search via Imitation" (Bhardwaj, Choudhury & Scherer, CoRL 2017, PMLR 78:271–280).**
  - Small estimation error can still produce a large search wavefront, so the method trains the heuristic or policy to imitate an oracle's "expansions-to-go", computed by dynamic programming with full world knowledge.
  - It beats behaviour-cloning and RL baselines, and learns to escape bug-traps. It is not admissible. [verified] — [PMLR](https://proceedings.mlr.press/v78/bhardwaj17a.html)

### Inferences
- For the planar arm, the analogue of workspace BFS is a 2-D grid BFS from the goal end-effector (and/or elbow) position around obstacles. Several such "keypoint" BFS heuristics, one per link tip, plus the box-tree path length are natural inadmissible heuristics for MHA*. Weighted Manhattan, or better the sub-arm PDB, is the consistent anchor.
- This gives bounded suboptimality without needing a strong admissible heuristic, and it matches lazystar's observation that weighted A* (w = 2..5) solves 4–5 of 12 queries.
- E-graphs fit lazystar's certified-free-box tree well. Paths through certified-free boxes are known to be collision-free, so they can serve as an experience graph without stored demonstrations. [inference]

### Gaps
- No exact expansion-count reductions were found for the workspace-BFS heuristic, MHA*, or E-graphs on arms.
- The MHA* theorem statements were not read in full.
- No learned-heuristic work specifically on N-link planar arms was found.

---

## 4. Bidirectional heuristic search theory: MM, fractional MM, NBS, GBFHS, DIBBS, front-to-front, must-expand pairs, when bidirectional beats unidirectional

### Takeaway
Since 2015 there has been a precise theory of when front-to-end bidirectional heuristic search (Bi-HS) helps.

- **Barker & Korf (2015):** with **strong** heuristics, front-to-end Bi-HS is generally beaten by unidirectional A* (or by bidirectional brute force). The gains appear when the heuristic is **weak**.
- **Eckerle et al. (2017):** characterise must-expand **pairs** (u,v) with lb(u,v) < C*. Any admissible front-to-end bidirectional algorithm must expand one node of each such pair.
- **Chen et al. (2017):** the minimum number of required expansions is a minimum **vertex cover** of the must-expand graph. **NBS** expands at most 2·VC, and no admissible front-to-end algorithm has a better worst case.
- **MM (Holte et al. 2016/2017):** priority max(f, 2g). It never expands beyond the midpoint and is optimal with merely admissible h.
- **GBFHS (2018):** reported to expand fewer nodes than MM and NBS.

lazystar's arm heuristic is weak (Manhattan ignores obstacles), so this theory predicts that NBS or MM could cut expansions substantially versus A*, without any new heuristic.

### Cited Findings
- **Kaindl & Kainz, "Bidirectional Heuristic Search Reconsidered," JAIR 7 (1997).**
  - Survey arguing that front-to-front methods are expensive per node.
  - The main inefficiency of front-to-end methods is the effort spent *after* the frontiers meet, to prove optimality, not a failure to meet.
  - Proposes "add" and "max" heuristic improvements based on the opposite search. [background] — [arXiv cs/9712102](https://arxiv.org/pdf/cs/9712102)
- **Barker & Korf, "Limitations of Front-to-End Bidirectional Heuristic Search," AAAI 2015, pp. 1086–1092.**
  - Front-to-end Bi-HS will likely be outperformed by unidirectional heuristic search or by bidirectional brute-force search. The result covers any front-to-end algorithm, not just specific ones.
  - Contrary to common belief, strong Bi-HS finds the optimal solution *late* in the search.
  - On 4-peg Towers of Hanoi, bidirectional brute force beats unidirectional search with PDBs. [verified] — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/9374); [PDF](https://ojs.aaai.org/index.php/AAAI/article/download/9374/9233)
  - Background on the underlying argument: A* expands nodes with f < C*. Bi-HS gains only on nodes that A* expands at depth g > C*/2 and that the backward search can avoid. With a strong h, few nodes have f < C* and g > C*/2. [background]
- **MM (Holte, Felner, Sharon & Sturtevant, AAAI 2016, Outstanding Paper; extended with Chen in AIJ 252:232–266, 2017).**
  - The first Bi-HS algorithm guaranteed to "meet in the middle": neither direction expands a node beyond the solution midpoint.
  - Formal proof that with an **admissible (not necessarily consistent)** heuristic, MM meets in the middle and returns an optimal solution. [verified] — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/10436); [AAAI-16 PDF](https://www.cse.sc.edu/~mgv/csce580sp17/gradPres/holte_BidirectionalAAAI2016.pdf)
  - Mechanics [background]:
    - Priority in each direction: pr(n) = max(f(n), 2g(n)).
    - Expand from the direction with the smaller minimum priority C = min(prmin_F, prmin_B).
    - Stop when U ≤ max(C, fmin_F, fmin_B, gmin_F + gmin_B + ε), where ε is the minimum edge cost.
    - MM0 (h = 0) is the bidirectional brute-force variant.
  - The paper's analysis divides states into near and far regions relative to start and goal. MM's advantage over A* comes from not expanding "far" states that A* expands when h is weak. [background]
- **Fractional MM (Shaham, Felner, Chen & Sturtevant, SoCS 2017, "The Minimal Set of States that Must Be Expanded in a Front-to-End Bidirectional Search").**
  - Parameterises the meeting point at a fraction p of C*.
  - With the correct parameter, this generalisation of MM is the optimal front-to-end bidirectional search (a theoretical result). [verified via search summary] — [SoCS PDF link](https://webdocs.cs.ualberta.ca/~nathanst/papers/shaham2017min.pdf)
- **Sufficient conditions for node expansion (Eckerle, Chen, Sturtevant, Zilles & Holte, ICAPS 2017).**
  - Assumes consistent heuristics and covers both front-to-front and front-to-end search.
  - The conditions are on **pairs** of states, and for each eligible pair only one of the two states must be expanded.
  - Front-to-end form: lb(u,v) = max(g_F(u) + h_F(u), g_B(v) + h_B(v), g_F(u) + g_B(v) + ε). If lb(u,v) < C* (along optimal-g paths), every admissible front-to-end Bi-HS must expand u or v.
  - Dechter & Pearl's unidirectional result (A* must expand every node with f < C*) is a special case.
  - BDS1 (front-to-front) is shown optimally efficient for a class of instances. [verified] — [ICAPS 2017](https://ojs.aaai.org/index.php/ICAPS/article/view/13825); [PDF](https://webdocs.cs.ualberta.ca/~nathanst/papers/eckerle17sufficient.pdf)
- **NBS (Chen, Holte, Zilles & Sturtevant, IJCAI 2017, DOI 10.24963/ijcai.2017/69).**
  - VC is defined as the minimum vertex cover of the bipartite must-expand graph G_MX.
  - NBS is admissible and front-to-end, and expands **≤ 2·VC** nodes. No admissible front-to-end algorithm has a worst case better than 2·VC.
  - Empirically, NBS "competes with or outperforms existing bidirectional search algorithms, and often outperforms A* as well". [verified] — [IJCAI](https://www.ijcai.org/proceedings/2017/69)
  - Mechanics [background]: NBS repeatedly selects the pair (u,v), one node from each open list, that minimises lb(u,v), and expands *both*. This greedy matching is the 2-approximation of vertex cover. It needs only an admissible h, and its consistency assumptions are for the bound.
  - Follow-up: DVCBS (Shperberg et al., AAAI 2019, "Enriching non-parametric bidirectional search algorithms") computes a dynamic vertex cover and expands fewer nodes than NBS on several domains. [background] — [DVCBS PDF](https://webdocs.cs.ualberta.ca/~nathanst/papers/DVCBS.pdf)
- **GBFHS (Barley, Riddle, Linares López, Dobson & Pohl, SoCS 2018).**
  - A single algorithm covering unidirectional and bidirectional heuristic search.
  - Expands substantially fewer nodes than MM, MMe and NBS on the reported benchmarks, and avoids the "hump-in-the-middle" anomaly.
  - Defines "well-behaved" algorithms: never more expansions with a stronger heuristic. [verified] — [SoCS 2018](https://ojs.aaai.org/index.php/SOCS/article/view/18452)
- **DIBBS (Sewell & Jacobson).** Dynamically improved bounds bidirectional search, reported in later work (around 2021, AIJ) to perform strongly. Its key idea is per-node bounds that use the opposite direction's information ("bound propagation"). Not confirmed by search this session. [background; unverified]
- **Front-to-front.**
  - Computes h between frontier pairs (de Champeaux & Sint's BHFFA, 1977; Kaindl & Kainz 1997). It is usually costly per node.
  - Front-to-end simplifications can be enriched by reverse-direction bounds ("bound propagation", SoCS 2019, which cites GBFHS). [verified that the SoCS 2019 bounds-propagation paper exists] — [SoCS](https://ojs.aaai.org/index.php/SOCS/article/download/18508/18299)

### Inferences
- **Theoretical case for bidirectional on the arm.**
  - The heuristic is weak: Manhattan ignores obstacles, and A* stalls at 300k expansions.
  - The graph is undirected with symmetric costs, so h_B(q) = weighted Manhattan to the start, which costs the same to compute.
  - Under Barker & Korf's analysis, a weak h is exactly where front-to-end Bi-HS (NBS, MM, GBFHS) can save large numbers of expansions. A* expands huge "far" regions with g > C*/2 behind obstacles, and the backward search can avoid them.
- **Engineering notes for lazystar.**
  - NBS needs two open lists keyed by f and g plus pair selection. With consistent h, MM's max(f, 2g) is a one-line priority change.
  - Both work with lazy collision checking, if the meeting test uses edges that have been validated.
  - With a *strong* heuristic (for example the sub-arm PDB from Section 1), the theory predicts smaller or no benefit. Measure both. [inference]
- **RRT-Connect analogue.** Bidirectional growth is standard in sampling-based C-space planning (Kuffner & LaValle, ICRA 2000, RRT-Connect) and works because each tree escapes its own local minimum. In the heuristic-search setting, NBS and MM give the analogue with optimality guarantees. [background]
- **Bidirectional and bounded-suboptimal together.** A bounded-suboptimal bidirectional search with consistent heuristics exists in recent work. [verified that it exists, from a search hit] — [arXiv 2511.10272](https://arxiv.org/pdf/2511.10272)

### Gaps
- The exact experimental expansion counts in the MM, NBS and GBFHS papers (pancake, sliding tile, grid maps) were not retrieved, because full-text fetch was blocked for arxiv.org and webdocs.cs.ualberta.ca.
- The DIBBS citation (venue and year) is unconfirmed.
- No paper was found applying NBS or MM to manipulator C-space grids.

---

## 5. Anytime / bounded-suboptimal search: Focal, EES, dynamic potential search, weighted A* in high dimensions, ARA*

### Takeaway
Bounded-suboptimal search offers a principled way to use lazystar's inadmissible but informative estimates (workspace BFS, certified-free-box path length, learned h) while keeping a w-bound.
- **ARA*** reuses weighted A* work across decreasing w and gives an anytime w-bound.
- **Focal search / A*ε** and **EES** separate "order by best estimate of effort or cost" from "prove the bound with admissible f".
- **MHA*** generalises this to many inadmissible heuristics (Section 3).

### Cited Findings
- **Explicit Estimation Search (Thayer & Ruml, IJCAI 2011, pp. 674–678).**
  - Uses potentially inadmissible information to order the search and admissible information to guarantee the bound.
  - Competitive with the state of the art on unit-cost domains and substantially better when action costs vary.
  - Motivation: A*ε's focal list is built relative to fmin and keeps emptying and refilling. [verified] — [IJCAI 2011](https://ijcai.org/proceedings/2011/119); [UNH TR 10-01](https://www.cs.unh.edu/~ruml/papers/tr-10-01.pdf)
  - Background on the mechanics: EES keeps three orderings, by f (admissible), by f̂ (inadmissible cost estimate), and by d̂ (distance-to-go). It expands the node with the smallest d̂ among nodes with f̂ ≤ w·f̂_min, provided its f-bound check passes. [background]
- **Focal search / A*ε (Pearl & Kim 1982).** Expands from FOCAL = {n : f(n) ≤ w·f_min}, ordered by a secondary (possibly inadmissible) heuristic. The guarantee is cost ≤ w·C*. [background]
- **Dynamic potential search (Gilon, Felner & Stern, SoCS 2016).** Bounded-suboptimal search that prioritises by the potential (w·f_min − g)/h, so no focal list is kept. [background; not verified this session]
- **ARA* (Likhachev, Gordon & Thrun, NIPS 2003).** Anytime repairing A*: weighted A* with decreasing w, reusing search effort through INCONS lists and expanding each state at most once per iteration. Each solution is ≤ w·C*. It is the base of the E-graphs work. [verified that E-graphs builds on ARA*-style weighted A* without re-expansions] — [RSS VIII](https://roboticsproceedings.org/rss08/p43.html)
- **Weighted A* in high dimensions.** Wilt & Ruml ("When Does Weighted A* Fail?", SoCS 2012) show that weighted A* gives large speedups only when the heuristic correlates well with true distance-to-go. With large local minima, such as obstacles that Manhattan ignores, increasing w can *increase* expansions. [background; not verified this session]

### Inferences
- lazystar's result (w = 2..5 solves 4–5 of 12 versus 2 of 12 for w = 1) matches Wilt & Ruml's prediction. Increasing w cannot help much when the heuristic's error comes from obstacle-induced local minima.
- Fixing the heuristic quality (Sections 1–3) or the search direction (Section 4) should give larger returns than tuning w. [inference]
- A good bounded-suboptimal configuration for the arm:
  - anchor or admissible bound: the sub-arm PDB plus Manhattan, or the box-tree over-approximation distance;
  - ordering heuristics: workspace BFS from the goal tip, and certified-free-box path length;
  - algorithm: EES or MHA*, possibly bidirectional (cf. arXiv 2511.10272). [inference]

### Gaps
- No quantitative EES, DPS or focal-search results on manipulator grids were found.
- The Wilt & Ruml and Gilon et al. claims were not verified this session.
- The AGV waiting-lower-bound (200×) and RRA* results from the assignment are internal lazystar results, not literature. They support the general principle that per-query exact abstract distances computed lazily (Hierarchical A*, RRA*) give very large expansion reductions when the abstraction captures the dominant cost structure.
