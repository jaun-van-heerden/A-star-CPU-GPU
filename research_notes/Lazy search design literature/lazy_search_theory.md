# Lazy graph search and edge-evaluation-optimal motion planning: theory, algorithms, and implications for lazystar

> **How these notes were made.** Every full-text fetch failed because these hosts are not allowed on this session's network: arxiv.org, export.arxiv.org, ojs.aaai.org, ri.cmu.edu and personalrobotics.cs.washington.edu. The cited findings therefore come from search-result abstracts and excerpts, plus links to the primary PDFs.
>
> Some algorithmic details are marked **[recollection, unverified]**. They come from the researcher's prior knowledge of the papers and were not confirmed against the text this session. The report writer should treat them as plausible but uncited. To verify them, allow arxiv.org in the network settings and read arXiv 1603.04089 (LazySP), 1803.04998 (LRA*), 1904.02795 (GLS) and 1710.04101 (Haghtalab et al.).

## Lazy Weighted A* (Cohen, Phillips, Likhachev 2014): algorithm, candidate parents, guarantees

### Takeaway
LWA* is weighted A* with a one-step lazy lookahead. A successor goes into OPEN with a cheap underestimated edge cost. The true edge cost is computed only when that (vertex, parent) entry reaches the top of OPEN, and the entry is reinserted with the true cost or dropped if the edge is invalid. OPEN can hold several copies of a vertex, one per candidate parent, which is the same duplication lazystar sees.

### Cited Findings
- **Origin.** LWA* is attributed to Cohen, Phillips and Likhachev, "Planning Single-arm Manipulations with n-Arm Robots," Robotics: Science and Systems (RSS X), July 2014. — [RSS X proceedings p33](https://www.roboticsproceedings.org/rss10/p33.html); [CMU RI record](https://www.ri.cmu.edu/publications/planning-single-arm-manipulations-with-n-arm-robots/)
  - A related version appeared at SoCS 2015. — [SoCS listing](https://ojs.aaai.org/index.php/SOCS/article/view/18340)
- **Mechanism.** The planner adds each successor to OPEN using an underestimate of the action's cost. It computes the true cost only once that successor is selected for expansion, then reinserts it into the search based on that true cost. — summary in search excerpts of [LTO (arXiv 2103.01333)](https://arxiv.org/pdf/2103.01333) and [Lazy Lifelong Planning (arXiv 2105.12076)](https://arxiv.org/pdf/2105.12076)
- **Failed or costlier edges.** An edge (u,v) is evaluated only when the algorithm believes v should be the next node expanded. Its cost may turn out higher than the lazy estimate, or infinite, in which case the node is discarded. — [LRA* paper, arXiv 1803.04998](https://arxiv.org/pdf/1803.04998)
- **Duplicates in OPEN.** Lecture slides (UW CSE490R) describe LWA* as follows: when a node is expanded, do not collision-check the edges to its successors; instead check the edge to its parent. They also state "OPEN list will have multiple copies of a node", one per candidate parent. — [UW CSE490R lec23](https://courses.cs.washington.edu/courses/cse490r/19sp/site/resources/lec23_lazy.pdf); [UW CSE478 lazy search slides](https://courses.cs.washington.edu/courses/cse478/26wi/lectures/17-LazySearch-ss.pdf)
- **Implementation pattern.** LTO's Algorithm 1 follows LWA*. Each vertex and edge carries a TrueVertex/TrueEdge flag. A popped vertex that is already expanded is skipped. A popped vertex whose parent edge is unevaluated has the edge evaluated and is reinserted rather than expanded. — [LTO, arXiv 2103.01333](https://arxiv.org/pdf/2103.01333)
- **Lookahead depth.** LWA* uses a one-step lookahead to postpone edge evaluation. LazySP uses an infinite-step lookahead. — [LRA*, arXiv 1803.04998](https://arxiv.org/pdf/1803.04998)
- **[recollection, unverified] Pruning duplicate copies.** LWA* keeps a per-state best "true" g, the cost via an already evaluated edge. A new lazy copy of v is inserted only if its lazy g is below v's current best true g, because a copy that cannot improve on an evaluated cost is useless. Copies of an already-expanded (CLOSED) state are discarded. This bounds the duplicates, but it does not reduce them to one per state.
- **[recollection, unverified] Guarantees.** With an admissible heuristic, inflation w ≥ 1 and lazy estimates that never exceed the true cost, LWA* keeps weighted A*'s w-suboptimality bound, and w = 1 gives an optimal path. The paper reports large reductions in expensive evaluations on manipulation problems; exact numbers were not retrieved.

### Inferences
- lazystar's Lazy mode, with one heap entry per candidate parent and validity checked at pop, is essentially LWA* with w = 1. Duplicate entries are intrinsic to the original algorithm, not a bug in our implementation.
- The cheapest optimality-preserving fix is LWA*'s own pruning rule. Do not push a candidate (v, u) whose key is ≥ the key of v's best entry that already carries an evaluated edge. Do not push anything for a CLOSED v.
- Our domains have uniform unit edge costs, so lazy estimate = true cost whenever the edge is valid. An evaluated valid edge therefore never needs reinsertion: it either expands immediately or is discarded. Only failure, never cost increase, triggers fallback to another parent.

### Gaps
- The exact LWA* pseudocode, the pruning rule and the reported speedups could not be read from the primary text because the hosts were blocked. The RSS 2014 PDF is linked from Likhachev's publications page, [cs.cmu.edu/~maxim/publications.html](http://www.cs.cmu.edu/~maxim/publications.html).

## LazySP (Dellin & Srinivasa, ICAPS 2016): edge selectors and edge-evaluation optimality

### Takeaway
LazySP repeats one loop until the shortest path is fully evaluated:
1. Find the shortest path on the current optimistic graph.
2. Let an edge selector choose which of that path's unevaluated edges to evaluate.
3. Update the weights.

The result is always the true shortest path. The selector decides only how many evaluations that takes. The paper presents it as a unifying formalism: LWA*-like and A*-like behaviour fall out of particular selectors.

### Cited Findings
- **Venue.** Christopher M. Dellin and Siddhartha S. Srinivasa, "A Unifying Formalism for Shortest Path Problems with Expensive Edge Evaluations via Lazy Best-First Search over Paths with Edge Selectors," ICAPS 2016. arXiv 1603.04089. — [ICAPS recording page](https://www.icaps-conference.org/recording/a-unifying-formalism-for-shortest-path-problems-with-expensive-edge-evaluations-via-lazy-best-first-search-over-paths-with-edge-selectors/); [CMU PDF](https://www.ri.cmu.edu/pub_files/2016/3/paper-lazysp.pdf)
- **Algorithm.** LazySP runs a shortest-path algorithm on the graph, then evaluates edges along that path. Variants differ only in the selector, which chooses which edges on the path to evaluate. — search summary of [Dellin & Srinivasa 2016](https://www.ri.cmu.edu/pub_files/2016/3/paper-lazysp.pdf) and [GLS](https://arxiv.org/pdf/1904.02795)
- **Selectors.**

  | Selector | Rule | Source |
  |---|---|---|
  | Forward | First unevaluated edge from the start | [GLS](https://ojs.aaai.org/index.php/ICAPS/article/download/3543/3411/6592), [Haghtalab et al.](https://arxiv.org/pdf/1710.04101) |
  | Reverse | First unevaluated edge from the goal; mirror of Forward, similar average performance | same |
  | Alternate | Toggles between Forward and Reverse every iteration | same |
  | Bisect | Unevaluated edge in the middle of the path | exact rule unverified |
  | WeightSamp | Uses a probability distribution over paths | [search summary](https://www.ri.cmu.edu/pub_files/2016/3/paper-lazysp.pdf) |
  | Partition | Uses a probability distribution over paths; expensive to compute | [search summary](https://www.ri.cmu.edu/pub_files/2016/3/paper-lazysp.pdf) |
  | Expand | Not covered | see Gaps |

- **Edge optimality of Forward.** LazySP with the Forward selector is described as proven edge-optimal. — per search summary of follow-up work ([GLS ICAPS 2019](https://ojs.aaai.org/index.php/ICAPS/article/download/3543/3411/6592), [Haghtalab et al. ICAPS 2018](https://ojs.aaai.org/index.php/ICAPS/article/download/13879/13728/17397))
- **Experiments.** They range from toy problems that show each selector's strengths to articulated 7-D manipulation planning, where nontrivial problems are solved within seconds. — [search summary of Dellin & Srinivasa 2016](https://www.ri.cmu.edu/pub_files/2016/3/paper-lazysp.pdf)
- **[recollection, unverified] Expand selector.** Expand selects the first vertex on the path whose out-edges are not all evaluated, and evaluates all of that vertex's out-edges. The paper argues that LazySP-Expand reproduces (weighted) A*'s eager edge-evaluation set and LazySP-Forward reproduces LWA*'s, under matching tie-breaking. On the 7-DOF HERB arm experiments, the path-distribution selectors (WeightSamp, Partition) and Alternate/Bisect generally needed fewer evaluations than Forward/Reverse. Partition's selector computation cost was significant.
- **[recollection, unverified] Correctness theorem.** If evaluations only ever raise optimistic weights, LazySP terminates with a shortest path on the true graph.

### Inferences
- The LazySP view separates **which edges get evaluated** (the selector) from **how the search is organised** (repeated shortest-path replanning). LazySP replans the whole path after every evaluation, which costs heavy graph operations. Incremental replanning (LPA*-like) is used in practice. Bookkeeping already dominates our runtime (64–81%), so full LazySP would likely make the overhead worse, not better.
- Our evaluation order (the parent edge of the popped vertex) is the Forward-like, one-step special case.

### Gaps
- Exact theorem numbers, the definition of Expand, and per-selector counts and times could not be confirmed because the PDF was not retrievable.

## Edge-evaluation lower bounds; when lazy is provably no worse than eager

### Takeaway
In a worst-case probabilistic model, LazySP's number of edge evaluations has an upper bound matched by a lower bound, so LazySP is asymptotically worst-case optimal (Haghtalab et al., ICAPS 2018). The same paper shows LazySP can be suboptimal in the probabilistic setting. LRA*'s analysis shows that more lookahead means monotonically fewer evaluations, with α = ∞ being edge-optimal.

### Cited Findings
- **Haghtalab et al.** Nika Haghtalab, Simon Mackenzie, Ariel D. Procaccia, Oren Salzman and Siddhartha Srinivasa, "The Provable Virtue of Laziness in Motion Planning," ICAPS 2018, 28(1):106–113. IJCAI 2019 version at pp. 6161–6165. arXiv 1710.04101. — [ICAPS](https://ojs.aaai.org/index.php/ICAPS/article/view/13879); [IJCAI 2019 listing](https://mlanthology.org/ijcai/2019/haghtalab2019ijcai-provable/)
  - Main result: an analytical upper bound, in a probabilistic model, on the edge evaluations LazySP needs, plus a matching lower bound showing these algorithms are asymptotically optimal in the worst case. — [arXiv 1710.04101](https://arxiv.org/pdf/1710.04101)
  - "Theorem 2 implies that algorithms in LazySP may be suboptimal in the probabilistic setting." — [arXiv 1710.04101](https://arxiv.org/pdf/1710.04101)
- **LRA* lemmas.**
  - LRA* with α = ∞ is edge-optimal.
  - The larger the lookahead, the fewer edge evaluations LRA* performs.
  - Larger lookahead typically requires more graph operations.

  — [LRA*, arXiv 1803.04998](https://arxiv.org/pdf/1803.04998); [AAAI CDN copy](https://cdn.aaai.org/ojs/13931/13931-40-17449-1-2-20201228.pdf)
- **Choudhury et al. (Bayesian).** Under a Bayesian prior with independent Bernoulli edges, finding the minimum-evaluation policy maps to Decision Region Determination (DRD). BISECT solves it near-optimally, cutting computational complexity from exponential to linear in the number of edges. — Choudhury, Javdani, Srinivasa, Scherer, "Near-Optimal Edge Evaluation in Explicit Generalized Binomial Graphs," NIPS 2017, pp. 4631–4641 — [NeurIPS page](https://papers.nips.cc/paper_files/paper/2017/hash/e139c454239bfde741e893edb46a06cc-Abstract.html)
- **Bhardwaj et al. (StrOLL).** The journal version derives an analytic edge-selection policy with near Bayes-optimality bounds, which the authors call the first such bounds for lazy shortest path. — Bhardwaj, Choudhury, Boots, Srinivasa, RSS 2019 and Autonomous Robots 45 (2021) — [Springer](https://link.springer.com/article/10.1007/s10514-021-10018-5)

### Inferences (our own argument; not a theorem found in the literature)
- **Claim.** With unit (or exactly known) costs, an admissible consistent heuristic and identical tie-breaking, one-step lazy (LWA*, w = 1) evaluates a subset of the edges eager A* evaluates.
- **Setup.** Eager A* checks every out-edge of every expanded vertex. Lazy checks (u,v) only when the pair is popped, which requires u to be expanded. Invalid edges are ∞ in both modes, so g-values and the expanded set coincide.
- **Consequence.** Every edge lazy evaluates is also evaluated by eager. Edges eager evaluates toward vertices with f > C*, or toward vertices already reached by a cheaper valid parent, are never evaluated by lazy.
- **Caveats.** The claim also needs vertex-validity checks to be treated consistently in both modes. Tie-breaking differences can break exact containment.
- **Fit with our data.** This is consistent with the measured 5x fewer checks at 7 links.

### Gaps
- No exact statement of the Haghtalab model (graph family, edge-probability model) or the bound's functional form was retrieved.
- No published theorem specifically on "LWA* ≤ eager A*" in evaluations was found; the containment argument above is ours.

## The broader family: Lazy PRM, Lazy PRM*, LRA*, GLS, Bayesian/learned selectors, anytime/parallel/incremental lazy search

### Takeaway
LRA* and GLS are the frameworks most relevant to lazystar because they explicitly trade edge evaluations against graph operations. That trade-off is exactly our cost structure, where heap and hash work is 64–81% of time. The other lines of work (sampling-based lazy planners, learned and Bayesian selectors, parallel lazy A*) matter mostly as ideas to borrow.

### Cited Findings
- **Lazy PRM** (Bohlin & Kavraki, "Path planning using Lazy PRM," ICRA 2000):
  - Optimistically assumes all roadmap vertices and edges are valid.
  - Finds a shortest path, checks only its unvalidated vertices and edges, and removes invalid ones before repeating.
  - Tailored to single queries.

  — as described in [EIRM*, arXiv 2205.08480](https://arxiv.org/pdf/2205.08480)
- **Lazy-PRM\* and Lazy-RRG\*** (Hauser, "Lazy collision checking in asymptotically-optimal motion planning," ICRA 2015):
  - Anytime and asymptotically optimal.
  - Converge up to several orders of magnitude faster than PRM*, RRT* and similar planners on rigid-body and manipulator problems up to 12-D.

  — [Hauser ICRA 2015 PDF](https://motion.cs.illinois.edu/papers/ICRA2015-Hauser-lazy-optimal.pdf)
- **LRA\*** (Mandalika, Salzman, Srinivasa, "Lazy Receding Horizon A* for Efficient Path Planning in Graphs with Expensive-to-Evaluate Edges," ICAPS 2018, not ICRA):
  - A lazy-lookahead parameter α gives a family of algorithms that continuously interpolates between LWA* (α = 1) and LazySP (α = ∞).
  - Goal: minimise total planning time by balancing edge evaluations against graph operations.
  - With an intermediate lookahead it outperforms both LWA* and LazySP on random worlds in R² and R⁴ and on 7-DOF manipulation.

  — [arXiv 1803.04998](https://arxiv.org/pdf/1803.04998); [AAAI page](https://aaai.org/papers/00476-13931-lazy-receding-horizon-a-for-efficient-path-planning-in-graphs-with-expensive-to-evaluate-edges/)
- **GLS** (Mandalika, Choudhury, Salzman, Srinivasa, "Generalized Lazy Search for Robot Motion Planning: Interleaving Search and Edge Evaluation via Event-based Toggles," ICAPS 2019, 29(1):745–753):
  - An Event module decides when to stop extending the lazy search tree and switch to evaluation.
  - A Selector module chooses which edge to evaluate.
  - Particular Event/Selector pairs recover LazySP and LRA*.
  - The Event makes the method adaptive and yields edge-optimal variants that save search effort.

  — [ICAPS page](https://ojs.aaai.org/index.php/ICAPS/article/view/3543); [arXiv 1904.02795](https://arxiv.org/pdf/1904.02795)
- **[recollection, unverified] GLS events and repair.** GLS's named events include ShortestPath (LazySP-like), ConstantDepth (LRA*-like) and SubPathExistence. It keeps a persistent lazy search tree and repairs the subtree under an invalidated edge, instead of replanning from scratch.
- **Bayesian selection:**
  - BISECT, for the DRD formulation (NIPS 2017). — [NeurIPS](https://papers.nips.cc/paper_files/paper/2017/hash/e139c454239bfde741e893edb46a06cc-Abstract.html)
  - "Bayesian Active Edge Evaluation on Expensive Graphs" (Choudhury, Srinivasa, Scherer) combines the DRD algorithms DIRECT and BISECT. — [arXiv 1711.07329](https://arxiv.org/pdf/1711.07329)
- **Learned selectors.** StrOLL learns a selector by imitating a clairvoyant oracle.
  - Reported example: on BUGTRAP, 180 evaluations versus 292 for Alternate.
  - Reported example: nearly 40% fewer evaluations on BAFFLE.
  - Both figures come from secondary summaries.

  — [arXiv 1907.07238](https://arxiv.org/html/1907.07238); [RSS 2019](https://www.roboticsproceedings.org/rss15/p50.pdf)
- **MPLP** (arXiv 2107.02826; IEEE Xplore 9730025, 2022; the venue is unclear, as one search summary said ICAPS but the IEEE listing suggests an IEEE robotics conference), a parallel lazy planner:
  - Bounded-suboptimal lazy search for multi-core machines.
  - Graph search and edge evaluation run asynchronously: one thread hands open edges to a pool of evaluator threads.
  - Beats lazy-search and parallel-search baselines, with speedup growing as evaluations get more expensive.
  - Recommended when successors can be generated without evaluating the connecting edges.

  — [arXiv 2107.02826](https://arxiv.org/abs/2107.02826); [IEEE](https://ieeexplore.ieee.org/document/9730025/)
  - Related edge-based parallel A*: [GePA*SE](https://arxiv.org/pdf/2301.10347) and anytime [A-ePA*SE](https://arxiv.org/pdf/2305.04408). Author attribution (Mukherjee, Aine, Likhachev) is from memory and was not shown in the results.
- **Incremental and bounded-suboptimal lazy replanning:**
  - "Lazy Lifelong Planning for Efficient Replanning in Graphs with Expensive Edge Evaluation" — [arXiv 2105.12076](https://arxiv.org/pdf/2105.12076)
  - "Lazy Incremental Search for Efficient Replanning with Bounded Suboptimality Guarantees" — [arXiv 2210.12851](https://arxiv.org/pdf/2210.12851)
- **Lazy Theta\*** (Nash, Koenig, Tovey, AAAI 2010):
  - Assumes line-of-sight from a successor to its candidate parent at generation, and checks it in SetVertex just before the vertex is expanded.
  - If the check fails, the g-value and parent are corrected.
  - Result: about one check per expanded vertex, and about an order of magnitude fewer line-of-sight checks than Theta* on 26-neighbour 3-D grids, with no increase in path length.

  — [AAAI 2010 PDF](https://www.cs.huji.ac.il/~jeff/aaai10/02/AAAI10-035.pdf)
- **[recollection, unverified] Lazy Theta\* repair rule.** On failure, Lazy Theta* sets parent(s) to the argmin over s's already-expanded (CLOSED) neighbours s'' of g(s'') + c(s'', s). Grid-adjacent edges are always visible, so a valid fallback parent exists. This keeps exactly one OPEN entry per vertex.

### Inferences
- LRA*'s explicit objective, total time = evaluation time + graph-operation time, is the published framing of our measured problem. When evaluations are only 19–36% of time, LRA* and GLS predict that more laziness (larger lookahead) loses. The lever is cutting graph operations per expansion.
- The Lazy Theta* repair pattern (one entry per vertex; on failure, recompute the best parent from expanded neighbours) is the clearest published template for "one heap entry per node without losing optimality" in a lazy grid search.

### Gaps
- LEGO could not be pinned down. It is likely Kumar et al., "LEGO: Leveraging Experience in Roadmap Generation for Sampling-Based Planning," IROS 2019, which is roadmap generation rather than lazy edge evaluation; it was not verified.
- No dedicated "anytime LWA*" paper was found beyond A-ePA*SE and Lazy-PRM*'s anytime behaviour.

## Lazy heuristic evaluation (Tolpin et al. 2013, "Lazy A*")

### Takeaway
Lazy A* applies the same trick to heuristics instead of edges. The expensive heuristic h2 is computed only when a node reaches the top of OPEN, and the node is reinserted if its f rises. Rational Lazy A* goes further and uses a myopic value-of-information test to skip computing h2 when it is not worth it.

### Cited Findings
- **Venue.** Tolpin, Beja, Shimony, Felner, Karpas, "Towards Rational Deployment of Multiple Heuristics in A*," IJCAI 2013, pp. 674–680. The venue is IJCAI, not AAAI.
  - Extended abstract at SoCS 2013. — [SoCS PDF](https://tzin.bgu.ac.il/~felner/2013/SoCS/lazyaSoCS2013short.pdf)
  - arXiv 1305.5030. — [arXiv](https://arxiv.org/abs/1305.5030)
  - Journal extension, "Rational deployment of multiple heuristics in optimal state-space search," Artificial Intelligence 256 (2018). — cited in [this GitHub issue](https://github.com/microprediction/metareasoning/issues/73)

  — [IJCAI abstract](https://www.ijcai.org/Abstract/13/106)
- **Rational Lazy A\*.** It decides whether to compute the more expensive heuristics at all, using a myopic value-of-information estimate. Lazy A* and Rational Lazy A* are reported as state-of-the-art heuristic-combination methods across several domains; this is an empirical claim. — [IJCAI abstract](https://www.ijcai.org/Abstract/13/106)
- **Lazy A\* mechanics.** The second heuristic is computed only when the node reaches the top of OPEN, and the node is reinserted if the estimate increases. — [arXiv 1305.5030](https://arxiv.org/pdf/1305.5030)
- **[recollection, unverified] Expansion parity.** Lazy A* expands the same nodes as A* using max(h1, h2), up to tie-breaking, while computing h2 for fewer nodes. Rational Lazy A* may expand more nodes in exchange for fewer h2 computations, and remains admissible and optimal.

### Inferences
- The "evaluate at pop, reinsert if the key worsens" pattern is shared by LWA* (edges) and Lazy A* (heuristics). For unit-cost valid edges, the key never worsens on success, so reinsertion is needed only on failure. In our domains, re-pushes are therefore driven by the invalid-edge rate.
- The rational-metareasoning idea, evaluating only if expected time saved exceeds cost, is the principled answer to "when laziness stops paying". It suggests an adaptive per-domain switch: eager when checks are cheap relative to bookkeeping (drone/AGV voxel lookups), lazy when checks are expensive (swept arm subdivision).

### Gaps
- The exact VOI decision formula was not retrieved.

## Bookkeeping vs evaluation cost, and implementation implications for lazystar

### Takeaway
The literature names the trade-off but gives no tuned constants. LRA* and GLS balance "edge evaluations" against "graph operations", and MPLP targets settings where evaluation dominates. At lazystar's measured split (checks are 19–36% of time), the payoff now comes from cutting heap pushes and hash traffic per expansion, not from saving more checks.

### Cited Findings
- **LRA\* trade-off.** LRA* explicitly targets total planning time and balances edge evaluations against graph operations. More lookahead means fewer evaluations but more graph operations. — [arXiv 1803.04998](https://arxiv.org/pdf/1803.04998)
- **GLS.** GLS adds the Event toggle precisely to save search effort while staying edge-optimal. — [arXiv 1904.02795](https://arxiv.org/pdf/1904.02795)
- **MPLP applicability.** Recommended when edge evaluation is the bottleneck and successors can be generated without evaluating their edges. — [arXiv 2107.02826](https://arxiv.org/abs/2107.02826)
- **Lazy Theta\* cost profile.** It trades somewhat more expansions for about one check per expanded vertex. — [AAAI 2010](https://www.cs.huji.ac.il/~jeff/aaai10/02/AAAI10-035.pdf)

### Inferences
These are design recommendations derived from the findings above. They are not published results.

1. **Option A: LWA* pruning (cheapest change).**
   - Keep `best_true_g[v]`, the g via an evaluated valid edge.
   - Skip a push of (v, u) if g(u)+c ≥ the minimum of `best_true_g[v]` and the best pending lazy g for v **that has already been validated**. Skip any push for a CLOSED v.
   - Unit costs mean a validated valid pop expands immediately, so in our domains "best true g" is almost always CLOSED.
   - Real savings come from one more rule: do not push (v, u) if a pending entry for v has key ≤ the new key **and** an identical parent edge class. This needs care; see Option B.
2. **Option B: one heap entry per vertex with a candidate-parent set (recommended).**
   - Store per vertex the best lazy key plus a small set of candidate parents outside the heap. With axis-only moves there are at most 2N, so a 2N-bit direction mask works.
   - Push v only when its best candidate key improves (a decrease-key, or a lazy-deletion push with a stale-entry check).
   - At pop, test the best candidate's edge.
     - On success: expand v.
     - On failure: clear that bit, recompute the minimum over remaining candidates, and re-push v once if any remain.
   - Admissibility holds because each key is still min over unrejected candidates of g(u)+c+h(v) ≤ the true f*. A consistent h then gives the usual no-reopen guarantee once v is expanded via a valid edge.
   - This evaluates the same edges as LWA* under the same tie-breaking. It cuts heap pushes from 3–9 per expansion to about 1 + (number of failed edges at v).
   - The rejected-edge mask should be cached per (u, direction) so a failed edge is never re-checked. It is the Lazy Theta* repair pattern generalised to arbitrary candidates.
3. **Alternative to stored candidates.** Because the graph is implicit and predecessors are cheap to enumerate (2N axis neighbours), the fallback parent can be recomputed by scanning v's expanded neighbours (CLOSED, with known g). This needs no candidate list at all, only a per-vertex failed-direction mask. Unit costs make the scan trivially O(2N).
4. **Consistency.** Correct closed-list (no-reopen) behaviour requires a consistent h and lazy edge estimates ≤ true cost. Our domains use unit costs with invalid = ∞, which satisfies this. A weighted variant (w > 1) gives w-bounded suboptimality as in weighted A*/LWA*; with inconsistency, either allow reopening or accept the bound without it.
5. **Heap and hash costs.** Unit costs and integer f make a bucket or radix queue (O(1) push/pop) the natural replacement for a binary heap. Keeping g, the candidate mask and the CLOSED bit in a single open-addressed hash record (or a dense array when the joint grid fits) attacks the 64–81% bookkeeping share directly.
6. **When to use which mode.** Follow the rational-metareasoning and LRA* logic:
   - Use eager (or lazy only for vertex checks) when per-check cost is comparable to the cost of a heap push plus a hash probe, e.g. voxel lookups for drones and AGVs.
   - Use lazy, preferably Option B, when checks are swept-volume subdivisions, e.g. arm links ≥ 5.
   - A deeper lookahead (LRA*/LazySP) is justified only if checks become the dominant cost (> ~70% of time). Even then, GLS-style persistent-tree repair is preferable to full replanning.

### Gaps
- No published quantitative threshold, e.g. "laziness pays when t_eval / t_push > k", was found. The literature reports empirical crossovers per domain.
- No paper was found that specifically benchmarks LWA* heap duplication against single-entry variants.
