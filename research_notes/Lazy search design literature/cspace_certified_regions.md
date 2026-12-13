# Configuration-space theory, complexity of motion planning, and certified collision-free regions

> **Method note (read first).** In this session the network sandbox blocked direct fetches of arxiv.org, ar5iv.labs.arxiv.org and groups.csail.mit.edu, so no full paper text could be opened. Everything below comes from search-engine summaries of primary-source abstracts, PDFs and listings, plus well-known bibliographic facts. Treat the numbers marked **(snippet)** as unverified until checked against the PDF. Where I could not find a source, the item is listed under Gaps rather than stated. Inferences specific to lazystar are labelled as inferences: they are my derivations, not literature claims.

---

## (a1) Foundations: C-space, approximate cell decomposition, resolution completeness

### Takeaway
The C-space formalism (Lozano-Pérez 1983) turns arm planning into finding a path for a point in a D-dimensional space with obstacles. Hierarchical approximate cell decomposition into rectangloid cells, labelled EMPTY, FULL or MIXED and refined lazily, is the direct ancestor of lazystar's certified k-d tree. It was studied heavily around 1985–1991 (Brooks & Lozano-Pérez; Zhu & Latombe) and fell out of favour for D above about 4–5 because the number of MIXED cells grows exponentially. A grid planner such as lazystar is resolution complete in LaValle's sense. Certification changes the cost of checks, not the completeness class.

### Cited Findings
- Lozano-Pérez, "Spatial planning: a configuration space approach," IEEE Trans. Computers C-32(2), 1983. It introduces C-space and C-obstacles, and is cited as foundational throughout the literature (e.g., LaValle's book; see the link below). — [LaValle, Planning Algorithms (online)](https://lavalle.pl/planning/node202.html)
- Zhu & Latombe, "New Heuristic Algorithms for Efficient Hierarchical Path Planning," IEEE Trans. Robotics & Automation 7(1):9–20, Feb 1991. It considers "hierarchical approximate cell decomposition": successive decompositions of C-space into **rectangloid cells**, with the connectivity graph searched at each level. Its contributions are (1) cell decomposition based on constraint reformulation and (2) hierarchical search that records failure conditions. A 1989 Stanford TR (CS-89-1279) reports it is significantly faster than earlier planners using the same approach. — [Stanford TR018 / PURL](https://purl.stanford.edu/rt697vp3106); [IEEE record via scilit](https://scilit.com/publications/93f1177ea6a4c5edaf8c0eda055036eb); [DTIC copy](https://apps.dtic.mil/sti/pdfs/ADA220168.pdf)
- LaValle (2006), Ch. 5. Sampling-based methods trade completeness for weaker guarantees. Random sampling is dense with probability 1, which gives probabilistic completeness. "If a grid-based motion planning algorithm can increase the resolution arbitrarily, it becomes resolution complete." More generally, reducing **dispersion** arbitrarily gives resolution completeness. Dispersion lower-bounds coverage and generalises grid resolution. — [LaValle, Grid resolution issues](https://lavalle.pl/planning/node224.html); [LaValle node202](https://lavalle.pl/planning/node202.html)
- LaValle & Branicky (2004): deterministic PRM variants are resolution complete and achieve the best possible asymptotic convergence rate, better than random sampling. — [Illinois experts listing](https://experts.illinois.edu/en/publications/on-the-relationship-between-classical-grid-search-and-probabilist-2/)

### Inferences
- Lazystar's certified-box k-d tree is a lazily refined version of Zhu–Latombe approximate cell decomposition. The difference is that the grid remains the planning graph and the boxes serve only as a check cache. The classical lesson carries over directly. The number of MIXED cells at depth k scales with the (D−1)-dimensional measure of the C-obstacle boundary divided by the cell size^(D−1). A box tree therefore needs O((1/ε)^(D−1)) leaves to resolve the boundary to accuracy ε, and this term dominates at D = 5–10.
- A* on a grid spends most of its expansions near C-obstacle boundaries, because that is where search fronts get stuck. Those are exactly the regions a box tree cannot certify cheaply. A 20–30% hit rate is therefore unsurprising: the cache helps most where checks were already cheap and least where search is busy.

### Gaps
- Brooks & Lozano-Pérez 1985 ("A subdivision algorithm in configuration space for findpath with rotation," IEEE SMC) is a known reference, but I did not retrieve a source with its quantitative results.
- Latombe's 1991 book (*Robot Motion Planning*, Kluwer) is a standard reference. I did not retrieve specific statements from it.
- I did not retrieve the exact definition of the Sukharev grid or dispersion-optimality from LaValle §5.2.

---

## (a2) Complexity: what it implies about the dependence on D and the limits of certified decomposition

### Takeaway
The generalised mover's problem, which covers many-link robots and therefore lazystar's setting, is PSPACE-hard (Reif 1979). Canny (1988) showed it is in PSPACE via a roadmap algorithm whose running time is singly exponential in D. Planar linkage reachability is PSPACE-hard even in 2-D workspaces with obstacles, including for a chain (path-graph) linkage (Hopcroft, Joseph, Whitesides 1984). So no exact or certified decomposition can avoid exponential worst-case dependence on D unless P = PSPACE. Only constants and typical-case behaviour can be improved.

### Cited Findings
- Reif, "Complexity of the mover's problem and generalizations," FOCS 1979, pp. 421–427. A generalised 3-D movers problem, where the robot is a set of freely linked polyhedra, is PSPACE-hard, by log-space reduction from acceptance by polynomial-space Turing machines. — [Reif PDF (typeset.io)](https://typeset.io/pdf/complexity-of-the-mover-s-problem-and-generalizations-fpucxxfax1.pdf); [Duke scholars listing](https://scholars.duke.edu/publication/754206)
- Canny 1988, "Some algebraic and geometric computations in PSPACE" (STOC 1988). The generalised movers' problem "drops from EXPTIME into PSPACE, and is therefore PSPACE-complete by a previous hardness result [Rei]." — [Canny 1988 PDF](https://people.eecs.berkeley.edu/~jfc/papers/88/Castoc88.pdf)
- Canny's roadmap algorithm (thesis 1987 / *The Complexity of Robot Motion Planning*, MIT Press 1988) is singly exponential in DoF. It is based on Morse theory and resultants, and is "near optimal provided P≠NP." — [NUROA paper summarising Canny](https://arxiv.org/pdf/1403.5384) (snippet); [AAAI paper citing Can87](https://ojs.aaai.org/index.php/AAAI/article/view/6607/6461) (snippet)
- Hopcroft, Joseph & Whitesides, "Movement problems for 2-dimensional linkages," SIAM J. Comput. 13:610–629, 1984. Reachability for planar linkages is PSPACE-hard, and this holds "also if L is a linear linkage, that is, G is a path, in the presence of obstacles" (Hopcroft et al. 1984; Joseph & Plantinga 1985). A follow-up (Hopcroft, Joseph, Whitesides, SIAM J. Comput. 1985, "On the movement of robot arms in 2-dimensional bounded regions") studied ruler-folding inside a circle. — [McGill unfolding paper citing HJW](https://www.cs.mcgill.ca/~sue/papers/unfolding.pdf); [scilit record](https://scilit.com/publications/b6c783abbe8aa39edb49131a463a0800); [UVic record of 1985 paper](https://dspace.library.uvic.ca/items/4ad5d87c-8b3f-4d45-82a1-d2c198a36dd2)
- Hopcroft, Schwartz & Sharir 1984: the warehouseman's problem (coordinating many rectangles) is PSPACE-hard. — [search summary of related literature](https://www.cs.mcgill.ca/~sue/papers/unfolding.pdf)

### Inferences
- **Direct relevance:** an N-link planar chain among polygonal obstacles is exactly the HJW hardness class. For lazystar's family (3–10 revolute joints, obstacles in the plane), there is therefore no polynomial-in-N exact method in the worst case, and any certified decomposition that is complete for connectivity must have exponential worst-case size in N.
- The "singly exponential" upper bound (roughly (n·d)^{O(D^c)} for n constraints of degree d; I could not verify the exact exponent) is a worst-case statement. Practical cell or region decompositions behave like (feature size / cell size)^D, so the base of the exponential is what engineering can change. The bigger levers are larger certified regions per query and fewer regions, rather than better asymptotics.
- These results bound exact completeness. Resolution-complete grid planners (lazystar) sidestep PSPACE-hardness by giving up completeness below the grid resolution. They still pay (1/h)^D in the worst case.

### Gaps
- Schwartz & Sharir "On the piano movers' problem II" (Adv. Appl. Math. 1983): cylindrical algebraic decomposition, doubly exponential in D, polynomial in n for fixed D. This is standard knowledge, but my search did not return a citable source.
- Basu–Pollack–Roy roadmap improvements (e.g., roadmaps in s^{d+1} d^{O(k^2)} time; later Basu–Roy–Safey El Din–Schost "baby-step giant-step" roadmaps around d^{O(k^{3/2})}): not retrieved. Exact bounds are not verified.

---

## (b1) Interval / distance-based certificates (boxes, balls, continuous collision checking)

### Takeaway
The classical certificate that a C-space neighbourhood is free is distance-based. If the robot at configuration q has workspace clearance d, every configuration whose maximum point displacement is below d is free. This gives Quinlan–Khatib "bubbles" and the Schwarzer–Saha–Latombe adaptive edge checker, which "never fails to detect collision." For a serial chain the displacement bound is a weighted L1 norm in joint space. The largest region one clearance query certifies is therefore a cross-polytope (diamond), and an axis-aligned box inscribed in it is a factor of about D^D/D! smaller in volume.

### Cited Findings
- Quinlan & Khatib, "Elastic bands: connecting path planning and control," ICRA 1993. A bubble at b is the set of configurations q with distance(b, q) < ρ(b), where ρ(b) is the minimum distance from the robot at b to obstacles. Any motion inside the bubble is collision-free. Bubbles are large far from obstacles. Spherical bubbles only coarsely represent free space, and ellipses fit better but are harder to compute. — [Khatib elastic bands handout](https://khatib.stanford.edu/teaching/old_cs327a/handouts/elastic.pdf); [Quinlan 1991 ISER](https://ai.stanford.edu/manips/publications/pdfs/Quinlan_1991_ISER.pdf)
- Brock & Khatib, elastic strips (IJRR 2002): free space is described as overlapping workspace spheres. — [Brock 2002 IJRR](https://ai.stanford.edu/manips/publications/pdfs/Brock_2002_IJRR.pdf)
- Schwarzer, Saha & Latombe, "Adaptive Dynamic Collision Checking for Single and Multiple Articulated Robots in Complex Environments," IEEE T-RO 21(3):338–353, 2005. The checker adapts the step size by comparing lower bounds on obstacle distances against upper bounds on link motion lengths. It compares favourably with fixed-resolution checking and "never fails to detect collision." — [dblp](https://dblp.uni-trier.de/rec/journals/trob/SchwarzerSL05.html); [typeset PDF](https://typeset.io/pdf/adaptive-dynamic-collision-checking-for-single-and-multiple-1nf1vuonxs.pdf); [Saha DC page](https://ai.stanford.edu/~mitul/dc/)
- Later work combines Schwarzer et al. adaptive checking with Lin–Canny closest-feature distance. — [Landry et al. preprint](https://opus4.kobv.de/opus4-matheon/files/1293/prepr_nf-cl.pdf)

### Inferences (derived for lazystar; not literature claims)
- **Your interval box test is a box inscribed in a weighted-L1 ball.** For planar link i, a joint perturbation Δθ moves every point of link i by at most Σ_{m≤i} R_{m,i}|Δθ_m|, where R_{m,i} is the distance from joint m to the farthest point of link i. Your E_i = Σ L·α is the same bound evaluated at the box corners. So the box is certified iff the box ⊂ ∩_i { Δθ : Σ_m R_{m,i}|Δθ_m| < d_i }, where d_i is link i's clearance at the box centre.
- **Volume gap.** The L1 ball Σ R_m|Δθ_m| < d has volume (2d)^D / (D!·ΠR_m). The largest box inside it has half-widths d/(D·R_m) and volume (2d/D)^D / ΠR_m. The ratio is D^D/D! ≈ e^D/√(2πD):
  - D = 3: 4.5×; D = 5: 26×; D = 7: 163×; D = 10: about 2,756×.

  With one distance query per link, you can certify the diamond intersection (the "diamond test" for membership: Σ_m R_{m,i}|θ_m − c_m| < d_i for all i, which is O(D²) arithmetic). Each such query certifies a region 1–3 orders of magnitude larger than the box you currently keep. Diamonds do not tile a k-d tree, so use them as a **ball cache** (a list or spatial hash of (centre, per-link clearances)), not as tree leaves.
- **Per-link nesting helps further.** Distal joints (large m) affect only links ≥ m, and proximal links have small R. The per-link intersection is larger than a single ball with R_max.
- **This explains why random boxes at 5 links rarely certify.** A random box in a k-d tree is not centred where clearance is large, and its corners lie at weighted-L1 distance D times its half-width. Box certification is also all-or-nothing: one corner too close fails the whole box.
- **Lipschitz skipping on the grid (the cheapest win).** The clearance-to-step relation gives an O(1) test for every grid neighbour of an already-checked node. If grid step h_m per joint and Σ_m R_{m,i}·k_m·h_m < d_i, then the node offset by k steps is free. A* successors differ by one step in one or a few joints, so a single exact distance computation per expanded node can certify most of its successors, plus the edges to them (this is precisely the Schwarzer–Saha–Latombe edge certificate). This yields a check-elimination rate that is high exactly where clearance is moderate. It fails only within about R·h of obstacles, where a real check is unavoidable anyway.

### Gaps
- Interval-analysis robot collision works (Jaulin et al., set inversion via SIVIA) and Taylor-model continuous collision detection (Tang, Kim, Manocha, conservative advancement for articulated models, e.g., "C2A," ICRA/RSS 2009) were not retrieved in this session. Precise results are not reported.
- No source found reporting the empirical fraction of C-space certifiable by distance balls at 5–7 DoF.

---

## (b2) Convex certified / probabilistic regions: IRIS, C-IRIS, IRIS-NP, IRIS-ZO, clique covers

### Takeaway
The Tedrake-group line grows large convex polytopes in C-space. C-IRIS gives **rigorous** certificates via SOS programs in the tangent-half-angle (TC-space) parametrization s = tan(θ/2), in which forward kinematics is rational. It has been demonstrated at 3, 7 and 12 DoF, but each region costs many SDPs. IRIS-NP, IRIS-ZO and the GPU variants trade rigour for **probabilistic** certification and run 1–2 orders of magnitude faster. Clique-cover methods (ICRA 2024) report covering about 70% of free C-space of a 7-DoF arm with about 46 regions in about an hour **(snippet)**.

### Cited Findings
- **IRIS** (Deits & Tedrake, WAFR 2014 / Springer 2015): alternates a max-volume inscribed ellipsoid SDP with separating-hyperplane QPs to grow convex obstacle-free regions. It requires convex obstacles in the space being decomposed, so it applies directly to task space but not to C-space obstacles. — background cited in [IRIS-NP abstract](https://arxiv.org/abs/2303.14737v1)
- **C-IRIS** (Amice, Dai, Werner, Zhang, Tedrake, "Finding and Optimizing Certified, Collision-Free Regions in Configuration Space for Robot Manipulators," WAFR 2022, arXiv 2205.03690). It generates large convex polytopes in a rational parameterization of C-space, and uses SOS programming to search for non-collision certificates when obstacles are convex sets in task space. It fills a non-trivial amount of free C-space in a 3-DoF example, with scalability shown on a 7-DoF KUKA iiwa and a 12-DoF bimanual system. — [arXiv 2205.03690](https://arxiv.org/abs/2205.03690v1); [MIT PDF](https://groups.csail.mit.edu/robotics-center/public_papers/Amice22.pdf)
- **Certified polyhedral decompositions** (Dai, Amice, Werner, Zhang, Tedrake, IJRR 43(9):1322–1341, Aug 2024; arXiv 2302.12219; DOI 10.1177/02783649231201437). It uses the bijective "tangent configuration space" (TC-space) parametrization. Two convex SOS programs certify that a TC-space polyhedron is collision-free (for convex task-space obstacles), and regions grow by alternating max-inscribed-ellipsoid search (with certificate) and polytope expansion. It claims to be "the first … rigorous method for approximately decomposing a rational parametrization of C-free into certified polyhedral regions." It is open-sourced in Drake. — [arXiv 2302.12219](https://arxiv.org/abs/2302.12219v2); [Crossref](https://api.crossref.org/works/10.1177%2F02783649231201437); [CAS catalogue (venue/pages)](https://katalog.lib.cas.cz/KNAV/EdsRecord/edb,179974757)
- **IRIS-NP** (Petersen & Tedrake, arXiv 2303.14737, 2023). It replaces IRIS's convex hyperplane step with nonlinear programs that search for collisions in the polytope. It "gives up rigorous certification … in exchange for probabilistic certification and faster region generation," and regions are convex in C-space coordinates. It can seed C-IRIS, which then certifies quickly. It scales to a dual-arm manipulator and handles additional nonlinear constraints. — [arXiv 2303.14737](https://arxiv.org/abs/2303.14737v1)
- **IRIS-ZO / IRIS-NP2** (Werner, Cohn, Jiang, et al., "Faster Algorithms for Growing Collision-Free Convex Polytopes in Robot Configuration Space," ISRR 2024, arXiv 2410.12649; journal version in IJRR, DOI 10.1177/02783649261436917). IRIS-NP's runtime is "substantial" and its runtime/correctness trade-off hard to tune. IRIS-ZO is about 15.5× faster than IRIS-NP ("Fast" settings, about 1.4× fewer hyperplanes) and about 14× faster ("Precise"), with smaller regions. IRIS-NP2 (greedy) is 6.55× faster ("Fast") and 12.3× faster ("Precise"), with 2.1–2.4× fewer hyperplanes. The journal version reports a further about 10× speedup of IRIS-ZO via GPU parallelism. **(snippet; table text partly garbled)** — [arXiv 2410.12649](https://arxiv.org/abs/2410.12649); [SAGE](https://sage.cnpereading.com/doi/10.1177/02783649261436917)
- **Clique covers** (Werner, Amice, Marcucci, Rus, Tedrake, "Approximating Robot Configuration Spaces with few Convex Sets using Clique Covers of Visibility Graphs," ICRA 2024, arXiv 2310.02875). It samples free configurations, builds a visibility graph (edges between pairs with mutual line of sight), computes a clique cover (minimum clique cover is NP-complete, so a greedy heuristic is used), fits an ellipsoid per clique, and inflates each into a polytope. It reports covering larger portions of C-free with fewer polytopes in a fraction of the time of previous methods. One 7-DoF example reportedly needs about 46 regions and about 1 h to cover 70% of free space **(snippet)**. — [arXiv 2310.02875](https://arxiv.org/abs/2310.02875)
- **GPU edge inflation, EI-ZO** (Werner, Cheng, Stewart, Tedrake, Rus, "Superfast Configuration-Space Convex Set Computation on GPUs for Online Motion Planning," RSS 2025, arXiv 2504.10783). It builds probabilistically collision-free convex sets on the fly around roadmap edges, in a pipeline with large dynamic roadmaps feeding trajectory optimisation through the sets. It is about 17.1× faster than a nonlinear trajectory-optimisation baseline, with 27.9% better reliability, and is demonstrated on a KUKA iiwa 7 with perception in the loop. — [arXiv 2504.10783](https://arxiv.org/abs/2504.10783v1); [RSS 2025 proceedings](https://www.roboticsproceedings.org/rss21/p045.html); [TRI page](https://www.tri.global/research/superfast-configuration-space-convex-set-computation-gpus-online-motion-planning)

### Inferences
- **Certification machinery fit.** For a planar revolute chain, s_i = tan(θ_i/2) makes cos θ = (1−s²)/(1+s²) and sin θ = 2s/(1+s²). The position of link k is rational in s_1..s_k, with degree growing linearly in k. For link 10 the SOS polynomials have many variables and growing degree, so Gram matrices grow combinatorially. Expect C-IRIS certification to be feasible but costly for 3–5 links and expensive at 10. It is an offline tool, not one for per-query use inside A*.
- **Rigour.** Only C-IRIS (SOS) and interval/distance certificates are rigorous. IRIS-NP, IRIS-ZO and clique covers are probabilistic. If lazystar's soundness requirement is strict, the fast IRIS variants would need a rigorous post-check, for example the diamond or interval test on sub-boxes, or a C-IRIS certification pass.
- **Coverage reality check.** Even the best reported convex covers of a 7-DoF free space hit about 70% coverage with tens of regions and hour-scale compute **(snippet)**. Rigorous certified coverage at 5–7 DoF is likely substantially less. I found no reported certified-coverage numbers.

### Gaps
- Exact C-IRIS/IJRR timing tables (seconds per certification, regions per environment, coverage %) could not be retrieved because the PDF fetch was blocked.
- IRIS-NP per-region times and C-IRIS seeding times: not retrieved.
- The precise coverage-estimation procedure in the clique-cover paper (Monte Carlo sampling of C-free) is assumed, not verified.

---

## (b3) Planning over regions: Graphs of Convex Sets (GCS)

### Takeaway
GCS plans continuous trajectories through a graph of convex regions by solving a mixed-integer convex program whose convex relaxation is typically very tight. On a 7-DoF arm it found better trajectories faster than widely used sampling planners. It needs a precomputed set of (typically IRIS-family) regions and gives near-global optimality certificates (a relaxation-gap bound).

### Cited Findings
- Marcucci, Petersen, von Wrangel, Tedrake, "Motion planning around obstacles with convex optimization," Science Robotics 8(84), 2023 (arXiv 2205.04422). C-free is decomposed into convex regions, and planning becomes a mixed-integer program over the graph of regions. The convex relaxation is "typically very tight," so cheap rounding yields globally optimal or near-optimal trajectories, with an optimality-gap bound from relaxed vs rounded cost. It outperforms widely used sampling-based planners with higher-quality trajectories in less time on a 7-DoF manipulator, and is also shown on a quadrotor in buildings and a 14-DoF dual-arm system. — [arXiv 2205.04422](https://arxiv.org/abs/2205.04422v1); [dblp](https://dblp.org/rec/journals/scirobotics/MarcucciPWT23); [code](https://github.com/RobotLocomotion/gcs-science-robotics)
- Marcucci, Umenberger, Parrilo, Tedrake, "Shortest paths in graphs of convex sets," SIAM J. Optim. 2024 (arXiv 2101.11565): the theory behind the GCS relaxation. Bibliographic only; not retrieved in this session.

### Inferences
- GCS replaces the grid entirely. It is a different planner rather than a cache, and it needs (i) a region cover that contains the start, goal and connecting corridors, and (ii) pairwise region overlaps. Its value for lazystar would be large if the workload is many queries in a static environment, where offline region generation amortises. It is low for single queries with changing obstacles, where region generation (minutes to hours at 7 DoF) dominates.
- A lighter hybrid fits lazystar better. Keep the grid A*, but treat a certified region as a macro-node: any two grid nodes inside the same convex certified region are mutually reachable by a straight line, so the edge needs no checks. This gives free long-range "shortcut" edges, which is far more valuable than caching single-cell checks.

### Gaps
- No source compares GCS to a well-tuned resolution-complete grid A* on planar N-link arms.

---

## (b4) Distance fields (ESDF) for O(1) clearance queries

### Takeaway
A 2-D Euclidean signed distance field (ESDF) over the workspace gives O(1) clearance per query point, independent of obstacle count. For capsule links, a sampled ESDF lookup along the link axis, minus the capsule radius and minus an interpolation and Lipschitz error term, gives a conservative clearance d_i. That is exactly the input the diamond and Lipschitz certificates above need.

### Cited Findings
- Not retrieved in this session (Oleynikova et al., "Voxblox: Incremental 3D Euclidean Signed Distance Fields for on-board MAV planning," IROS 2017; Han et al., "FIESTA," IROS 2019 are the standard references). Bibliographic only.

### Inferences
- In 2-D with discs and walls, an exact closed-form distance from a capsule to a disc or segment is already cheap. An ESDF mainly helps if obstacle count is large. Its main value for lazystar is making d_i nearly free, which makes per-node clearance plus Lipschitz skipping cheaper than a full collision check.

### Gaps
- No quantitative ESDF numbers were retrieved.

---

## (c) Implications for lazystar

### Takeaway
The theory rules out any certified decomposition that is sub-exponential in D in the worst case (PSPACE-hard, HJW for planar chains). Constants matter enormously, though. A single clearance query certifies a weighted-L1 diamond about D^D/D! times larger in volume than the box you currently certify: 26× at 5 DoF and 163× at 7 DoF. The highest-leverage changes, in order, are below.

### Recommendations (inferences, ranked by expected payoff / effort)
1. **Clearance-based successor and edge certification (Schwarzer–Saha–Latombe style).** At each expanded node, compute per-link clearance d_i once. Mark every successor and every edge with Σ_m R_{m,i}·|Δθ_m| < d_i for all i as free without checking. This is O(D²) per successor, sound, with no tree. It targets exactly the A* access pattern (neighbours of the current node) instead of random boxes.
2. **Diamond cache instead of (or alongside) box leaves.** Store (centre, d_1..d_N) records in a spatial hash keyed on coarse grid cells. A query checks the few diamonds whose centre is nearby. This is sound and has a much larger certified volume per stored record than boxes.
3. **Certified-region shortcut edges.** Where a large convex region is certified (a diamond is convex), connect any two grid nodes inside it directly. This reduces the expansions in open space, which caching does not.
4. **GCS / C-IRIS only if the environment is static and queries are many.** Region generation at 7 DoF is minutes to hours, and rigorous SOS certification scales poorly with chain length. The literature reports about 70% coverage with tens of regions at 7 DoF probabilistically, not rigorously **(snippet)**. Do not expect certified coverage to remove most checks near obstacles, which is where A* spends its time.
5. **Expectation management.** Near-boundary checks are irreducible: certified regions shrink in proportion to clearance there. So the achievable speedup from any certification scheme is bounded by the fraction of A* checks made at clearance above about R·h. Measure the clearance histogram of actual check requests before investing. If most requested configurations have clearance below R_max·h, no certificate type will help much.

### Gaps
- No published study quantifies certified-coverage fraction versus DoF for planar chains. This would need a lazystar experiment: sample uniform configurations, compute the diamond volume per clearance query, and estimate covered volume vs number of queries at D = 3, 5, 7, 10.
- Full-text verification of C-IRIS, clique-cover and IRIS-ZO quantitative tables requires access to arxiv.org or groups.csail.mit.edu. Both were blocked in this session's network settings.
