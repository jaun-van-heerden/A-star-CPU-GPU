# Reducing A* Bookkeeping Cost: Priority Queues, Memory/Cache Efficiency, and Node-Generation Reduction

Research note for "lazystar", a Rust A* engine. It uses u32 fixed-point costs and u64 f-keys of the form g·den + h·num. Ties go to lowest f, then highest g. The open list is a BinaryHeap of 24-byte entries. The node index is an FxHashMap or a stamped dense array.

Method caveat: page fetching was blocked in this session. Requests to jair.org, arxiv.org and webdocs.cs.ualberta.ca failed with "host not in allowed network domains". Every finding below therefore comes from search-engine summaries and abstracts of the primary sources, not from full-text reading. I left out exact table numbers I could not see. Classical facts I know but could not re-verify here are marked "(unverified here)" or placed in Inferences/Gaps.

---

## 1. Monotone integer priority queues (Dial, radix heaps, multi-level buckets / HOT queues, Thorup) and their use in A*

### Takeaway
For integer keys whose minimum never decreases, bucket-based queues give O(1) insert and amortized O(1) to O(log C) extract-min, against O(log n) for a binary heap. On Dijkstra workloads they are reported to be up to about 2–2.5x faster than a binary heap on large inputs, and no faster or slightly slower on small ones. A* with a consistent heuristic pops f in non-decreasing order, so this applies to optimal lazystar runs. Weighted A* (w>1) and inconsistent heuristics break strict monotonicity. They need a bucket structure that tolerates inserts below the current minimum, which a circular Dial array does and a radix heap does not.

### Cited Findings
- **Definition.** Thorup calls a priority queue *monotone* if its minimum is non-decreasing over time. Dial's 1969 shortest-path algorithm implicitly uses such a queue. — [Exploring Monotone Priority Queues for Dijkstra Optimization (review, arXiv 2409.06061; RAIRO 2025)](https://arxiv.org/html/2409.06061v2)
- **Dial's buckets (Dial 1969).** Bucket insert and delete are O(1), so insert and decrease-key are O(1). Dijkstra with Dial's buckets runs in **O(m + nC)**, where C is the maximum arc cost. — [Monotone PQ review](https://arxiv.org/html/2409.06061v2)
- **Radix heap (Ahuja, Mehlhorn, Orlin, Tarjan, J. ACM 37(2):213–223, 1990).** One-level radix heap: Dijkstra in **O(m + n log C)**. Two-level: **O(m + n log C / log log C)**. Radix heap combined with a Fibonacci heap: the abstract gives a better bound, which the search snippet garbled. The commonly quoted value is O(m + n√log C) (unverified here). The radix heap improved on a monotone queue by D. B. Johnson (1977). — [ACM DL](https://dl.acm.org/doi/pdf/10.1145/77600.77615); [Semantic Scholar](https://www.semanticscholar.org/paper/Faster-algorithms-for-the-shortest-path-problem-Ahuja-Mehlhorn/b0bcc6dc67f33f9957758abdaef2d43b74256b46)
- **HOT queues (Cherkassky, Goldberg, Silverstein, SODA 1997; SIAM J. Comput. 1999).** A heap-on-top queue puts a heap over the Denardo–Fox multi-level buckets. It yields Dijkstra in **O(m + n(log C)^{1/3+ε}) expected time**. Sorted lists can implement small priority queues in practice. — [Buckets, Heaps, Lists, and Monotone Priority Queues (ACM DL)](https://dl.acm.org/doi/pdf/10.5555/314161.314187); [OSTI record](https://osti.gov/biblio/471662-buckets-heaps-lists-monotone-priority-queues)
- In the Cherkassky et al. evaluation, HOT queues were "substantially faster than a standard heap in most of the problem instances". — [Monotone PQ review](https://arxiv.org/pdf/2409.06061)
- With Thorup's heaps, a carefully parameterized HOT-style queue reaches amortized **O(m + n log log C)** for Dijkstra. Secondary sources disagree on the bound for the Fibonacci-heap variant: O(m + n log C) versus O(m + n (log C)^{1/2}). — [Monotone PQ review](https://arxiv.org/pdf/2409.06061)
- **Thorup (STOC 2003), "Integer priority queues with decrease key in constant time…".** Fibonacci-heap-style integer queues with insert and decrease-key in constant (amortized) time. The deterministic variant has O(log log n) delete. A randomized monotone variant has expected constant-time decrease-key. — [Thorup PDF](https://perso.ens-lyon.fr/eric.thierry/Graphes2009/thorup.pdf); [ACM DL](https://dl.acm.org/doi/pdf/10.1145/780542.780566)
- **Empirical radix heap results (non-peer-reviewed).** The iwiwi/radix-heap C++ benchmark on road-network Dijkstra was "about 2X faster than std::priority_queue at maximum". — [iwiwi/radix-heap](https://github.com/iwiwi/radix-heap)
- A pre-registered .NET benchmark found a radix heap **2.52x faster than PriorityQueue at 100,000 entries**, but **1.07–1.17x slower at 1,000 entries**. — [Celerity PR #569](https://github.com/marius-bughiu/Celerity/pull/569)
- Radix-heap Dijkstra with "lazy update" improved runtime by about 50% over a conventional Dijkstra. That gain is not isolated to the heap. — [SASIMI 2019](https://sasimi.jp/new/sasimi2019/files/archive/pdf/p152_R2-16.pdf)

### Inferences
- **Monotonicity in lazystar's setting** (my derivation, not from a source). With a consistent h, A* pops f in non-decreasing order, so radix heaps and Dial buckets are exact.
  - For an undirected graph, which covers reversible joint moves, consistency gives |h(p) − h(c)| ≤ c(p,c). A child therefore has f(c) ∈ [f(p), f(p) + 2·c_max].
  - All open f-values thus lie in a window [f_min, f_min + 2·c_max]. A circular Dial array of 2·c_max/δ + 1 buckets suffices, where δ is the gcd of reachable f-increments.
  - With per-joint integer weights, c_max is small (largest joint weight × den), so the array is tiny and fits in cache.
- **Weighted A* (g·den + h·num, num>den) is not monotone.** f_w(c) can be smaller than f_w(p).
  - A radix heap requires every insert to be ≥ the last extracted minimum, so it cannot be used directly.
  - A circular Dial array with a movable min-pointer handles it: when an insert falls below the cursor, move the cursor back. Pops are still exact best-first because the cursor always points at the true minimum bucket.
  - The window is then [f_min − (w−1)·…, …]. It is bounded but larger, so size it as a power-of-two ring over the observed spread, with an overflow heap for outliers. This is a HOT-like idea.
- **Lazy mode re-pushes** (push with an optimistic key, re-push with the true key after evaluation). These remain monotone as long as the optimistic key is a lower bound on the true key.
- **Tie-break "lowest f, then highest g".** Within one f bucket, highest g equals lowest h, so a two-level bucket (f → h, or f → g descending) gives exact tie-breaking with no comparisons.
  - Each (f,h) cell can be a LIFO Vec<u32> of node indices: 4 bytes per entry against today's 24 bytes.
  - LIFO inside a cell is deterministic, so results stay reproducible.
- **Determinism and optimality.** Bucket queues with deterministic intra-bucket order (LIFO/FIFO) preserve both. They change *which* equal-(f,g) node is popped compared with BinaryHeap, which has no stable order among equal keys, so expansion counts on plateaus may change. Solution cost does not.

### Gaps
- The exact radix-heap + Fibonacci-heap bound could not be read from the primary text. The snippet was garbled.
- I found no peer-reviewed A*-specific (as opposed to Dijkstra-specific) benchmark of radix heaps or multi-level buckets with numbers.
- Burns et al. (SoCS 2012, below) reportedly use a bucket open list for the 15-puzzle, but I could not confirm the bucket-specific speedup.

---

## 2. Empirical priority-queue studies (d-ary heaps, pairing heaps, decrease-key vs. lazy duplicates)

### Takeaway
Empirically, simple array-based heaps without decrease-key, which insert duplicates and skip stale entries, beat "theoretically better" heaps for Dijkstra-like workloads. L1 cache misses are the strongest predictor of wall time. Implementation details alone can produce speedups of up to 28x for the same A* algorithm.

### Cited Findings
- **Larkin, Sen, Tarjan, "A Back-to-Basics Empirical Study of Priority Queues" (ALENEX 2014).**
  - Tested binomial queues, d-ary heaps, pairing heaps, rank-pairing heaps, violation heaps and strict Fibonacci heaps with standard optimizations.
  - **L1 cache miss rate was strongly correlated with wall-clock time.**
  - Some random insert/delete benchmark sequences are degenerate and misleading.
  - "Conventional wisdom holds in some cases but fails in others."
  - I could not retrieve the full ranking. Commonly cited conclusions are that implicit d-ary heaps, especially 4-ary, and pairing heaps perform best (unverified here).
  - [arXiv 1403.0252](https://arxiv.org/pdf/1403.0252v1.pdf); [SIAM](https://epubs.siam.org/doi/pdf/10.1137/1.9781611973198.7)
- **Chen, Chowdhury, Ramachandran, Lan Roche, Tong, "Priority Queues and Dijkstra's Algorithm" (UTCS TR-07-54, 2007).**
  - "Using a standard priority queue without the decrease-key operation results in better performance than using one with the decrease-key operation in most cases", both in-core and out-of-core.
  - Cache-efficient priority queues improve Dijkstra's performance.
  - The dual-priority-queue variant has large constant-factor overhead in-core.
  - [TR-07-54](https://cs.utexas.edu/ftp/techreports/tr07-54.pdf); [summary page](https://www3.cs.stonybrook.edu/~rezaul/papers/TR-07-54.html)
- **Burns, Hatem, Leighton, Ruml, "Implementing Fast Heuristic Search Code" (SoCS 2012, pp. 25–32).**
  - In C++ A* and IDA* on the 15-puzzle with Manhattan distance, implementation details account for **speedups of up to 28x** between implementations of the same algorithm.
  - "Several optimizations deemed critical in folklore provide only small improvements while seemingly innocuous choices can play a large role."
  - Code: cs.unh.edu/~eaburns/socs12.
  - [AAAI OJS](https://ojs.aaai.org/index.php/SOCS/article/view/18245); [code](https://www.cs.unh.edu/~eaburns/socs12/)

### Inferences
- lazystar's profile (64–81% of time in heap plus hash map) fits the Larkin et al. finding that cache misses dominate.
  - Shrinking heap entries from 24 bytes to 8–16, for example packing (f:u64-truncated, g or h, idx:u32) into a u128 or u64 key, raises entries per cache line.
  - A 4-ary heap reduces tree depth by 2x, and children of a node share one cache line.
  - Both are low-risk, deterministic, optimality-preserving changes to try before a bucket queue.
- lazystar already uses lazy duplicate insertion with no decrease-key, which the 2007 TR supports.
  - Each stale pop still costs a hash or array lookup to detect staleness.
  - Storing a generation/"best g" check inline in the node arena, indexed by u32, avoids a hash probe on stale pops.

### Gaps
- I could not see per-heap numeric results (e.g. 4-ary vs binary heap speed ratios) from Larkin et al.
- I could not see which specific optimizations gave the 28x in Burns et al.

---

## 3. Partial Expansion A* (PEA*) and Enhanced Partial Expansion A* (EPEA*)

### Takeaway
PEA* cuts memory, and with it open-list size, by up to about 100x in large-branching domains such as multiple sequence alignment, at the cost of re-expanding nodes. EPEA* adds an operator selection function (OSF) that uses a priori knowledge of each operator's Δf. It generates *only* the children with f = F(n) and re-inserts n with the next-best Δf, so surplus nodes are never generated, pushed or hashed. This is the most directly relevant node-generation technique for lazystar's branching-2D axis-move domain. Both preserve optimality with an admissible heuristic.

### Cited Findings
- **PEA*: Yoshizumi, Miura, Ishida, "A* with Partial Expansion for Large Branching Factor Problems" (AAAI 2000, pp. 923–929).**
  - Generates all children but stores only the promising ones (those with f equal to the parent's f).
  - Re-inserts the parent with the f of its best discarded child.
  - [ResearchGate](https://www.researchgate.net/publication/2464707_A_with_Partial_Expansion_for_Large_Branching_Factor_Problems); mechanism as summarized in the [EPEA* JAIR abstract](https://jair.org/index.php/jair/article/view/10882)
- For multiple sequence alignment, PEA* "is able to reduce the memory requirement of the classic A* algorithm by up to a factor of 100". It can still exhaust memory on hard instances. — [JAIR 62 (2018)](https://www.jair.org/index.php/jair/article/download/11209/26420/20775)
- **EPEA*: Felner, Goldenberg, Sharon, Stern, Beja, Sturtevant, Schaeffer, Holte, "Partial-Expansion A* with Selective Node Generation" (AAAI 2012, pp. 471–477; SoCS 2012 short).**
  - Journal version: Goldenberg, Felner, Stern, Sharon, Sturtevant, Holte, Schaeffer, "Enhanced Partial Expansion A*", JAIR 50:141–187, 2014, doi:10.1613/jair.4171.
  - Given domain- and heuristic-specific knowledge, EPEA* "generates only the nodes with f = f(n)", reducing time as well as memory.
  - The approach extends to IDA* as EPE-IDA*.
  - [AAAI 2012](https://ojs.aaai.org/index.php/AAAI/article/view/8137); [JAIR 2014](https://jair.org/index.php/jair/article/view/10882); [mlanthology record](https://mlanthology.org/jair/2014/goldenberg2014jair-enhanced)
- **Reported EPEA* results** (third-party summary of JAIR 2014; verify against the paper's tables):
  - EPEIDA* vs IDA*: 15-puzzle **1.97x fewer nodes, 1.25x faster**; pancake puzzle **68x fewer nodes, 54x faster**.
  - On multi-agent pathfinding, EPEA* generated "orders of magnitude fewer nodes" and was significantly faster than A* and PEA*.
  - In MAPF, EPEA* with an additive-PDB OSF ran up to 3x faster than EPEA* with the SIC-based OSF.
  - [Lacuna summary](https://lacuna.tiptreesystems.com/work/enhanced-partial-expansion-a/wrk_58e18d27b090f55a91ab1eaf03a94093); domains (15-puzzle, pancake, Rubik's cube, MAPF) per the [JAIR article](https://www.jair.org/index.php/jair/article/download/10882/25958/20302)
- A direct-computation OSF for the 15-puzzle with Manhattan distance was impractical, so OSF construction is domain-specific. — [JAIR 2014](https://www.jair.org/index.php/jair/article/download/10882/25958/20302)

### Inferences
- **Fit for lazystar's arm domain.** The domain has axis moves with per-joint integer weight w_i, and h is plausibly a weighted-L1 or similar separable heuristic matching the move costs.
  - Δf of each operator is computable in O(1) from the sign of (goal_i − q_i): a move toward the goal on joint i has Δf = 0, and a move away has Δf = 2·w_i in g+h units, scaled by num/den for weighted A*.
  - This is the ideal EPEA* case: an exact, cheap OSF.
  - The first expansion of a node generates at most D children instead of 2D, and fewer when the node is already aligned on some joints.
  - The node is re-queued at F(n) + min Δf to produce the rest only if the search ever gets there.
  - In obstacle-free stretches most "away" children are never generated, so they are never collision-checked, pushed or hashed.
  - This could plausibly cut heap pushes and hash inserts by around 2x or more. That figure is extrapolated and must be measured.
- **Interaction with lazy evaluation.** EPEA* already defers generation, so the 3–9 pushes per expansion seen in lazy mode could fall because fewer children are pushed at all. The cost is one parent re-push per Δf level, and there are only a few Δf levels (distinct 2·w_i values).
- **Correctness and determinism.**
  - With an admissible h, EPEA* returns optimal solutions (per the JAIR abstract's framing of PEA*/EPEA* as A* variants).
  - Determinism holds if the OSF generates children in a fixed order.
  - Re-inserting the parent must keep the tie-break consistent: the parent's re-insert key is (F_next, g(n)).
- For a non-separable heuristic (e.g. a Euclidean or learned h), Δf is not known a priori. Fall back to PEA* (generate everything, store only f = F(n)). That saves open-list memory and pushes but not generation or collision checks.

### Gaps
- I could not fetch exact EPEA* vs A* runtime tables from JAIR 2014. The 1.97x/54x/68x figures come from a secondary summary.
- I found no published EPEA* application to robot-arm or continuous-configuration lattice planning.

---

## 4. Tie-breaking theory and plateau behaviour

### Takeaway
On positive-cost domains, the standard "lowest f, then lowest h" (equivalently highest g) tie-break is adequate. The second-level tie-break (LIFO/FIFO/random among equal f and h) matters mainly with zero-cost operators or large final plateaus. Asai and Fukunaga show that depth-diversified tie-breaking significantly beats standard strategies in 0-cost domains.

### Cited Findings
- **Asai and Fukunaga.**
  - "Tie-Breaking Strategies for Cost-Optimal Best First Search", JAIR 58:67–121, 2017, doi:10.1613/jair.5249.
  - Earlier version: AAAI 2016, "Tiebreaking Strategies for A* Search: How to Explore the Final Frontier".
  - Tie-breaking has a significant impact, especially in domains with 0-cost operators, which create large plateaus.
  - A **depth diversification** strategy (ties broken by distance from the plateau entrance) significantly outperforms standard strategies there.
  - A multi-heuristic tie-break embeds inadmissible distance-to-go estimates inside an admissible search.
  - [JAIR](https://www.jair.org/index.php/jair/article/view/11039); [AAAI 2016 PDF](https://ai.dmi.unibas.ch/research/reading_group/asai-fukunaga-aaai2016.pdf); [mlanthology](https://mlanthology.org/jair/2017/asai2017jair-tiebreaking)
- **Corrêa, Pereira, Ritt (IJCAI 2018), "Analyzing Tie-Breaking Strategies for the A* Algorithm".** Notes that Asai and Fukunaga (2016) showed the common assumption (favour small h) is often false: A* with tie-breaking that does not favour small h can solve more instances and expand fewer states. — [IJCAI 2018](https://ijcai.org/proceedings/2018/655)

### Inferences
- lazystar's domains have strictly positive integer costs (per-joint weights), so the h-based second key already captures most of the benefit.
- A LIFO third-level order within (f,g) cells is cheap with bucket stacks. It is deterministic and tends to dive into the most recently generated equal-key node, which approximates depth-first on the final plateau.
- Changing tie-breaking never changes the optimal cost. It changes expansion counts and, with multiple optimal paths, *which* optimal path is returned. Pick one fixed rule for reproducibility.
- In uniform-cost grid domains (unit or octile moves), the final f* plateau can be huge. The tie-break choice matters more there than in weighted arm domains.

### Gaps
- I could not see quantitative tables, such as the fraction of expansions on the final plateau, from Asai and Fukunaga's full text.

---

## 5. Duplicate detection, hash tables and memory (compact states, DDD/SDD, frontier search, IDA*, SMA*)

### Takeaway
State storage and the duplicate-detection hash table are typically the dominant memory cost. Packing states into machine words can save up to 90% of memory per state. External-memory and frontier methods (DDD, SDD, frontier search) trade I/O or structure assumptions for memory. IDA* and SMA* trade regeneration for memory, a poor fit when node generation (collision checks) is the expensive step. For lazystar, a dense ranked or perfect-hash index over a bounded lattice is the in-memory analogue of these ideas.

### Cited Findings
- **Compact state packing (Fast Downward).**
  - Variables are packed into words with greedy bin-packing (largest domain that still fits). "In some cases we save 90% of memory per state."
  - [FD issue 214](https://issues.fast-downward.org/issue214)
  - The StateRegistry's hash table (std::unordered_set) was identified as the main memory cost. A leaner table would need about 4 bytes per entry plus overhead.
  - [FD issue 214](https://issues.fast-downward.org/issue214); [FD issue 693 (new hash function; registry limited to 2^31−1 states)](https://issues.fast-downward.org/issue693)
- A comparative study reports that Fast Downward uses up to two orders of magnitude more RAM than LOES on tested instances, attributed largely to STL containers. — via search summary of [Fast Downward issue tracker / related work](https://issues.fast-downward.org/issue348)
- In a 2025 study of state storage for planning, a packed hash set (Hashset-Packed with SCP) reached the highest coverage (2659 tasks), above the best tree-database configuration (2627). — [Dynamic Tree Databases in Automated Planning (arXiv 2511.12677)](https://arxiv.org/pdf/2511.12677)
- **Frontier search (Korf, Zhang, Thayer, Hohwald, J. ACM 52(5):715–748, 2005).** Stores only the frontier (open) nodes and uses special techniques to prevent regenerating closed nodes. — [via SDD/DDD literature summary](https://cdn.aaai.org/AAAI/2006/AAAI06-170.pdf)
- **Delayed duplicate detection (Korf 2003/2004).**
  - Expands a set of nodes without checking duplicates, writes all children (with duplicates) to disk, and later removes duplicates by sorting or hashing.
  - Hash-based DDD is faster than sort-based DDD.
  - [Zhou & Hansen AAAI 2006](https://cdn.aaai.org/AAAI/2006/AAAI06-170.pdf); [Korf AAAI 2005 "Large-Scale Parallel BFS"](https://cdn.aaai.org/AAAI/2005/AAAI05-219.pdf)
- **Structured duplicate detection (Zhou and Hansen, AAAI 2004; domain-independent version AAAI 2006).**
  - Detects duplicates as soon as they are generated by exploiting graph locality: a state-space projection partitions nodes so that only neighbouring buckets need to be in RAM.
  - More efficient than DDD but requires local structure. For graphs with sufficient locality it outperforms other external-memory approaches.
  - [Zhou & Hansen AAAI 2006](https://cdn.aaai.org/AAAI/2006/AAAI06-170.pdf)
- **IDA* (Korf 1985).**
  - Linear space, no open or closed list.
  - Overhead is regeneration across iterations, characterized by the heuristic branching factor.
  - In graphs with cycles, the main overhead is re-expanding duplicate states within an iteration.
  - [Bu & Korf IJCAI 2019](https://ijcai.org/proceedings/2019/168.md); [overview slides](https://cse.sc.edu/~mgv/csce580f11/gradPres/580f11SiminFahimIDAStar.pdf)
- **SMA* (Russell 1992).** A memory-bounded A* that uses whatever memory is available, pruning the worst leaves and backing up their values. — [Russell SMA* paper copy](https://www2.cs.uh.edu/~ceick/ai/SMA.pdf)

### Inferences
- **Fit for lazystar.** In the robot-arm lattice, each joint is discretized to a bounded integer range, so states can be *ranked*: index = Σ q_i·stride_i. This is a minimal perfect hash with zero collisions and no stored keys.
  - lazystar's "dense generation-stamped array" already does this.
  - When the full lattice is too large (e.g. 7 joints × 100 steps = 10^14 cells), use a hash table with a 64-bit packed key (rank as u64) and open addressing (SwissTable/hashbrown is already behind FxHashMap). Store only a u32 node index per slot, 12–16 bytes per entry.
  - Avoid storing the full State in the map: store the rank key and keep the state in the arena, or recompute it from the rank.
- **Merge per-node fields with the map.** Store (g, parent, closed-bit, generation) directly in the hash slot or arena entry. A stale-pop check and a duplicate check then each cost one cache miss, not two (map probe followed by arena access).
- DDD/SDD/frontier search target disk-scale problems. Their in-RAM lesson is that batching duplicate detection improves locality: sort or hash a batch of children by bucket before probing. This is a possible micro-optimization when generating 2D children at once.
- Frontier search drops closed nodes and needs special handling for solution reconstruction (divide-and-conquer). That is overkill unless memory, not time, binds.
- IDA*, EPE-IDA* and SMA* *regenerate* nodes, which in lazystar means repeated collision checks, and IDA* does poorly on graphs with many transpositions such as lattices. They do not fit when collision checking is the expensive step, unless validity results are cached.

### Gaps
- I found no source quantifying hash-table design (open addressing vs chaining, Robin Hood, SwissTable) specifically for A* closed lists.
- I could not obtain numeric memory results (e.g. bytes per node) for SDD or frontier search.

---

## 6. Parallel A* (HDA*, PA*SE, ePA*SE) and parallel validity checking

### Takeaway
HDA* distributes nodes by hash ownership and scales to tens of times faster on 64–128 cores, with shared-memory speedups of about 3.8–6.6x on 8 cores. Its output is not deterministic in expansion order, and optimality requires a termination check. PA*SE and ePA*SE target the "slow expansion / slow edge evaluation" regime. They expand or evaluate in parallel only those states or edges provably independent of the current expansions, preserving optimality without re-expansions. That regime matters for lazystar only when collision checks dominate, which they currently do not (19–36% of time).

### Cited Findings
- **HDA* (Kishimoto, Fukunaga, Botea, ICAPS 2009; AIJ 2013).**
  - Zobrist hashing assigns each state to an owning process. Asynchronous message passing, no global open list.
  - **30–60x speedup on 128 cores** (2009).
  - Later figures: 8–13x on 16 cores, 27–41x on 64 cores, 31–64x on 128 cores (efficiency 0.25–0.50 at 128).
  - [ICAPS 2009 / AIJ summary via search](https://www.researchgate.net/publication/236025260_Evaluation_of_a_Simple_Scalable_Parallel_Best-First_Search_Strategy); [arXiv 1201.3204](https://arxiv.org/pdf/1201.3204)
  - Shared memory, 8 cores: **3.8–6.6x**. — [arXiv 1201.3204](https://arxiv.org/pdf/1201.3204)
  - Scaling study: efficiency relative to 1 core is 0.56–0.76 at 16 cores and falls to 0.05–0.64 at 1024 cores. HDA* scales well up to 64 cores, with diminishing returns from 128. — [Kishimoto, SoCS "On the Scaling Behavior of HDA*"](https://ojs.aaai.org/index.php/SOCS/article/download/18163/17954/21679)
  - Work-distribution functions matter: with 8 cores, speedup is 7.84 (GRAZHDA*/sparsity) and 7.85 (HDA*[Z, Afeature]) versus 5.95 (plain HDA*[Z]). — [Jinnai & Fukunaga, JAIR 60 (2017)](https://arxiv.org/pdf/1706.03254)
- **PA*SE (Phillips, Likhachev, Koenig, ICAPS 2014, pp. 208–216).** An optimal parallel A* for slow expansions: it parallelizes state expansions *without re-expansions*, expanding only states that cannot be affected by other currently open or being-expanded states. — [AAAI OJS](https://ojs.aaai.org/index.php/ICAPS/article/view/13652); description in [GePA*SE](https://ojs.aaai.org/index.php/SOCS/article/download/27295/27068/31339)
- **ePA*SE (Mukherjee, Aine, Likhachev, ICAPS 2022, arXiv 2203.01369).** PA*SE threads evaluate a state's outgoing edges serially, which is inefficient when edge evaluation (e.g. collision checking) is expensive. ePA*SE parallelizes at the *edge* level. — [arXiv 2203.01369](https://arxiv.org/pdf/2203.01369)
  - Follow-ups: **GePA*SE** (SoCS 2023) handles domains with heterogeneous action costs; **A-ePA*SE** is an anytime variant. — [GePA*SE](https://ojs.aaai.org/index.php/SOCS/article/download/27295/27068/31339); [A-ePA*SE](https://arxiv.org/pdf/2305.04408)
- **MPLP (Massively Parallelized Lazy Planning)** is a related line that parallelizes lazy edge evaluation. — [arXiv 2107.02826](https://arxiv.org/pdf/2107.02826)

### Inferences
- With bookkeeping at 64–81% of runtime, parallelizing collision checks alone (ePA*SE-style) is capped by Amdahl's law: if checks are 19–36% of time, infinite parallelism on them yields at most about 1.2–1.6x.
  - Fix the single-thread bookkeeping first (sections 1–3, 5).
  - After that, checks become a larger share and edge-parallel lazy evaluation becomes worthwhile.
- **Determinism.**
  - HDA* is nondeterministic in expansion order, and in which optimal path is returned among ties, unless extra synchronization is added.
  - ePA*SE/PA*SE return optimal costs, but thread timing affects which states are expanded in parallel.
  - A deterministic alternative fits lazystar's lazy mode: batch-evaluate the edges of the top-k open entries in parallel, then commit results in a fixed order (a speculative, deterministic, bulk-synchronous scheme).
- A simple shared-memory option: a validity-check cache (edge → bool), with checks for the next several popped candidates prefetched on a thread pool. Commit stays serial, so this preserves determinism and optimality.

### Gaps
- I did not obtain the ePA*SE vs PA*SE numeric speedups from the paper.
- I found no study combining bucket queues with HDA* or PA*SE.

---

## 7. Cache-efficient layouts and other quantitative implementation evidence

### Takeaway
Hard evidence says cache behaviour dominates priority-queue performance (Larkin et al.) and that implementation choices can swing A* speed by up to 28x (Burns et al.). I found no A*-specific quantitative struct-of-arrays vs array-of-structs study. Design guidance here is therefore inference.

### Cited Findings
- L1 cache miss rate correlated strongly with priority-queue wall time. — [Larkin, Sen, Tarjan ALENEX 2014](https://arxiv.org/pdf/1403.0252v1.pdf)
- Cache-efficient priority queues improved Dijkstra performance. — [Chen et al. TR-07-54](https://cs.utexas.edu/ftp/techreports/tr07-54.pdf)
- Implementation details yield up to 28x speed differences for A*/IDA* on the 15-puzzle. Some folklore optimizations matter little, and some innocuous choices matter a lot. — [Burns et al. SoCS 2012](https://ojs.aaai.org/index.php/SOCS/article/view/18245)
- Bit-packing states can save up to 90% of per-state memory, and STL hash containers carry large per-entry overhead. — [FD issue 214](https://issues.fast-downward.org/issue214)

### Inferences (prioritized build list for lazystar)
1. **Shrink the open-list entry** from 24 bytes to 8–16 (e.g. u64 key = f in the high bits, inverted g or h in the low bits, plus a u32 index), and try a 4-ary heap. Cheap, deterministic, optimality-preserving. Likely a constant-factor gain on heap time. Literature basis: cache-miss dominance.
2. **Two-level bucket open list** (f ring → h or g sub-bucket → LIFO Vec<u32>). The f window is bounded by 2·c_max for consistent h on reversible moves. Keep a cursor that can move backward for weighted A*, and add an overflow heap for outliers. O(1) push and amortized O(1) pop, against O(log n) with millions of entries. Literature basis: Dial, Denardo–Fox, HOT queues, and up to 2.5x radix-heap gains at large n.
3. **EPEA*-style operator selection** for the arm domain with a separable h. It cuts generated children, and thus hash probes, pushes and lazy re-pushes. The biggest potential reduction because it removes work rather than speeding it up. Literature: EPEA* gains are largest in high-branching domains (pancake 54x vs IDA*, MAPF orders of magnitude fewer nodes).
4. **Single-probe duplicate and stale check.** Fuse g, parent, closed-flag and generation into the hash slot or arena so each pop and each child does one random memory access.
5. **Parallel (deterministic, batched) validity checking** only after items 1–4, because of the Amdahl ceiling.
- All of items 1–4 preserve optimality with admissible/consistent h and preserve determinism given fixed intra-bucket and operator orders. Bucket queues and EPEA* may change which optimal path is returned on ties compared with the current BinaryHeap.

### Gaps
- I found no peer-reviewed A*-specific measurement of SoA vs AoS node layout, prefetching, or Robin Hood vs SwissTable hashing.
- I found no published measurement of bucket-queue speedups specifically in robot-arm or lattice motion planners (as opposed to grid, puzzle, or road-network Dijkstra).
