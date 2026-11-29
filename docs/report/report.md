# Construction and Local Search Heuristics for the RC-k-ST

Authors: Filip Milanov, Maximilian Fischer

## 1 Implementation overview

Python 3.12, NumPy. All algorithms run on a single CPU thread. A solution is an integer array of shape 2 x (k-1) (column i = the two nodes of the i-th tree edge), together with its total weight and a feasibility flag. The instance stores an `n x n` edge lookup matrix (node pair -> edge id), so an edge is found in O(1).

The resource balance of a tree is the sum of the yields of its nodes minus the sum of the costs of its edges; the tree is feasible if the balance is >= 0 in all m dimensions. **Infeasible solutions are allowed during the search** but always rank worse than feasible ones (feasible beats infeasible, then lower weight wins). This keeps the neighborhoods connected through infeasible regions, but costs search effort and, as the results show, is not always enough to get back to feasibility.

Evaluation of candidates is vectorized: whole batches of candidate trees (default 1024) are evaluated with one NumPy call.

## 2 Algorithms

### 2.1 Construction heuristics

**Randomized construction.** Choose a root node by a softmax over the mean resource yield of the nodes (Gumbel trick), so resource-rich nodes are likely roots. Then k-1 times: collect all edges that connect the current tree to exactly one new node, compute the resulting resource balance for each, and rank the edges by

`rank = alpha * resourceScore + (1 - alpha) * edgeWeight`

where `resourceScore` is the sum of the squared negative balance entries (the violation), and both parts are normalized by their maximum. The next edge is drawn by a softmax over `-rank / temperature`. This is repeated for `rootRetries` roots and the best tree (feasible first, then lightest) is returned. The degree of randomization is controlled by `temperature`. The balance is updated incrementally per added edge.

**Deterministic construction** is the same code with `temperature = 0` (always the best-ranked edge).

**Beam search.** Starts with the empty tree and in each of the k-1 levels extends all kept partial trees by every connecting edge. Only the `beta` best (same blended rank) survive. At the end the lightest feasible tree is returned (or the lightest overall if none is feasible). Everything is vectorized over the beam. We implemented Beam Search and not Pilot.

### 2.2 Neighborhoods

All three neighborhoods keep the solution a tree with k nodes.

| Neighborhood | Move | Delta evaluation |
|---|---|---|
| Shift | remove a leaf, attach a different new node to the same parent | yes |
| Extension | remove a leaf, attach a new node anywhere in the remaining tree (superset of Shift) | yes |
| Swap | replace any tree edge by any graph edge with an endpoint in the tree, if the result is still a tree | yes |

Shift and Extension only move leaves and therefore cannot restructure inner parts of the tree; Swap can. Swap is the largest and slowest neighborhood, because for every removed edge a tree traversal is needed to check that the result is connected. Each neighborhood also has a random sampling function used for the random step function and for shaking.

### 2.3 Local search, VND, GRASP, GVNS

**Local search** is the VND with one neighborhood. The step function is `first_improvement` (first better neighbor), `best_improvement` (best of the whole neighborhood) or `random_step` (sample one neighbor, accept if better).

**VND** takes an ordered list of neighborhoods. It searches the first one; after an improvement it returns to the first, otherwise it moves to the next. It stops when the last neighborhood finds no improvement. The start solution is the deterministic construction.

**GRASP.** `graspIterations` times: randomized construction (a new seed each time), then VND with `first_improvement`; the best result (feasible first) is kept.

**GVNS** (our metaheuristic of task 8) on top of the VND. Start: deterministic construction + VND. Then `gvnsIterations` rounds: shake the current solution with s random moves (each in a randomly chosen neighborhood), improve it with VND, and accept it if it is better. After an improvement s is reset to 1, otherwise s grows up to `maxShake`.

### 2.4 Delta evaluation (task 9)

Every neighbor differs from the current tree by one removed and one added edge, and weight and resource balance are sums, so they can be corrected exactly:

`W' = W - w(old) + w(new)`

`R' = R + c(old) - c(new) - yield(leaving node) + yield(joining node)`

A node leaves if it is a leaf endpoint of the old edge and not an endpoint of the new one; a node joins if it is an endpoint of the new edge that was not in the tree. Per neighborhood scan, `W`, `R` and the node degrees are computed once in O(k*m). Each candidate then costs O(m), against O(k*m + k log k) for the full evaluation (summing all k-1 edges and sorting the endpoints to find the unique nodes). Delta evaluation is used in first- and best-improvement, so in local search, VND, GRASP and GVNS. The random step evaluates only one candidate and uses the full evaluation. Constructions and beam search update the balance incrementally per added edge.

We checked on all neighbors of 6 start solutions that delta and full evaluation give identical weights and feasibility (`scripts/check_delta.py`). The evaluation of a whole neighborhood was 130-137 times faster on an instance with n = 1000, k = 300, but only 1.7-2.5 times on n = 100, k = 30 where the NumPy call overhead dominates:

| instance | neighborhood | neighbors | full | delta | speedup |
|---|---|---|---|---|---|
| n=100, k=30 | shift | 41 | 0.0005 s | 0.0003 s | 1.7x |
| n=100, k=30 | extension | 1,717 | 0.0063 s | 0.0026 s | 2.5x |
| n=100, k=30 | swap | 2,314 | 0.0081 s | 0.0045 s | 1.8x |
| n=1000, k=300 | shift | 20,815 | 0.37 s | 0.003 s | 132x |
| n=1000, k=300 | extension | 1,212,293 | 21.4 s | 0.16 s | 137x |
| n=1000, k=300 | swap | 1,225,330 | 22.0 s | 0.17 s | 130x |

These are evaluation times only. Generating a candidate still copies a 2 x (k-1) array (O(k)), and Swap needs a traversal per removed edge, so the speedup of a complete run is smaller.

## 3 Parameter tuning (task 10)

Tuning was done by hand, changing one parameter at a time, on 6 instances of `instances/train` (one per type n in {100, 200, 500} x m in {2, 3}) with 3 seeds (0, 1000, 2000; far apart because GRASP uses seed, seed+1, ... internally). Criteria: number of feasible runs first, then the mean gap to the best feasible solution found for the instance; differences below about 0.5 percentage points were treated as noise (script `scripts/tune.py`, raw data in `docs/results/tuning/`).

| parameter | default | chosen | comment |
|---|---|---|---|
| temperature (GRASP) | 1.0 | 0.003 | biggest effect: at 1.0 only 7/18 runs were feasible; with <= 0.03 all 18 |
| alpha (GRASP) | 0.9 | 0.7 | smallest alpha with all runs feasible (0.5: 15/18) and the best gap |
| alpha (GVNS start) | 0.9 | 0.99 | with 0.7 the start on one instance was infeasible and GVNS never recovered |
| rootRetries | 50 | 50 | 1 root: 6/18 infeasible |
| step function | first | first | 5.15 % vs 5.81 % gap, same time |
| neighborhood order | shift, extension, swap | same | all orders within noise (4.8-5.2 %) |
| graspIterations | 10 | 20 | 40 only 0.65 points better for double time |
| maxShake (GVNS) | 3 | 20 | gap 7.2 % -> 6.0 % |
| gvnsIterations | 20 | 20 | 50 iterations only 0.85 points better |

On the test instances (16 instances, 3 seeds) the tuned values clearly helped GRASP (feasible 22/48 -> 48/48, gap 3.3 % -> 2.9 %) and GVNS (gap 9.3 % -> 5.9 %).

## 4 Experimental setup

Apple M4 Pro, 24 GB RAM, macOS, Python 3.12 with NumPy; every run uses one thread, but up to 10 runs were executed at the same time in different processes, so runtimes may be somewhat higher than for isolated runs. Results are reported on `instances/test`: for n in {50, 100, 200, 500} 3 instances with m = 2 and 3 with m = 3, for n = 1000 two of each and for n = 2000 one of each (30 instances). No instances with n >= 5000 were run.

| algorithm | configuration |
|---|---|
| deterministic | alpha = 0.99 |
| randomized | alpha = 0.7, temperature = 0.003 |
| beam search | beta = 5 |
| local search | extension neighborhood, first improvement, deterministic start |
| VND | shift, extension, swap, first improvement, deterministic start |
| GRASP | randomized construction (as above) + VND, 20 iterations |
| GVNS | maxShake = 20, 20 iterations, deterministic start (alpha = 0.99) |

Deterministic algorithms were run once per instance, randomized ones with 5 seeds (n <= 500) or 3 seeds (n >= 1000); 1650 runs in total. There is no common time limit: each algorithm stops by its own rule (local optimum or fixed number of iterations), so we compare quality against the runtime each algorithm needs. The maximal runtime was 401 s (GRASP, n = 2000), below the 15 minute limit. The gap is `100 * (weight - best) / best` where best is the best feasible weight found for the instance by any algorithm and seed (a "best known" value of our own, not an optimum). Objective and gap use feasible runs only. "Iterations" are VND iterations (one scan of one neighborhood), "evaluated neighbors" are all candidates evaluated by delta evaluation, both summed over restarts. The script is `scripts/experiments.py`, raw data `docs/results/overview.csv`.

## 5 Results

### 5.1 Means per instance size

#### Mean objective value (feasible runs)

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 1120 | 2378 | 3191 | 8856 | 37728 | 55210 |
| randomized | 1122 | 2478 | 3216 | 7719 | 32385 | 53374 |
| beam_search | 1099 | 3071 | 3202 | 7581 | 82436 | 40420 |
| local_search | 1094 | 2172 | 3114 | 8501 | 31606 | 53008 |
| vnd | 1078 | 2050 | 2987 | 8259 | 31623 | 51332 |
| grasp | 1011 | 1793 | 2963 | 6848 | 26975 | 50268 |
| gvns | 960 | 1971 | 2879 | 8112 | 29242 | 50648 |

#### Mean gap to best known in % (feasible runs)

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 21.23 | 28.15 | 11.16 | 20.58 | 32.60 | 10.88 |
| randomized | 16.73 | 24.56 | 10.90 | 23.31 | 19.08 | 6.98 |
| beam_search | 14.49 | 33.27 | 16.12 | 34.37 | 86.74 | 26.33 |
| local_search | 11.95 | 16.02 | 8.92 | 15.78 | 15.27 | 6.28 |
| vnd | 9.38 | 12.19 | 5.06 | 12.35 | 13.59 | 2.37 |
| grasp | 3.90 | 2.88 | 0.45 | 2.56 | 1.28 | 0.47 |
| gvns | 3.50 | 7.98 | 0.58 | 10.33 | 7.77 | 1.01 |

#### Mean runtime in seconds

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 0.011 | 0.029 | 0.052 | 0.180 | 0.497 | 1.693 |
| randomized | 0.019 | 0.040 | 0.075 | 0.239 | 0.664 | 1.919 |
| beam_search | 0.001 | 0.004 | 0.016 | 0.192 | 1.527 | 30.416 |
| local_search | 0.013 | 0.031 | 0.054 | 0.217 | 1.186 | 4.260 |
| vnd | 0.013 | 0.033 | 0.078 | 0.332 | 1.583 | 18.407 |
| grasp | 0.396 | 0.902 | 1.822 | 8.369 | 46.173 | 257.662 |
| gvns | 0.085 | 0.233 | 0.339 | 5.418 | 16.979 | 52.563 |

#### Mean VND iterations

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 0 | 0 | 0 | 0 | 0 | 0 |
| randomized | 0 | 0 | 0 | 0 | 0 | 0 |
| beam_search | 0 | 0 | 0 | 0 | 0 | 0 |
| local_search | 2 | 11 | 9 | 37 | 152 | 283 |
| vnd | 7 | 24 | 46 | 124 | 325 | 904 |
| grasp | 116 | 440 | 817 | 2871 | 9735 | 12813 |
| gvns | 483 | 839 | 724 | 4442 | 6745 | 2105 |

#### Mean evaluated neighbors

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 0 | 0 | 0 | 0 | 0 | 0 |
| randomized | 0 | 0 | 0 | 0 | 0 | 0 |
| beam_search | 0 | 0 | 0 | 0 | 0 | 0 |
| local_search | 295 | 3530 | 2731 | 60403 | 2029946 | 5432374 |
| vnd | 757 | 5228 | 15562 | 176699 | 2268266 | 20366114 |
| grasp | 13640 | 122917 | 251787 | 3663754 | 74816488 | 275154242 |
| gvns | 34977 | 197135 | 158310 | 6579683 | 38514968 | 49546030 |

#### Feasible runs

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 6/6 | 6/6 | 5/6 | 5/6 | 4/4 | 2/2 |
| randomized | 27/30 | 25/30 | 27/30 | 20/30 | 10/12 | 6/6 |
| beam_search | 6/6 | 3/6 | 4/6 | 3/6 | 1/4 | 1/2 |
| local_search | 6/6 | 6/6 | 5/6 | 5/6 | 4/4 | 2/2 |
| vnd | 6/6 | 6/6 | 5/6 | 5/6 | 4/4 | 2/2 |
| grasp | 30/30 | 30/30 | 30/30 | 23/30 | 12/12 | 6/6 |
| gvns | 30/30 | 30/30 | 25/30 | 25/30 | 12/12 | 6/6 |

Instances: 30. Instances where the algorithm found the best known solution: {'grasp': 16, 'gvns': 11, 'vnd': 3}

### 5.2 Best, average and standard deviation on single instances

First m = 2 instance of each size (runs: 1 for deterministic algorithms, 5 for n <= 500, 3 for n >= 1000). "-" = no feasible run. Std is over the feasible runs.

| instance | algorithm | feasible | best | mean | std | mean s |
|---|---|---|---|---|---|---|
| n100_k30_m2_s20001 | deterministic | 1/1 | 2005 | 2005 | - | 0.03 |
| | randomized | 5/5 | 1621 | 1631 | 6 | 0.04 |
| | beam search | 0/1 | - | - | - | 0.00 |
| | local search | 1/1 | 1553 | 1553 | - | 0.03 |
| | VND | 1/1 | 1596 | 1596 | - | 0.04 |
| | GRASP | 5/5 | 1527 | 1588 | 35 | 0.81 |
| | GVNS | 5/5 | 1484 | 1484 | 0 | 0.16 |
| n500_k150_m2_s20001 | deterministic | 1/1 | 3855 | 3855 | - | 0.17 |
| | randomized | 5/5 | 3270 | 3580 | 245 | 0.23 |
| | beam search | 1/1 | 3981 | 3981 | - | 0.19 |
| | local search | 1/1 | 3742 | 3742 | - | 0.19 |
| | VND | 1/1 | 3635 | 3635 | - | 0.20 |
| | GRASP | 5/5 | 2445 | 2535 | 80 | 7.12 |
| | GVNS | 5/5 | 3563 | 3607 | 38 | 10.02 |
| n1000_k300_m2_s20001 | deterministic | 1/1 | 70113 | 70113 | - | 0.68 |
| | randomized | 3/3 | 60108 | 61738 | 1706 | 0.88 |
| | beam search | 1/1 | 82436 | 82436 | - | 2.08 |
| | local search | 1/1 | 56293 | 56293 | - | 2.62 |
| | VND | 1/1 | 58880 | 58880 | - | 2.54 |
| | GRASP | 3/3 | 44144 | 45128 | 868 | 92.71 |
| | GVNS | 3/3 | 48668 | 49786 | 1017 | 34.24 |
| n2000_k1200_m2_s20017 | deterministic | 1/1 | 74432 | 74432 | - | 2.38 |
| | randomized | 3/3 | 71569 | 72207 | 652 | 2.56 |
| | beam search | 0/1 | - | - | - | 48.51 |
| | local search | 1/1 | 71684 | 71684 | - | 6.57 |
| | VND | 1/1 | 70074 | 70074 | - | 28.26 |
| | GRASP | 3/3 | 68111 | 68359 | 356 | 401.18 |
| | GVNS | 3/3 | 68934 | 69140 | 202 | 85.72 |

## 6 Discussion

**Quality.** The ranking by gap is nearly the same for all sizes: GRASP is best (gap 0.5-3.9 %), then GVNS, VND, local search, randomized construction, deterministic construction and beam search. GRASP found the best known solution on 16 of the 30 instances, GVNS on 11, VND on 3. VND is better than the local search with only the extension neighborhood (e.g. 12.2 % vs 16.0 % at n = 100, 2.4 % vs 6.3 % at n = 2000), so the additional neighborhoods pay off, but a single descent from one start still ends 2-16 % above the best known value.

**Runtime.** The constructions and the single local searches need less than 2 s for n <= 1000. GRASP needs 46 s (n = 1000) and 258 s on average (n = 2000), since it does 20 constructions and 20 VND runs. GVNS is 3-5 times faster than GRASP for n >= 1000 (17 s, 53 s) at a larger gap (7.8 % and 1.0 %, but see the instance at n = 500, where the mean gap of GVNS is 10.3 % against 2.6 % for GRASP). If time matters, GVNS is the better choice for the large instances; if not, GRASP.

**Neighbors and iterations.** The cost of a VND run grows quickly with n: about 760 evaluated neighbors at n = 50, 177,000 at n = 500 and 20 million at n = 2000, since the neighborhood sizes grow with k and n. GRASP evaluates 275 million neighbors at n = 2000. GRASP does more VND iterations than GVNS for n >= 1000 (9,700 vs 6,700 at n = 1000), but the iterations of GVNS are cheaper: a shaken solution is close to a local optimum, while a new GRASP start is not.

**Feasibility and tightness of the constraints.** The resource constraints are the main difficulty. The randomized construction (temperature 0.003) is infeasible in 10-33 % of the runs, beam search with beta = 5 in about half of the runs or more for n >= 100 (only 1 of 4 runs feasible at n = 1000). The deterministic construction fails on one instance with n = 200 and one with n = 500, and then local search and VND do not reach feasibility either. GRASP and GVNS are always feasible for n <= 100 but not at n = 200 (GVNS 25/30) and n = 500 (GRASP 23/30, GVNS 25/30). We have no real repair step: a restart (GRASP) helps, shaking (GVNS) helps less. During tuning a high alpha made trees always feasible but expensive, a low alpha made them cheap but often infeasible, so the instances are hard because the feasible region is small, and our trade-off parameter alpha has a strong effect. We did not measure in which resource dimensions the constraints are active in the final solutions.

**Beam search.** With beta = 5 beam search is very fast for small n but not competitive: gap 14-33 % for n <= 500 and the worst algorithm for n = 1000 (86.7 %). Its runtime grows fastest of all constructions (30 s at n = 2000). We did not vary beta, so we cannot say how much a larger beam would change this.

**Reachability.** Shift and Extension only move leaves, so they cannot restructure the inner part of the tree; Swap can replace any edge, and together with the infeasible solutions being allowed it can in principle reach every tree with k nodes by a sequence of moves. We did not prove this formally.

**Delta evaluation.** It removes the evaluation cost per candidate (O(m) instead of O(k*m + k log k)) but not the cost of generating candidates, which is now the bottleneck, in particular for Swap. This explains why the full runs at n = 2000 still take minutes although the evaluation itself is up to 137 times faster.

## 7 Conclusion

On our instances the best results come from restarting a VND from many randomized constructions (GRASP), at the cost of runtime that grows to minutes for n = 2000. GVNS gives a good compromise for large instances. The construction heuristics alone leave gaps of 10-35 %, and beam search with a small beam is not a good choice for these instances. The main weakness of all algorithms is the handling of the resource constraints: runs that start infeasible are often never repaired, so the choice of alpha is more important than the choice of the neighborhood order.
