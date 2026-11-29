# Task 11 - Overview of all algorithms

## Setup

We compared all seven algorithms with the parameters found in task 10, on instances from `instances/test`:

| algorithm | settings |
|---|---|
| deterministic | alpha = 0.99 |
| randomized | alpha = 0.7, temperature = 0.003 |
| beam search | beta = 5 |
| local search | extension neighborhood, first improvement, start = deterministic construction |
| VND | shift, extension, swap, first improvement, start = deterministic construction |
| GRASP | randomized construction + VND, 20 iterations |
| GVNS | VND, maxShake = 20, 20 iterations, start = deterministic construction (alpha = 0.99) |

For every size n in {50, 100, 200, 500} we took 3 instances with m = 2 and 3 with m = 3, for n = 1000 two of each and for n = 2000 one of each (30 instances in total). The deterministic algorithms (deterministic construction, beam search, local search, VND) were run once per instance, the randomized ones (randomized construction, GRASP, GVNS) with 5 seeds (n <= 500) or 3 seeds (n >= 1000). Seeds 0, 1000, 2000, ... as in task 10. In total 1650 runs. We did not run n >= 5000, because GRASP already needs more than 4 minutes for n = 2000.

Instead of a common time limit every algorithm runs with its own natural stopping rule (a local optimum or a fixed number of iterations). So the runtimes differ a lot, and the comparison is "what do you get for how much time", not "what do you get in the same time". Because of this, the number of iterations is the number of VND iterations (one VND iteration = one scan of one neighborhood until the first improvement, or the full neighborhood if there is none) and the evaluated neighbors are all candidate solutions that were evaluated by the delta evaluation. For GRASP and GVNS these are summed over all restarts. The constructions do not evaluate neighbors, so they have 0 there.

The gap is `100 * (weight - best) / best`, where best is the best feasible weight found for this instance by any algorithm and any seed. Only feasible runs count for objective and gap, the number of feasible runs is in the last table. All numbers are means over the runs. Setup: Apple M4 Pro, single thread per run, 10 runs in parallel, so runtimes may be a bit higher than when run alone.

The script is `scripts/experiments.py`, all raw results are in `docs/results/overview.csv`. The counters come from `STATS` in `vnd.py`.

## Results



### Mean objective value (feasible runs)

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 1120 | 2378 | 3191 | 8856 | 37728 | 55210 |
| randomized | 1122 | 2478 | 3216 | 7719 | 32385 | 53374 |
| beam_search | 1099 | 3071 | 3202 | 7581 | 82436 | 40420 |
| local_search | 1094 | 2172 | 3114 | 8501 | 31606 | 53008 |
| vnd | 1078 | 2050 | 2987 | 8259 | 31623 | 51332 |
| grasp | 1011 | 1793 | 2963 | 6848 | 26975 | 50268 |
| gvns | 960 | 1971 | 2879 | 8112 | 29242 | 50648 |

### Mean gap to best known in % (feasible runs)

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 21.23 | 28.15 | 11.16 | 20.58 | 32.60 | 10.88 |
| randomized | 16.73 | 24.56 | 10.90 | 23.31 | 19.08 | 6.98 |
| beam_search | 14.49 | 33.27 | 16.12 | 34.37 | 86.74 | 26.33 |
| local_search | 11.95 | 16.02 | 8.92 | 15.78 | 15.27 | 6.28 |
| vnd | 9.38 | 12.19 | 5.06 | 12.35 | 13.59 | 2.37 |
| grasp | 3.90 | 2.88 | 0.45 | 2.56 | 1.28 | 0.47 |
| gvns | 3.50 | 7.98 | 0.58 | 10.33 | 7.77 | 1.01 |

### Mean runtime in seconds

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 0.011 | 0.029 | 0.052 | 0.180 | 0.497 | 1.693 |
| randomized | 0.019 | 0.040 | 0.075 | 0.239 | 0.664 | 1.919 |
| beam_search | 0.001 | 0.004 | 0.016 | 0.192 | 1.527 | 30.416 |
| local_search | 0.013 | 0.031 | 0.054 | 0.217 | 1.186 | 4.260 |
| vnd | 0.013 | 0.033 | 0.078 | 0.332 | 1.583 | 18.407 |
| grasp | 0.396 | 0.902 | 1.822 | 8.369 | 46.173 | 257.662 |
| gvns | 0.085 | 0.233 | 0.339 | 5.418 | 16.979 | 52.563 |

### Mean VND iterations

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 0 | 0 | 0 | 0 | 0 | 0 |
| randomized | 0 | 0 | 0 | 0 | 0 | 0 |
| beam_search | 0 | 0 | 0 | 0 | 0 | 0 |
| local_search | 2 | 11 | 9 | 37 | 152 | 283 |
| vnd | 7 | 24 | 46 | 124 | 325 | 904 |
| grasp | 116 | 440 | 817 | 2871 | 9735 | 12813 |
| gvns | 483 | 839 | 724 | 4442 | 6745 | 2105 |

### Mean evaluated neighbors

| algorithm | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 |
|---|---|---|---|---|---|---|
| deterministic | 0 | 0 | 0 | 0 | 0 | 0 |
| randomized | 0 | 0 | 0 | 0 | 0 | 0 |
| beam_search | 0 | 0 | 0 | 0 | 0 | 0 |
| local_search | 295 | 3530 | 2731 | 60403 | 2029946 | 5432374 |
| vnd | 757 | 5228 | 15562 | 176699 | 2268266 | 20366114 |
| grasp | 13640 | 122917 | 251787 | 3663754 | 74816488 | 275154242 |
| gvns | 34977 | 197135 | 158310 | 6579683 | 38514968 | 49546030 |

### Feasible runs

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

## Discussion

**Quality.** The ranking by gap is the same for nearly all sizes: GRASP is the best (gap 0.5 to 3.9 %), then GVNS, then VND, local search, randomized construction, deterministic construction and beam search. GRASP found the best known solution on 16 of 30 instances, GVNS on 11 and VND on 3. VND is better than the single neighborhood local search (e.g. 12.2 % vs. 16.0 % at n = 100, 2.4 % vs. 6.3 % at n = 2000), so the additional neighborhoods are worth their time. Both have a gap that is still large, 6 to 16 %, because a single local search from one start solution ends in one local optimum.

**Runtime.** The price is the runtime. The constructions and the local searches need less than 2 s up to n = 1000, GRASP needs 46 s (n = 1000) and 258 s (n = 2000), because it does 20 constructions and 20 VND runs. GVNS is 3 to 5 times faster than GRASP for the large instances (17 s and 53 s), but its gap is 1.0 to 10 %. So per second GVNS is the better choice for n >= 1000, and if the time does not matter GRASP is better. We cannot say exactly how much better GRASP would be in a fixed time budget, see the limits below.

**Evaluated neighbors.** The number of evaluated neighbors grows fast with n: a single VND run evaluates about 750 (n = 50), 177 000 (n = 500) and 20 million (n = 2000) neighbors, because the neighborhood sizes grow with k and n. GRASP evaluates 275 million neighbors for n = 2000, which is what the 258 s are spent on. GRASP does more iterations than GVNS for n >= 1000 (9 700 vs. 6 700 at n = 1000), but GVNS' iterations are cheaper: its shaken solution is close to a local optimum and the VND only needs a few steps, but a new GRASP start is far away from a local optimum.

**Feasibility.** The infeasible results are an important point. The randomized construction (temperature 0.003) is infeasible in about 10 to 33 % of the runs, beam search with beta = 5 in about half of the runs or more for n >= 100. The deterministic construction is infeasible on one instance with n = 200 and one with n = 500, and then local search and VND cannot get to feasibility either (5/6). GRASP and GVNS are feasible in all runs for n <= 100, but not on n = 200 (GVNS 25/30) and n = 500 (GRASP 23/30, GVNS 25/30). So these instances are harder because the resource constraints are tighter, and our algorithms have no real repair step for them: a restart (GRASP) helps, a shaking step (GVNS) helps less. This is the same problem as in task 10.

**Beam search.** With beta = 5 beam search is fast for small n but not good: the gap is 14 to 33 %, and it is the worst algorithm for n = 1000 (86.7 %, only 1 of 4 runs feasible). Its runtime grows fastest of the constructions (30 s at n = 2000, which is 18 times the deterministic construction). The ranking by weight uses only the edge weight and the resource balance, with a small beam this does not keep enough feasible partial trees. A bigger beta would help, but is also slower; this is analysed in task 12b.

**Sizes.** The gap of the constructions does not go down with n, so the large instances are not easier. GRASP and GVNS get better compared to the others for larger n (GRASP 0.5 % at n = 2000), but there we also only have 1 instance per m, so we do not want to over-interpret that.
