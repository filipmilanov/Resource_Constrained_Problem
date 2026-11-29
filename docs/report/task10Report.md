# Task 10 - Parameter Tuning

## How we tuned

Our algorithms have quite a lot of parameters, so testing all combinations was not possible in the time we had. We tuned by hand and changed only one parameter at a time. We started with the default values from our code. For every parameter we tried a few values and kept all other parameters fixed. The best value was then kept for all following tests.

We tuned in this order:

1. GRASP construction: temperature, alpha, rootRetries
2. VND inside GRASP: step function and order of the neighborhoods
3. number of GRASP iterations
4. GVNS: alpha, maxShake, number of GVNS iterations

For tuning we only used instances from `instances/train`. We took one instance of every type up to n = 500, so we have small and medium instances and both m = 2 and m = 3:

- n100_k30_m2_s10002, n100_k30_m3_s10001
- n200_k60_m2_s10001, n200_k60_m3_s10004
- n500_k150_m2_s10001, n500_k150_m3_s10002

We did not use the bigger instances (n >= 1000) for tuning, because one GRASP or GVNS run takes several minutes there and we needed many runs.

Every setting was run with 3 seeds (0, 1000, 2000), so we have 18 runs per setting. We chose seeds that are far apart because GRASP uses seed, seed+1, seed+2, ... internally for its restarts, so with seeds 0, 1, 2 most restarts would be the same.

To compare settings we looked at:

- how many runs found a feasible solution (most important, an infeasible solution is useless)
- the gap in percent to the best feasible solution we found for this instance in any of our runs: `gap = 100 * (weight - best) / best`. Only feasible runs are counted here.
- the average runtime

A setting is better if it has more feasible runs. If this is equal, the lower mean gap wins. If the difference is very small (less than about 0.5 percentage points) we see it as noise and keep the default or the faster setting. For the number of iterations more is always better, so there we stopped when doubling the runtime gave less than 1 percentage point better gap.

Setup: Apple M4 Pro, 24 GB RAM, macOS, Python 3.12 with NumPy. Every single run uses one thread, but to save time we ran several runs at the same time in different processes. This does not change the solutions (fixed seeds), but the runtimes may be a bit higher than with only one run at a time.

The script is `scripts/tune.py` and all raw results are in `docs/results/tuning/`.

## Results

### Temperature (GRASP)

The temperature controls how random the construction is. With 0 it is greedy, with a high value it picks edges almost at random.

| temperature | feasible | mean gap % | max gap % | mean time (s) |
|---|---|---|---|---|
| 0.001 | 18/18 | 6.06 | 12.45 | 2.27 |
| 0.003 | 18/18 | 6.32 | 16.81 | 2.89 |
| 0.01 | 18/18 | 8.94 | 32.85 | 4.34 |
| 0.03 | 18/18 | 19.69 | 90.72 | 6.08 |
| 0.1 | 11/18 | 13.21 | 81.84 | 6.78 |
| 0.3 | 7/18 | 4.56 | 9.25 | 6.46 |
| 1.0 (default) | 7/18 | 3.82 | 8.65 | 5.75 |

This was the parameter with the biggest effect. With our default of 1.0 the construction is nearly random, because the ranks are normalized to [0, 1]. Then 11 of 18 runs were infeasible, nearly all on the n = 200 and n = 500 instances, and the VND could not fix that. The small gap for high temperatures looks good but is misleading, because only the few feasible runs (mostly on n = 100) are counted. From 0.03 and lower all runs were feasible. 0.001 and 0.003 are almost the same, we took 0.003 so that GRASP still has a bit of randomness.

### Alpha (GRASP)

Alpha decides how much the construction cares about the resources compared to the edge weight.

| alpha | feasible | mean gap % | max gap % | mean time (s) |
|---|---|---|---|---|
| 0.5 | 15/18 | 5.97 | 9.02 | 3.00 |
| 0.7 | 18/18 | 5.15 | 10.55 | 2.30 |
| 0.9 (default) | 18/18 | 6.32 | 16.81 | 2.94 |
| 0.97 | 18/18 | 10.36 | 28.89 | 4.05 |
| 0.99 | 18/18 | 15.62 | 52.82 | 4.54 |

Here you can see the trade-off. With a small alpha the trees are cheap but sometimes infeasible (with 0.5 one instance was never feasible). With a big alpha the trees are feasible but expensive and the VND can not improve them enough. 0.7 was the smallest value where all runs were feasible and it also had the best gap, so we took 0.7.

### Other GRASP and VND parameters

These did not change much, so we only list them short:

- rootRetries (1, 5, 20, 50): with only 1 root 6 of 18 runs were infeasible. 50 (default) was the best (mean gap 5.15 % vs. 7.26 % with 20) and was not slower, so we kept 50.
- step function: first improvement 5.15 %, best improvement 5.81 %, same runtime. We kept first improvement.
- neighborhood order: all four orders we tried were between 4.79 % and 5.24 %, and every order won on a different instance. We think this is noise and kept shift, extension, swap because it was the fastest.
- GRASP iterations (5, 10, 20, 40): mean gap 5.73, 5.15, 4.36, 3.71 % and the time doubles every step. From 20 to 40 we only gain 0.65 points for double time, so we took 20.

### GVNS

GVNS does not use the randomized construction, it starts with the deterministic one. With alpha = 0.7 from GRASP the start solution of n200_k60_m2 was infeasible and GVNS never got it feasible. So GVNS gets its own alpha:

| alpha | feasible | mean gap % | max gap % | mean time (s) |
|---|---|---|---|---|
| 0.5 | 15/18 | 6.56 | 10.91 | 6.02 |
| 0.7 | 15/18 | 8.92 | 17.31 | 5.90 |
| 0.9 (default) | 18/18 | 7.52 | 17.31 | 6.17 |
| 0.97 | 18/18 | 8.74 | 17.22 | 5.06 |
| 0.99 | 18/18 | 7.18 | 17.31 | 3.48 |

We took 0.99, it was always feasible, had the best gap and was the fastest.

maxShake is the most important GVNS parameter:

| maxShake | feasible | mean gap % | max gap % | mean time (s) |
|---|---|---|---|---|
| 1 | 18/18 | 7.85 | 17.31 | 5.14 |
| 3 (default) | 18/18 | 7.18 | 17.31 | 4.45 |
| 5 | 18/18 | 6.64 | 16.72 | 5.49 |
| 10 | 18/18 | 6.44 | 17.31 | 5.61 |
| 20 | 18/18 | 5.96 | 12.33 | 5.08 |
| 40 | 18/18 | 5.96 | 12.33 | 4.89 |

Stronger shaking helps every time. Our guess is that a few random moves on a tree with 30 to 150 nodes are just undone by the VND and we land in the same local optimum again. 20 and 40 give the same result, because with 20 iterations the shake size can never get higher than 20. We took 20.

For the number of GVNS iterations (10, 20, 50, 100) the mean gap was 8.20, 5.96, 5.11, 4.51 %. From 20 to 50 we gain only 0.85 points for more than double the time, so we kept 20. Then GRASP (about 4.6 s) and GVNS (about 5.8 s) also have a similar runtime, which is nice for comparing them later.

## Final values

| parameter | default | chosen |
|---|---|---|
| temperature (GRASP) | 1.0 | 0.003 |
| alpha (GRASP) | 0.9 | 0.7 |
| alpha (GVNS start) | 0.9 | 0.99 |
| rootRetries | 50 | 50 |
| step function | first improvement | first improvement |
| neighborhood order | shift, extension, swap | shift, extension, swap |
| graspIterations | 10 | 20 |
| maxShake | 3 | 20 |
| gvnsIterations | 20 | 20 |

## Check on the test instances

To see if the values also work on new instances, we ran the default and the tuned settings on instances from `instances/test`: 2 instances of every type up to n = 500 (16 instances) with 3 seeds each, so 48 runs per row. The gap is to the best feasible solution of all four variants.

| algorithm | feasible | mean gap % | max gap % | mean time (s) |
|---|---|---|---|---|
| GRASP default | 22/48 | 3.32 | 9.70 | 3.56 |
| GRASP tuned | 48/48 | 2.92 | 12.14 | 2.71 |
| GVNS default | 45/48 | 9.33 | 56.96 | 0.69 |
| GVNS tuned | 45/48 | 5.91 | 48.67 | 0.98 |

For GRASP the tuning clearly helped. With the default values more than half of the runs were infeasible, with the tuned values all runs were feasible and the gap was even a bit lower. For GVNS the mean gap went down from 9.3 % to 5.9 % and it only takes about 0.3 s longer. On one instance (n200_k60_m2_s20004) GVNS was infeasible with both settings. The start solution is infeasible there and GVNS does not find a way back to feasible solutions. This is a problem of our GVNS and not of the parameters. The big max gap comes from a few instances where GVNS stays far away from the best GRASP solution.
