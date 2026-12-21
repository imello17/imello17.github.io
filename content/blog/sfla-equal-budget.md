+++
title = "The shuffled frog-leaping algorithm at an equal evaluation budget"
date = 2026-12-21
draft = true
authors = ["Ian Mello", "Saurabh Dingwani"]
tags = ["metaheuristics", "swarm-intelligence", "optimization", "benchmarking", "evolutionary-computation"]
summary = "More memeplexes and deeper local search looked better, but those settings also got up to 30× more evaluations. At an equal budget, part of the memeplex effect survives, the local-depth effect mostly doesn't, and SFLA never beats the better of an untuned PSO and an untuned GA."
+++

The shuffled frog-leaping algorithm (SFLA) splits its population into small groups,
improves each group locally for a while, then reshuffles everyone and starts again.
Our first experiment varied the number of groups and the depth of local search, and
the most distributed, most local-search-heavy setting won on every benchmark. The
catch is that the experiment ran every setting for the same number of reshuffles,
not the same number of objective evaluations, and the winning setting used about 30
times more evaluations than the cheapest one. We reran everything at a fixed budget
of 30,000 evaluations and added two baselines, particle swarm optimization (PSO)
and a real-coded genetic algorithm (GA).

The short version: part of the advantage of more groups survives an equal budget on
the two easier functions, but the advantage of deeper local search mostly doesn't.
And at that budget SFLA never beats the better of the two untuned baselines.

## How SFLA works

SFLA keeps a population of P candidate solutions ("frogs"). One *shuffle cycle* is:

1. Sort all frogs by objective value (we minimize).
2. Deal them round-robin into m groups ("memeplexes"): the best frog to memeplex 1,
   the second to memeplex 2, and so on, wrapping around. Every memeplex gets a mix of
   good and weak frogs.
3. In each memeplex, repeat q times: take its current worst frog and try to improve it.
4. Merge the memeplexes and go back to step 1.

The improvement step is the whole algorithm. The worst frog leaps a random
fraction of the way toward the memeplex's best frog, with each coordinate's
step capped at S_max. If that doesn't improve it, it leaps toward the global best
instead. If that also fails, it is replaced by a random point:

```python
step = np.clip(rng.random(d) * (frogs[best] - worst_frog), -smax, smax)
candidate = np.clip(worst_frog + step, lower, upper)
f_candidate = problem(candidate)                        # 1st evaluation
if f_candidate >= f_worst:                              # no improvement: aim at global best
    step = np.clip(rng.random(d) * (global_best - worst_frog), -smax, smax)
    candidate = np.clip(worst_frog + step, lower, upper)
    f_candidate = problem(candidate)                    # 2nd evaluation
if f_candidate >= f_worst:                              # still none: random restart
    candidate = rng.uniform(lower, upper, size=d)
    f_candidate = problem(candidate)                    # 3rd evaluation
frogs[worst], fitness[worst] = candidate, f_candidate
```

So the two parameters mean something concrete. Each shuffle cycle improves the
worst frog of each memeplex q times, which is m·q worst-frog updates per cycle.
More memeplexes means more worst frogs improved per shuffle, and so does deeper
local search. Each update costs one to three objective evaluations.

## The original experiment

| Setting | Value |
|---|---|
| Functions | Sphere, Ackley, Rastrigin, all 10-dimensional, minimum 0 at the origin |
| Domains | [−5.12, 5.12]¹⁰ (Sphere, Rastrigin), [−32.768, 32.768]¹⁰ (Ackley) |
| Population | P = 60 frogs, initialized uniformly |
| Step cap | S_max = 0.25 × domain width, per coordinate |
| Grid | m ∈ {3, 6, 12} × q ∈ {1, 4, 8} |
| Stopping rule | 200 shuffle cycles |
| Seeds | 20 per setting: 20260427 + 10000·(function index) + 100·(setting index) + trial |

The result looked clean. At q = 4, the median final objective improved steadily
with m on all three functions:

| Function | m = 3 | m = 6 | m = 12 |
|---|---:|---:|---:|
| Sphere | 2.42e-02 | 1.30e-02 | 2.79e-03 |
| Ackley | 2.63 | 1.34 | 1.18 |
| Rastrigin | 7.51 | 6.17 | 4.32 |

The best setting over the whole grid was m = 12, q = 8, with medians of
1.82e-05 on Sphere, 1.63e-02 on Ackley and 3.98 on Rastrigin.

## The confound

The mechanism above already explains the result: 200 shuffles at m = 12, q = 8 means
19,200 worst-frog updates; at m = 3, q = 1, it means 600. We had acknowledged that
deeper local search uses more evaluations, but we never measured how much. Once the
script counted evaluations, the spread was large: runs used between 660 (m = 3,
q = 1) and 21,536 (m = 12, q = 8). Failed leaps turned out to be rare. The m = 12,
q = 8 setting used a median of 20,434 evaluations for its 19,200 updates plus the
60 initial frogs, so nearly every update cost a single evaluation.

{{< plot src="/images/writing/sfla-equal-budget/fixed_shuffle_heatmap.png" alt="Three heatmaps over memeplexes m and local steps q for 200 fixed shuffles. Cells get darker (better) toward m = 12, q = 8 on every function, and the evaluations printed in each cell grow from under 1k to about 21k in the same direction." caption="Fixed 200 shuffles: log10 median final objective per setting, with the median evaluations each setting used. Each panel has its own colour scale, and lighter cells are worse." dark=true >}}

Better results and more evaluations line up along the same diagonal. The fixed-shuffle
grid can't tell "more memeplexes help" apart from "more evaluations help".

## The equal-budget re-test

We gave every run exactly 30,000 evaluations, counting the initial population,
and stopped mid-cycle if necessary. That is above the most any fixed-shuffle run used
(21,536), so no setting gets less than before, and it equals 3,000 × d. Each setting
reuses its original seeds, so every new run is a continuation of the corresponding
old run: its first evaluations are identical, and a check in the script confirms
this for all 540 runs.

| Function | m | q | 200 shuffles: median (evals) | 30,000 evals: median [IQR] |
|---|---:|---:|---:|---:|
| Sphere | 3 | 1 | 5.02e-02 (660) | 3.68e-05 [1.02e-04] |
| Sphere | 3 | 8 | 2.42e-02 (4,987) | 1.21e-04 [1.66e-04] |
| Sphere | 12 | 1 | 1.48e-02 (2,574) | 6.73e-06 [4.19e-05] |
| Sphere | 12 | 8 | 1.82e-05 (20,434) | 8.24e-07 [4.52e-06] |
| Ackley | 3 | 1 | 3.18 (671) | 3.50e-02 [0.53] |
| Ackley | 3 | 8 | 1.39 (5,060) | 7.76e-02 [0.73] |
| Ackley | 12 | 1 | 2.14 (2,620) | 7.29e-02 [0.59] |
| Ackley | 12 | 8 | 1.63e-02 (20,635) | 3.32e-03 [7.91e-03] |
| Rastrigin | 3 | 1 | 22.6 (899) | 4.48 [5.25] |
| Rastrigin | 3 | 8 | 6.16 (5,395) | 5.97 [2.01] |
| Rastrigin | 12 | 1 | 5.56 (3,046) | 3.49 [2.98] |
| Rastrigin | 12 | 8 | 3.98 (21,254) | 3.98 [2.00] |

The corners of the grid are shown; all nine settings are in the
[results folder](https://github.com/imello17/bio-inspired-computation/tree/main/shuffled-frog-leaping/results).
Comparing m = 12 with m = 3 at each q (Wilcoxon rank-sum on 20 vs 20 runs, Holm-adjusted
over the nine comparisons):

| Function | q = 1 | q = 4 | q = 8 |
|---|---|---|---|
| Sphere | p = 0.055 | **p = 0.004** | **p = 2.5e-4** |
| Ackley | p = 0.98 | **p = 0.002** | **p = 1.1e-4** |
| Rastrigin | p = 0.098 | p = 0.14 | p = 0.055 |

{{< plot src="/images/writing/sfla-equal-budget/equal_budget_heatmap.png" alt="Three heatmaps over m and q at 30,000 evaluations. Sphere and Ackley are still best at m = 12, q = 8, but the m = 3 row no longer improves with q, and Rastrigin shows no consistent pattern." caption="Equal budget of 30,000 evaluations: log10 median final objective per setting. Each panel has its own colour scale, and lighter cells are worse." dark=true >}}

Three things change once the budget is equal:

- **The local-depth effect was mostly budget.** With three memeplexes, deeper local
  search is now *worse* on Sphere: q = 8 ends at 1.21e-04 against 3.68e-05 for q = 1.
- **The memeplex effect partly survives.** With q = 4 or q = 8, twelve memeplexes still
  beat three on Sphere and Ackley at an equal budget, by more than an order of
  magnitude in median. With q = 1, and on Rastrigin at any q, the difference is not
  significant after correction.
- **Rastrigin flattens out.** At 30,000 evaluations every setting ends with a median
  between 3.49 and 5.97, which on Rastrigin means a handful of coordinates stuck in
  neighbouring local minima.

The part that survives isn't explained by "more worst frogs improved per shuffle",
because at an equal budget every setting performs roughly the same number of
updates. What differs is how those updates are organized: twelve memeplexes of five
frogs each, reshuffled every 96 updates at q = 8, against three memeplexes of twenty,
reshuffled every 24 updates. TODO: separate memeplex size from shuffle frequency
(for example by varying P with m) before attributing the remaining effect to either.

## Against PSO and a GA

Both baselines get the same 30,000 evaluations, a population of 60, and the
seeds of the m = 3, q = 1 SFLA setting. Neither was tuned:

| Baseline | Settings |
|---|---|
| PSO | synchronous global best, inertia 0.729, c1 = c2 = 1.49445, zero initial velocity, speed capped at half the domain width, positions clipped to the domain |
| GA | generational, binary tournament, SBX crossover (η = 15, probability 0.9), Gaussian mutation per gene (probability 1/d, σ = 0.1 × domain width), elitism of 1 |

For each function we compare against the SFLA setting with the lowest median,
**chosen on the same seeds used for the test**, which favours SFLA slightly.
Nothing (SFLA, PSO or GA) was tuned for these functions.

| Function | SFLA (best m, q) | PSO | GA |
|---|---:|---:|---:|
| Sphere | 8.24e-07 (12, 8) | **1.93e-27** | 8.36e-05 |
| Ackley | 3.32e-03 (12, 8) | **4.73e-13** | 1.42e-01 |
| Rastrigin | 3.49 (12, 1) | 3.98 | **0.73** |

{{< plot src="/images/writing/sfla-equal-budget/equal_budget_convergence.png" alt="Best value against evaluations for the best SFLA setting, PSO and the GA on each function. PSO falls steadily to about 1e-27 on Sphere and 1e-12 on Ackley; SFLA and the GA flatten out far above. On Rastrigin the GA ends lowest." caption="Best value found so far against evaluations: median of 20 runs, band = interquartile range." dark=true >}}

Rank-sum tests, Holm-adjusted over the six comparisons: PSO beats SFLA on Sphere and
Ackley (p < 1e-6), SFLA beats the GA on both (p < 1e-5), and on Rastrigin SFLA ties
PSO (p = 0.79) and loses to the GA (p < 1e-5), whose runs reach within 0.1 of the
optimum in 8 of 20 cases. On no function does SFLA beat the better baseline.

## Where SFLA is used

SFLA was introduced for water distribution network design, the discrete problem of
choosing pipe sizes for a network at minimum cost while meeting pressure
constraints (Eusuff & Lansey, 2003). It was then formalized as a general memetic
metaheuristic for discrete optimization (Eusuff, Lansey & Pasha, 2006). The
continuous version used here follows the same leap rule on real-valued vectors.
TODO: add other application areas only with a reference that supports each one.

## What we take from it

The original conclusion bundled two claims. "Deeper local search helps" was a
budget effect: at an equal budget it does nothing, or makes things worse. "More
memeplexes help" survives on Sphere and Ackley when each memeplex gets four or
more local steps, for reasons we haven't isolated, and disappears on Rastrigin.
Either way, on these three benchmarks at 30,000 evaluations, a textbook PSO or a
textbook GA does at least as well as the best SFLA setting. The
limits are real: one dimension (10), one budget, three functions and no tuning of
any method, so this is evidence about SFLA's defaults on standard benchmarks, not a
verdict on the algorithm.

The code, raw results and figures are in the
[shuffled-frog-leaping folder](https://github.com/imello17/bio-inspired-computation/tree/main/shuffled-frog-leaping)
of the repository.

## References

- Eusuff, M. M., & Lansey, K. E. (2003). Optimization of water distribution network design using the shuffled frog leaping algorithm. *Journal of Water Resources Planning and Management*, 129(3), 210–225.
- Eusuff, M., Lansey, K., & Pasha, F. (2006). Shuffled frog-leaping algorithm: a memetic meta-heuristic for discrete optimization. *Engineering Optimization*, 38(2), 129–154.
- Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. *Proceedings of ICNN'95*, 4, 1942–1948.
- Eberhart, R. C., & Shi, Y. (2000). Comparing inertia weights and constriction factors in particle swarm optimization. *Proceedings of CEC 2000*, 84–88.
- Deb, K., & Agrawal, R. B. (1995). Simulated binary crossover for continuous search space. *Complex Systems*, 9(2), 115–148.
