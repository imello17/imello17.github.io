+++
title = "Keeping a genetic algorithm on five peaks at once: restricted tournament selection"
date = 2026-12-21
draft = false
tags = ["evolutionary-computation", "genetic-algorithms", "niching", "optimization"]
summary = "An elitist GA collapses onto one of five equal peaks in every run. Restricted tournament selection keeps all five, as long as its window is large enough."
+++

Give a genetic algorithm a function with five equally good peaks and it will
usually find one of them and forget the rest. That's fine if you only need one
answer. It isn't if you want the alternatives, for example several distinct
designs that score the same. Niching methods change selection or replacement so
that individuals mostly compete with their neighbours, which lets separate
subpopulations settle on separate peaks. I tested one of them, restricted
tournament selection (RTS), against an elitist baseline on a one-dimensional
function with five identical peaks. I also measured how the result depends on
RTS's one parameter, the window size `w`.

## The test function

I used P1 from Singh and Deb (2006):

$$P_1(x) = \sin^6(5\pi x), \quad x \in [0, 1],$$

which has five peaks of height 1 at x = 0.1, 0.3, 0.5, 0.7 and 0.9. Because the
peaks are identical, there is no fitness reason to prefer one over another, so
any collapse onto a single peak comes from the selection mechanism, not the landscape.
I count a peak as *found* if some individual in the final population lies within
±0.05 of it with fitness ≥ 0.95.

## Two replacement rules, everything else identical

Both variants share every operator except survivor selection:

| Setting | Value |
|---|---|
| Population | 50 real-valued individuals, initialized uniformly on [0, 1] |
| Generations | 200 |
| Parent selection | binary tournament |
| Crossover | arithmetic, random weight α ~ U(0, 1), probability 0.7 per pair |
| Mutation | Gaussian, σ = 0.02, applied to an individual with probability 0.8 |
| Bounds | children clipped to [0, 1] |
| Runs | 30 per variant (seeds 100·i for the baseline, 100·i + 1 for RTS, i = 0…29) |
| Window sweep | w ∈ {2, 5, 10, 20, 30, 40}, 30 runs each (seed 77·i + w) |

The **baseline** is elitist (μ+λ) truncation: parents and offspring are pooled
and the best 50 survive, regardless of where they are on the x-axis. With every
peak equally good, nothing protects a peak whose occupants are slightly less fit
at the moment, and once a peak's individuals are gone, they don't come back.

**RTS** (Harik, 1995) replaces that with a local contest. Each offspring draws a
random window of `w` population members, finds the one closest to it, and
replaces it only if the offspring is at least as fit:

```python
def rts_replace(pop, fitness, offspring, off_fitness, w, rng):
    new_pop, new_fit = pop.copy(), fitness.copy()
    for i in range(len(offspring)):
        idx = rng.choice(len(pop), min(w, len(pop)), replace=False)
        closest = idx[np.argmin(np.abs(new_pop[idx] - offspring[i]))]
        if off_fitness[i] >= new_fit[closest]:
            new_pop[closest] = offspring[i]
            new_fit[closest] = off_fitness[i]
    return new_pop, new_fit
```

An offspring near the peak at 0.3 almost always competes with another
individual near 0.3, so it can't push out the individuals sitting on 0.7. The
window only has to be large enough to contain a member of the offspring's own
niche.

## Result: one peak vs five

The difference is total. Across 30 runs, the elitist baseline ended on exactly
one peak every time, and RTS with w = 20 ended on all five every time.

{{< plot src="/images/writing/niching-restricted-tournament-selection/example_runs.png" alt="Final populations of three runs of each variant on the five-peak function. The elitist runs each sit on a single peak; the RTS runs have individuals on all five peaks." caption="Final populations of three example runs. Top: elitist (μ+λ) truncation, one peak each. Bottom: RTS with w = 20, all five peaks." dark=true >}}

Which peak the baseline settles on changes from run to run, as the three
examples show. With no fitness difference between peaks, whichever one gets
ahead early takes over the population.

## How large must the window be?

| w | mean peaks | std | min | max | runs ending with 0/1/2/3/4/5 peaks |
|---:|---:|---:|---:|---:|---|
| 2 | 2.10 | 0.65 | 1 | 3 | 0/5/17/8/0/0 |
| 5 | 3.00 | 0.82 | 2 | 5 | 0/0/8/16/4/2 |
| 10 | 4.73 | 0.44 | 4 | 5 | 0/0/0/0/8/22 |
| 20 | 5.00 | 0.00 | 5 | 5 | 0/0/0/0/0/30 |
| 30 | 5.00 | 0.00 | 5 | 5 | 0/0/0/0/0/30 |
| 40 | 5.00 | 0.00 | 5 | 5 | 0/0/0/0/0/30 |

{{< plot src="/images/writing/niching-restricted-tournament-selection/window_sweep.png" alt="Peaks found against RTS window size: a mean of about 2 at w = 2, 3 at w = 5, 4.7 at w = 10 and 5 from w = 20 on, all above the baseline's 1." caption="Peaks found per run against window size (dots are individual runs, the white line is the mean). The dashed line is the elitist baseline." dark=true >}}

Even a window of two helps: 25 of 30 runs keep two or three peaks instead of
one. It isn't enough, though. With five niches in a population of 50, two random
individuals often include no one from the offspring's niche, so offspring still
overwrite other niches, just more slowly than under global truncation. At w = 10,
8 of 30 runs lose one peak. From w = 20 on, every run keeps all five.

Larger windows cost more distance computations per offspring (w per offspring,
so 50·w per generation), which is negligible here. On this problem, a window of
20 out of 50 is safe and anything smaller is a gamble.

## What theory says, and what it doesn't

Osuna and Sudholt (2022) analyse RTS rigorously on TwoMax, a bitstring function
with two optima. They prove that a window that grows with the population size and
the logarithm of the problem size is enough for RTS to find both optima efficiently,
and that too small a window makes it fail with high probability. That matches
the shape of the sweep above: there is a threshold below which local competition
breaks down. But their bound is derived for bitstrings, two optima and Hamming
distance. I don't apply it numerically to a real-valued function with five
peaks, so the threshold of 10–20 here is an empirical number for this problem,
not a prediction of the theorem.

## Limits

This is a one-dimensional problem with equal, evenly spaced peaks, which is
the friendliest possible case for distance-based niching. Unequal peak heights,
peaks of different widths, or higher dimensions (where nearest-neighbour
distances become less informative) would all make the window choice harder. Singh
and Deb (2006) report that RTS degrades as dimensionality grows. The
peak-found criterion (±0.05, fitness ≥ 0.95) is also my choice, and a different
threshold could shift the counts for the small windows.

The code, raw per-run results and figures are in the
[niching-rts folder](https://github.com/imello17/bio-inspired-computation/tree/main/niching-rts)
of the repository.

## References

- Harik, G. R. (1995). Finding multimodal solutions using restricted tournament selection. *Proceedings of the 6th International Conference on Genetic Algorithms*, 24–31.
- Singh, G., & Deb, K. (2006). Comparison of multi-modal optimization algorithms based on evolutionary algorithms. *Proceedings of GECCO '06*, 1305–1312.
- Osuna, E. C., & Sudholt, D. (2022). Runtime analysis of restricted tournament selection for bimodal optimisation. arXiv:2201.06485.
