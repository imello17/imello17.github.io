+++
title = "Evolution strategy vs differential evolution on 20-D Rosenbrock, at an equal budget"
date = 2026-12-21
draft = true
tags = ["evolutionary-computation", "evolution-strategies", "differential-evolution", "optimization", "benchmarking"]
summary = "At the same 70,000 evaluations, differential evolution ends lower, but a self-adaptive ES is ahead for the first 22,000 evaluations and stalls in 5 of 30 runs. Which one is better depends on when you stop."
+++

I first compared a self-adaptive evolution strategy (ES) with differential
evolution (DE) on the 20-dimensional Rosenbrock function by running both for 500
generations. DE won by a wide margin: over five runs, its mean final value was
1.42 against the ES's 28.9. But 500 generations is not the same amount of work for
the two methods. The ES evaluates 140 offspring per generation, 70,000 in
total; DE, with 400 population vectors, evaluates 200,400. DE had 2.9 times
the budget. So I reran the comparison at an equal number of objective
evaluations, with 30 seeds instead of five. DE still wins at the end, but the
gap shrinks a lot, and the ES is ahead for roughly the first third of the run.

## The problem

$$f(\mathbf{x}) = \sum_{i=1}^{19} \left[100\,(x_{i+1} - x_i^2)^2 + (1 - x_i)^2\right], \quad \mathbf{x} \in [-2, 2]^{20},$$

with minimum f(1, …, 1) = 0. The minimum lies at the end of a long, curved, narrow
valley. Reaching the valley floor is easy. Moving along it requires changing
neighbouring coordinates together, because each term couples x_i and x_{i+1}.
An optimizer whose steps are aligned with the coordinate axes has to take many
small steps to follow a valley that runs diagonally to them.

{{< plot src="/images/writing/es-vs-differential-evolution/rosenbrock_landscape.png" alt="Contour plot of the two-dimensional Rosenbrock function on [-2, 2] squared, showing a dark, curved, parabola-shaped valley with the minimum at (1, 1)." caption="The 2-D Rosenbrock function (log scale, lighter is higher). The 20-D version chains 19 such valleys together." dark=true >}}

## The two methods

**ES.** A (μ, λ)-ES written from scratch, with μ = 20 parents and λ = 140
offspring per generation. Each individual carries its own step size per
coordinate. An offspring copies a random parent, perturbs the parent's step sizes
log-normally (one shared factor plus one per coordinate), then mutates its
position with the new step sizes:

```python
tau, tau_prime = 1 / np.sqrt(2 * n), 1 / np.sqrt(2 * np.sqrt(n))   # n = 20
sigma = parent_sigma * np.exp(tau * rng.standard_normal()
                              + tau_prime * rng.standard_normal(n))
sigma = np.clip(sigma, 1e-6, 1.5)
child = np.clip(parent_x + sigma * rng.standard_normal(n), -2, 2)
```

Selection is comma selection: the best 20 of the 140 offspring become the next
parents and the old parents are discarded, even if they were better. There is no
recombination. Initial positions are uniform on [−2, 2] and initial step sizes
uniform on [0.1, 0.5].

**DE.** SciPy's `differential_evolution` with its defaults (`best1bin`,
mutation factor dithered in [0.5, 1), crossover rate 0.7), 400 vectors (popsize
20 per dimension), `tol=0` so it never stops early, and `polish=False` so no
gradient-based refinement runs at the end. A DE trial vector is built from the
best vector plus a scaled difference of two others, so its step direction comes
from the population's spread rather than the coordinate axes. It replaces its target
vector only if it is at least as good (greedy one-to-one replacement).

| Setting | ES | DE |
|---|---|---|
| Population | μ = 20, λ = 140 | 400 |
| Budget | 70,000 evaluations (500 generations) | 70,000 evaluations (400 initial + 174 iterations) |
| Variation | self-adaptive per-coordinate Gaussian mutation | best1bin, F ∈ [0.5, 1), CR = 0.7 |
| Survivor selection | comma (best 20 of 140 offspring) | greedy one-to-one |
| Seeds | 13·i, i = 0…29 | same |

Seeds 0, 13, 26, 39 and 52 are the five runs of the original comparison, and they
reproduce its numbers exactly.

## Result at the end of the budget

| Method | Evaluations | Median | IQR | Mean |
|---|---:|---:|---:|---:|
| ES | 70,000 | 15.94 | 4.23 | 24.20 |
| DE | 70,000 | 12.47 | 1.02 | 12.80 |
| DE (original 500 iterations) | 200,400 | 0.99 | 0.66 | 1.41 |

At 70,000 evaluations, DE's final values are lower (Wilcoxon rank-sum, 30 vs 30
runs, p = 1.9 × 10⁻⁶), but the medians differ by about 1.3×, not 20×. Most of the
original gap came from DE's extra 130,400 evaluations: in that time it goes from a
median of 12.5 to 1.0. Neither method reaches the minimum within 70,000
evaluations.

{{< plot src="/images/writing/es-vs-differential-evolution/final_values.png" alt="Final values of every run on a log scale: the ES clusters around 15 with five runs near 60 to 80 and one near 1; DE at 70,000 evaluations clusters tightly around 12; DE at 200,400 evaluations clusters around 1." caption="Final best value of every run. Bars are medians." dark=true >}}

## Who is ahead depends on when you stop

The final number hides the shape of the runs. The median ES run is ahead for
the first 22,000 evaluations: at 10,000 evaluations its median best is 62.4 against
DE's 135.0, and at 20,000 it is 27.9 against 32.9. Between 22,000 and 31,000 the two
medians stay close and swap order more than once. From 31,000
evaluations on, DE stays ahead, and the gap widens to 15.9 against 12.5 at 70,000.

{{< plot src="/images/writing/es-vs-differential-evolution/convergence.png" alt="Median best value against evaluations for both methods on a log scale. The ES drops faster early; DE starts higher, draws level with the ES between 22,000 and 31,000 evaluations, and ends lower." caption="Best value found so far against evaluations: median over 30 runs, band = interquartile range." dark=true >}}

That makes this an anytime-performance tradeoff rather than a clear ranking.
If evaluations are expensive and you can afford only a few tens of thousands,
the ES gets you lower values sooner. Its 20 parents and 140 offspring per
generation concentrate the search from the start, while DE spends its early
evaluations on 400 vectors spread over the whole box. Later, DE's difference
vectors point along the directions the population is spread in. Once the
population lies along the valley, those directions follow it, which is the likely
reason DE keeps making progress after the ES slows down.

## The ES is less reliable

The ES's spread is the other cost. 5 of the 30 runs stall between 61.9 and 78.1,
while the other runs end between 7.8 and 19.2, and one reaches 0.99. DE's 30
runs all end between 11.0 and 17.7. That is why the ES's mean (24.2) is far
above its median (15.9). Two features of the ES make this possible. Comma
selection discards the parents every generation, so a run can lose its best point
and settle in a worse region. And per-coordinate step sizes cannot represent a step
along a diagonal valley, only an axis-aligned ellipse. An ES that adapts a full
covariance matrix (CMA-ES) addresses exactly that, and it would be the natural next
comparison. TODO: run CMA-ES at the same 70,000-evaluation budget before
claiming it fixes the stalls.

## Limits

One function, one dimension, one budget, and neither method tuned: the ES uses
textbook learning rates and the DE uses SciPy's defaults with a population of
400, which is large for this budget. Where the curves cross presumably depends on
both population sizes, so what generalizes, if anything, is the shape (ES faster
early, DE better late, ES less reliable), not the particular crossover point of 22,000 to 31,000 evaluations.

The code, per-run results and figures are in the
[es-vs-differential-evolution folder](https://github.com/imello17/bio-inspired-computation/tree/main/es-vs-differential-evolution)
of the repository.

## References

- Beyer, H.-G., & Schwefel, H.-P. (2002). Evolution strategies: a comprehensive introduction. *Natural Computing*, 1(1), 3–52.
- Storn, R., & Price, K. (1997). Differential evolution: a simple and efficient heuristic for global optimization over continuous spaces. *Journal of Global Optimization*, 11(4), 341–359.
- Rosenbrock, H. H. (1960). An automatic method for finding the greatest or least value of a function. *The Computer Journal*, 3(3), 175–184.
