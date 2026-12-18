+++
title = 'Brain Network Analysis'
date = '2026-12-07'
draft = false
topic = 'Machine Learning'
tags = ['machine-learning', 'neuroimaging', 'graph-features', 'scikit-learn', 'statistics']
summary = 'Replicated a brain-connectivity sex-classification study with nested CV and permutation tests: 57.7% balanced accuracy.'
role = 'Modeling, evaluation & permutation testing'
team = 5
github = 'https://github.com/namrata-335/CSE575_Brain_Network_Analysis'
website = ''
link = ''
+++

## Overview

Can you tell someone's sex from the wiring of their brain? We set out to replicate a published result
(Duarte-Carvajalino et al., *NeuroImage*, 2012) using structural connectivity data from 114 subjects, one 70×70
connectivity matrix per subject.

With 114 subjects and thousands of candidate features, it is very easy to fool yourself. So the project was as much
about **methodology** as about the model: every accuracy number had to come from data the model never touched
during tuning, and had to be tested against what chance alone would produce.

From each matrix we extracted 4,970 graph features: clustering coefficient and PageRank per brain region, plus
communicability and edge betweenness for every pair of regions.

## What I did

I built the modeling and evaluation half of the pipeline:

- **Feature table.** I added the edge-betweenness features, merged them with the rest, and attached the labels.
  The pipeline checks the regenerated features against the original spreadsheet.
- **Nested cross-validation.** The outer loop is 5-fold, repeated 5 times (25 test folds). Inside each training
  fold, a 3-fold grid search tunes the hyperparameters, including how many features to keep. Feature selection
  happens *inside* the folds, so the held-out data never influences which features are chosen. Every model is
  scored with balanced accuracy.
- **Models and ablations.** An SVM with univariate feature selection (the primary model), L1-regularized logistic
  regression, an SVM on all features, and a majority-class baseline. Each was run on four feature sets (all,
  without edge betweenness, edge betweenness only, node-level only).
- **Permutation testing.** The full nested-CV procedure is rerun on shuffled labels to build a null distribution.
  I fixed an early version whose shuffles didn't follow the same CV protocol as the real run, and made the runs
  reproducible.
- **One-command reproduction** (`run_all.py`), with a quick mode for a ~3-minute check.

## Results

The primary model reached **57.7% balanced accuracy** (chance is 50%). In a 10,000-shuffle permutation test, only about
3.6% of shuffled-label runs matched or beat it (**p = 0.036**):

{{< plot src="/images/projects/brain-network-analysis/permutation-histogram.png"
    alt="Histogram of balanced accuracy over 10,000 label shuffles, with the observed 0.577 just past the 95th percentile at 0.570"
    caption="Balanced accuracy of the full pipeline on 10,000 shuffled-label runs. The observed 0.577 (red) sits just past the null's 95th percentile (dashed)." >}}

That is a **modest signal, and I'd describe it that way.** Fold-to-fold variation was large (SD 9.5 points across
the 25 folds). The team's statistical analysis computed a confidence interval corrected for the overlap between
cross-validation training sets: **[0.47, 0.68]**, which **includes chance** (p = 0.075). The permutation test and the corrected interval answer
slightly different questions. Together they say there is probably some sex-related structure in these features,
but not enough, at this sample size, for a confident claim.

Some other model/feature combinations scored higher; for example, an SVM on edge-betweenness features alone
reached 63.4%. I kept the primary configuration as the headline rather than reporting the best of the
combinations after the fact.
