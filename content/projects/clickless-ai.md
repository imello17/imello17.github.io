+++
title = 'ClickLess AI'
date = '2026-12-07'
draft = false
topic = 'Conversational AI'
tags = ['llm', 'evaluation', 'knowledge-graph', 'nlp', 'python']
summary = 'LLM-based EV charging planner; I built the evaluation, where the LLM setup raised exact request match from 0.38 to 0.72.'
role = 'Evaluation lead (benchmark, independent planning oracle, metrics & statistics)'
team = 5
github = 'https://github.com/aaryapendharkar/G9---P4-ClickLess-AI----Conversational-Agent'
website = ''
link = ''
+++

## Overview

ClickLess turns one plain-English request, like *"From Downtown LA to Santa Monica in my Model 3, I have 25% battery,
want to arrive with at least 20%, and I'd like a coffee shop while I charge"*, into a verified charging itinerary.
The plan has to be connector-compatible and battery-feasible under a documented energy model. The system explains
it with sources and trade-offs, and only opens Google Maps after the driver approves.

We compared three configurations that share the same deterministic planner and verifier:

- **A:** a classical baseline: rule-based extraction, TF-IDF matching, template explanations.
- **B:** a local LLM (Qwen3 8B) for extraction, plus Sentence-BERT matching.
- **C:** B plus knowledge-graph evidence, clarification questions and source-grounded explanations.

## What I did

I owned the evaluation: the part that decides whether any of this actually works.

- **Benchmark.** 150 annotated requests covering urban, rural, sparse-charging, multi-stop, incomplete and
  accessibility cases. I froze them into a 50 dev / 100 test split with hashed split files, and with rules such
  as "the same origin–destination pair never straddles the split". The report tooling refuses to touch the test
  split unless the final run is explicitly requested, so all tuning stayed on dev.
- **Independent planning oracle.** It's a separate implementation that never imports the planner's code. A
  label-setting search with dominance pruning decides whether *any* itinerary satisfies the hard constraints, and
  it checks every itinerary the system returns. Disagreements with the planner's own verifier are reported as
  findings.
- **Metrics and statistics.** Request understanding (field F1, exact match, clarification), plan feasibility,
  hard-constraint violations, grounding and provenance, handoff correctness, latency, and nDCG@3 for ranking. I
  reported every result with 95% bootstrap confidence intervals and paired McNemar / Wilcoxon tests between
  configurations. I also measured inter-annotator agreement (Cohen's κ) on 40 blind double-annotated items.
- **Reproducible final run.** A single script runs all configurations with preflight checks. Every run records
  the git commit, model digest, prompt version and data snapshot.

## Results

On the 100 held-out test requests (B and C produced identical understanding and planning outcomes):

| Metric | A (rules) | B / C (LLM) |
|---|---:|---:|
| Exact request match | 0.380 | **0.720** |
| Field-level F1 | 0.863 | **0.934** |
| Valid plan, when one exists | 0.386 | **0.571** |
| Hard-constraint violation rate | 0.310 | **0.000** |
| nDCG@3 (17-item relevance subset) | 0.699 | **0.956** |
| Mean latency per request (one laptop) | ~0.9 s | ~11 s |

The improvements in exact match, feasibility and violations were statistically significant. Three findings
mattered more than the headline numbers:

- **All of A's violations were parser errors, not planning errors.** The verifier and oracle agreed on every
  itinerary. The rules simply dropped constraints phrased in ways they hadn't seen, like *"I want 25% left when I
  get there"* or *"no detours at all"*.
- **The knowledge graph changed what the explanations could cite, not which plan was chosen.** Config C cited KG
  evidence for all of its displayed facts, but recommended the same stops as the no-KG ablation on every item.
- **B's clarification advantage on dev disappeared on test.** I traced all 36 of its false clarification requests
  to place names the offline gazetteer couldn't resolve, such as "kingman az" or "jfk".

Annotators agreed strongly on when a request needed clarification (κ = 0.80).

## What I'd do next

- Normalize place names before geocoding (state suffixes without commas, airport and district aliases), since
  that was the single cause of the LLM configurations' clarification false positives.
- Grow the ranking relevance subset: it reached 21 of a planned 30 items, and the nDCG confidence intervals are
  wide.
