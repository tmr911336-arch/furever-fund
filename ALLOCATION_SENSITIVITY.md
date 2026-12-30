# Allocation sensitivity analysis — Furever Fund

Reproduce: `python3 allocation_sensitivity.py` (pure numpy, deterministic,
~3 s). This document records its output and the design conclusions.

## What this is — and is not

This is a **mechanism simulation**, not evidence of real fundraising lift.
A synthetic population (2,000 pets, 120 shelters, 20 seeds averaged) has
its risk distribution calibrated to the real GBM calibration deciles in
`metrics_real.json` (14,993 real starter profiles, long-stay prevalence
0.2799, GBM OOF AUC 0.7991; synthetic mean risk 0.293). Unfunded need,
urgency (days waiting, correlated with risk) and popularity
(anti-correlated with risk) are assumed distributions. The "lift index"
uses three *assumed* response curves to test which conclusions are robust
to the assumption and which are not.

The real-data anchor remains the notebook simulation: a $10,000 pool sent
**35.73%** to top-quartile-risk pets under Furever risk weighting vs
**25.0%** (equal) and **23.09%** (popularity), assumed-curve lift index
8.291 vs 7.664 / 7.553. The synthetic share below (60.7%) is higher
because the synthetic weights also multiply urgency and need and the
synthetic risk spread is wider; treat synthetic numbers as *relative*
comparisons between settings, not as predictions.

Allocation rule simulated: weights = risk^exponent × (0.5 + urgency) ×
√(need/mean need), allocated proportionally with iterative
cap-and-redistribute under per-pet cap, per-shelter cap, and a hard cap at
each pet's unfunded need.

## Baselines (pool $10,000, caps 35%/55%, exponent 1)

| Mode | Share to top-risk quartile | Gini | Lift concave | Lift convex | Lift threshold |
|---|---|---|---|---|---|
| Equal | 25.0% | 0.000 | 139.68 | 4.07 | 0.35 |
| Popularity | 14.7% | 0.258 | 119.65 | 3.89 | 1.02 |
| Furever (base) | 60.7% | 0.546 | 153.49 | 4.90 | 0.00 |

Risk weighting beats equal and popularity under concave (+9.9% / +28.3%)
and convex (+20.4% / +26.0%) response. Under a strict threshold response
(a pet only benefits once ≥50% of its need is funded) it loses at
platform scale, because $10,000 over 2,000 pets spreads too thin for any
pet to cross the threshold — see the weekly-pool regime below, where the
same rule crosses thresholds routinely. This is the honest limit of
risk-weighting: it optimises *where* money goes, not *how concentrated*
each grant is; grant concentration is controlled by pool scoping
(weekly spotlight pools) and the exponent.

## Fairness caps

At platform scale (2,000 pets, $10,000 pool) the caps **never bind**:
maximum pet share is 0.4% of pool and maximum shelter share 6.2% for
every cap combination (pet 20/35/50% × shelter 40/55/70% all give
identical results: 60.7% to top quartile, Gini 0.546). The caps are not
a platform-scale allocation lever; they are a **small-pool and
viral-pet guardrail**.

Weekly spotlight pool (24 pets, 6 shelters, pool $500) — where caps bind:

| Pet cap | Shelter cap | Share top-Q | Gini | Max pet | Max shelter | Top-Q floor (p10) | Lift concave | Lift threshold |
|---|---|---|---|---|---|---|---|---|
| 20% | 40% | 57.7% | 0.533 | 17.2% | 38.4% | $29.36 | 3.50 | 1.19 |
| 20% | 55% | 59.8% | 0.529 | 16.7% | 46.1% | $31.36 | 3.56 | 1.40 |
| 20% | 70% | 60.8% | 0.528 | 16.7% | 49.0% | $31.90 | 3.57 | 1.39 |
| 35% | 40% | 58.1% | 0.539 | 18.1% | 38.6% | $28.88 | 3.49 | 1.21 |
| 35% | 55% | 60.3% | 0.536 | 18.0% | 46.5% | $30.67 | 3.54 | 1.38 |
| 35% | 70% | 61.3% | 0.535 | 18.0% | 49.8% | $31.35 | 3.56 | 1.37 |
| 50% | 55% | 60.3% | 0.536 | 18.0% | 46.5% | $30.67 | 3.54 | 1.38 |
| none | none | 62.1% | 0.536 | 17.7% | 51.0% | $31.82 | 3.57 | 1.36 |

Findings:

- The **shelter cap is the binding constraint** in small pools: tightening
  70% → 40% cuts top-quartile share by ~3 pts and the funding floor by
  ~8%, because high-risk pets cluster in large shelters. 55% keeps most
  of the benefit (60.3% vs 62.1% uncapped) while guaranteeing no shelter
  takes a majority of a weekly pool.
- The **pet cap rarely binds** under risk weighting (max pet ≈18% even
  uncapped, because need caps bite first). Its real job is insurance
  against a single viral profile in a *popularity-driven* inflow, and
  against model error on one pet. 35% vs 20% changes almost nothing in
  normal operation; 35% is kept so a genuinely urgent case (major
  surgery) can still be funded from one pool.
- Cost of fairness is small: 35%/55% vs uncapped loses 1.8 pts of
  top-quartile share and 0.8% concave lift in the weekly regime, and
  nothing at platform scale.

## Risk exponent (caps 35%/55%, pool $10,000)

| Exponent | Share top-Q | Gini | Top-Q floor (p10) | Pets funded | Lift concave | Lift convex | Lift threshold |
|---|---|---|---|---|---|---|---|
| 0.5 | 49.5% | 0.428 | $5.35 | 100.0% | 150.00 | 3.61 | 0.00 |
| 1.0 | 60.7% | 0.546 | $6.06 | 98.3% | 153.49 | 4.90 | 0.00 |
| 1.5 | 69.6% | 0.628 | $6.34 | 96.5% | 153.60 | 6.21 | 0.00 |
| 2.0 | 76.5% | 0.687 | $6.33 | 93.9% | 151.93 | 7.54 | 0.33 |

Exponent 1.0–1.5 is the sweet spot: concave lift peaks at 1.5 (153.60,
statistically tied with 1.0), while 2.0 starts costing concave lift,
funding breadth (93.9% of pets) and fairness (Gini 0.687) for gains that
only materialise under convex/threshold assumptions. **Recommendation:
exponent 1.0 default** (matches the shipped engine), with 1.5 as a
documented option if field data later shows convex response. Note the
funding floor for top-quartile pets is *highest* around exponent 1.5 —
concentration on the riskiest also lifts the worst-funded among them,
until ~2.0 where within-quartile inequality takes over.

## Sponsor matching (caps 35%/55%, exponent 1, donor pool $10,000)

Matching = sponsor adds a multiple of the amount allocated to
top-quartile-risk pets, redistributed by the same weights, caps applied
to the enlarged total.

| Match on top-Q allocation | Effective pool | Share top-Q | Top-Q floor (p10) | Lift concave | Lift threshold |
|---|---|---|---|---|---|
| 0.0x | $10,000 | 60.7% | $6.06 | 153.49 | 0.00 |
| 0.5x | $13,034 | 60.7% | $7.90 | 175.24 | 0.07 |
| 1.0x | $16,069 | 60.7% | $9.74 | 194.57 | 0.90 |
| 2.0x | $22,137 | 60.7% | $13.42 | 228.37 | 6.87 |

Matching tied to top-quartile allocation scales the pool without
distorting shares (by construction) and is the only lever that fixes the
threshold-regime weakness at platform scale: at 2.0x, grants become
large enough to cross 50%-of-need thresholds (lift 6.87 vs 0.00). It
also aligns sponsor incentives with need rather than cuteness — a sponsor
cannot buy placement for a photogenic pet, only amplify the risk-weighted
result. **Recommendation: 1.0x match as the headline sponsor product**
(effective pool +61% on a $10k donor pool), unlocked by community shares
as in the demo, never by popularity votes overriding need.

## Pool size (caps 35%/55%, exponent 1)

| Pool | Share top-Q | Gini | Top-Q floor (p10) | Pets funded | Unallocated (need-capped) |
|---|---|---|---|---|---|
| $100 | 60.7% | 0.546 | $0.06 | 75.9% | 0.00% |
| $1,000 | 60.7% | 0.546 | $0.61 | 95.9% | 0.00% |
| $10,000 | 60.7% | 0.546 | $6.06 | 98.3% | 0.00% |
| $100,000 | 57.6% | 0.539 | $46.27 | 100.0% | 0.00% |

Shares are scale-invariant until need caps bind at very large pools
($100k: top-quartile share eases to 57.6% because the riskiest pets'
itemised needs are fully funded and money flows down the risk ranking —
the desired saturation behaviour). Small pools mainly lose *breadth*
(75.9% of pets funded at $100), which argues for bundling micro-donations
into weekly pools rather than allocating per-transaction.

## Recommendation summary

| Parameter | Shipped | Sensitivity verdict |
|---|---|---|
| Pet cap | 35% | Keep. Rarely binds; insurance vs viral capture/model error; ~zero cost. |
| Shelter cap | 55% | Keep. The binding fairness lever in small pools; 40% costs ~3 pts top-Q share, 70% allows majority capture. |
| Risk exponent | 1.0 | Keep (1.5 documented option). Concave-optimal plateau 1.0–1.5; 2.0 trades fairness/breadth for assumption-dependent gains. |
| Sponsor matching | share-unlocked | Formalise as 1.0x on top-quartile allocation; only lever that fixes threshold-regime thin-spreading. |
| Pool scoping | weekly spotlight | Keep and emphasise: small scoped pools cross funding thresholds that platform-wide spreading cannot. |

Fairness rationale: the mechanism deliberately sacrifices a small,
measured amount of top-quartile share (≤1.8 pts in the regime where caps
bind, zero at platform scale) to guarantee that no single pet, shelter,
or sponsor can capture a pool, and that every listed pet retains a
funding floor. Popularity is excluded from weights entirely — in this
simulation popularity allocation sends only 14.7% to the top-risk
quartile, worse than equal split — and is used only to unlock matching.
