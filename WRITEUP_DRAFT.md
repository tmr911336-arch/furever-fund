# Furever Fund — AI that routes micro-donations to overlooked shelter pets

*Draft Kaggle Writeup for “PetFinder.my - AI Fur Good” (TomMRR, terms
accepted). Data-science metrics below are the real starter-data results from
the Kaggle notebook run of 2026-12-30 (private committed version:
https://www.kaggle.com/code/tommrr/notebook6d9dfef3d5), retrieved as
`metrics_real.json` together with the real logistic-regression
`model_params.js` now running in the demo. Before submitting, refresh them
from the final notebook run — do not invent numbers. Word count ≤1,500.*

## The problem

Shelter fundraising has a popularity bias. Donors browsing profiles fund the
young, small and photogenic first, while senior, large, dark-coated and
special-needs pets — the ones who wait longest and cost shelters most — are
systematically overlooked. Shelters don't just need *more* donations; they
need donations routed to where each ringgit changes an outcome, and profiles
fixed before they go stale.

## What we built

Furever Fund is a working digital fundraising system with three ML-driven
parts. First, a model predicts each pet's probability of still waiting after
90 days from age, size, coat, health, profile quality (photo count/quality,
description length), fee and shelter capacity pressure. Second, an allocation
engine splits every donation across pets by greedy marginal utility —
weighting risk, urgency (days waiting, special needs) and unfunded need, with
diminishing returns per pet and hard fairness caps: no pet takes more than
35% of a pool, no shelter more than 55%, so neither a viral kitten nor a large
shelter can capture everything. Third, shelters get counterfactual profile
recommendations: we re-score a pet under concrete changes and show the
predicted risk delta (“add three bright photos: 88% → 77%”), turning the model
into a coaching tool, not just a ranking.

Donors see exactly which pets their money helps, can join a weekly spotlight
chosen by *need* — community shares unlock sponsor matching, but votes can
never override need — and receive a shareable impact card. Inference runs
entirely in the browser; the site is static, so marginal cost per user is
near zero.

## Data science

We trained on the permitted PetFinder.my Adoption Prediction starter data
inside Kaggle — 14,993 labelled profiles, no live site scraped, raw data
never leaving Kaggle. The target is long-stay = `AdoptionSpeed == 4` (still
waiting after 90 days), prevalence 28.0%. Starter columns are mapped onto
the same 21-feature contract the web app's form produces (age, size, coat,
health, photo count, description length, fee, rescuer load, …); four form
fields unobserved in the starter data (photo quality, sociability,
good-with-kids, days in shelter) are held constant and honestly carry no
model weight, and the Pawpularity photo set is not fake-joined to different
pets. Frequency maps and standardization are fit inside each fold of a
stratified 5-fold cross-validation. Out-of-fold AUC: prevalence baseline
0.500, a shelter-style heuristic (older + fewer photos + health issues)
0.642, L2 logistic regression 0.717, and HistGradientBoosting 0.799
(log-loss 0.472, Brier 0.156). Calibration is close to the diagonal: the
gradient-boosting model's lowest risk decile predicts 2.4% long-stay versus
1.9% observed, and its highest decile predicts 76.5% versus 78.3% observed,
so a quoted risk means roughly what it says. Subgroup analysis checks the
pets the product exists to help are not silently under-scored: seniors
(>96 months) have a 53.0% long-stay prevalence against a 52.7% mean
prediction, and pets with at most two photos — prevalence 37.5%, the
hardest subgroup to rank at AUC 0.694 — are exactly the profiles the
coaching tool targets first.

The demo currently runs the real-data logistic-regression model in the
browser (calibrated, interpretable, zero-cost inference). Because gradient
boosting won by a wide margin, the notebook also exports it as compact tree
arrays for pure-JS browser traversal, parity-checked against scikit-learn
(max probability difference < 1e-6); it ships behind a feature flag once
that export is verified on Kaggle, rather than silently keeping the weaker
model.

In an allocation simulation on the real starter data, a $10,000 pool routed
by Furever Fund's risk-weighted engine sent 32.9% of funds to
top-quartile-risk pets, versus 25.0% for an equal split and 22.0% for a
popularity-weighted split; under an assumed saturating response curve the
expected-lift index was 7.923 versus 7.664 (equal) and 7.497 (popularity).
We present this strictly as a mechanism simulation, not evidence: the
response curve is an assumption, the fairness caps deliberately limit how
concentrated funding can become, and our A/B plan (pet-level randomization
within shelter, days-to-adoption primary metric, fairness share as a
secondary metric, guardrails so no pet loses existing funding) is how we
would prove real lift with a partner shelter.

## Impact, viability and money flow

Who pays: individual micro-donors and sponsors funding matching pools. In
production, checkout runs through a Malaysian payment gateway (FPX/e-wallet);
funds settle to the verified shelter's registered bank account, earmarked per
pet against itemized care goals, with public allocation receipts. In this
prototype every payment step is simulated and labeled as such. Anti-abuse:
verified shelter accounts, goals tied to itemized costs, duplicate-profile
detection, payout only to registered accounts, and popularity signals that
cannot override need.

Shelters adopt it because it is free to list, brings matched funds they would
not otherwise reach, and the profile coaching is a premium feature worth
paying for once donations flow. Donors return because impact is specific —
named pets, amounts, expected effect — rather than a generic thank-you.

## Operating cost

Static hosting plus client-side inference makes infrastructure nearly free:
at 10,000 monthly active users, 3% donor conversion and an $18 average gift,
gross funds are $5,400/month against about $0.54 of hosting/bandwidth —
**$0.054 infrastructure cost per 1,000 active users** versus $540 raised per
1,000. The only material variable cost is payment processing (2.9% + $0.30),
leaving roughly 95% margin to shelters. Full assumptions and sensitivity are
in COST_MODEL.md and the in-app calculator.

## Limitations and next steps

The model is trained on historical starter data, not live listings, so
performance on today's shelter population still needs a pilot to confirm.
A few form
fields (photo quality, sociability, days in shelter) are unobserved in the
starter data and carry ~zero model weight until listing-time data exists —
the Pawpularity photo set is a future photo-quality model, not fake-joined
to different pets. Next: pilot the A/B test with one shelter and integrate
a real payment gateway with proper charity compliance. The code is
MIT-licensed and the demo runs from any static host.
