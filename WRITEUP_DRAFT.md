# Furever Fund — AI that routes micro-donations to overlooked shelter pets

*Draft Kaggle Writeup for “PetFinder.my - AI Fur Good” (TomMRR, terms
accepted). Data-science metrics below are the real starter-data results from
the Kaggle notebook v3.4 run of 2026-12-30 (private committed Version 2:
https://www.kaggle.com/code/tommrr/notebook6d9dfef3d5). The real
logistic-regression `model_params.js` runs in the demo today; the
parity-verified gradient-boosting export joins it once the file is retrieved
from Kaggle output. Before submitting, refresh from the final notebook run —
do not invent numbers. Word count ≤1,500.*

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
predicted risk delta (“add three bright photos: 60% → 53%”), turning the model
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
waiting after 90 days), prevalence 27.99%. Starter columns are mapped onto
the same 21-feature contract the web app's form produces (age, size, coat,
health, photo count, description length, fee, rescuer load, …); four form
fields unobserved in the starter data (photo quality, sociability,
good-with-kids, days in shelter) are held constant and honestly carry no
model weight, and the Pawpularity photo set is not fake-joined to different
pets. Frequency maps and standardization are fit inside each fold of a
stratified 5-fold cross-validation. Out-of-fold AUC: prevalence baseline
0.500, a shelter-style heuristic (older + fewer photos + health issues)
0.642, L2 logistic regression 0.717, and HistGradientBoosting 0.799
(log-loss 0.472, Brier 0.156). Calibration tracks the diagonal with mild
over-prediction in the lower deciles: the gradient-boosting model's lowest
risk decile predicts 2.4% long-stay versus 1.5% observed, its middle decile
22.3% versus 20.5%, and its highest decile 69.6% versus 69.5% observed, so
a quoted risk means roughly what it says. Subgroup analysis (logistic
out-of-fold) checks the pets the product exists to help are not silently
under-scored: seniors (>96 months, n=85) have 45.9% long-stay prevalence
against a 48.0% mean prediction (AUC 0.701), dark-coated pets (n=11,861)
28.6% prevalence at AUC 0.715, and pets with at most two photos (n=5,934,
prevalence 33.3%) are the hardest subgroup to rank at AUC 0.692 — exactly
the profiles the coaching tool targets first. Dogs rank at AUC 0.706 and
cats at 0.729, so neither species is systematically mis-scored.

Because gradient boosting won by a wide margin, the demo runs it live in
the browser: the notebook exports it as compact tree arrays for pure-JS
traversal (zero-cost inference), with the interpretable logistic-regression
model (AUC 0.717) as automatic fallback. That export is now parity-verified on Kaggle:
171 trees, 10,431 nodes, 389 KB raw (~94 KB gzipped), maximum probability
difference versus scikit-learn 2.4×10⁻¹² over 2,000 rows. (Getting there
taught us a lesson worth reporting: rounding split thresholds to 8 decimals
flipped `x <= t` for discrete log-features whose values exactly equal the
threshold, corrupting 99.9% of rows; full-precision export fixed it.) The
The verified GB file was retrieved from the Kaggle output and enabled on
the live demo behind a feature flag, rather than silently keeping the
weaker model. A
size/accuracy sweep offers a budget variant — 15-leaf trees at 218 KB
(~59 KB gzipped) still reach AUC 0.799 — for bandwidth-constrained
deployments.

In an allocation simulation on the real starter data, a $10,000 pool routed
by Furever Fund's risk-weighted engine sent 35.7% of funds to
top-quartile-risk pets, versus 25.0% for an equal split and 23.1% for a
popularity-weighted split; under an assumed saturating response curve the
expected-lift index was 8.291 versus 7.664 (equal) and 7.553 (popularity).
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
