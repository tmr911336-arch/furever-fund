# Furever Fund — AI that routes micro-donations to overlooked shelter pets

*Draft Writeup, “PetFinder.my - AI Fur Good” (TomMRR). Real starter-data
results, notebook v3.5, 2026-12-30, private Version 3:
https://www.kaggle.com/code/tommrr/notebook6d9dfef3d5. Live demo:
https://tmr911336-arch.github.io/furever-fund/ (GB in browser, logistic
fallback, payments simulated and labeled). ≤1,500 words.*

## The problem

Shelter fundraising has a popularity bias. Donors browsing profiles fund
the young, small and photogenic first, while senior, large, dark-coated
and special-needs pets — the ones who wait longest and cost shelters
most — are systematically overlooked. Shelters don't just need *more*
donations; they need donations routed to where each ringgit changes an
outcome, and profiles fixed before they go stale.

## What we built

Furever Fund is a working digital fundraising system with three
ML-driven parts. First, a model predicts each pet's probability of still
waiting after 90 days from age, size, coat, health, profile quality
(photo count, description length), fee and shelter capacity pressure.
Second, an allocation engine splits every donation across pets by greedy
marginal utility — weighting risk, urgency (days waiting, special
needs) and unfunded need, with diminishing returns per pet and hard
fairness caps: no pet takes more than 35% of a pool, no shelter more
than 55%, so neither a viral kitten nor a large shelter can capture
everything. Third, shelters get counterfactual profile recommendations:
we re-score a pet under concrete changes and show the predicted risk
delta (“add three bright photos: 60% → 53%”), turning the model into a
coaching tool, not just a ranking; the dashboard ranks these fixes by
predicted efficiency so a busy rescuer knows what to do first.

Donors see exactly which pets their money helps, can give one-off or
(simulated) recurring gifts, join a weekly spotlight chosen by *need*
(shares unlock sponsor matching; votes never override need), and
receive a shareable impact card. A trust/model-card section states the
training data, AUC, calibration, unweighted form fields, and that
payments are simulated. Inference is entirely in-browser; marginal
cost per user is near zero.

## Data science

We trained on the permitted PetFinder.my Adoption Prediction starter
data inside Kaggle — 14,993 labelled profiles, no live site scraped,
raw data never leaving Kaggle. The target is long-stay =
`AdoptionSpeed == 4` (still waiting after 90 days), prevalence 27.99%.
Starter columns are mapped onto the same 21-feature contract the web
app's form produces; four form fields unobserved in the starter data
(photo quality, sociability, good-with-kids, days in shelter) are held
constant and honestly carry no model weight. Frequency maps and
standardization are fit inside each fold of a stratified 5-fold
cross-validation. Out-of-fold AUC: prevalence baseline 0.500, a
shelter-style heuristic (older + fewer photos + health issues) 0.642,
L2 logistic regression 0.717, and HistGradientBoosting 0.799 (log-loss
0.472, Brier 0.156). Calibration tracks the diagonal with mild
over-prediction in the lower deciles: the lowest risk decile predicts
2.4% long-stay versus 1.5% observed, the middle decile 22.3% versus
20.5%, and the highest decile 69.6% versus 69.5%, so a quoted risk
means roughly what it says. Subgroup analysis (logistic out-of-fold)
checks the pets the product exists to help are not silently
under-scored: seniors (>96 months, n=85) have 45.9% prevalence against
a 48.0% mean prediction (AUC 0.701), dark-coated pets (n=11,861) 28.6%
prevalence at AUC 0.715, and pets with at most two photos (n=5,934,
prevalence 33.3%) are the hardest subgroup to rank at AUC 0.692 —
exactly the profiles the coaching tool targets first. Dogs rank at AUC
0.706 and cats at 0.729, so neither species is systematically
mis-scored.

Because gradient boosting won by a wide margin, the demo runs it live
in the browser: the notebook exports it as compact tree arrays for
pure-JS traversal (zero-cost inference), parity-verified against
scikit-learn at maximum probability difference 2.4×10⁻¹² over 2,000
rows (171 trees, 389 KB raw, ~94 KB gzipped), with logistic regression
as automatic fallback. (Lesson worth reporting: rounding split
thresholds to 8 decimals flipped `x <= t` for discrete log-features
whose values exactly equal the threshold, corrupting 99.9% of rows;
full-precision export fixed it.) A size/accuracy sweep offers a budget
variant — 15-leaf trees at 218 KB (~59 KB gzipped) still reach AUC
0.799 — for bandwidth-constrained deployments.

**Pawpularity photo checklist: a weak prior, honestly.** The second
starter set (9,912 photos, mean score 38.08, sd 20.60) has no reliable
key joining it to Adoption Prediction pets, so we do not fake-join it.
Notebook §7 fits a regressor on the 12 binary photo-metadata flags —
and the flags barely predict the score: five-fold CV RMSE is 20.595
for the mean baseline (R² −0.0004), 20.596 for ridge (−0.0005) and
20.640 for gradient boosting (−0.0047). That is expected: several
flags are near-constant (Subject Focus 99.1% on, Eyes 93.4%, Face
90.4%) and Pawpularity mostly reflects image content the flags don't
capture. Correlations are directionally sensible (Eyes 0.144, Face
0.139, Near 0.122), so we ship the parity-checked export (200 trees,
max difference 7.8×10⁻¹⁴; clear close-up 0.377 vs blurry collage
0.360) only as a *guidance estimate*: the add-pet 12-item checklist
gives qualitative retake tips and logs structured answers for the
validation protocol below. It is never a learned weight in the
long-stay model and never a second penalty on overlooked pets.

**Description-text features: an honest null.** Fixed a-priori keyword
groups (urgent, shy, friendly, medical, trained, negative) plus
text-shape stats, evaluated in-fold, moved logistic AUC from 0.6586
to 0.6585 (Δ −0.0001; Brier 0.1883 → 0.1885), so we ship no text
features. Description coaching stays qualitative until listing-time
data can validate it.

## Allocation: simulation and sensitivity

In an allocation simulation on the real starter data, a $10,000 pool
routed by the risk-weighted engine sent 35.7% of funds to
top-quartile-risk pets, versus 25.0% for an equal split and 23.1% for
a popularity-weighted split; under an assumed saturating response
curve the expected-lift index was 8.291 versus 7.664 (equal) and 7.553
(popularity). Sensitivity analysis (synthetic population calibrated to the real
deciles; relative comparisons only): fairness caps are guardrails, not
a platform lever — at 2,000 pets they never bind, and in small weekly
pools 35%/55% costs at most 1.8 points of top-quartile share versus
uncapped. Risk exponent 1.0 sits on the optimal plateau (1.0–1.5).
Sponsor matching (1.0x on top-quartile allocation) enlarges a $10,000
pool to ~$16.1k without distorting shares. Honest limitation: under a
strict threshold response (benefit only once ≥50% of need is funded),
risk weighting loses at platform scale by spreading too thin; weekly
scoped pools and matching cross thresholds. All of this is mechanism simulation, not evidence: the
response curve is an assumption, and our A/B plan (pet-level
randomization within shelter, days-to-adoption primary metric,
fairness share secondary, guardrails so no pet loses existing funding)
is how we would prove real lift with a partner shelter.

## Impact, viability and money flow

Who pays: individual micro-donors and sponsors funding matching pools.
In production, checkout runs through a Malaysian payment gateway
defaulting to FPX/DuitNow rails; funds settle to a segregated escrow
account, are earmarked per pet against itemized care goals, and pay
out only to the verified shelter's registered bank account, with
public allocation receipts. In this prototype every payment step is
simulated and labeled as such. Anti-abuse: verified shelter accounts,
goals tied to itemized costs, duplicate-profile detection, payout only
to registered accounts, and popularity signals that cannot override
need. Shelters adopt it because it is free to list, brings matched
funds they would not otherwise reach, and the profile coaching is a
premium feature worth paying for once donations flow. Donors return
because impact is specific — named pets, amounts, expected effect —
rather than a generic thank-you.

## Operating cost

Static hosting plus client-side inference makes infrastructure nearly
free: **≈$0.05 infrastructure cost per 1,000 active users** (bandwidth
only; inference $0). At the mid scenario — 3% donor conversion, $10
average gift — the platform raises **$300 per 1,000 active users** and
delivers **$282 net to shelters, a 94.1% margin**, after card fees
(2.9% + $0.30); even the pessimistic corner (1%, $5) delivers 91.0%.
Defaulting Malaysian donors to FPX/DuitNow (~1% assumed) pushes margin
toward ~99%, and bundling micro-donations into one transaction
allocated across many pets avoids fixed fees eating small gifts. The
real break-even is human operations (verification, payout review,
support), funded by sponsor grants or premium subscriptions, not
netted from donations (COST_MODEL.md).

## Limitations and next steps

The model is trained on historical starter data, not live listings, so
performance on today's shelter population still needs a pilot to
confirm. Unobserved form fields carry ~zero weight until listing-time
data exists; the Pawpularity checklist is a weak-prior
guidance estimate (CV R²≈0), not a validated photo scorer or adoption
predictor, and description text added no predictive signal. Next: pilot the A/B test with one
shelter, log checklist answers against real outcomes, and integrate a
real payment gateway with proper charity compliance. The code is
MIT-licensed and the demo runs from any static host.
