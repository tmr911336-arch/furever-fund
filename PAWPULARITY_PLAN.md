# Pawpularity photo checklist — weak-prior guidance (Notebook §7)

Status: **run on Kaggle with real data** (notebook v3.5 §7, Private
Version 3, 2026-12-30) and integrated into the site's add-pet flow
locally (checklist + qualitative retake tips); not yet
deployed/submitted. Headline finding: the 12 binary flags do **not**
predict the Pawpularity score — the checklist ships as a weak-prior
guidance estimate and structured data-collection tool, not a
predictive model.

## Real results (Kaggle v3.5, Private Version 3)

- Pawpularity starter data: n=9,912, score mean 38.08, sd 20.60.
- Flag prevalence: Subject Focus 0.991, Eyes 0.934, Face 0.904,
  Near 0.795, Human 0.159, Occlusion 0.104, Info 0.078, Accessory
  0.070, Group 0.058, Collage 0.055, Blur 0.040, Action 0.024.
  Several flags are near-constant, so they carry little information.
- Correlation with score: Eyes 0.144, Face 0.139, Near 0.122, Human
  0.104, Occlusion 0.090, Group 0.085, Blur 0.070, Accessory 0.068,
  Info 0.061, Collage 0.050, Subject Focus 0.028, Action 0.010 —
  directionally sensible for eyes/face/near, but weak.
- 5-fold CV: mean baseline RMSE 20.595 (R² −0.0004); ridge 20.596
  (−0.0005); gradient boosting 20.640 (−0.0047). **No model beats
  predicting the mean.** Pawpularity mostly reflects image content
  that 12 binary flags don't capture; this is a weak prior by design,
  not a predictive photo-quality model, and we claim no R².
- Browser export parity max abs diff 7.816e-14, 200 trees (parity
  verifies the export mechanics, not predictive value).
- Sanity: clear close-up → photo_quality 0.377; blurry collage →
  0.360. The spread is tiny, as the CV says it should be.
- Description-text features (§7.4): honest null — logistic AUC
  0.6586 (Brier 0.1883) without text, 0.6585 (0.1885) with text,
  Δ −0.0001; no text features shipped.
- Value of the checklist: structured retake guidance for shelter
  staff plus logged answers that make the validation protocol below
  possible. That — not prediction — is what §7 contributes today.

## Why

The web app's `photo_quality` feature is a constant 0.5 today: the Adoption
Prediction starter data (14,993 profiles) has a photo *count* (`PhotoAmt`)
but no photo-quality labels, so the long-stay GB model (OOF AUC 0.7991)
cannot learn from it. The competition's second starter dataset,
**Pawpularity** (9,912 photos, 12 binary photo-metadata flags, 0–100
popularity score), is the intended source for a photo-quality signal.
Using both starter datasets — honestly, without fabricating a join — is
directly relevant to the Data Science & Modeling judging criterion (30%).

## The no-join rule

Pawpularity `Id`s do not correspond to Adoption Prediction `PetID`s; there
is no reliable shared key and no overlapping label. Row-wise merging would
fabricate data. §7 therefore:

1. Fits a **separate** photo-quality regressor on Pawpularity alone and reports its CV honestly (result: R²≈0, weak prior only).
2. Compares only *marginal* distributions between the datasets
   (Pawpularity score/metadata prevalence vs Adoption `PhotoAmt`).
3. Keeps `photo_quality` **out of the long-stay model's learned weights**
   until shelter data with both photo metadata and adoption outcomes
   exists (protocol below). Until then it powers shelter
   profile-improvement recommendations only — which is also the
   fairness-safe use: poor photos should trigger help (retake prompts,
   allocation compensation), not a second penalty on overlooked pets.

## What §7 does

- **Locate + validate** Pawpularity `train.csv`: env override
  (`FUREVER_PAWPULARITY_CSV`) → known paths → bounded directory listings →
  fixed-depth globs, header-checked (`Pawpularity` + `Subject Focus`).
  No recursive glob (that took 478–844 s on Kaggle in v2). Synthetic
  schema-mimic fallback, clearly labeled, if not found.
- **Model**: `HistGradientBoostingRegressor` (200 iter, lr 0.05, 15 leaves,
  L2 1.0) on the 12 binary flags — Subject Focus, Eyes, Face, Near,
  Action, Accessory, Group, Collage, Human, Occlusion, Info, Blur —
  predicting the Pawpularity score. Ridge regression on standardized
  flags is fit alongside as a tiny interpretable fallback.
- **Validation**: 5-fold CV, RMSE/MAE/R² for GBM vs ridge vs mean baseline.
- **Export**: `photo_quality_model.json` + `photo_quality_model.js`
  (`window.FUREVER_PHOTO_QUALITY_MODEL`) containing GB trees in the same
  parallel-array format as `model_gb.js` (full float precision, parity
  asserted < 1e-6 against sklearn before writing), ridge coefficients,
  CV metrics, and the checklist definition. Expected size: ~100-200 KB compact JSON (200 trees x 15 leaves);
  (12 binary features, 15-leaf trees) — negligible next to `model_gb.js`.
- **Definition**: `photo_quality = clip(estimated Pawpularity, 0, 100)/100`, labeled in the UI as a guidance estimate / weak prior.
- **Description-text features** (§7.4): fixed a-priori keyword/sentiment
  groups (urgent, shy, friendly, medical, trained, negative; presence +
  per-100-words rate) plus text-shape stats, evaluated by in-fold CV AUC
  delta in a logistic comparison. Lexicon is not fit on the
  target; frequency maps are fit in-fold as in §2. Reported either way,
  including a ~zero delta.

## Web integration (done locally, pending deploy)

1. Shelter dashboard / add-pet form gains a 12-item photo checklist with
   plain-language questions (already defined in the export, e.g.
   "Is the pet's face visible?", "Is the photo blurry?").
2. Browser computes `photo_quality` client-side from checklist answers
   (same tree-traversal code as `model_gb.js`; ridge fallback if trees
   absent). Zero external requests, consistent with the current app.
3. Uses, in order of safety:
   - **Recommendations**: unchecked positive items / checked negative
     items become concrete, qualitative retake tips (no predicted-gain
     numbers — the weak prior cannot support them).
   - **Display**: the add-pet flow shows a guidance estimate labeled
     as a weak prior, never an absolute grade.
   - **Not yet**: a learned weight inside the long-stay model (see
     protocol). If shown in risk explanations at all before validation,
     label it as unvalidated.
4. Demo pets get checklist answers so the demo shows real variation
   instead of the constant 0.5.

## Expected judging value

- **Data Science (30%)**: both starter datasets used; second experiment
  with proper CV reported honestly even though R²≈0 (prevalence +
  correlation analysis explains why), parity-checked browser export,
  leakage-safe text-feature experiment with an honest delta, and
  explicit no-false-join reasoning — a common failure mode in this
  competition that judges can spot.
- **Impact & Viability (30%)**: photo retakes are the cheapest lever a
  shelter has; checklist → qualitative retake prompt → logged answers
  is a concrete, low-cost intervention + data-collection loop,
  complementing donation allocation.
- **Functionality & UX (20%)**: interactive checklist with live
  photo-quality feedback in the shelter flow.
- **Operating Cost (10%)**: client-side inference, ~100-200 KB model,
  no per-photo API cost.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Distribution shift: Pawpularity photos are curated; shelter intake photos are worse, so predicted quality skews low | Treat as relative improvement signal, not absolute grade; §7.3 marginal check; recalibrate on shelter photos when available |
| Popularity ≠ adoptability: score rewards cuteness cues the product explicitly de-prioritizes ("Need decides. Not cuteness.") | Use for recommendations/compensation only; never let high photo quality reduce a high-need pet's allocation; fairness check in protocol |
| Checklist answers are self-reported and gameable | It only affects recommendations/display pre-validation; spot-check against actual photos in a real deployment |
| Pawpularity path on Kaggle differs from guesses | Bounded search + header validation + env override; synthetic fallback is labeled and asserts column schema |
| Text lexicon is English-only; Malaysian listings may mix Malay/Chinese | Note as limitation; lexicon is extensible; delta reported honestly |
| CV R² ≈ 0 (confirmed: flags are near-constant/coarse, score is mostly image content) | Ship only as weak-prior guidance estimate with qualitative tips; no R² claim, no predicted-gain numbers; value is guidance + data collection for the validation protocol |

## Validation protocol (when both labels exist)

1. Log checklist answers + `photo_quality` at listing time; join to
   days-to-adoption / long-stay outcome by pet id (a real key).
2. Refit long-stay model with `photo_quality` as a real feature; report
   in-fold CV AUC delta vs the 21-feature model and calibration by
   photo-quality quartile (fairness: no double penalty).
3. A/B test the retake prompt; primary metrics: profile click-through
   and inquiry rate; guardrail: allocation share to top-risk quartile
   must not fall.

## What the Kaggle run will output

- `PAWPULARITY: REAL starter data: <path>`, row count (~9,912), score
  mean/sd, metadata prevalence table.
- 5-fold CV table: mean / ridge / GBM RMSE, MAE, R².
- Export parity line (max abs diff, must be < 1e-6) and
  `photo_quality_model.json` size; sanity values for a clear close-up vs
  a blurry collage.
- Distribution-shift marginals + protocol text.
- Text-feature logistic AUC/Brier with vs without text and the delta.
- New output files alongside existing ones: `photo_quality_model.json`,
  `photo_quality_model.js`. Commit as a new **Private** version only
  after parity passes; retrieve the two files for web integration.
  No Writeup submission or publishing without explicit approval.
