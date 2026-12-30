# Furever Fund — AI that routes micro-donations to overlooked shelter pets

Prototype v3.2 (real-data logistic model retrieved from Kaggle and running
in the demo; GB browser export fixed for Kaggle's scikit-learn node schema,
pending a verification rerun) for the Kaggle competition **“PetFinder.my - AI Fur Good”**
(entry deadline 2027-02-21 23:59 UTC, final submission 2027-02-28 23:59 UTC).
Not submitted, not publicly hosted yet. All payments are simulated.

## The idea

Donors fund the cutest profiles first; senior, large, dark-coated and
special-needs pets wait. Furever Fund:

1. **Predicts** each pet's probability of still waiting after 90 days
   (logistic-regression model in the browser today; a stronger
   gradient-boosting export is feature-flagged pending verification —
   see below).
2. **Allocates** every donation across pets with a greedy marginal-utility
   optimizer weighted by risk × urgency × unfunded need, with fairness caps
   (≤35% of a pool per pet, ≤55% per shelter) so popular pets and large
   shelters cannot capture everything.
3. **Improves** profiles: shelters get counterfactual recommendations
   (e.g. “add 3 bright photos: 88% → 77% predicted risk”).
4. **Engages** the community with a weekly spotlight chosen by *need*, where
   shares unlock sponsor matching instead of votes deciding who gets help.

## Run the demo

No build step, no network requests, works from `file://`:

```bash
# option A: just open index.html in a browser
# option B: serve it (any static host works the same way)
python3 -m http.server 8000
# then visit http://localhost:8000
```

Try: move the donation slider, toggle the sponsor match, add a fresh pet in
section 3 (it is scored instantly and joins the allocation), run the
simulated checkout, then check the shelter dashboard and cost calculator.

## Retrain the model

```bash
python3 train_model.py   # numpy + pandas only; no scikit-learn needed
```

This regenerates `data/synthetic_pets.csv`, `model.json`, `model_params.js`
and `metrics.json`, and prints the validation report. JavaScript inference
in `app.js` mirrors the Python feature transforms 1:1 (verified numerically
identical). **Warning:** `model_params.js` in this repo is now the *real*
Kaggle-trained logistic model (AUC 0.7174, retrieved 2026-12-30); running
`train_model.py` would overwrite it with synthetic parameters — only do so
deliberately, and restore the real file from the Kaggle notebook output
afterwards.

The synthetic pipeline results are validation AUC **0.735** / test AUC
**0.723** (see `metrics.json`) — pipeline validation only, not results.

**Real starter-data results** (Kaggle notebook run, 2026-12-30; 14,993
profiles, long-stay prevalence 0.280, stratified 5-fold CV, out-of-fold
AUC): prevalence baseline **0.4999**, heuristic **0.6418**, logistic
regression **0.7174**, HistGradientBoosting **0.7991** (log-loss 0.4717,
Brier 0.1561). Private committed notebook:
<https://www.kaggle.com/code/tommrr/notebook6d9dfef3d5>. The real
logistic-regression parameters and `metrics_real.json` were retrieved from
the Kaggle output on 2026-12-30, so the web app now runs the real model by
default. Notebook §6 additionally exports the GBM as `model_gb.js`
(compact tree arrays, pure-JS traversal in `app.js`, parity-checked against
scikit-learn `predict_proba` at < 1e-6), used only when
`window.FUREVER_USE_GB === true` and a real `model_gb.js` is present —
otherwise it falls back to logistic regression. The first §6 run on Kaggle
failed because that environment's `TreePredictor.nodes` has no
`is_leaf`/`threshold` fields; v3.1 introspects the node schema, maps field
aliases (e.g. `num_threshold`), infers leaves, and prints the scikit-learn
version + field names for diagnosis. That fixed export is pending a Kaggle
verification rerun; the committed `model_gb.js` here is still a placeholder.

**Allocation simulation (real data, mechanism check only):** a $10,000 pool
sent **32.9%** to top-quartile-risk pets under Furever risk weighting,
versus **25.0%** equal split and **22.0%** popularity-weighted; under the
assumed saturating response curve the expected-lift index was **7.923**
versus 7.664 (equal) and 7.497 (popularity). Calibration deciles track the
diagonal (GBM top decile: 76.5% predicted vs 78.3% observed); seniors have
53.0% long-stay prevalence vs 52.7% mean prediction, and few-photo pets
(≤2 photos) are the hardest subgroup (AUC 0.694). Full numbers:
`metrics_real.json`.

## Files

| File | Purpose |
|---|---|
| `index.html`, `styles.css`, `app.js` | Static web app (mobile responsive, English UI) |
| `model_params.js`, `model.json` | Logistic-regression parameters used by the app (default model) |
| `model_gb.js` | Placeholder for the parity-checked gradient-boosting export from notebook §6 (feature-flagged in `app.js`) |
| `train_model.py` | Synthetic data generation + training + evaluation |
| `data/synthetic_pets.csv` | Generated synthetic dataset (6,000 rows) |
| `metrics.json` | Synthetic-pipeline validation metrics |
| `metrics_real.json` | Real starter-data results retrieved from Kaggle: CV AUCs, calibration, subgroups, allocation simulation |
| `furever_fund_notebook.ipynb` | Kaggle notebook v3.2: fast known-path starter `train.csv` discovery, CV baselines vs logistic vs GBM, exports `model_params.js` + `model_gb.js` (schema-robust, parity-checked) + metrics + size/accuracy sweep |
| `KAGGLE_RUNBOOK.md` | Click-by-click steps for TomMRR to run the notebook on Kaggle and bring back only the two output files |
| `DEPLOYMENT.md` + `.github/workflows/pages.yml` | Free static-host comparison (GitHub Pages / Cloudflare Pages / Netlify) and ready GitHub Pages workflow — not published yet |
| `SUBMISSION_CHECKLIST.md` | Deadlines, Writeup/notebook/demo/video/repo items, licence notes |
| `assets/cover.png`, `assets/cover.svg`, `SCREENSHOTS.md` | Original cover artwork + screenshot capture plan |
| `WRITEUP_DRAFT.md` | Draft Kaggle Writeup (≤1,500 words) |
| `COST_MODEL.md` | Cost per 1,000 active users vs funds raised |
| `DEMO_SCRIPT.md` | ≤3-minute demo video script |
| `LICENSE` | MIT |

## Data honesty & limitations

- **No competition data in this repo.** No live PetFinder.my data was
  scraped (prohibited by the competition). Real-data training happens
  inside Kaggle on the permitted starter data; only exported model
  parameters and metrics come back. The local synthetic generator validates
  the *pipeline* only.
- **Feature-contract gaps.** `photo_quality`, `sociability`,
  `good_with_kids` and `log_days_in_shelter` are unobserved in the starter
  data (constant in training, no GB splits, ~zero LR weight), so changing
  them in the form does not move the real-data score. `health_issues` was
  0–2 in training; the form allows up to 6 and tree thresholds saturate.
  `breed_popularity` / `shelter_capacity_pressure` were frequency-percentile
  ranks in training; the form takes hand-entered 0–1 values.
- The allocation “expected lift” uses an assumed saturating response curve.
  It is a mechanism simulation, to be replaced by A/B-test estimates
  (plan in the app's shelter section and the writeup).
- Payments, matching pools and share counts are simulated and labeled as such.
- Risk scores must only route *additional* fundraising, never deprioritize a
  pet's basic care.

## Next steps before submission

1. ~~Register on Kaggle and accept the rules~~ — done (user **TomMRR**,
   terms accepted 2026-12-30).
2. ~~Run the notebook on Kaggle with the competition data attached~~ —
   done 2026-12-30 (real data, 14,993 rows; GBM OOF AUC 0.7991 vs logistic
   0.7174). Notebook v3 fixes the slow recursive-glob data discovery and
   adds the parity-checked `model_gb.js` export plus a size/accuracy sweep.
3. ~~Retrieve real `model_params.js` + `metrics_real.json`~~ — done
   2026-12-30; the demo now runs the real logistic model. Remaining: re-run
   notebook v3.2 on Kaggle to verify the schema-robust, traversal-variant-checked GB export
   (`model_gb.js`, parity < 1e-6, printed sklearn version + node fields),
   download `model_gb.js`, then decide on enabling `FUREVER_USE_GB`.
4. Publish this folder as a public GitHub repo (MIT) and deploy the demo
   via GitHub Pages (`DEPLOYMENT.md`); keep it online through judging.
5. Record the ≤3-minute demo video from `DEMO_SCRIPT.md`; capture
   screenshots per `SCREENSHOTS.md` (cover artwork already in `assets/`).
6. Finalize the Writeup with real-data metrics and the live demo link.
   See `SUBMISSION_CHECKLIST.md`.
