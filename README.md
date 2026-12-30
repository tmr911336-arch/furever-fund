# Furever Fund — AI that routes micro-donations to overlooked shelter pets

Prototype v3.4 (real-data gradient-boosting model retrieved from Kaggle,
parity-verified, and running live in the demo; logistic regression is the
automatic fallback) for the Kaggle competition **“PetFinder.my - AI Fur Good”**
(entry deadline 2027-02-21 23:59 UTC, final submission 2027-02-28 23:59 UTC).
Live demo: <https://tmr911336-arch.github.io/furever-fund/> (public repo
<https://github.com/tmr911336-arch/furever-fund>). Not yet submitted as a
Kaggle Writeup. All payments are simulated.

## The idea

Donors fund the cutest profiles first; senior, large, dark-coated and
special-needs pets wait. Furever Fund:

1. **Predicts** each pet's probability of still waiting after 90 days
   (parity-verified gradient-boosting model, AUC 0.7991, running live in
   the browser; logistic regression, AUC 0.7174, is the automatic
   fallback — see below).
2. **Allocates** every donation across pets with a greedy marginal-utility
   optimizer weighted by risk × urgency × unfunded need, with fairness caps
   (≤35% of a pool per pet, ≤55% per shelter) so popular pets and large
   shelters cannot capture everything. Sensitivity analysis:
   [`ALLOCATION_SENSITIVITY.md`](ALLOCATION_SENSITIVITY.md).
3. **Improves** profiles: shelters get counterfactual recommendations
   (e.g. “add 3 bright photos: 60% → 53% predicted risk”), ranked on the
   dashboard by predicted efficiency so rescuers know what to fix first.
4. **Engages** the community with a weekly spotlight chosen by *need*, where
   shares unlock sponsor matching (match-unlock: 1.0x on top-quartile-risk
   allocation enlarges a $10k donor pool to ~$16.1k) instead of votes
   deciding who gets help. Donors can give one-off or simulated recurring
   gifts and receive a shareable impact card.
5. **Shows its work**: an on-site trust/model-card section states the
   training data, AUC, calibration, which form fields carry no learned
   weight, and that all payments are simulated. Operating-cost model
   (≈$0.05 infra per 1,000 users; mid scenario $300 raised / $282 net /
   94.1% margin): [`COST_MODEL.md`](COST_MODEL.md).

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

**Real starter-data results** (Kaggle notebook v3.4 run, 2026-12-30; 14,993
profiles, long-stay prevalence 0.2799, stratified 5-fold CV, out-of-fold
AUC): prevalence baseline **0.4999**, heuristic **0.6418**, logistic
regression **0.7174**, HistGradientBoosting **0.7991** (log-loss 0.4717,
Brier 0.1561). Private committed notebook (Version 2):
<https://www.kaggle.com/code/tommrr/notebook6d9dfef3d5>. The real
logistic-regression parameters and `metrics_real.json` were retrieved from
the Kaggle output on 2026-12-30, so the web app now runs the real model by
default. Notebook §6 additionally exports the GBM as `model_gb.js`
(compact tree arrays, pure-JS traversal in `app.js`), used only when
`window.FUREVER_USE_GB === true` and a real `model_gb.js` is present —
otherwise it falls back to logistic regression. **Parity verified on
Kaggle 2026-12-30:** 171 trees, 10,431 nodes, 389,025 bytes (96,575
gzipped), max probability difference vs scikit-learn **2.402e-12** over
2,000 rows, baseline −0.9448439674, leaf_scale 1.0, `<=` traversal. The
long debugging trail (node-schema aliases in v3.1, traversal variants in
v3.2, isolation diagnostics in v3.3) ended at the real root cause in v3.4:
split thresholds were rounded to 8 decimals, flipping `x <= t` for
discrete log-features whose values exactly equal the threshold and
corrupting 99.9% of rows; full-precision export fixed it. The verified
`model_gb.js` was retrieved from Kaggle output on 2026-12-30 and is now
enabled on the site (`window.FUREVER_USE_GB = true` in `index.html`), with
logistic regression as the automatic fallback if the GB file fails to load. Size/accuracy sweep: the chosen 171-tree export is 389 KB; a 15-leaf variant (262 trees,
217.6 KB, 58.8 KB gzipped) still reaches CV AUC 0.7992 as a budget option,
while 31-leaf/300-iter reaches 0.7998 at 435 KB.

**Allocation simulation (real data, mechanism check only):** a $10,000 pool
sent **35.7%** to top-quartile-risk pets under Furever risk weighting,
versus **25.0%** equal split and **23.1%** popularity-weighted; under the
assumed saturating response curve the expected-lift index was **8.291**
versus 7.664 (equal) and 7.553 (popularity). GBM calibration deciles track
the diagonal with mild low-end over-prediction (lowest decile 2.4%
predicted vs 1.5% observed; top decile 69.6% vs 69.5%). Logistic subgroup
AUCs: dogs 0.706, cats 0.729, seniors >96mo (n=85, prevalence 45.9%) 0.701,
dark coat (n=11,861) 0.715, few-photo pets ≤2 (n=5,934, prevalence 33.3%)
0.692 — the hardest subgroup. Full numbers: `metrics_real.json`.

## Files

| File | Purpose |
|---|---|
| `index.html`, `styles.css`, `app.js` | Static web app (mobile responsive, English UI) |
| `model_params.js`, `model.json` | Logistic-regression parameters used by the app (default model) |
| `model_gb.js` | Parity-verified gradient-boosting export from notebook §6 (171 trees, 389 KB, parity 2.402e-12); live in the demo via `FUREVER_USE_GB`, logistic fallback in `app.js` |
| `train_model.py` | Synthetic data generation + training + evaluation |
| `data/synthetic_pets.csv` | Generated synthetic dataset (6,000 rows) |
| `metrics.json` | Synthetic-pipeline validation metrics |
| `metrics_real.json` | Real starter-data results retrieved from Kaggle: CV AUCs, calibration, subgroups, allocation simulation |
| `furever_fund_notebook.ipynb` | Kaggle notebook v3.4: fast known-path starter `train.csv` discovery, CV baselines vs logistic vs GBM, exports `model_params.js` + `model_gb.js` (schema-robust, parity-checked) + metrics + size/accuracy sweep |
| `KAGGLE_RUNBOOK.md` | Click-by-click steps for TomMRR to run the notebook on Kaggle and bring back only the two output files |
| `DEPLOYMENT.md` + `.github/workflows/pages.yml` | Free static-host comparison (GitHub Pages / Cloudflare Pages / Netlify); demo live on GitHub Pages since 2026-12-30 |
| `SUBMISSION_CHECKLIST.md` | Deadlines, Writeup/notebook/demo/video/repo items, licence notes |
| `assets/cover.png`, `assets/cover.svg`, `SCREENSHOTS.md` | Original cover artwork + screenshot capture plan |
| `WRITEUP_DRAFT.md` | Draft Kaggle Writeup (≤1,500 words) |
| `ALLOCATION_SENSITIVITY.md` + `allocation_sensitivity.py` | Allocation mechanism sensitivity: fairness caps as guardrails (fairness cost ≤1.8pp), risk exponent, 1.0x matching ($10k → ~$16.1k), threshold-curve limitation |
| `COST_MODEL.md` | Cost per 1,000 active users vs funds raised (≈$0.05 infra; mid scenario $300/$282/94.1%), FPX/DuitNow rails, escrow money flow, verification & compliance |
| `PAWPULARITY_PLAN.md` | Pawpularity photo checklist (notebook §7, v3.5, Kaggle Private Version 3): no-fake-join design, weak-prior guidance estimate (CV R²≈0), 12-item checklist in add-pet flow, validation protocol |
| `photo_quality_model.js` / `.json` | Pawpularity GB export (200 trees, parity 7.816e-14); weak-prior checklist guidance estimate only — CV R²≈0, not a predictive model, not a long-stay model weight |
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
   2026-12-30; the demo now runs the real logistic model. ~~Verify GB
   export parity on Kaggle~~ — done 2026-12-30 (v3.4, Private Version 2,
   parity 2.402e-12). ~~Retrieve `model_gb.js` and enable GB~~ — done
   2026-12-30; the demo now runs the GB model with logistic fallback.
4. ~~Publish public GitHub repo (MIT) and deploy demo via GitHub Pages~~ —
   done 2026-12-30 (<https://tmr911336-arch.github.io/furever-fund/>);
   keep it online through judging.
5. ~~Run notebook **v3.5** (§7 Pawpularity + text features) on Kaggle~~ —
   done 2026-12-30, Private Version 3. Pawpularity (9,912 photos, mean
   38.08, sd 20.60) 5-fold CV: mean RMSE 20.595 (R² −0.0004), ridge
   20.596 (−0.0005), GBM 20.640 (−0.0047) — the 12 binary flags do
   **not** predict the score (several are near-constant: Subject Focus
   0.991, Eyes 0.934, Face 0.904; correlations Eyes 0.144, Face 0.139,
   Near 0.122 are directionally sensible). Export parity 7.816e-14,
   200 trees; sanity clear close-up 0.377 vs blurry collage 0.360.
   The checklist therefore ships as a **weak-prior guidance estimate**
   with qualitative retake tips and structured data collection for
   validation — not a predictive model, and no long-stay model weight.
   Description-text features were an honest null: logistic AUC 0.6586
   → 0.6585 with text (Δ −0.0001, Brier 0.1883 → 0.1885); no text
   features shipped. See `PAWPULARITY_PLAN.md`.
6. Capture screenshots per `SCREENSHOTS.md` (cover artwork already in
   `assets/`) and record the ≤3-minute demo video from `DEMO_SCRIPT.md`.
7. Finalize the Writeup (draft in `WRITEUP_DRAFT.md`, ≤1,500 words, with
   live demo link) and submit **only after explicit approval** of the
   final package. See `SUBMISSION_CHECKLIST.md`.
