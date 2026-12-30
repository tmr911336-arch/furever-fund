# Kaggle Runbook — train Furever Fund on the real starter data

For Kaggle user **TomMRR** (competition terms already accepted).
Goal: run `furever_fund_notebook.ipynb` (v3.2) inside Kaggle with the
competition data attached, then bring back **only three output files**:
`model_params.js`, `model_gb.js` and `metrics_real.json`.

v3 changes vs the 2026-12-30 run: (1) data discovery checks known paths
first — no more 478–844 s recursive glob; (2) §6 exports the
gradient-boosting model as `model_gb.js` with an asserted parity check
against scikit-learn (max abs diff < 1e-6) and reports its size;
(3) a small size/accuracy sweep (informational only).

> ⚠️ **Never share** your Kaggle password, API token, or `kaggle.json` file —
> with anyone, including me. **Do not download and re-upload the raw
> competition data** here; it stays inside Kaggle. Only the exported model
> parameters and metrics come back.

## Step by step

1. Go to <https://www.kaggle.com> and log in as **TomMRR**.
2. Open the competition:
   <https://www.kaggle.com/competitions/petfinder-ai-fur-good>
   Confirm it shows you as entered/joined (you already accepted the terms).
3. Click the **Code** tab, then **New Notebook**.
   (Alternative: top-left **+ Create → New Notebook**.)
4. In the notebook editor, open **File → Import Notebook**, then drag in
   `furever_fund_notebook.ipynb` from this folder and confirm the import.
   You should see the title “Furever Fund — … (Notebook v3.2)”.
5. Attach the data: in the right-hand panel click **Add Input**, search for
   the competition / **PetFinder.my Adoption Prediction** starter dataset,
   and add it. (The Pawpularity set is optional — the notebook does not
   join it, on purpose; see the notebook's data-honesty notes.)
6. Leave the accelerator on **None/CPU** — no GPU is needed. Internet access
   is not required; the notebook downloads nothing.
7. Click **Run → Run All** (the ▶▶ “run all cells” button) and wait for all
   cells to finish (a few minutes at most).
8. **Check the first code cell's banner.** It must say:
   - `REAL starter data: /kaggle/input/.../train.csv`
   - `rows=14993` (approximately) and a long-stay prevalence value.
   - If it instead says **SYNTHETIC SCHEMA MIMIC**, the data is not attached —
     go back to step 5. Do not use synthetic metrics for the submission.
9. Scroll through the results: model comparison table (prevalence /
   heuristic / logistic / gradient boosting), calibration table and plot,
   subgroup table, allocation simulation. In §6, confirm the line
   `GB parity vs predict_proba ... max abs diff = ... (must be < 1e-6)`
   passed and note the `model_gb.js` size and the sweep table.
10. Click **Save Version** (top right), choose **Save & Run All (Commit)**,
    and wait for the committed run to finish. This makes the outputs
    downloadable and is also the version you will later attach to the
    Writeup. Keep it **private for now**; we make it public at submission.
11. Open the **Output** tab of the committed version and download exactly:
    - `model_params.js`
    - `model_gb.js`
    - `metrics_real.json`
12. Upload those three files back here in chat. I will verify the GB export,
    decide on enabling the `FUREVER_USE_GB` feature flag, swap in the
    real-data parameters, and check the demo scores pets with the real model.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Banner says SYNTHETIC SCHEMA MIMIC | Competition data not attached. Redo step 5, then Run All again. To inspect what's attached, add a cell with `import os; print(os.listdir('/kaggle/input'))` and run it. |
| `train.csv` found but wrong file / Pawpularity picked | The notebook prefers paths containing “adoption” and requires `AdoptionSpeed` + `PhotoAmt` columns, so this should not happen. If it does, detach the Pawpularity input and re-run. |
| `ModuleNotFoundError: sklearn` | Rare on Kaggle. Restart the session (Run → Restart) and Run All; the notebook also degrades gracefully and skips gradient boosting if sklearn is truly unavailable — tell me if that happens. |
| Import Notebook fails / blank notebook | Create a blank notebook, then File → Import Notebook again; or copy the cells from the `.ipynb` manually. Make sure the file is the v3.2 notebook from this folder. |
| Cells run but no Output files | The export cell writes to `/kaggle/working`. Re-run the last cell, then Save Version → Save & Run All (Commit); outputs only appear for committed versions. |
| Out-of-memory / session died | Restart session, set accelerator to None, Run All again. The data is small (≈15k rows); this should not recur. |
| Kaggle asks for phone/identity verification | Complete it yourself in Kaggle's UI. Never send verification codes to anyone. |
| Numbers look “too good” (AUC > 0.95) | Stop and tell me before submitting — that usually means leakage. Expected honest range is far below that. |

## Rules reminders

- One Kaggle account only; do not create a second account or join another team.
- No scraping or querying the live PetFinder.my website/app.
- Simulated payments only in the demo; label them as simulated.
- Entry / team-merger deadline: **2027-02-21 23:59 UTC**
  (2027-02-22 07:59 Taipei). Final submission: **2027-02-28 23:59 UTC**
  (2027-03-01 07:59 Taipei).
