# Submission checklist — PetFinder.my “AI Fur Good” (TomMRR)

## Deadlines (all 23:59 UTC)

- [x] Register on Kaggle as **TomMRR** and accept competition terms (done 2026-12-30)
- [ ] **Entry / team-merger deadline: 2027-02-21 23:59 UTC** (2027-02-22 07:59 Taipei)
- [ ] **Final submission deadline: 2027-02-28 23:59 UTC** (2027-03-01 07:59 Taipei)
- [ ] Keep the live demo online through judging (results expected ~2027-04-30)

## Model & notebook

- [ ] Run `furever_fund_notebook.ipynb` v2 on Kaggle with competition data
      attached (see `KAGGLE_RUNBOOK.md`); confirm the REAL-data banner
- [ ] Download only `model_params.js` + `metrics_real.json`; bring them back
- [ ] Decide logistic vs gradient boosting from the CV comparison
      (distill GBM only if it wins by a wide, calibrated margin)
- [ ] Swap the real `model_params.js` into the web app; re-verify scoring
- [ ] Make the Kaggle notebook **public**, end-to-end runnable, and attach it
      to the Writeup under Project Files
- [ ] No synthetic metrics anywhere in the final submission

## Demo & repo

- [ ] Publish public GitHub repo (MIT `LICENSE` included) — see `DEPLOYMENT.md`
- [ ] Deploy live demo (GitHub Pages via `.github/workflows/pages.yml`);
      optional Cloudflare Pages mirror
- [ ] Test demo on fresh inputs (add-a-pet form) on phone + desktop
- [ ] Simulated payments clearly labelled; no real checkout
- [ ] No scraping/querying of live PetFinder.my anywhere in code or data

## Writeup & media

- [ ] Kaggle Writeup ≤ 1,500 words (`WRITEUP_DRAFT.md` updated with
      real-data metrics, live demo link, repo link)
- [ ] Who pays, how money reaches rescuers, which payment steps are simulated
- [ ] Hosting + inference cost per 1,000 active users vs expected funds raised
      (`COST_MODEL.md`)
- [ ] Model validation, calibration, subgroup/error analysis, limitations
- [ ] Cover image (`cover.png` / `cover.svg` in this folder)
- [ ] Product screenshots (see `SCREENSHOTS.md`)
- [ ] Demo video ≤ 3 minutes on YouTube (`DEMO_SCRIPT.md`), linked in Writeup
- [ ] Submit the Writeup (drafts are not judged); one submission per team

## Rules & licensing

- [ ] One Kaggle account (TomMRR), one team, team size ≤ 5
- [ ] Age/eligibility requirements met; local-law check done
- [ ] Winner licence readiness: code under an OSI-approved licence
      (MIT included in this folder; Apache 2.0 also acceptable),
      written documentation under CC BY 4.0
- [ ] External/synthetic data use disclosed; competition data not redistributed
- [ ] AI/coding-assistant use disclosed where the Writeup asks
- [ ] If a prize is won: sign prize documents, W-8BEN (non-US resident),
      Payoneer payout setup — only through Kaggle/PetFinder.my official channels

## Final-week checks

- [ ] Demo URL loads from a clean browser/incognito; no console errors
- [ ] Notebook re-runs end to end on Kaggle from a fresh session
- [ ] Writeup links (demo, repo, video, notebook) all resolve
- [ ] Deadlines re-checked on the competition Timeline page
- [ ] Weekly demo-uptime check scheduled until results are announced
