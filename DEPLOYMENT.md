# Deployment plan — free static hosting (not published yet)

The demo is a fully static site (`index.html`, `styles.css`, `app.js`,
`model_params.js`): no backend, no database, no API keys, no external
requests, simulated payments only. Any static host works; the binding
constraint is **keeping the live demo online through judging** (final
submission 2027-02-28 23:59 UTC; results expected around 2027-04-30, so
plan to keep it up at least through May 2027).

## Free host comparison

> Limits below are the long-standing published free tiers; re-check each
> host's pricing page before committing, as quotas change.

| | GitHub Pages | Cloudflare Pages | Netlify |
|---|---|---|---|
| Cost | Free (public repo) | Free | Free |
| Bandwidth | ~100 GB/month soft limit | Unlimited on free plan | ~100 GB/month |
| Builds | GitHub Actions minutes (free for public repos) | 500 builds/month | ~300 build minutes/month |
| Site size / files | ~1 GB site | 20,000 files, 25 MB/file | ~100 MB/file |
| HTTPS | Included | Included | Included |
| Custom domain | Supported (domain itself costs money — skip) | Supported | Supported |
| Account needed | GitHub (also needed for the public repo) | Cloudflare | Netlify |
| Risk | Repo must stay public; Actions/Pages quotas | Separate account to manage | Free-tier bandwidth caps; account pauses if exceeded |

**Recommendation:** GitHub Pages as primary — the competition wants a public
repo anyway, so one account covers repo + demo, and
`.github/workflows/pages.yml` in this folder is ready to go. Optionally add
Cloudflare Pages as a mirror URL in the Writeup in case one host has an
outage during judging.

## GitHub Pages steps (when TomMRR says go — not done yet)

1. Create a **public** GitHub repository (e.g. `furever-fund`) under
   TomMRR's GitHub account. Do not share the GitHub password/token with anyone.
2. Push the contents of this folder to the repo root (so `index.html` and
   `.github/workflows/pages.yml` are at the top level). `.nojekyll` is
   included so GitHub serves files as-is.
3. In the repo: **Settings → Pages → Build and deployment → Source:
   GitHub Actions**.
4. Push to `main` (or run the workflow manually from the **Actions** tab).
   The workflow publishes the site; the URL appears in Settings → Pages
   and in the workflow run summary, typically
   `https://<github-username>.github.io/furever-fund/`.
5. Open the URL on a phone and a desktop browser; test the donation slider,
   add-a-pet form, simulated checkout and cost calculator on fresh inputs.
6. Put the live URL in the Kaggle Writeup and README. Keep the repo public
   and the site online through judging; check the URL weekly.

If the prototype must live in a subfolder of a larger repo, edit
`path: '.'` in `.github/workflows/pages.yml` to that subfolder.

## Cloudflare Pages / Netlify (alternatives)

- **Cloudflare Pages:** dashboard → Workers & Pages → Create → Pages →
  connect the GitHub repo (or direct-upload this folder) → no build command,
  output directory `/`. Deploy; URL is `https://<project>.pages.dev`.
- **Netlify:** Add new site → Import from Git (or drag-and-drop this folder
  onto Netlify Drop) → no build command, publish directory `/`.
  URL is `https://<site>.netlify.app`.

## Operating notes

- **Cost:** $0/month on any of the three at demo traffic levels; see
  `COST_MODEL.md` for cost per 1,000 active users vs funds raised.
- **No secrets in the repo.** There are none to leak: inference is
  client-side and payments are simulated. Never commit Kaggle tokens,
  `kaggle.json`, or raw competition data.
- **Model updates:** replacing `model_params.js` with the real-data export
  and pushing to `main` redeploys automatically.
- **Rollback:** revert the commit; Pages redeploys the previous version.
- **Uptime:** static hosts are highly available; the main risks are account
  or quota issues, mitigated by the optional mirror and weekly checks.
