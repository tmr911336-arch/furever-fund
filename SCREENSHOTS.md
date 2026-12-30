# Screenshots for the Kaggle Writeup media gallery (final shot list)

The demo is live (GitHub Pages) with the gradient-boosting model in the
browser: Omar 60%, Milo 46%, Shadow 41% long-stay risk. Capture from the
live URL (or a local server) so percentages match the Writeup exactly.
`cover.png` / `cover.svg` are original artwork (no copyrighted images)
and serve as the Writeup cover.

## Capture setup

1. Open the deployed demo in a clean browser profile (no personal
   bookmarks/tabs visible), zoom 100%.
2. Wide shots at ~1440×900; one mobile shot at 390×844 (phone or device
   toolbar).
3. Use the sample pets as-is; enter no real personal data. Keep
   "simulated" payment labels visible wherever they appear — honesty is
   part of the pitch.
4. Save PNGs into `assets/` with the filenames below, in gallery order.

## Final shot list (gallery order)

| # | File | Exact state to capture | Caption for the Writeup |
|---|---|---|---|
| 0 | `assets/cover.png` | Provided cover artwork | “Furever Fund — AI that routes micro-donations to overlooked shelter pets.” |
| 1 | `assets/shot-0-hero.png` | Hero at 1440×900: headline, cover art, “Need decides. Not cuteness.” chip, stat cards | “Need decides. Not cuteness. The overlooked pets get funded first.” |
| 2 | `assets/shot-1-allocation.png` | Donation section: slider $50, sponsor match ON (match-unlock bar at 20%), recurring toggle ON, allocation bars + summary visible | “Every donation is split by predicted long-stay risk × urgency × unfunded need — Omar, Shadow and Mei first, fairness caps ≤35% per pet, ≤55% per shelter. Sponsor-match unlock progress and simulated monthly giving included.” |
| 3 | `assets/shot-5-impact.png` | After clicking Simulated checkout: dark impact card with share-text variant buttons (Heartfelt/Data/Short) | “Donors see exactly which pets they helped and share it — payments simulated in the prototype, labeled as such.” |
| 4 | `assets/shot-2-pets.png` | Pet grid top rows: Omar (60%), Milo (46%), Shadow (41%) risk badges + illustrated portraits | “Risk badges surface the pets popularity-based fundraising overlooks: Omar, 10 years old, waiting 305 days, 60% long-stay risk.” |
| 5 | `assets/shot-4-dashboard.png` | Shelter dashboard: recommendations for Omar ranked by risk reduction per effort (photos 60%→53%, 2-min effort tag, A/B “Prove it” line) | “Counterfactual coaching ranked by impact per minute of shelter effort — three photos buy Omar −6.8 risk points; each suggestion names its A/B test.” |
| 6 | `assets/shot-8-spotlight.png` | Weekly spotlight dark-teal card + share progress bar | “The spotlight is chosen by need score (risk × urgency × funding gap), never popularity votes; shares unlock sponsor matching instead.” |
| 7 | `assets/shot-9-model-card.png` | Trust & transparency section: allocation explanation + model card table (AUC, calibration, limitations) | “Transparent by design: plain-language allocation rules, simulated-payment disclosure, and a model card with calibration and known limitations.” |
| 8 | `assets/shot-3-add-pet.png` | Add-a-pet form: 12-item photo checklist showing weak-prior guidance estimate + qualitative retake tips, then submitted example + instant risk result line | “Shelters add a pet and get an instant long-stay risk score; the photo checklist is honestly labeled a weak prior (CV R²≈0) with qualitative retake tips — judges can test fresh inputs, no server call.” |
| 9 | `assets/shot-6-mobile.png` | Mobile 390×844: donation section with match bar and allocation | “Mobile-first, static, client-side inference — near-zero running cost.” |
| 10 | `assets/shot-7-cost.png` | Cost calculator at defaults (10,000 users, 3%, $18) | “Infrastructure cost per 1,000 active users vs funds raised.” |

Shots 1–7 are the core gallery if space is tight; 8–10 are supporting.

## Tips

- Scroll so the relevant section fills the frame; the sticky topbar is
  fine to include.
- Capture allocation/impact shots in one session in order (2 → 3) so the
  numbers tell one story; note checkout marks funds as raised, so reload
  before re-capturing shot 2.
- Re-capture if model numbers change; captions above assume Omar 60%,
  Milo 46%, Shadow 41%, AUC 0.799.
