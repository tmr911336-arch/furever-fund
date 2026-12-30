# Screenshots for the Kaggle Writeup media gallery

No browser is available in the build environment, so screenshots were not
captured automatically. `cover.png` / `cover.svg` (original artwork, no
copyrighted images) are ready to use as the cover. Capture the product
screenshots below once the demo is deployed (or from a local server).

## Capture setup

1. Serve the demo: `python3 -m http.server 8000` in this folder, or open the
   deployed GitHub Pages URL once live.
2. Use a desktop browser at ~1440×900 for wide shots and a phone (or device
   toolbar at 390×844) for one mobile shot.
3. Use the sample pets as-is; do not enter real personal data. Simulated
   payment labels must stay visible where they appear.
4. Save as PNG into `assets/` with the filenames below.

## Shot list

| File | What to show | Caption for the Writeup |
|---|---|---|
| `assets/cover.png` | Provided cover artwork | “Furever Fund — AI that routes micro-donations to overlooked shelter pets.” |
| `assets/shot-1-allocation.png` | Donation section with slider at a mid value, sponsor match on, allocation bars visible | “Every donation is split by predicted long-stay risk × urgency × unfunded need, with fairness caps.” |
| `assets/shot-2-pets.png` | Pet cards with risk badges (include a high-risk senior) | “Risk badges surface the pets popularity-based fundraising overlooks.” |
| `assets/shot-3-add-pet.png` | Add-a-pet form filled with a fresh example + instant risk result | “Shelters add a pet and get an instant long-stay risk score — judges can test fresh inputs.” |
| `assets/shot-4-dashboard.png` | Shelter dashboard with profile recommendations | “Counterfactual coaching: concrete profile changes with predicted risk deltas.” |
| `assets/shot-5-impact.png` | Simulated checkout result / shareable impact card | “Donors see exactly which pets they helped (payments simulated in the demo).” |
| `assets/shot-6-mobile.png` | Mobile viewport, donation section | “Mobile-first, static, client-side inference — near-zero running cost.” |
| `assets/shot-7-cost.png` | Cost-per-1,000-users calculator | “Infrastructure cost per 1,000 active users vs funds raised.” |
| `assets/shot-0-hero.png` | Hero at 1440×900: headline, cover art, floating chip, stat cards | “Need decides. Not cuteness.” |
| `assets/shot-8-spotlight.png` | Weekly spotlight (dark teal card, illustrated portrait, share progress) | “The spotlight is chosen by need score, never popularity votes.” |

After the 2026-12-30 art upgrade, re-capture all shots: pet cards now use
illustrated SVG portraits, the impact card is a dark shareable card, and the
hero integrates the cover art. For the demo video, open on the hero (2s),
then donation slider → allocation bars moving → impact card → spotlight.

## Tips

- Keep each screenshot focused: scroll so the relevant section fills the frame.
- Avoid browser chrome with personal bookmarks/tabs; use a clean profile or crop.
- Re-capture after the real-data model is swapped in, so risk percentages
  match the final Writeup numbers.
