# Cost model — Furever Fund

Goal (per competition): operating cost per 1,000 active users vs funds raised,
who pays, and how money reaches rescuers. All figures USD/month unless noted.
The in-app calculator (section 6 of the demo) implements the same formulas.

## Architecture cost drivers

| Component | Choice | Marginal cost |
|---|---|---|
| Web hosting | Static site (GitHub Pages / Netlify / Cloudflare Pages free tier, then ~$5/mo) | ~$0 until large scale |
| ML inference | Logistic regression in the donor's browser (21 features) | $0 |
| Model retraining | Batch job, minutes on a laptop / free CI | ~$0 |
| Bandwidth | ~0.6 MB per user per month (HTML/CSS/JS, no pet photos hosted by us; CSS/SVG visuals) | $0.09/GB assumed |
| Database | None in prototype; production: managed Postgres free/low tier for shelters, pets, receipts | $0–25/mo at pilot scale |
| Payments | Gateway fee 2.9% + $0.30 per donation (card-style pricing; FPX/e-wallet often cheaper — sensitivity below) | variable |

Formula used in the app:

```
donors      = monthly_active_users × conversion
gross       = donors × average_donation
hosting     = $0 if users ≤ 20,000 else $5 + (users − 20,000)/1,000 × $0.15
bandwidth   = users × 0.0006 GB × $0.09/GB
infra       = hosting + bandwidth            (inference = $0, client-side)
processing  = gross × 2.9% + donors × $0.30
net         = gross − infra − processing
```

## Scenarios

| Monthly active users | Conversion | Avg gift | Gross raised | Infra cost | Infra / 1,000 users | Raised / 1,000 users | Net to shelters | Margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 3% | $18 | $540 | $0.05 | $0.054 | $540 | $515 | 95.4% |
| 10,000 | 3% | $18 | $5,400 | $0.54 | $0.054 | $540 | $5,153 | 95.4% |
| 50,000 | 3% | $18 | $27,000 | $12.20 | $0.244 | $540 | $25,757 | 95.4% |
| 10,000 | 1% | $10 | $1,000 | $0.54 | $0.054 | $100 | $940 | 94.0% |
| 10,000 | 5% | $25 | $12,500 | $0.54 | $0.054 | $1,250 | $11,962 | 95.7% |
| 200,000 | 3% | $18 | $108,000 | $42.80 | $0.214 | $540 | $102,925 | 95.3% |

Payment processing is the only material variable cost. If a Malaysian
FPX/e-wallet gateway charges ~1% with no fixed fee, margin rises to ~99%;
if average gift falls to $5, the $0.30 fixed fee dominates and margin drops
to ~88% — mitigated by encouraging matched/bundled giving (one transaction,
many pets), which is exactly what the allocation engine does.

## Who pays, how money reaches rescuers

- **Donors** pay via gateway checkout (production). **Sponsors** fund matching
  pools that unlock against community shares and high-risk allocations.
- **Shelters/rescuers** are verified accounts; funds settle to their
  registered bank account, earmarked per pet against itemized care goals,
  with public allocation receipts. Payout only to registered accounts;
  duplicate-profile detection and per-pet caps limit abuse.
- **Platform revenue (later, optional):** premium shelter analytics
  (counterfactual coaching, A/B tooling) as a subscription, so donation
  margin to shelters stays maximal. No platform cut is assumed above.
- **Prototype status:** every payment step is simulated and labeled; no real
  money moves, no gateway is integrated yet. Charity/fundraising compliance
  in Malaysia must be confirmed before handling real funds.
