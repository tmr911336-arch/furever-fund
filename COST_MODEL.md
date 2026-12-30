# Cost model — Furever Fund

Competition question: **operating cost per 1,000 active users vs funds
raised**, who pays, and how money reaches rescuers. All figures USD/month
unless noted; MYR notes where Malaysia-specific. Every number below is an
explicit assumption, not a quote — the sensitivity tables show which
assumptions matter (payment fees and conversion) and which do not
(hosting, bandwidth, inference).

**Prototype status:** all payment steps in the demo are simulated and
labelled; no real money moves and no gateway is integrated. The live demo
runs on GitHub Pages at zero hosting cost with client-side GBM inference
(AUC 0.7991, parity-verified export).

## Architecture cost drivers

| Component | Choice | Marginal cost |
|---|---|---|
| Web hosting | Static site on GitHub Pages (free); Cloudflare/Netlify free tiers as mirror | $0 at pilot and judging scale |
| ML inference | HistGradientBoosting trees executed in the donor's browser (`model_gb.js`, 389 KB raw / ~94 KB gzip, parity diff 2.4e-12) | $0 — no inference server, no per-request billing |
| Model retraining | Batch notebook run (Kaggle/laptop, minutes) | ~$0 |
| Bandwidth | ~183 KB gzip full page; assume 3 page loads/user/month ≈ 0.55 MB/user | 0.55 GB per 1,000 users ≈ $0.05 at $0.09/GB; $0 while on free-tier hosting |
| Database/backend | None in prototype. Production option: managed Postgres + small API (shelters, pets, receipts, payout ledger) | $0–25/mo pilot; ~$50–150/mo at 100k users (assumption) |
| Payments | Gateway fee per donation — the only material variable cost (below) | 1–3.5% + fixed fee, gateway-dependent |
| Human operations | Shelter verification, payout review, support | Not in infra tables; see "Who pays" — must be funded by sponsor/premium revenue, not silently by donations |

Formula (same as the in-app calculator, section 6 of the demo):

```
donors      = monthly_active_users × conversion
gross       = donors × average_donation
bandwidth   = users × 3 loads × 183 KB ≈ users × 0.00055 GB
infra       = hosting ($0 free tier) + bandwidth × $0.09/GB   [inference $0]
processing  = gross × fee_rate + donors × fixed_fee
net         = gross − infra − processing
```

## Cost per 1,000 active users vs funds raised

Infrastructure cost per 1,000 users is **≈ $0.05** on free-tier hosting
(bandwidth only), and stays under $0.30/1,000 even with a paid backend
amortised at 100k users ($25/mo ÷ 100 = $0.25/1,000). Against that:

| Conversion | Avg donation | Donors /1,000 | Gross /1,000 | Processing (2.9% + $0.30) | Infra /1,000 | Net to shelters /1,000 | Margin |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | $5 | 10 | $50 | $4.45 | $0.05 | $45.50 | 91.0% |
| 1% | $10 | 10 | $100 | $5.90 | $0.05 | $94.05 | 94.1% |
| 1% | $25 | 10 | $250 | $10.25 | $0.05 | $239.70 | 95.9% |
| 3% | $5 | 30 | $150 | $13.35 | $0.05 | $136.60 | 91.1% |
| 3% | $10 | 30 | $300 | $17.70 | $0.05 | $282.25 | 94.1% |
| 3% | $25 | 30 | $750 | $30.75 | $0.05 | $719.20 | 95.9% |
| 5% | $5 | 50 | $250 | $22.25 | $0.05 | $227.70 | 91.1% |
| 5% | $10 | 50 | $500 | $29.50 | $0.05 | $470.45 | 94.1% |
| 5% | $25 | 50 | $1,250 | $51.25 | $0.05 | $1,198.70 | 95.9% |

Reading: at the mid scenario (3% conversion, $10 average) the platform
raises **$300 per 1,000 active users against ~$0.05 infrastructure** —
a ~6,000:1 ratio — and delivers 94.1% of gross to shelters after card
fees. Even the pessimistic corner (1%, $5) delivers 91.0%. The margin is
set almost entirely by the gateway's fixed fee on small gifts, which is
why the product bundles micro-donations into one transaction allocated
across many pets, and why sponsor matching (see
`ALLOCATION_SENSITIVITY.md`: 1.0x match on top-quartile allocation
enlarges a $10k donor pool to ~$16.1k) is charged to sponsors, not
netted from donations.

Scale check (mid scenario, 3% × $10): 1,000 users → $300 gross;
10,000 → $3,000; 100,000 → $30,000/mo gross, ~$28,200 net, infra
still ≤ $30/mo including a paid backend. Infrastructure never becomes
the constraint; donor acquisition and shelter verification capacity do.

## Break-even

- **Infrastructure break-even is trivial:** ~$0.05–25/mo is covered by
  the first 1–3 donations. There is no user count at which hosting or
  inference loses money, because both are $0 marginal.
- **Real break-even is operational:** verification, payout review,
  support and compliance are human costs. At an illustrative $500/mo
  part-time operations cost, break-even needs ~$8,300/mo gross if funded
  by a transparent 6% platform fee, or ~17 premium shelter subscriptions
  at $30/mo, or one sponsor matching pool with an operations grant.
  The model deliberately does **not** hide this inside "margin":
  donation margin above is before human operations, and the funding
  source for operations must be chosen and disclosed before launch.
- **Gateway choice break-even:** below ~$7 average gift, a fixed-fee
  card gateway (2.9% + $0.30) costs >7% of gross; a percentage-only
  local rail (~1% FPX/e-wallet, assumption) is then worth more than any
  hosting optimisation by two orders of magnitude.

## Payment processing fees (assumptions, verify before launch)

| Rail | Assumed pricing | Cost on $10 gift | Cost on $5 gift | Notes |
|---|---|---:|---:|---|
| Card (Stripe-style) | 2.9% + $0.30 | $0.59 (5.9%) | $0.45 (9.0%) | International cards may add FX/cross-border fees |
| PayPal-style | ~3.49% + $0.49 | $0.84 (8.4%) | $0.66 (13.3%) | Worst for micro-gifts; avoid as default |
| FPX online banking (MY) | ~1% (often capped/fixed per txn) | ~$0.10 | ~$0.05 | Dominant Malaysian e-commerce rail; needs local gateway (e.g. Billplz/iPay88 class) |
| E-wallet / DuitNow QR (MY) | ~0.5–1.5% | $0.05–0.15 | $0.03–0.08 | Touch 'n Go / GrabPay class; QR suits share-driven giving |

Strategy: default to FPX/DuitNow for Malaysian donors (margin → ~99%),
cards for international donors, and let donors optionally cover the fee
at checkout ("add $0.59 so 100% reaches the pets"), a proven pattern
that must stay optional and un-ticked by default. All fee figures are
planning assumptions to be re-quoted with the chosen gateway; simulated
checkout in the demo charges nothing.

## Who pays, how money reaches rescuers

**Who pays**

- **Donors** fund itemised per-pet care goals via gateway checkout.
- **Sponsors** fund matching pools (recommended 1.0x on top-quartile-risk
  allocation, unlocked by community shares) and, in the operating model,
  are the intended funder of human operations via grants or premium
  shelter analytics subscriptions — so donation margin stays maximal and
  no platform cut is assumed in the tables above.
- **Shelters/rescuers pay nothing** to list; optional premium analytics
  (counterfactual profile coaching, A/B tooling) is the later revenue
  line, priced per shelter, never per donation.

**Money flow (production design)**

1. Donor checks out → gateway settles into a **segregated platform
   escrow/client account**, never operating cash. The allocation engine
   earmarks the gift across pets (risk × urgency × unfunded need, caps
   ≤35% per pet / ≤55% per shelter) and issues a public allocation
   receipt the donor can share.
2. Funds are **held until the pet's goal milestone** (e.g. vet bill,
   boarding period) is evidenced, or released on a fixed weekly payout
   cycle for verified shelters with a clean history; new rescuers start
   on milestone release with lower caps.
3. **Payout only to the verified registered bank account** of the
   shelter/rescuer (DuitNow/FPX transfer in Malaysia), with a per-pet
   ledger: amount earmarked, evidence attached, amount paid, remainder.
   Unspent earmarks (pet adopted early, goal met by others) roll to the
   shelter's next-highest-risk pet under the same caps, disclosed on the
   receipt — never silently to the platform.
4. Sponsor matching follows the identical path; sponsors receive
   aggregate impact reports, not control over individual allocations.

**Verification & fraud controls**

- Shelter/rescuer onboarding: identity (MyKad/passport for individuals,
  SSM registration for organisations), bank-account name match, physical
  location/photo evidence, and PetFinder.my listing consistency where
  applicable. Re-verification annually and on payout-detail changes
  (with cooling-off period — the classic account-takeover vector).
- Duplicate-profile detection (photo hashes, description similarity,
  bank account / phone / device overlap), per-pet and per-shelter caps,
  velocity limits for new accounts, and manual review above thresholds.
- Itemised goals only (vet estimate, boarding rate × days, food,
  transport): no open-ended "general fund" goals for unverified
  rescuers; evidence upload before milestone release; random audits.
- Popularity signals can unlock matching but can never override
  risk-weighted allocation, removing the incentive to farm shares with
  fake profiles.

**Refunds & failures**

- Before payout release: donor refund on request, minus non-recoverable
  gateway fee where the gateway does not return it (disclosed at
  checkout).
- After payout: no clawback from rescuers except proven fraud, which
  triggers account freeze, escrow hold on remaining earmarks, and
  referral; affected donors are made whole from a small fraud reserve
  funded by sponsor/operations revenue, capped and disclosed.
- Failed/duplicate charges auto-refund; chargebacks are absorbed by the
  reserve, not by shelters that acted in good faith.

## Malaysia context notes

- **Rails:** FPX and DuitNow QR/e-wallets are the default expectation for
  local giving; card-only checkout would exclude many Malaysian donors
  and cost more per ringgit. Budget in MYR for operations; the USD
  tables above convert at the prevailing rate and the conclusions are
  rate-insensitive because costs and gifts scale together.
- **Compliance to confirm before handling real funds:** charity/
  fundraising registration and state-level collection permits, whether
  the platform or partner shelters must be the registered recipient,
  tax-deductibility only via LHDN-approved institutions (do not promise
  deductions otherwise), PDPA obligations for donor/rescuer data, and
  e-money/payment licensing via a licensed gateway partner rather than
  holding funds directly. A partnership with an established Malaysian
  animal-welfare NGO as fiscal host is the lowest-risk launch path.
- **Trust design:** public per-pet ledgers and allocation receipts matter
  more than brand polish in a market where donation scams are a known
  concern; every number in this document is written to be checkable
  against the live demo and `metrics_real.json`.
