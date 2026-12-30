#!/usr/bin/env python3
"""Allocation sensitivity analysis for Furever Fund (mechanism simulation).

WHAT THIS IS
------------
A synthetic-population simulation of the allocation *mechanism*: how the
fairness caps (per-pet / per-shelter), the risk exponent, sponsor matching,
and pool size affect where money lands. The synthetic risk distribution is
calibrated to the real GBM calibration deciles in metrics_real.json
(14,993 real starter profiles, long-stay prevalence 0.2799, GBM OOF
AUC 0.7991), so the risk mix resembles the real population.

WHAT THIS IS NOT
----------------
It is NOT evidence of real fundraising lift. The "expected lift index"
uses assumed response curves (concave / convex / threshold) precisely to
show which conclusions survive across assumptions and which do not. The
real-data allocation check remains the one in metrics_real.json
($10,000 pool: 35.73% to top-risk quartile vs 25.0% equal, 23.09%
popularity; assumed-curve lift index 8.291 vs 7.664 / 7.553).

Run:  python3 allocation_sensitivity.py
Pure numpy, deterministic seeds, no external data.
"""

import numpy as np

# GBM calibration deciles from metrics_real.json (mean predicted per decile).
GB_DECILE_MEAN_PREDICTED = np.array(
    [0.024, 0.0614, 0.1088, 0.1652, 0.223, 0.2855, 0.3616, 0.4512, 0.5553, 0.696]
)
PREVALENCE = 0.2799  # real long-stay prevalence (AdoptionSpeed == 4)

N_PETS = 2000
N_SHELTERS = 120
SEEDS = range(20)


def make_population(rng, n_pets=N_PETS, n_shelters=N_SHELTERS):
    """Synthetic pets: risk ~ GB calibration deciles, need/urgency/popularity."""
    decile = rng.integers(0, 10, n_pets)
    risk = np.clip(rng.normal(GB_DECILE_MEAN_PREDICTED[decile], 0.03), 0.001, 0.98)
    # Shelter sizes are unequal: a few large shelters, many small rescuers.
    shelter_w = rng.lognormal(0.0, 1.0, n_shelters)
    shelter = rng.choice(n_shelters, n_pets, p=shelter_w / shelter_w.sum())
    # Unfunded care need (USD): lognormal, higher for high-risk pets.
    need = rng.lognormal(np.log(70) + 0.8 * risk, 0.7)
    # Urgency: days waiting, correlated with risk (normalised 0..1).
    days = np.clip(rng.normal(30 + 240 * risk, 45), 1, 720)
    urgency = days / days.max()
    # Popularity (shares/views): anti-correlated with risk, as in reality
    # the cutest/youngest profiles attract attention first.
    popularity = np.clip(rng.normal(1.0 - risk, 0.25), 0.01, None)
    return risk, shelter, need, urgency, popularity


def allocate(weights, pool, shelter, pet_cap_frac, shelter_cap_frac, need, n_shelters=N_SHELTERS):
    """Proportional allocation with iterative cap-and-redistribute.

    Caps: per-pet <= pet_cap_frac * pool, per-shelter <= shelter_cap_frac
    * pool, and never more than a pet's unfunded need. Leftover that cannot
    be placed under the caps is reported (returned unallocated).
    """
    alloc = np.zeros_like(weights, dtype=float)
    active = weights > 0
    remaining = float(pool)
    pet_cap = pet_cap_frac * pool
    shelter_cap = shelter_cap_frac * pool
    for _ in range(200):
        if remaining <= 1e-9 or not active.any():
            break
        w = np.where(active, weights, 0.0)
        if w.sum() <= 0:
            break
        proposed = alloc + remaining * w / w.sum()
        # Enforce caps.
        capped = np.minimum(proposed, np.minimum(pet_cap, need))
        # Shelter cap: scale down over-cap shelters proportionally.
        for s in range(n_shelters):
            idx = shelter == s
            total = capped[idx].sum()
            if total > shelter_cap and total > 0:
                capped[idx] *= shelter_cap / total
        placed = capped.sum() - alloc.sum()
        alloc = capped
        remaining -= placed
        # Freeze pets at a cap; keep redistributing to the rest.
        at_cap = (alloc >= np.minimum(pet_cap, need) - 1e-9)
        shelter_totals = np.array([alloc[shelter == s].sum() for s in range(n_shelters)])
        in_full_shelter = shelter_totals[shelter] >= shelter_cap - 1e-9
        new_active = active & ~at_cap & ~in_full_shelter
        if placed <= 1e-9 or (new_active == active).all():
            active = new_active
            if placed <= 1e-9:
                break
        active = new_active
    return alloc, remaining


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) @ x) / (n * x.sum()) - (n + 1) / n)


def lift_index(risk, alloc, need, curve):
    """Assumed-response expected-lift index (arbitrary units, comparative).

    Funding a pet covers fraction alloc/need of its care goal; the chance
    that funding converts to an adoption outcome is assumed proportional
    to risk (funding a pet that would be adopted anyway adds little).
    """
    frac = np.clip(alloc / need, 0, 1)
    if curve == "concave":
        resp = np.sqrt(frac)
    elif curve == "convex":
        resp = frac ** 2
    elif curve == "threshold":
        resp = (frac >= 0.5).astype(float)
    else:
        raise ValueError(curve)
    return float(np.sum(risk * resp))


def run_scenario(pet_cap=0.35, shelter_cap=0.55, exponent=1.0,
                 matching=0.0, pool=10_000.0, mode="furever",
                 n_pets=N_PETS, n_shelters=N_SHELTERS):
    """Average metrics over seeds. Matching: sponsor adds `matching` x the
    amount allocated to top-quartile-risk pets, redistributed by the same
    weights (so matching amplifies the mechanism, caps still apply to the
    enlarged total)."""
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(10_000 + seed)
        risk, shelter, need, urgency, popularity = make_population(rng, n_pets, n_shelters)
        top_q = risk >= np.quantile(risk, 0.75)
        if mode == "equal":
            weights = np.ones(n_pets)
        elif mode == "popularity":
            weights = popularity
        else:
            weights = (risk ** exponent) * (0.5 + urgency) * np.sqrt(need / need.mean())
        alloc, unalloc = allocate(weights, pool, shelter, pet_cap, shelter_cap, need, n_shelters)
        if matching > 0 and mode == "furever":
            bonus = matching * alloc[top_q].sum()
            total = pool + bonus
            alloc, unalloc = allocate(weights, total, shelter, pet_cap, shelter_cap, need, n_shelters)
            pool_eff = total
        else:
            pool_eff = pool
        shelter_totals = np.array([alloc[shelter == s].sum() for s in range(n_shelters)])
        rows.append({
            "share_top_q": alloc[top_q].sum() / alloc.sum() if alloc.sum() else 0,
            "gini": gini(alloc),
            "floor_top_q_p10": float(np.quantile(alloc[top_q], 0.10)),
            "pct_funded": float((alloc > 0.01).mean()),
            "max_pet_share": alloc.max() / pool_eff,
            "max_shelter_share": shelter_totals.max() / pool_eff,
            "unallocated_frac": unalloc / pool_eff,
            "lift_concave": lift_index(risk, alloc, need, "concave"),
            "lift_convex": lift_index(risk, alloc, need, "convex"),
            "lift_threshold": lift_index(risk, alloc, need, "threshold"),
            "pool_eff": pool_eff,
        })
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def main():
    print("# Allocation sensitivity — raw output")
    print(f"\nSynthetic population: {N_PETS} pets, {N_SHELTERS} shelters, "
          f"{len(list(SEEDS))} seeds averaged. Risk calibrated to GBM deciles "
          f"(mean predicted {GB_DECILE_MEAN_PREDICTED.mean():.3f} vs real "
          f"prevalence {PREVALENCE}). Mechanism simulation only — not proof "
          f"of real fundraising lift.\n")

    base = run_scenario()
    equal = run_scenario(mode="equal")
    pop = run_scenario(mode="popularity")
    print("## Baselines (pool $10,000, caps 35%/55%, exponent 1)\n")
    print(table(
        ["Mode", "Share to top-risk quartile", "Gini", "Lift concave",
         "Lift convex", "Lift threshold"],
        [[name, pct(m["share_top_q"]), f"{m['gini']:.3f}",
          f"{m['lift_concave']:.2f}", f"{m['lift_convex']:.2f}",
          f"{m['lift_threshold']:.2f}"]
         for name, m in [("Equal", equal), ("Popularity", pop),
                         ("Furever (base)", base)]]))

    print("\n## Fairness caps (exponent 1, pool $10,000)\n")
    rows = []
    for pet_cap in (0.20, 0.35, 0.50):
        for shelter_cap in (0.40, 0.55, 0.70):
            m = run_scenario(pet_cap=pet_cap, shelter_cap=shelter_cap)
            rows.append([pct(pet_cap, 0), pct(shelter_cap, 0),
                         pct(m["share_top_q"]), f"{m['gini']:.3f}",
                         pct(m["max_pet_share"]), pct(m["max_shelter_share"]),
                         f"${m['floor_top_q_p10']:.2f}", pct(m["unallocated_frac"], 2)])
    print(table(["Pet cap", "Shelter cap", "Share top-Q", "Gini",
                 "Max pet", "Max shelter", "Top-Q floor (p10)", "Unallocated"], rows))

    print("\n## Risk exponent (caps 35%/55%, pool $10,000)\n")
    rows = []
    for e in (0.5, 1.0, 1.5, 2.0):
        m = run_scenario(exponent=e)
        rows.append([e, pct(m["share_top_q"]), f"{m['gini']:.3f}",
                     f"${m['floor_top_q_p10']:.2f}", pct(m["pct_funded"]),
                     f"{m['lift_concave']:.2f}", f"{m['lift_convex']:.2f}",
                     f"{m['lift_threshold']:.2f}"])
    print(table(["Exponent", "Share top-Q", "Gini", "Top-Q floor (p10)",
                 "Pets funded", "Lift concave", "Lift convex", "Lift threshold"], rows))

    print("\n## Sponsor matching (caps 35%/55%, exponent 1, donor pool $10,000)\n")
    rows = []
    for match in (0.0, 0.5, 1.0, 2.0):
        m = run_scenario(matching=match)
        rows.append([f"{match:.1f}x", f"${m['pool_eff']:,.0f}",
                     pct(m["share_top_q"]), f"${m['floor_top_q_p10']:.2f}",
                     f"{m['lift_concave']:.2f}", f"{m['lift_threshold']:.2f}"])
    print(table(["Match on top-Q allocation", "Effective pool", "Share top-Q",
                 "Top-Q floor (p10)", "Lift concave", "Lift threshold"], rows))

    print("\n## Pool size (caps 35%/55%, exponent 1)\n")
    rows = []
    for pool in (100, 1_000, 10_000, 100_000):
        m = run_scenario(pool=float(pool))
        rows.append([f"${pool:,}", pct(m["share_top_q"]), f"{m['gini']:.3f}",
                     f"${m['floor_top_q_p10']:.2f}", pct(m["pct_funded"]),
                     pct(m["unallocated_frac"], 2)])
    print(table(["Pool", "Share top-Q", "Gini", "Top-Q floor (p10)",
                 "Pets funded", "Unallocated (need-capped)"], rows))

    print("\n## Weekly spotlight pool (24 pets, 6 shelters, pool $500) — where caps bind\n")
    print("At platform scale (2,000 pets) the 35%/55% caps never bind "
          "(max pet 0.4% of pool). Caps are a small-pool / viral-pet guardrail:\n")
    rows = []
    for pet_cap in (0.20, 0.35, 0.50, 1.00):
        for shelter_cap in (0.40, 0.55, 0.70, 1.00):
            if pet_cap == 1.00 and shelter_cap != 1.00:
                continue
            m = run_scenario(pet_cap=pet_cap, shelter_cap=shelter_cap, pool=500.0,
                             n_pets=24, n_shelters=6)
            rows.append([pct(pet_cap, 0) if pet_cap < 1 else "none",
                         pct(shelter_cap, 0) if shelter_cap < 1 else "none",
                         pct(m["share_top_q"]), f"{m['gini']:.3f}",
                         pct(m["max_pet_share"]), pct(m["max_shelter_share"]),
                         f"${m['floor_top_q_p10']:.2f}",
                         f"{m['lift_concave']:.2f}", f"{m['lift_threshold']:.2f}"])
    print(table(["Pet cap", "Shelter cap", "Share top-Q", "Gini", "Max pet",
                 "Max shelter", "Top-Q floor (p10)", "Lift concave",
                 "Lift threshold"], rows))

    print("\n## Response-curve robustness: lift index by mode\n")
    print("Ranking of modes under each assumed curve (higher = better):")
    for curve in ("concave", "convex", "threshold"):
        vals = {name: m[f"lift_{curve}"] for name, m in
                [("equal", equal), ("popularity", pop), ("furever", base)]}
        ranking = " > ".join(sorted(vals, key=vals.get, reverse=True))
        print(f"- {curve}: {ranking}  " +
              ", ".join(f"{k}={v:.2f}" for k, v in vals.items()))


if __name__ == "__main__":
    main()
