#!/usr/bin/env python3
"""
Furever Fund — long-stay risk model training.

DATA HONESTY: This script generates a clearly-labeled SYNTHETIC dataset.
No live PetFinder.my data is scraped or used, and no competition data is
included. The synthetic generator encodes plausible domain effects
(older, larger, dark-coated, special-needs and poorly photographed pets
wait longer) plus nonlinear interactions and noise, so the pipeline,
validation and allocation logic can be built and tested end to end.
After registering for the Kaggle competition and accepting its rules,
replace `generate_synthetic()` with the permitted historical PetFinder
dataset (see the notebook's "swap in real data" section) and re-run.

Model: L2-regularized logistic regression implemented in pure NumPy
(no scikit-learn dependency), standardized features, gradient descent.
Exports model.json + model_params.js; the web app's JavaScript inference
uses exactly these parameters and the same feature transforms.
"""

import csv
import json
import math
import os

import numpy as np

SEED = 20261230
N_ROWS = 6000
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- features
# Feature order is part of the model contract: app.js mirrors this exactly.
FEATURE_NAMES = [
    "log_age_months",
    "is_dog",
    "size_large",
    "size_small",
    "is_male",
    "breed_popularity",
    "photo_count_capped",
    "photo_quality",
    "log_description_words",
    "health_issues",
    "special_needs",
    "vaccinated",
    "neutered",
    "log_days_in_shelter",
    "shelter_capacity_pressure",
    "log_fee_usd",
    "sociability",
    "good_with_kids",
    "dark_coat",
    "senior",
    "young_puppy_kitten",
]


def featurize(pet: dict) -> list:
    """Raw pet dict -> feature vector. Mirrored 1:1 in app.js `featurize`."""
    age = float(pet["age_months"])
    return [
        math.log1p(age),
        1.0 if pet["species"] == "dog" else 0.0,
        1.0 if pet["size"] == "large" else 0.0,
        1.0 if pet["size"] == "small" else 0.0,
        1.0 if pet["sex"] == "male" else 0.0,
        float(pet["breed_popularity"]),
        min(float(pet["photo_count"]), 10.0),
        float(pet["photo_quality"]),
        math.log1p(float(pet["description_words"])),
        float(pet["health_issues"]),
        1.0 if pet["special_needs"] else 0.0,
        1.0 if pet["vaccinated"] else 0.0,
        1.0 if pet["neutered"] else 0.0,
        math.log1p(float(pet["days_in_shelter"])),
        float(pet["shelter_capacity_pressure"]),
        math.log1p(float(pet["fee_usd"])),
        float(pet["sociability"]),
        1.0 if pet["good_with_kids"] else 0.0,
        1.0 if pet["dark_coat"] else 0.0,
        1.0 if age > 96 else 0.0,
        1.0 if age < 6 else 0.0,
    ]


# ------------------------------------------------------- synthetic generator
def generate_synthetic(n=N_ROWS, seed=SEED):
    """Generate synthetic shelter pets with a long-stay (>90 day) label.

    The latent score uses plausible main effects plus interactions
    (age x large size, photo quality with diminishing returns, senior
    special-needs compounding) so a linear model is good but imperfect,
    which makes validation and error analysis meaningful.
    """
    rng = np.random.default_rng(seed)
    pets = []
    for _ in range(n):
        species = "dog" if rng.random() < 0.62 else "cat"
        # Age: mixture of young / adult / senior.
        u = rng.random()
        if u < 0.35:
            age = float(rng.integers(2, 12))
        elif u < 0.85:
            age = float(rng.integers(12, 84))
        else:
            age = float(rng.integers(84, 180))
        size = rng.choice(
            ["small", "medium", "large"],
            p=[0.30, 0.42, 0.28] if species == "dog" else [0.55, 0.40, 0.05],
        )
        pet = {
            "species": species,
            "age_months": age,
            "size": str(size),
            "sex": "male" if rng.random() < 0.5 else "female",
            "breed_popularity": float(np.clip(rng.beta(2.0, 3.0), 0, 1)),
            "photo_count": int(np.clip(rng.poisson(4.0), 0, 14)),
            "photo_quality": float(np.clip(rng.beta(3.0, 2.5), 0, 1)),
            "description_words": int(np.clip(rng.gamma(2.2, 28.0), 0, 320)),
            "health_issues": int(np.clip(rng.poisson(0.55), 0, 4)),
            "special_needs": bool(rng.random() < 0.09),
            "vaccinated": bool(rng.random() < 0.82),
            "neutered": bool(rng.random() < 0.74),
            "days_in_shelter": int(np.clip(rng.gamma(1.7, 26.0), 0, 420)),
            "shelter_capacity_pressure": float(np.clip(rng.beta(3.2, 2.2), 0, 1)),
            "fee_usd": float(rng.choice([0, 25, 50, 75, 100, 150, 200],
                                         p=[0.14, 0.18, 0.26, 0.18, 0.13, 0.07, 0.04])),
            "sociability": float(np.clip(rng.beta(3.4, 2.2), 0, 1)),
            "good_with_kids": bool(rng.random() < 0.58),
            "dark_coat": bool(rng.random() < 0.34),
        }
        # Latent long-stay propensity (logit scale).
        z = -1.20
        z += 0.55 * math.log1p(age) / math.log1p(180) * 2.2
        z += 0.42 if species == "dog" and size == "large" else 0.0
        z += 0.30 if size == "large" else (-0.22 if size == "small" else 0.0)
        z += -0.95 * pet["breed_popularity"]
        z += -0.16 * min(pet["photo_count"], 6)          # diminishing returns
        z += -0.85 * pet["photo_quality"] ** 1.5
        z += -0.34 * math.log1p(pet["description_words"]) / math.log1p(320) * 2
        z += 0.38 * pet["health_issues"]
        z += 0.95 if pet["special_needs"] else 0.0
        z += 0.55 if pet["special_needs"] and age > 96 else 0.0  # interaction
        z += -0.30 if pet["vaccinated"] else 0.0
        z += -0.26 if pet["neutered"] else 0.0
        z += 0.62 * math.log1p(pet["days_in_shelter"]) / math.log1p(420) * 2
        z += 0.45 * pet["shelter_capacity_pressure"]
        z += 0.20 * math.log1p(pet["fee_usd"]) / math.log1p(200) * 2
        z += -0.80 * pet["sociability"]
        z += -0.28 if pet["good_with_kids"] else 0.0
        z += 0.34 if pet["dark_coat"] else 0.0            # "black pet syndrome"
        z += 0.65 if age > 96 else 0.0
        z += -0.85 if age < 6 else 0.0
        z += rng.normal(0, 0.40)                          # unobserved factors
        p_true = 1.0 / (1.0 + math.exp(-z))
        pet["long_stay"] = int(rng.random() < p_true)
        pet["p_true_synthetic"] = round(p_true, 4)  # generator only; never a feature
        pets.append(pet)
    return pets


# ------------------------------------------------------------------- model
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def train_logistic(X, y, l2=1.0, lr=0.25, epochs=2500):
    """Full-batch gradient descent on standardized features."""
    n, d = X.shape
    w = np.zeros(d)
    b = math.log(max(y.mean(), 1e-6) / max(1 - y.mean(), 1e-6))
    for epoch in range(epochs):
        p = sigmoid(X @ w + b)
        grad_w = X.T @ (p - y) / n + (l2 / n) * w
        grad_b = float(np.mean(p - y))
        step = lr / (1.0 + epoch / 900.0)
        w -= step * grad_w
        b -= step * grad_b
    return w, b


def auc(y, scores):
    """Rank-based AUC with tie handling."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks for ties.
    s = np.asarray(scores)[order]
    i = 0
    sorted_ranks = ranks[order]
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            sorted_ranks[i:j + 1] = sorted_ranks[i:j + 1].mean()
        i = j + 1
    ranks[order] = sorted_ranks
    pos, neg = y == 1, y == 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


def metrics(y, p):
    eps = 1e-12
    p_clip = np.clip(p, eps, 1 - eps)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "auc": round(auc(y, p), 4),
        "log_loss": round(float(-np.mean(y * np.log(p_clip)
                                          + (1 - y) * np.log(1 - p_clip))), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "accuracy": round(float(np.mean(pred == y)), 4),
        "precision_at_0.5": round(tp / max(tp + fp, 1), 4),
        "recall_at_0.5": round(tp / max(tp + fn, 1), 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def calibration(y, p, bins=10):
    rows = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (p >= lo) & (p < hi if i < bins - 1 else p <= hi)
        if mask.sum() >= 20:
            rows.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "n": int(mask.sum()),
                "mean_predicted": round(float(p[mask].mean()), 3),
                "observed_rate": round(float(y[mask].mean()), 3),
            })
    return rows


def main():
    pets = generate_synthetic()
    X = np.array([featurize(p) for p in pets], dtype=float)
    y = np.array([p["long_stay"] for p in pets], dtype=float)

    rng = np.random.default_rng(SEED + 1)
    idx = rng.permutation(len(pets))
    n_train, n_val = int(0.70 * len(pets)), int(0.15 * len(pets))
    tr, va, te = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

    mean, std = X[tr].mean(axis=0), X[tr].std(axis=0)
    std[std == 0] = 1.0
    Xs = (X - mean) / std

    w, b = train_logistic(Xs[tr], y[tr])
    p_val = sigmoid(Xs[va] @ w + b)
    p_test = sigmoid(Xs[te] @ w + b)

    # Baselines: prevalence-only and a naive age+days heuristic.
    prev = float(y[tr].mean())
    base_val = metrics(y[va], np.full(len(va), prev))
    heuristic = (np.array([pets[i]["age_months"] for i in va]) / 180.0
                 + np.array([pets[i]["days_in_shelter"] for i in va]) / 420.0)
    heur_auc = round(auc(y[va], heuristic), 4)

    # Subgroup error analysis on the test split.
    subgroups = {}
    test_pets = [pets[i] for i in te]
    for name, mask in {
        "dogs": np.array([p["species"] == "dog" for p in test_pets]),
        "cats": np.array([p["species"] == "cat" for p in test_pets]),
        "seniors_age_gt_96m": np.array([p["age_months"] > 96 for p in test_pets]),
        "special_needs": np.array([p["special_needs"] for p in test_pets]),
        "dark_coat": np.array([p["dark_coat"] for p in test_pets]),
        "few_photos_le_2": np.array([p["photo_count"] <= 2 for p in test_pets]),
    }.items():
        if mask.sum() >= 40 and len(np.unique(y[te][mask])) == 2:
            m = metrics(y[te][mask], p_test[mask])
            subgroups[name] = {"n": int(mask.sum()),
                               "prevalence": round(float(y[te][mask].mean()), 3),
                               "auc": m["auc"], "brier": m["brier"]}

    report = {
        "data": "SYNTHETIC (generated by train_model.py, seed %d); "
                "no PetFinder.my or competition data used" % SEED,
        "n_rows": len(pets),
        "prevalence_long_stay": round(float(y.mean()), 4),
        "split": {"train": int(len(tr)), "validation": int(len(va)),
                  "test": int(len(te))},
        "model": "L2 logistic regression (pure NumPy), standardized features",
        "validation": metrics(y[va], p_val),
        "test": metrics(y[te], p_test),
        "baseline_prevalence_validation": base_val,
        "baseline_heuristic_age_days_auc_validation": heur_auc,
        "calibration_test": calibration(y[te], p_test),
        "subgroups_test": subgroups,
        "coefficients_standardized": {
            name: round(float(c), 4) for name, c in zip(FEATURE_NAMES, w)
        },
        "intercept": round(float(b), 4),
    }

    model = {
        "model_type": "logistic_regression",
        "target": "P(long stay > 90 days)",
        "data_note": report["data"],
        "feature_names": FEATURE_NAMES,
        "feature_mean": [round(float(v), 6) for v in mean],
        "feature_std": [round(float(v), 6) for v in std],
        "weights": [round(float(v), 6) for v in w],
        "intercept": round(float(b), 6),
        "validation_auc": report["validation"]["auc"],
        "test_auc": report["test"]["auc"],
    }

    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "synthetic_pets.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pets[0].keys()))
        writer.writeheader()
        writer.writerows(pets)
    with open(os.path.join(HERE, "model.json"), "w") as f:
        json.dump(model, f, indent=2)
    with open(os.path.join(HERE, "model_params.js"), "w") as f:
        f.write("// Generated by train_model.py — do not edit by hand.\n")
        f.write("window.FUREVER_MODEL = " + json.dumps(model) + ";\n")
    with open(os.path.join(HERE, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
