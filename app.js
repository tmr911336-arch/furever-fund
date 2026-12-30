"use strict";
/* Furever Fund prototype — client-side inference + allocation.
   Logistic-regression parameters come from model_params.js.
   Optional gradient-boosting trees come from model_gb.js (exported by
   furever_fund_notebook.ipynb §6, parity-checked against scikit-learn).
   The GB model is used ONLY when window.FUREVER_USE_GB === true AND a real
   model_gb.js is present; otherwise inference falls back to logistic
   regression. index.html enables GB (parity-verified on Kaggle
   2026-12-30, max diff 2.402e-12); logistic remains the fallback. featurize() produces the shared 21-feature vector both models
   consume. No network requests. */

const MODEL = (typeof window !== "undefined" && window.FUREVER_MODEL) || null;
const MODEL_GB = (typeof window !== "undefined" && window.FUREVER_MODEL_GB) || null;
const USE_GB = typeof window !== "undefined" && window.FUREVER_USE_GB === true &&
  !!(MODEL_GB && Array.isArray(MODEL_GB.trees) && MODEL_GB.trees.length);

function featurize(pet) {
  const age = Number(pet.age_months);
  return [
    Math.log1p(age),
    pet.species === "dog" ? 1 : 0,
    pet.size === "large" ? 1 : 0,
    pet.size === "small" ? 1 : 0,
    pet.sex === "male" ? 1 : 0,
    Number(pet.breed_popularity),
    Math.min(Number(pet.photo_count), 10),
    Number(pet.photo_quality),
    Math.log1p(Number(pet.description_words)),
    Number(pet.health_issues),
    pet.special_needs ? 1 : 0,
    pet.vaccinated ? 1 : 0,
    pet.neutered ? 1 : 0,
    Math.log1p(Number(pet.days_in_shelter)),
    Number(pet.shelter_capacity_pressure),
    Math.log1p(Number(pet.fee_usd)),
    Number(pet.sociability),
    pet.good_with_kids ? 1 : 0,
    pet.dark_coat ? 1 : 0,
    age > 96 ? 1 : 0,
    age < 6 ? 1 : 0,
  ];
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, z))));
}

/* Pure-JS traversal of the exported HistGradientBoosting trees.
   Tree arrays: f feature index (-1 = leaf), t threshold, l/r child node
   indices, v leaf value, m missing(NaN)-goes-left flag. Mirrors
   gb_traverse_raw() in the notebook exactly, including the traversal
   semantics the exporter verified against scikit-learn and recorded in
   the export: gb.comparison ("<=" default, or "<" — matters when
   x == threshold, common for discrete/binary features) and
   gb.missing_go_to_left_inverted (default false).
   Thresholds/leaf values are full float precision (v3.4): rounding
   thresholds flipped x == threshold rows for discrete log features.
   Only NaN is missing; +/-Infinity compare normally, matching sklearn.
   GB was trained on the raw 21 features, so no standardization here. */
function predictGBFromFeatures(x, gb) {
  const strictLess = gb.comparison === "<";
  const missingInverted = gb.missing_go_to_left_inverted === true;
  let total = 0;
  for (const tree of gb.trees) {
    let node = 0;
    while (tree.f[node] >= 0) {
      const val = x[tree.f[node]];
      const goLeft = Number.isNaN(val)
        ? (tree.m[node] === 1) !== missingInverted
        : strictLess ? val < tree.t[node] : val <= tree.t[node];
      node = goLeft ? tree.l[node] : tree.r[node];
    }
    total += tree.v[node];
  }
  return sigmoid(gb.baseline + gb.leaf_scale * total);
}

function predictRisk(pet, model) {
  const x = featurize(pet);
  if (!model && USE_GB) return predictGBFromFeatures(x, MODEL_GB);
  const m = model || MODEL;
  let z = m.intercept;
  for (let i = 0; i < x.length; i++) {
    z += m.weights[i] * ((x[i] - m.feature_mean[i]) / m.feature_std[i]);
  }
  return sigmoid(z);
}

function riskTier(p) { return p >= 0.42 ? "high" : p >= 0.24 ? "med" : "low"; }

/* ------------------------------------------- Pawpularity photo quality */
/* Pawpularity photo checklist (notebook section 7, starter data,
   9,912 photos; Private Version 3). Honest result: the 12 binary flags
   do NOT predict the Pawpularity score (5-fold CV R2 ~ 0; mean RMSE
   20.595, ridge 20.596, GBM 20.640) - several flags are near-constant
   and the score mostly reflects image content. The exported trees in
   photo_quality_model.js (parity 7.816e-14) therefore provide only a
   weak-prior guidance estimate in the browser. IMPORTANT: this score is NOT an input with learned
   weight in the long-stay GB model above - photo_quality was constant
   (0.5) in that model's training data, so it has no splits there. It
   powers retake suggestions and display only, so a bad photo triggers
   help, never a second penalty. Ridge fallback if trees are absent. */
const PHOTO_MODEL = (typeof window !== "undefined" &&
  window.FUREVER_PHOTO_QUALITY_MODEL) || null;

/* Plain-language retake tip per factor, direction that usually helps
   (want=1 tick it, want=0 untick it), and a qualitative priority based
   on flag-score correlation (Eyes .144, Face .139, Near .122, ...).
   "Human" is ambiguous, so no directional tip. Tips are qualitative:
   the weak prior cannot support predicted-gain numbers. */
const PHOTO_TIPS = {
  "Subject Focus": { want: 1, tip: "Make the pet the clear, in-focus subject", priority: 9 },
  "Eyes":          { want: 1, tip: "Get the eyes visible, looking near the camera (treat or squeaker above the lens)", priority: 1 },
  "Face":          { want: 1, tip: "Show the face - shoot at the pet's eye level, not from above", priority: 2 },
  "Near":          { want: 1, tip: "Move closer so the pet fills most of the frame", priority: 3 },
  "Action":        { want: 1, tip: "Catch a moment of play or interaction", priority: 11 },
  "Accessory":     { want: 1, tip: "A bandana or favourite toy can add character", priority: 10 },
  "Group":         { want: 0, tip: "Use a solo portrait - group shots hide the individual pet", priority: 8 },
  "Collage":       { want: 0, tip: "Replace the collage with one clean photo", priority: 6 },
  "Occlusion":     { want: 0, tip: "Retake so nothing blocks or crops the pet (bars, hands, frame edge)", priority: 5 },
  "Info":          { want: 0, tip: "Remove text, overlays or watermarks from the photo", priority: 7 },
  "Blur":          { want: 0, tip: "Retake in brighter light and tap to focus - avoid blur", priority: 4 },
};

function predictPhotoScore(answers) {
  /* answers: array of 12 0/1 in PHOTO_MODEL.feature_names order.
     Returns predicted Pawpularity score clipped to [0, 100]. */
  if (!PHOTO_MODEL) return null;
  const g = PHOTO_MODEL.gbm_trees;
  let pred;
  if (g && Array.isArray(g.trees) && g.trees.length) {
    let total = 0;
    for (const tree of g.trees) {
      let node = 0;
      while (tree.f[node] >= 0) {
        node = answers[tree.f[node]] <= tree.t[node] ? tree.l[node] : tree.r[node];
      }
      total += tree.v[node];
    }
    pred = g.baseline + (g.leaf_scale == null ? 1 : g.leaf_scale) * total;
  } else if (PHOTO_MODEL.ridge_fallback) {
    const r = PHOTO_MODEL.ridge_fallback;
    pred = r.intercept;
    for (let i = 0; i < answers.length; i++) {
      pred += r.weights_standardized[i] *
        ((answers[i] - r.feature_mean[i]) / r.feature_std[i]);
    }
  } else return null;
  return Math.max(0, Math.min(100, pred));
}

function photoRetakeTips(answers) {
  /* Qualitative tips for weak factors, ordered by checklist priority
     (correlation-informed). No gain numbers: CV R2 ~ 0. */
  if (!PHOTO_MODEL) return [];
  const tips = [];
  PHOTO_MODEL.feature_names.forEach((key, i) => {
    const spec = PHOTO_TIPS[key];
    if (!spec || answers[i] === spec.want) return;
    tips.push({ key, tip: spec.tip, priority: spec.priority });
  });
  return tips.sort((x, y) => x.priority - y.priority).slice(0, 4);
}

/* ---------------------------------------------------------- allocation */
/* Greedy marginal-utility allocation with diminishing returns,
   per-pet cap (35% of pool) and per-shelter cap (55% of pool).
   Caps relax in a second pass only if they would strand funds;
   a pet can never receive more than its remaining need. */
function allocate(pool, pets, opts) {
  const urgentBoost = !!(opts && opts.urgentBoost);
  const active = pets
    .map((pet) => ({ pet, need: Math.max(0, pet.goal_usd - pet.raised_usd), amount: 0 }))
    .filter((e) => e.need > 0);
  if (pool <= 0 || active.length === 0) return [];
  for (const e of active) {
    const p = e.pet;
    const urgency =
      1 + (Math.min(p.days_in_shelter, 180) / 180) * 0.8 +
      (p.special_needs ? (urgentBoost ? 1.1 : 0.5) : 0) +
      p.health_issues * 0.12;
    const gap = 0.5 + e.need / Math.max(p.goal_usd, 1);
    e.weight = (0.25 + p.risk) * urgency * gap;
    e.scale = Math.max(40, e.need * 0.6);
    e.cap = Math.min(e.need, Math.max(0.35 * pool, pool / active.length));
  }
  const shelterCap = Math.max(0.55 * pool, pool / new Set(active.map((e) => e.pet.shelter)).size);
  const shelterTotals = {};
  const step = 0.25;
  let remaining = pool;

  function greedyPass(respectCaps) {
    while (remaining >= step - 1e-9) {
      let best = null, bestGain = -1;
      for (const e of active) {
        if (e.amount + step > e.need + 1e-9) continue;
        if (respectCaps && e.amount + step > e.cap + 1e-9) continue;
        if (respectCaps &&
            (shelterTotals[e.pet.shelter] || 0) + step > shelterCap + 1e-9) continue;
        const gain = e.weight *
          (Math.exp(-e.amount / e.scale) - Math.exp(-(e.amount + step) / e.scale));
        if (gain > bestGain) { bestGain = gain; best = e; }
      }
      if (!best) break;
      best.amount += step;
      shelterTotals[best.pet.shelter] = (shelterTotals[best.pet.shelter] || 0) + step;
      remaining -= step;
    }
  }
  greedyPass(true);
  if (remaining >= step) greedyPass(false); // relax fairness caps, keep need caps

  // Round to cents; push any leftover cents to the highest-weight pet with room.
  for (const e of active) e.amount = Math.round(e.amount * 100) / 100;
  let allocated = active.reduce((s, e) => s + e.amount, 0);
  let leftover = Math.round((pool - allocated) * 100) / 100;
  const byWeight = [...active].sort((a, b) => b.weight - a.weight);
  for (const e of byWeight) {
    if (leftover <= 0) break;
    const room = Math.round((e.need - e.amount) * 100) / 100;
    const add = Math.min(room, leftover);
    if (add > 0) { e.amount += add; leftover -= add; }
  }
  return active
    .filter((e) => e.amount > 0)
    .map((e) => ({
      pet: e.pet,
      amount: Math.round(e.amount * 100) / 100,
      // Simulated expected adoption-probability lift from funded care,
      // spotlighting and fee support; saturates with amount vs need.
      expectedLift: (0.10 + 0.35 * e.pet.risk) *
        (1 - Math.exp(-e.amount / (e.need * 0.7 + 30))),
    }))
    .sort((a, b) => b.amount - a.amount);
}

/* --------------------------------------------------------- sample pets */
/* Fictional sample pets (synthetic demo data, CSS/SVG visuals only). */
const SAMPLE_PETS = [
  { name: "Milo", shelter: "Hope Paws Shelter", species: "dog", age_months: 132, size: "large", sex: "male", breed_popularity: 0.22, photo_count: 2, photo_quality: 0.35, description_words: 40, health_issues: 2, special_needs: false, vaccinated: true, neutered: true, days_in_shelter: 214, shelter_capacity_pressure: 0.85, fee_usd: 50, sociability: 0.62, good_with_kids: true, dark_coat: true, goal_usd: 480, raised_usd: 90, hue: 24 },
  { name: "Luna", shelter: "Hope Paws Shelter", species: "cat", age_months: 8, size: "small", sex: "female", breed_popularity: 0.78, photo_count: 9, photo_quality: 0.92, description_words: 210, health_issues: 0, special_needs: false, vaccinated: true, neutered: true, days_in_shelter: 12, shelter_capacity_pressure: 0.85, fee_usd: 75, sociability: 0.9, good_with_kids: true, dark_coat: false, goal_usd: 220, raised_usd: 165, hue: 265 },
  { name: "Rocky", shelter: "Second Chance Rescue", species: "dog", age_months: 60, size: "large", sex: "male", breed_popularity: 0.4, photo_count: 4, photo_quality: 0.55, description_words: 90, health_issues: 1, special_needs: false, vaccinated: true, neutered: false, days_in_shelter: 96, shelter_capacity_pressure: 0.7, fee_usd: 100, sociability: 0.48, good_with_kids: false, dark_coat: true, goal_usd: 390, raised_usd: 60, hue: 205 },
  { name: "Mei", shelter: "Kucing Haven", species: "cat", age_months: 96, size: "medium", sex: "female", breed_popularity: 0.3, photo_count: 3, photo_quality: 0.45, description_words: 55, health_issues: 2, special_needs: true, vaccinated: true, neutered: true, days_in_shelter: 168, shelter_capacity_pressure: 0.6, fee_usd: 0, sociability: 0.7, good_with_kids: true, dark_coat: false, goal_usd: 520, raised_usd: 110, hue: 150 },
  { name: "Coco", shelter: "Second Chance Rescue", species: "dog", age_months: 4, size: "small", sex: "female", breed_popularity: 0.85, photo_count: 11, photo_quality: 0.95, description_words: 260, health_issues: 0, special_needs: false, vaccinated: true, neutered: false, days_in_shelter: 6, shelter_capacity_pressure: 0.7, fee_usd: 150, sociability: 0.95, good_with_kids: true, dark_coat: false, goal_usd: 200, raised_usd: 180, hue: 330 },
  { name: "Shadow", shelter: "Hope Paws Shelter", species: "cat", age_months: 36, size: "medium", sex: "male", breed_popularity: 0.35, photo_count: 2, photo_quality: 0.3, description_words: 30, health_issues: 0, special_needs: false, vaccinated: false, neutered: false, days_in_shelter: 121, shelter_capacity_pressure: 0.85, fee_usd: 25, sociability: 0.4, good_with_kids: false, dark_coat: true, goal_usd: 260, raised_usd: 25, hue: 230 },
  { name: "Aisha", shelter: "Kucing Haven", species: "cat", age_months: 24, size: "small", sex: "female", breed_popularity: 0.55, photo_count: 6, photo_quality: 0.7, description_words: 140, health_issues: 0, special_needs: false, vaccinated: true, neutered: true, days_in_shelter: 34, shelter_capacity_pressure: 0.6, fee_usd: 50, sociability: 0.8, good_with_kids: true, dark_coat: false, goal_usd: 240, raised_usd: 95, hue: 45 },
  { name: "Bruno", shelter: "Riverside Animal Home", species: "dog", age_months: 84, size: "large", sex: "male", breed_popularity: 0.28, photo_count: 3, photo_quality: 0.4, description_words: 65, health_issues: 3, special_needs: true, vaccinated: true, neutered: true, days_in_shelter: 260, shelter_capacity_pressure: 0.92, fee_usd: 0, sociability: 0.58, good_with_kids: false, dark_coat: false, goal_usd: 640, raised_usd: 130, hue: 12 },
  { name: "Pippa", shelter: "Riverside Animal Home", species: "dog", age_months: 18, size: "medium", sex: "female", breed_popularity: 0.62, photo_count: 7, photo_quality: 0.8, description_words: 175, health_issues: 0, special_needs: false, vaccinated: true, neutered: true, days_in_shelter: 21, shelter_capacity_pressure: 0.92, fee_usd: 100, sociability: 0.86, good_with_kids: true, dark_coat: false, goal_usd: 280, raised_usd: 140, hue: 95 },
  { name: "Omar", shelter: "Kucing Haven", species: "cat", age_months: 120, size: "medium", sex: "male", breed_popularity: 0.25, photo_count: 1, photo_quality: 0.28, description_words: 22, health_issues: 1, special_needs: false, vaccinated: true, neutered: true, days_in_shelter: 305, shelter_capacity_pressure: 0.6, fee_usd: 0, sociability: 0.52, good_with_kids: false, dark_coat: true, goal_usd: 380, raised_usd: 40, hue: 190 },
  { name: "Daisy", shelter: "Second Chance Rescue", species: "dog", age_months: 30, size: "medium", sex: "female", breed_popularity: 0.5, photo_count: 5, photo_quality: 0.65, description_words: 110, health_issues: 1, special_needs: false, vaccinated: true, neutered: true, days_in_shelter: 58, shelter_capacity_pressure: 0.7, fee_usd: 75, sociability: 0.74, good_with_kids: true, dark_coat: false, goal_usd: 320, raised_usd: 105, hue: 55 },
  { name: "Kopi", shelter: "Riverside Animal Home", species: "cat", age_months: 5, size: "small", sex: "male", breed_popularity: 0.45, photo_count: 4, photo_quality: 0.6, description_words: 80, health_issues: 1, special_needs: false, vaccinated: false, neutered: false, days_in_shelter: 18, shelter_capacity_pressure: 0.92, fee_usd: 25, sociability: 0.68, good_with_kids: true, dark_coat: true, goal_usd: 230, raised_usd: 55, hue: 35 },
];

/* --------------------------------------------------- recommendations */
/* Counterfactual profile fixes, ranked by predicted risk reduction per
   unit of shelter effort (points per 10 minutes of staff time), not raw
   delta alone — a 2-minute photo fix that buys 4 points beats a half-day
   vet trip that buys 5. Effort estimates are planning assumptions for
   ranking, stated in the UI; each recommendation carries the A/B test
   that would prove (or refute) its predicted effect. */
function recommendations(pet) {
  const base = pet.risk;
  const tries = [
    {
      label: "Add 3 bright, eye-level photos",
      patch: { photo_count: pet.photo_count + 3, photo_quality: Math.max(pet.photo_quality, 0.85) },
      effortMin: 2, effortTag: "2 min · phone photos",
      abTest: "Randomize eligible profiles to +3 photos vs as-is; compare inquiry rate and days-to-adoption over 60 days.",
    },
    {
      label: "Expand the story to ~150 words (personality, routine, ideal home)",
      patch: { description_words: Math.max(pet.description_words, 150) },
      effortMin: 10, effortTag: "10 min · writing",
      abTest: "A/B the long story against the short one within shelter; primary metric profile-view → inquiry conversion.",
    },
    {
      label: "Complete vaccination + neutering and badge it on the profile",
      patch: { vaccinated: true, neutered: true },
      effortMin: 240, effortTag: "half day · vet visit",
      abTest: "Stepped-wedge rollout as vet slots allow; compare adoption hazard before/after badging, stratified by risk tier.",
    },
    {
      label: "Waive or sponsor the adoption fee",
      patch: { fee_usd: 0 },
      effortMin: 5, effortTag: "5 min · sponsor ask",
      abTest: "Randomize fee-waiver badges on high-risk pets; measure inquiry lift per dollar of fee sponsored.",
    },
    {
      label: "Add a short sociability video / foster notes (raise sociability signal)",
      patch: { sociability: Math.min(1, pet.sociability + 0.25) },
      effortMin: 15, effortTag: "15 min · video + notes",
      abTest: "A/B video vs photos-only listings; track shares, inquiries and returns within 30 days of adoption.",
    },
  ];
  return tries
    .map((t) => {
      const p2 = predictRisk(Object.assign({}, pet, t.patch));
      const delta = base - p2;
      return {
        label: t.label, from: base, to: p2, delta,
        effortMin: t.effortMin, effortTag: t.effortTag, abTest: t.abTest,
        // Efficiency: predicted risk points bought per 10 minutes of effort.
        per10Min: (delta * 100) / (t.effortMin / 10),
      };
    })
    .filter((r) => r.delta > 0.005)
    .sort((a, b) => b.per10Min - a.per10Min);
}

/* ------------------------------------------------------------ cost */
function costModel(users, conversionPct, avgDonation) {
  const donors = users * (conversionPct / 100);
  const gross = donors * avgDonation;
  // Static hosting + CDN bandwidth (~0.6 MB/user/month), client-side inference.
  const hosting = users <= 20000 ? 0 : 5 + (users - 20000) / 1000 * 0.15;
  const bandwidth = users * 0.0006 * 0.09; // GB * $/GB, generous estimate
  const infra = hosting + bandwidth;
  const processing = gross * 0.029 + donors * 0.30; // card-style pricing
  const net = gross - infra - processing;
  return {
    donors, gross, infra, processing, net,
    costPer1000: (infra / users) * 1000,
    fundsPer1000: (gross / users) * 1000,
    marginPct: gross > 0 ? (net / gross) * 100 : 0,
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { featurize, predictRisk, predictGBFromFeatures, sigmoid, allocate, recommendations, costModel, SAMPLE_PETS };
}

/* --------------------------------------------------------------- UI */
if (typeof document !== "undefined") {
  const $ = (id) => document.getElementById(id);
  const money = (v) => "$" + v.toLocaleString("en-US", { maximumFractionDigits: v % 1 ? 2 : 0 });
  let pets = SAMPLE_PETS.map((p) => ({ ...p, risk: predictRisk(p) }));
  let shares = 137; const shareGoal = 200;

  function pawSVG() {
    return '<svg class="paw" viewBox="0 0 100 100" aria-hidden="true"><ellipse cx="50" cy="68" rx="24" ry="19"/>' +
      '<ellipse cx="20" cy="46" rx="10" ry="14"/><ellipse cx="40" cy="32" rx="10" ry="15"/>' +
      '<ellipse cx="62" cy="32" rx="10" ry="15"/><ellipse cx="82" cy="46" rx="10" ry="14"/></svg>';
  }

  /* Illustrated pet portrait (inline SVG, no photos / no requests).
     Deterministic per pet: species ears/muzzle, coat from dark_coat,
     backdrop hue constrained to a warm pastel range. */
  function nameHash(name) {
    let h = 0;
    for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0;
    return h;
  }
  function petArt(p) {
    const h = nameHash(p.name);
    const bgHue = 28 + (h % 5) * 38;               // warm-to-teal pastel family
    const coat = p.dark_coat ? "#453a56" : ["#e8b06a", "#d99a55", "#f0c98f", "#c98a5e"][h % 4];
    const coatDark = p.dark_coat ? "#332a44" : ["#c98a45", "#b57a3e", "#d9a862", "#a96f47"][h % 4];
    const muzzle = p.dark_coat ? "#6a5c84" : "#fff1dd";
    const ear = p.species === "cat"
      ? `<path d="M62 62 L52 22 L88 40 Z" fill="${coatDark}"/><path d="M138 62 L148 22 L112 40 Z" fill="${coatDark}"/>
         <path d="M64 54 L58 32 L80 42 Z" fill="#f4a9bc"/><path d="M136 54 L142 32 L120 42 Z" fill="#f4a9bc"/>`
      : `<ellipse cx="52" cy="78" rx="17" ry="34" fill="${coatDark}" transform="rotate(14 52 78)"/>
         <ellipse cx="148" cy="78" rx="17" ry="34" fill="${coatDark}" transform="rotate(-14 148 78)"/>`;
    const whiskers = p.species === "cat"
      ? `<g stroke="#8a7a68" stroke-width="2" stroke-linecap="round" opacity=".7">
           <path d="M38 104 L66 100"/><path d="M40 114 L66 110"/>
           <path d="M162 104 L134 100"/><path d="M160 114 L134 110"/></g>` : "";
    const patch = h % 3 === 0
      ? `<ellipse cx="128" cy="72" rx="20" ry="16" fill="${coatDark}" opacity=".55"/>` : "";
    return `<svg viewBox="0 0 200 150" role="img" aria-label="Illustrated portrait of ${p.name}">
      <rect width="200" height="150" fill="hsl(${bgHue},72%,88%)"/>
      <circle cx="168" cy="26" r="17" fill="#ffd9a0"/>
      <path d="M0 150 L0 122 Q55 100 105 118 T200 112 L200 150 Z" fill="hsl(${bgHue},45%,76%)"/>
      ${ear}
      <ellipse cx="100" cy="88" rx="52" ry="46" fill="${coat}"/>
      ${patch}
      <ellipse cx="100" cy="108" rx="27" ry="20" fill="${muzzle}"/>
      <circle cx="80" cy="82" r="6" fill="#26202e"/><circle cx="120" cy="82" r="6" fill="#26202e"/>
      <circle cx="82" cy="80" r="2" fill="#fff"/><circle cx="122" cy="80" r="2" fill="#fff"/>
      <path d="M92 102 Q100 96 108 102 Q104 112 100 112 Q96 112 92 102Z" fill="#26202e"/>
      <path d="M100 112 Q100 120 90 120 M100 112 Q100 120 110 120" stroke="#26202e"
        stroke-width="2.4" fill="none" stroke-linecap="round"/>
      <ellipse cx="64" cy="102" rx="9" ry="6" fill="#f4a9bc" opacity=".75"/>
      <ellipse cx="136" cy="102" rx="9" ry="6" fill="#f4a9bc" opacity=".75"/>
      ${whiskers}
    </svg>`;
  }

  function ageLabel(m) {
    return m < 12 ? m + " mo" : (Math.round(m / 12 * 10) / 10) + " yr";
  }

  function renderStats() {
    $("stat-pets").textContent = pets.length;
    $("stat-risk").textContent = pets.filter((p) => riskTier(p.risk) === "high").length;
    $("stat-gap").textContent = money(pets.reduce((s, p) => s + Math.max(0, p.goal_usd - p.raised_usd), 0));
    $("model-auc").textContent = (USE_GB && MODEL_GB.validation_auc ? MODEL_GB.validation_auc : MODEL.validation_auc).toFixed(3);
  }

  function renderPets() {
    $("pet-grid").innerHTML = [...pets].sort((a, b) => b.risk - a.risk).map((p) => {
      const tier = riskTier(p.risk);
      const pct = Math.min(100, (p.raised_usd / p.goal_usd) * 100);
      return `<article class="pet">
        <div class="avatar">${petArt(p)}</div>
        <h3>${p.name}</h3>
        <p class="meta">${p.species === "dog" ? "Dog" : "Cat"} · ${ageLabel(p.age_months)} · ${p.size}
          ${p.dark_coat ? "· dark coat" : ""}${p.special_needs ? " · special needs" : ""}<br>${p.shelter} · waiting ${p.days_in_shelter} days</p>
        <span class="badge ${tier}">${Math.round(p.risk * 100)}% long-stay risk</span>
        <div class="risk-meter" aria-hidden="true"><i class="${tier}" style="width:${Math.round(p.risk * 100)}%"></i></div>
        <div class="needbar"><i style="width:${pct}%"></i></div>
        <small><strong>${money(p.raised_usd)}</strong> of ${money(p.goal_usd)} care goal funded (${Math.round(pct)}%)</small>
      </article>`;
    }).join("");
  }

  const MATCH_CAP = 250;
  let lastImpact = null; // last simulated checkout, for share-copy variants

  function currentPool() {
    const amount = Number($("amount").value);
    const match = $("match").checked ? Math.min(amount, MATCH_CAP) : 0;
    const recurring = $("recurring").checked;
    return { amount, match, pool: amount + match, recurring };
  }

  function renderAllocation() {
    const { amount, match, pool, recurring } = currentPool();
    $("amount-out").textContent = money(amount) + (recurring ? " / month" : "");
    $("pool-out").textContent = money(pool) + (match ? ` (incl. ${money(match)} sponsor match)` : "") +
      (recurring ? ` per month · ${money(pool * 12)} over a year (simulated)` : "");
    // Sponsor match-unlock progress: how much of this week's match pool
    // this donation unlocks.
    const matchPct = Math.round((match / MATCH_CAP) * 100);
    $("match-bar").style.width = matchPct + "%";
    $("match-progress").setAttribute("aria-valuenow", String(matchPct));
    $("match-text").textContent = match
      ? `Your ${money(amount)} unlocks ${money(match)} of this week's ${money(MATCH_CAP)} sponsor match (${matchPct}%). ` +
        (match >= MATCH_CAP
          ? "Match fully unlocked — every extra dollar still goes to the pets."
          : `${money(MATCH_CAP - match)} of match is still on the table.`)
      : `Sponsor match is off — turn it on to unlock up to ${money(MATCH_CAP)} of matching funds.`;
    $("checkout").textContent = recurring
      ? "Simulated checkout — monthly" : "Simulated checkout";
    const rows = allocate(pool, pets, { urgentBoost: $("urgent-boost").checked });
    const max = rows.length ? rows[0].amount : 1;
    $("allocation").innerHTML = rows.length ? rows.map((r) => `
      <div class="alloc-row">
        <span class="chip" style="background:hsl(${28 + (nameHash(r.pet.name) % 5) * 38},55%,42%)">${r.pet.name[0]}</span>
        <span><strong>${r.pet.name}</strong><small>${r.pet.shelter} · ${Math.round(r.pet.risk * 100)}% risk · waiting ${r.pet.days_in_shelter}d</small></span>
        <span class="amt">${money(r.amount)}</span>
        <span class="bar"><i style="width:${(r.amount / max) * 100}%"></i></span>
      </div>`).join("")
      : `<div class="empty-state">${pawSVG()}<br>Every pet in the pool is fully funded. Add a new pet below to see the allocation engine work.</div>`;
    const lift = rows.reduce((s, r) => s + r.expectedLift, 0);
    const highShare = rows.filter((r) => riskTier(r.pet.risk) === "high")
      .reduce((s, r) => s + r.amount, 0);
    $("alloc-summary").textContent =
      `Simulated expected impact: +${lift.toFixed(2)} expected adoptions from this pool; ` +
      `${pool ? Math.round((highShare / pool) * 100) : 0}% reaches high-risk pets. ` +
      `Caps: ≤35% per pet, ≤55% per shelter.`;
    return rows;
  }

  function renderShelter() {
    const sorted = [...pets].sort((a, b) => b.risk - a.risk);
    $("shelter-table").innerHTML =
      '<div class="table-wrap"><table><thead><tr><th>Pet</th><th>Shelter</th><th>Risk</th><th>Waiting</th><th>Funding gap</th></tr></thead><tbody>' +
      sorted.map((p) => `<tr><td><strong>${p.name}</strong></td><td>${p.shelter}</td>
        <td><span class="badge ${riskTier(p.risk)}">${Math.round(p.risk * 100)}%</span></td>
        <td>${p.days_in_shelter}d</td><td>${money(Math.max(0, p.goal_usd - p.raised_usd))}</td></tr>`).join("") +
      "</tbody></table></div>";
    const focus = sorted[0];
    $("reco-title").textContent =
      `Recommendations for ${focus.name} (highest risk, ${Math.round(focus.risk * 100)}%) — ranked by risk reduction per effort`;
    const recos = recommendations(focus);
    $("recommendations").innerHTML = recos.length ? recos.map((r, i) =>
      `<div class="reco">
         <span class="reco-rank" aria-label="Rank ${i + 1}">${i + 1}</span>
         <div class="reco-body"><strong>${r.label}</strong>
           <span class="effort-tag">${r.effortTag}</span><br>
           Predicted long-stay risk <strong>${Math.round(r.from * 100)}% → ${Math.round(r.to * 100)}%</strong>
           <span class="fineprint">(model counterfactual, before/after)</span>
           <span class="reco-meter" aria-hidden="true">
             <i class="from" style="width:${Math.round(r.from * 100)}%"></i>
             <i class="to" style="width:${Math.round(r.to * 100)}%"></i></span>
           <span class="reco-ab"><strong>Prove it:</strong> ${r.abTest}</span>
         </div>
         <div class="delta"><strong>−${(r.delta * 100).toFixed(1)} pts</strong>
           <span>${r.per10Min.toFixed(1)} pts / 10 min effort</span></div>
       </div>`).join("")
      : "<p>No profile fix moves the needle — this pet mainly needs funding and spotlighting.</p>";
  }

  function renderSpotlight() {
    const need = (p) => p.risk * (1 + Math.min(p.days_in_shelter, 300) / 300) *
      Math.max(0, p.goal_usd - p.raised_usd);
    const star = [...pets].sort((a, b) => need(b) - need(a))[0];
    $("spotlight-body").innerHTML =
      `<div class="spotlight-flex">
         <div class="avatar">${petArt(star)}</div>
         <div class="spot-copy">
           <p class="spot-name">Meet ${star.name}</p>
           <p class="spot-meta">${star.shelter} · ${star.species === "dog" ? "Dog" : "Cat"}, ${ageLabel(star.age_months)}
             ${star.special_needs ? "· special needs" : ""}</p>
           <span class="badge ${riskTier(star.risk)}">${Math.round(star.risk * 100)}% long-stay risk</span>
           <p class="spot-meta" style="margin-top:.6rem">Waiting <strong>${star.days_in_shelter} days</strong> ·
             <strong>${money(Math.max(0, star.goal_usd - star.raised_usd))}</strong> of care still needed.
             Chosen by need score — risk × urgency × funding gap — never by votes.</p>
         </div>
       </div>`;
    $("spotlight-bar").style.width = Math.min(100, (shares / shareGoal) * 100) + "%";
    $("spotlight-progress").setAttribute("aria-valuenow",
      String(Math.round(Math.min(100, (shares / shareGoal) * 100))));
    $("spotlight-text").textContent =
      `${shares}/${shareGoal} community shares — at ${shareGoal}, a sponsor unlocks a $500 matching pool for high-risk pets.`;
  }

  function renderCost() {
    const users = Number($("users").value), conv = Number($("conv").value), avg = Number($("avg").value);
    $("users-out").textContent = users.toLocaleString();
    $("conv-out").textContent = conv + "%";
    $("avg-out").textContent = money(avg);
    const c = costModel(users, conv, avg);
    $("cost-output").innerHTML = `<table>
      <tr><td>Donors / month</td><td>${Math.round(c.donors).toLocaleString()}</td></tr>
      <tr><td>Gross funds raised / month</td><td>${money(Math.round(c.gross))}</td></tr>
      <tr><td>Hosting + bandwidth + inference</td><td>${money(Math.round(c.infra * 100) / 100)}</td></tr>
      <tr><td>Payment processing (2.9% + $0.30)</td><td>${money(Math.round(c.processing))}</td></tr>
      <tr><td>Net to shelters / month</td><td>${money(Math.round(c.net))}</td></tr>
      <tr><td>Infra cost per 1,000 active users</td><td>$${c.costPer1000.toFixed(3)}</td></tr>
      <tr><td>Funds raised per 1,000 active users</td><td>${money(Math.round(c.fundsPer1000))}</td></tr>
      <tr><td>Margin after all variable costs</td><td>${c.marginPct.toFixed(1)}%</td></tr>
    </table>`;
  }

  function renderAll() { renderStats(); renderPets(); renderAllocation(); renderShelter(); renderSpotlight(); renderCost(); }

  ["amount", "match", "urgent-boost", "recurring"].forEach((id) =>
    $(id).addEventListener("input", renderAllocation));
  ["users", "conv", "avg"].forEach((id) =>
    $(id).addEventListener("input", renderCost));

  /* Share-copy variants for the impact card: same facts, three voices.
     All keep the simulated-payment disclosure. */
  function impactCopy(variant) {
    const d = lastImpact;
    if (!d) return "";
    const per = d.recurring ? " every month" : "";
    if (variant === "data") {
      return `Long-stay risk, not cuteness, split my ${money(d.pool)}${per} across ${d.count} shelter pets ` +
        `(most to ${d.names}). Model: gradient boosting, AUC 0.799 on 14,993 PetFinder.my profiles; ` +
        `fairness caps ≤35% per pet, ≤55% per shelter. Expected impact +${d.lift.toFixed(2)} adoptions. ` +
        `(Simulated payment — prototype.)`;
    }
    if (variant === "short") {
      return `${money(d.pool)}${per} → ${d.count} overlooked shelter pets, routed by need. ` +
        `Need decides. Not cuteness. (Simulated — prototype.)`;
    }
    return `I routed ${money(d.pool)} (${money(d.amount)} mine${d.match ? " + sponsor match" : ""})${per} ` +
      `to ${d.count} overlooked shelter pets — most to ${d.names}, the ones who wait longest. ` +
      `Expected impact: +${d.lift.toFixed(2)} adoptions. (Simulated payment — prototype.)`;
  }

  function setImpactVariant(variant) {
    $("impact-text").textContent = impactCopy(variant);
    document.querySelectorAll(".variant-btn").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.variant === variant)));
    $("copy-done").textContent = "";
  }

  document.querySelectorAll(".variant-btn").forEach((b) =>
    b.addEventListener("click", () => setImpactVariant(b.dataset.variant)));

  $("checkout").addEventListener("click", () => {
    const { amount, match, pool, recurring } = currentPool();
    const rows = allocate(pool, pets, { urgentBoost: $("urgent-boost").checked });
    // Simulated settlement: mark funds as raised so the pool visibly changes.
    // (Recurring is simulated too: only this month's pool is applied.)
    for (const r of rows) r.pet.raised_usd = Math.min(r.pet.goal_usd, r.pet.raised_usd + r.amount);
    lastImpact = {
      amount, match, pool, recurring,
      count: rows.length,
      names: rows.slice(0, 3).map((r) => r.pet.name).join(", "),
      lift: rows.reduce((s, r) => s + r.expectedLift, 0),
    };
    setImpactVariant("heartfelt");
    $("impact-card").hidden = false;
    renderAll();
  });

  $("copy-impact").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("impact-text").textContent + " #AIFurGood #FureverFund");
      $("copy-done").textContent = "Copied.";
    } catch (e) { $("copy-done").textContent = "Copy failed — select the text manually."; }
  });

  $("share-spotlight").addEventListener("click", () => {
    shares = Math.min(shareGoal, shares + 7);
    renderSpotlight();
  });

  $("pet-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const f = new FormData(ev.target);
    const num = (k) => Number(f.get(k));
    const pet = {
      name: String(f.get("name")).trim() || "New pet",
      shelter: String(f.get("shelter")).trim() || "Independent rescuer",
      species: f.get("species"), age_months: num("age_months"), size: f.get("size"),
      sex: f.get("sex"), breed_popularity: num("breed_popularity"),
      photo_count: num("photo_count"), photo_quality: num("photo_quality"),
      description_words: num("description_words"), health_issues: num("health_issues"),
      special_needs: !!f.get("special_needs"), vaccinated: !!f.get("vaccinated"),
      neutered: !!f.get("neutered"), days_in_shelter: num("days_in_shelter"),
      shelter_capacity_pressure: 0.75, fee_usd: num("fee_usd"),
      sociability: num("sociability"), good_with_kids: !!f.get("good_with_kids"),
      dark_coat: !!f.get("dark_coat"), goal_usd: num("goal_usd"), raised_usd: 0,
      hue: Math.floor(Math.random() * 360),
    };
    pet.risk = predictRisk(pet);
    pets.push(pet);
    $("form-result").textContent =
      `${pet.name} scored ${Math.round(pet.risk * 100)}% long-stay risk (${riskTier(pet.risk)}), ` +
      `photo guidance estimate ~${Math.round(pet.photo_quality * 100)}/100 (weak prior, guidance only) ` +
      `and joined the allocation pool — scroll up to see the donation split change.`;
    renderAll();
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.getElementById("donate").scrollIntoView(
      { behavior: reduceMotion ? "auto" : "smooth" });
  });

  /* Photo checklist (add-pet flow): render the 12 plain-language
     questions from the model export, score live, show retake tips.
     The computed photo_quality is stored on the pet for display; it
     does not move the long-stay risk score (constant in training). */
  (function initPhotoChecklist() {
    const box = document.getElementById("photo-checklist");
    if (!box || !PHOTO_MODEL) return;
    const defaults = { "Face": 1, "Near": 1 };
    box.innerHTML = PHOTO_MODEL.checklist.map((item, i) =>
      `<label class="check"><input type="checkbox" name="paw_${i}"` +
      `${defaults[item.key] ? " checked" : ""}> ${item.question}</label>`).join("");
    const update = () => {
      const answers = PHOTO_MODEL.checklist.map((_, i) =>
        box.querySelector(`input[name="paw_${i}"]`).checked ? 1 : 0);
      const score = predictPhotoScore(answers);
      const hidden = document.querySelector('input[name="photo_quality"]');
      if (hidden && score != null) hidden.value = (score / 100).toFixed(3);
      $("photo-quality-result").textContent = score == null
        ? "Photo guidance estimate unavailable - suggestions only."
        : `Photo guidance estimate: ~${score.toFixed(0)}/100 (weak prior - the ` +
          `checklist flags barely predict photo popularity, CV R\u00b2\u22480; ` +
          `qualitative retake guidance only, not part of the long-stay risk score).`;
      const tips = photoRetakeTips(answers);
      $("photo-retake-tips").innerHTML = tips.length
        ? tips.map((t) => `<li>${t.tip}</li>`).join("")
        : "<li>This photo already ticks the helpful boxes - nice shot.</li>";
    };
    box.addEventListener("change", update);
    update();
  })();

  renderAll();
}
