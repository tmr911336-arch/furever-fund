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
function recommendations(pet) {
  const base = pet.risk;
  const tries = [
    ["Add 3 bright, eye-level photos", { photo_count: pet.photo_count + 3, photo_quality: Math.max(pet.photo_quality, 0.85) }],
    ["Expand the story to ~150 words (personality, routine, ideal home)", { description_words: Math.max(pet.description_words, 150) }],
    ["Complete vaccination + neutering and badge it on the profile", { vaccinated: true, neutered: true }],
    ["Waive or sponsor the adoption fee", { fee_usd: 0 }],
    ["Add a short sociability video / foster notes (raise sociability signal)", { sociability: Math.min(1, pet.sociability + 0.25) }],
  ];
  return tries
    .map(([label, patch]) => {
      const p2 = predictRisk(Object.assign({}, pet, patch));
      return { label, from: base, to: p2, delta: base - p2 };
    })
    .filter((r) => r.delta > 0.005)
    .sort((a, b) => b.delta - a.delta);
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

  function currentPool() {
    const amount = Number($("amount").value);
    const match = $("match").checked ? Math.min(amount, 250) : 0;
    return { amount, match, pool: amount + match };
  }

  function renderAllocation() {
    const { amount, match, pool } = currentPool();
    $("amount-out").textContent = money(amount);
    $("pool-out").textContent = money(pool) + (match ? ` (incl. ${money(match)} sponsor match)` : "");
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
    $("reco-title").textContent = `Recommendations for ${focus.name} (highest risk)`;
    const recos = recommendations(focus);
    $("recommendations").innerHTML = recos.length ? recos.map((r) =>
      `<div class="reco"><div><strong>${r.label}</strong><br>
       Predicted long-stay risk ${Math.round(r.from * 100)}% → ${Math.round(r.to * 100)}%
       <span class="fineprint">(model counterfactual)</span></div>
       <div class="delta"><strong>−${Math.round(r.delta * 100)} pts</strong><span>risk reduction</span></div></div>`).join("")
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

  ["amount", "match", "urgent-boost"].forEach((id) =>
    $(id).addEventListener("input", renderAllocation));
  ["users", "conv", "avg"].forEach((id) =>
    $(id).addEventListener("input", renderCost));

  $("checkout").addEventListener("click", () => {
    const { amount, pool } = currentPool();
    const rows = allocate(pool, pets, { urgentBoost: $("urgent-boost").checked });
    // Simulated settlement: mark funds as raised so the pool visibly changes.
    for (const r of rows) r.pet.raised_usd = Math.min(r.pet.goal_usd, r.pet.raised_usd + r.amount);
    const names = rows.slice(0, 3).map((r) => r.pet.name).join(", ");
    const lift = rows.reduce((s, r) => s + r.expectedLift, 0);
    $("impact-text").textContent =
      `I routed ${money(pool)} (${money(amount)} mine + sponsor match) to ${rows.length} overlooked shelter pets — ` +
      `most to ${names}. Expected impact: +${lift.toFixed(2)} adoptions. (Simulated payment — prototype.)`;
    $("impact-card").hidden = false;
    $("copy-done").textContent = "";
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
      `${pet.name} scored ${Math.round(pet.risk * 100)}% long-stay risk (${riskTier(pet.risk)}) ` +
      `and joined the allocation pool — scroll up to see the donation split change.`;
    renderAll();
    document.getElementById("donate").scrollIntoView({ behavior: "smooth" });
  });

  renderAll();
}
