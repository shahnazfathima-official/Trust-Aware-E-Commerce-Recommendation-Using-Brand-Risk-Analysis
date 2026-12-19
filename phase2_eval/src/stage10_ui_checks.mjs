// ============================================================
// phase2_eval/src/stage10_ui_checks.mjs
// Node-side Stage 10 gate checks.
//
// Invoked by phase2_eval/src/stage10_gate.py with:
//   node stage10_ui_checks.mjs <payloads.json> <out.json>
//
// Checks:
//   1. Badge-decision predicates (services/trustLogic.js) are correct for a
//      Phase II brand, a Phase I-only brand, an unknown brand, and the
//      provisional-relaxation case (oppo/lg) / well-supported case (huggies).
//   2. The offline mock registry in services/api.js matches the live backend
//      (no stale values that would make an offline demo lie).
//   3. Storefront files contain zero ML terminology and never import an
//      admin-only trust component.
//   4. Required admin component markers exist, and the old score-only colour
//      threshold / hardcoded candidate-brand values are gone from DashboardPage.
//   5. The production bundle contains all mandatory badge strings.
// ============================================================

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [, , payloadPath, outPath] = process.argv;
if (!payloadPath || !outPath) {
  console.error('usage: node stage10_ui_checks.mjs <payloads.json> <out.json>');
  process.exit(2);
}

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const SRC = path.join(REPO_ROOT, 'frontend', 'src');
const DIST = path.join(REPO_ROOT, 'frontend', 'dist');

const payloads = JSON.parse(fs.readFileSync(payloadPath, 'utf-8'));
const results = { checks: {}, details: {} };
const failures = [];

function check(name, ok, detail) {
  results.checks[name] = Boolean(ok);
  if (detail !== undefined) results.details[name] = detail;
  if (!ok) failures.push(name);
}

// ---------- 1. badge predicates ----------
const logic = await import(pathToFileURL(path.join(SRC, 'services', 'trustLogic.js')).href);
const { isZeroConfidence, isConfidenceUnavailable, isLowConfidence, isProvisionalRelaxation, confidenceBand } = logic;

const decisions = {};
for (const [key, info] of Object.entries(payloads.cases)) {
  decisions[key] = {
    zero: isZeroConfidence(info),
    band: confidenceBand(info),
    unreported: isConfidenceUnavailable(info),
    low: isLowConfidence(info),
    provisional: isProvisionalRelaxation(info),
  };
}
results.details.decisions = decisions;

const expect = (key, field, want) => {
  const got = decisions[key]?.[field];
  check(`predicate_${key}_${field}`, got === want, { got, want });
};

// Phase II brands
expect('phase2_epson', 'zero', false);
expect('phase2_epson', 'band', 'low');          // 0.2494 < 0.35
expect('phase2_epson', 'unreported', false);
expect('phase2_epson', 'provisional', false);
expect('phase2_canon', 'zero', false);
expect('phase2_canon', 'band', 'moderate');     // 0.4342 >= 0.35, < 0.60
expect('phase2_canon', 'low', false);
expect('phase2_canon', 'unreported', false);
// Stage 9: provisional relaxation (oppo / lg) and well-supported relaxation (huggies)
expect('phase2_oppo', 'zero', false);
expect('phase2_oppo', 'provisional', true);
expect('phase2_lg', 'provisional', true);
expect('phase2_huggies', 'provisional', false);
// Phase I-only (simulated: Phase II table absent)
expect('phase1_canon', 'zero', false);
expect('phase1_canon', 'band', 'unreported');
expect('phase1_canon', 'unreported', true);
expect('phase1_canon', 'provisional', false);
// Unknown brand -> fixed safety fallback
expect('unknown_live', 'zero', true);
expect('unknown_live', 'band', 'zero');
expect('unknown_live', 'unreported', false);
// Insufficient-evidence fallback
expect('fallback_acase', 'zero', true);
expect('fallback_acase', 'band', 'zero');

// ---------- 2. offline mock registry parity ----------
const apiSrc = fs.readFileSync(path.join(SRC, 'services', 'api.js'), 'utf-8');
const startMarker = 'export const BRAND_TRUST_REGISTRY = ';
const endMarker = '\nexport function getBrandTrustInfo';
const start = apiSrc.indexOf(startMarker);
const end = apiSrc.indexOf(endMarker, start);
if (start < 0 || end < 0) {
  check('mock_registry_present', false);
} else {
  check('mock_registry_present', true);
  const literal = apiSrc.slice(start + startMarker.length, end).trim().replace(/;$/, '');
  const registry = Function(`"use strict"; return (${literal});`)();

  const FIELDS = [
    'brand', 'trust_score', 'suspiciousness_score', 'risk_level', 'trust_category',
    'penalty_multiplier', 'confidence', 'evidence_coverage', 'scoring_status',
    'trust_source', 'low_confidence', 'components', 'phase1_risk_level',
    'risk_band_changed_vs_phase1', 'risk_band_relaxation_provisional', 'interpretation',
  ];
  const same = (a, b) => {
    if (a == null && b == null) return true;
    if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b) < 1e-9;
    if (typeof a === 'object' && typeof b === 'object' && a && b) {
      const ka = Object.keys(a).sort(), kb = Object.keys(b).sort();
      return ka.join(',') === kb.join(',') && ka.every((k) => same(a[k], b[k]));
    }
    return a === b;
  };

  let compared = 0;
  const stale = [];
  for (const [brandName, mock] of Object.entries(registry)) {
    const live = payloads.liveBrands[brandName];
    if (!live) { stale.push({ brand: brandName, missing_live_payload: true }); continue; }
    compared++;
    const diffs = FIELDS.filter((f) => !same(mock[f], live[f]));
    if (diffs.length) {
      stale.push({ brand: brandName, fields: diffs.map((f) => ({ field: f, mock: mock[f], live: live[f] })) });
    }
  }
  check('mock_registry_matches_backend', stale.length === 0, { compared, stale });
  results.details.mock_registry_brands = Object.keys(registry);
}

// ---------- 3. storefront terminology scan ----------
const STOREFRONT_FILES = [
  'pages/StorePage.jsx',
  'components/ProductCard.jsx',
  'components/ProductDetailModal.jsx',
  'components/RecommendationShelf.jsx',
  'components/CartDrawer.jsx',
  'components/CheckoutModal.jsx',
  'components/OrderConfirmationModal.jsx',
  'components/Navbar.jsx',
  'context/AppContext.jsx',
];
const BANNED = [
  'trust', 'confidence', 'risk level', 'penalty', 'scoring',
  'authenticity', 'multimodal', 'model 1', 'model 2', 'suspicious', 'calibrat',
];
const ADMIN_IMPORTS = [
  'TrustBadges', 'BrandTrustPanel', 'EvidenceBreakdownPanel',
  'ReviewAuthenticityPanel', 'trustLogic', 'DashboardPage',
];
const termHits = [];
const adminImportHits = [];
for (const rel of STOREFRONT_FILES) {
  const text = fs.readFileSync(path.join(SRC, rel), 'utf-8');
  const lower = text.toLowerCase();
  for (const term of BANNED) {
    if (lower.includes(term)) termHits.push({ file: rel, term });
  }
  const importLines = text.split('\n').filter((l) => /^\s*import\b/.test(l)).join('\n');
  for (const comp of ADMIN_IMPORTS) {
    if (importLines.includes(comp)) adminImportHits.push({ file: rel, import: comp });
  }
}
check('storefront_free_of_ml_terminology', termHits.length === 0, { files: STOREFRONT_FILES.length, hits: termHits });
check('storefront_no_admin_component_imports', adminImportHits.length === 0, { hits: adminImportHits });

// ---------- 4. admin component markers ----------
const readSrc = (rel) => fs.readFileSync(path.join(SRC, rel), 'utf-8');
const markers = {
  'components/TrustBadges.jsx': ['ConfidenceBadge', 'ZeroConfidenceFallbackBadge', 'ProvisionalRelaxationBadge', 'TrustScoreBlock'],
  'components/EvidenceBreakdownPanel.jsx': ['review_risk', 'sentiment_risk', 'behavior_risk', 'reputation_risk', 'evidence_coverage'],
  'components/ReviewAuthenticityPanel.jsx': ['review_risk', 'review_confidence', 'top_signal', 'has_image', 'has_text', 'image_missing', 'text_missing'],
  'pages/DashboardPage.jsx': ['EvidenceBreakdownPanel', 'ReviewAuthenticityPanel', 'TrustScoreBlock', 'brand_trust_cards', 'CurrentBrandCard'],
  'services/api.js': ['getBrandTrustDetail', 'getProductReviews', 'confidence', 'low_confidence', 'evidence_coverage'],
};
const missingMarkers = [];
for (const [rel, tokens] of Object.entries(markers)) {
  const text = readSrc(rel);
  for (const tok of tokens) if (!text.includes(tok)) missingMarkers.push({ file: rel, missing: tok });
}
check('admin_component_markers_present', missingMarkers.length === 0, { missing: missingMarkers });

const dash = readSrc('pages/DashboardPage.jsx');
const hardcodedGone = !/0\.9107|0\.7579|0\.6679|0\.7500/.test(dash) && !dash.includes('Xerox');
check('dashboard_hardcoded_brands_removed', hardcodedGone, {
  remaining: ['0.9107', '0.7579', '0.6679', '0.7500', 'Xerox'].filter((t) => dash.includes(t)),
});
const rawThresholdGone = !/trust_score\s*>=\s*0\.7/.test(dash);
check('dashboard_no_score_only_colour_threshold', rawThresholdGone);

// ---------- 5. production bundle contains mandatory badge strings ----------
const assetsDir = path.join(DIST, 'assets');
let bundleText = '';
if (fs.existsSync(assetsDir)) {
  for (const f of fs.readdirSync(assetsDir)) {
    if (f.endsWith('.js')) bundleText += fs.readFileSync(path.join(assetsDir, f), 'utf-8');
  }
}
const bundleMarkers = [
  'ZERO CONFIDENCE',
  'Safety default',
  'Confidence not reported',
  'PROVISIONAL',
  'Trust Evidence Breakdown',
  'Review Authenticity Evidence',
  'Evidence Coverage',
  'No review-authenticity sample matched this brand.',
];
const bundleMissing = bundleMarkers.filter((m) => !bundleText.includes(m));
check('bundle_contains_badge_strings', bundleText.length > 0 && bundleMissing.length === 0, {
  bundle_bytes: bundleText.length,
  missing: bundleMissing,
});

// ---------- summary ----------
results.failed_checks = failures;
results.pass = failures.length === 0;
fs.writeFileSync(outPath, JSON.stringify(results, null, 2), 'utf-8');
console.log(JSON.stringify({ pass: results.pass, checks: results.checks, failed: failures }));
process.exit(results.pass ? 0 : 1);
