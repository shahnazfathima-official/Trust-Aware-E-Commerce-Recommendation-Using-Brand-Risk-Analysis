/**
 * trustLogic.js
 * Stage 10 - pure predicates behind the admin trust badges.
 *
 * Kept free of JSX so the Stage 10 gate can unit-test the decision rules with
 * real backend payloads. Every admin trust display routes its badge decisions
 * through these functions, so the three safety constraints cannot drift apart.
 *
 * Constraints (from Stage 8 / Stage 9):
 *  1. A trust score is never rendered without a confidence statement.
 *  2. A fallback score (fixed policy constant) always carries the
 *     zero-confidence badge.
 *  3. A multi-signal risk-band relaxation below the support bar always carries the
 *     provisional badge.
 */

export const CONFIDENCE_MIN = 0.35;          // mirrors PHASE2_MIN_CONFIDENCE_THRESHOLD
export const RELAXATION_SUPPORT_MIN = 0.60;  // mirrors PHASE2_RELAXATION_SUPPORT_CONFIDENCE

export const FALLBACK_STATUSES = [
  'unbranded_fallback',
  'insufficient_evidence_fallback',
];

/**
 * True only when the score is a fixed safety constant with no supporting
 * evidence at all. A behavioural-only score has real evidence and a null
 * confidence, so it must NOT be reported as zero confidence.
 */
export function isZeroConfidence(info) {
  if (!info) return false;
  const source = info.trust_source || info.scoring_status;
  if (source === 'fallback') return true;
  if (FALLBACK_STATUSES.includes(info.scoring_status)) return true;
  if (info.confidence === 0) return true;
  return false;
}

/**
 * A real, evidence-backed score whose confidence was simply not estimated
 * (the behavioural-only path). Rendered as "confidence not reported",
 * never as zero confidence and never with an invented number.
 */
export function isConfidenceUnavailable(info) {
  if (!info) return false;
  if (isZeroConfidence(info)) return false;
  return info.confidence == null;
}

export function isLowConfidence(info) {
  if (!info || info.confidence == null) return false;
  return info.confidence < CONFIDENCE_MIN;
}

/**
 * Multi-signal verification lowered this brand's risk band versus the
 * behavioural-only model, and confidence is
 * below the support bar. Stage 9 finding: `oppo` and `lg` fall in this class.
 */
export function isProvisionalRelaxation(info) {
  if (!info) return false;
  if (info.risk_band_relaxation_provisional === true) return true;
  // Defensive derivation when only the audit fields are present.
  const p1 = info.phase1_risk_level;
  const now = info.risk_level;
  if (!p1 || !now) return false;
  const relaxed =
    (p1 === 'High' && now !== 'High') ||
    (p1 === 'Medium' && now === 'Low');
  return Boolean(relaxed && info.confidence != null && info.confidence < RELAXATION_SUPPORT_MIN);
}

/**
 * Human-readable confidence band, used for the badge label and tooltip.
 * Returns 'zero' | 'unreported' | 'low' | 'moderate' | 'strong'.
 */
export function confidenceBand(info) {
  if (isZeroConfidence(info)) return 'zero';
  if (!info || info.confidence == null) return 'unreported';
  const c = Number(info.confidence);
  if (c < CONFIDENCE_MIN) return 'low';
  if (c < RELAXATION_SUPPORT_MIN) return 'moderate';
  return 'strong';
}

/**
 * Display labels for the backend's `trust_source` / `scoring_status` values.
 * The response contract keeps its original machine values; only the wording
 * shown to an operator is mapped here.
 */
const SOURCE_LABELS = {
  phase2: 'Multi-signal verified',
  phase1: 'Behavioural only',
  fallback: 'Safety fallback',
};

const STATUS_LABELS = {
  phase2_scored: 'multi-signal scored',
  scored: 'behavioural only',
  unbranded_fallback: 'unbranded fallback',
  insufficient_evidence_fallback: 'insufficient-evidence fallback',
};

export function sourceLabel(info) {
  const source = (info && (info.trust_source || info.scoring_status)) || 'unknown';
  return SOURCE_LABELS[source] || String(source).replace(/_/g, ' ');
}

export function statusLabel(info) {
  const status = info && info.scoring_status;
  if (!status) return '—';
  return STATUS_LABELS[status] || String(status).replace(/_/g, ' ');
}

/**
 * Rewrites the backend's evidence sentences into operator-facing wording.
 * The frozen sentence (e.g. "Phase II trust 0.911 …") is left untouched in the
 * payload so it still matches the artifacts; only the rendered copy changes.
 */
export function humanizeTrustText(text) {
  if (!text) return text;
  return String(text)
    .replace(/Phase I behavioural trust only/gi, 'Clickstream-behavioural trust only')
    .replace(/no Phase I behavioral record/gi, 'no clickstream-behaviour record')
    .replace(/^Phase II trust/gi, 'Multi-signal verified trust')
    .replace(/Phase II and Phase I agree on the/gi, 'The multi-signal and behavioural-only models agree on the')
    .replace(/vs Phase I/gi, 'vs behavioural-only')
    .replace(/Phase II/gi, 'Multi-signal verification')
    .replace(/Phase I/gi, 'behavioural-only');
}

export const TRUST_UI_THRESHOLDS = {
  CONFIDENCE_MIN,
  RELAXATION_SUPPORT_MIN,
};
