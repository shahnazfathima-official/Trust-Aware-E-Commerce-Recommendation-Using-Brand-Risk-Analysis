/**
 * TrustBadges.jsx
 * Stage 10 - additive, admin-only UI primitives.
 *
 * Safety constraints carried from Stage 8 / Stage 9:
 *  1. A trust score is NEVER rendered without its confidence beside it.
 *  2. A zero-confidence fallback (the standard 0.75 / 0.50 safety default)
 *     ALWAYS renders the zero-confidence badge.
 *  3. A provisional risk-band relaxation (multi-signal verification moves a
 *     behavioural-only High brand down to Medium at low confidence) ALWAYS renders the provisional badge.
 *
 * Decision rules live in services/trustLogic.js so they are unit-testable.
 * All copy here is admin-facing. Never import this into storefront components.
 */

import React from 'react';
import { AlertTriangle, ShieldAlert, ShieldQuestion, Info } from 'lucide-react';
import {
  isZeroConfidence,
  isProvisionalRelaxation,
  confidenceBand,
  TRUST_UI_THRESHOLDS,
} from '../services/trustLogic';

const CONFIDENCE_MIN = TRUST_UI_THRESHOLDS.CONFIDENCE_MIN;
const RELAXATION_SUPPORT_MIN = TRUST_UI_THRESHOLDS.RELAXATION_SUPPORT_MIN;

/**
 * ConfidenceBadge — always shown next to a trust score.
 * Renders confidence as a percentage with an explicit band label, never
 * silently omitted.
 */
export function ConfidenceBadge({ confidence, info, compact = false }) {
  const merged = { ...(info || {}), confidence: confidence != null ? confidence : (info || {}).confidence };
  const band = confidenceBand(merged);

  if (band === 'zero') {
    return (
      <span
        className="badge badge-zero-confidence"
        title="No evidence supports this trust score. Treat it as a safety default, not a validated estimate."
        style={{
          display: 'inline-flex', alignItems: 'center', gap: 4,
          background: 'rgba(239, 68, 68, 0.16)', color: '#fca5a5',
          border: '1px solid rgba(239, 68, 68, 0.45)', fontWeight: 700
        }}
      >
        <ShieldAlert size={12} />
        {compact ? 'zero conf' : 'ZERO CONFIDENCE'}
      </span>
    );
  }

  // Honest "unknown" state: evidence exists, but no confidence was estimated.
  if (band === 'unreported') {
    return (
      <span
        className="badge badge-confidence-unreported"
        title="This score is backed by evidence, but a confidence estimate was not reported for this source. Treat it as uncalibrated."
        style={{
          display: 'inline-flex', alignItems: 'center', gap: 4,
          background: 'rgba(148, 163, 184, 0.14)', color: '#cbd5e1',
          border: '1px solid rgba(148, 163, 184, 0.4)', fontWeight: 700
        }}
      >
        <ShieldQuestion size={12} />
        {compact ? 'conf n/r' : 'Confidence not reported'}
      </span>
    );
  }

  const c = Number(merged.confidence);
  const pct = (c * 100).toFixed(0);
  const low = band === 'low';
  const moderate = band === 'moderate';
  const style = low
    ? { background: 'rgba(245, 158, 11, 0.16)', color: '#fcd34d', border: '1px solid rgba(245, 158, 11, 0.45)' }
    : moderate
      ? { background: 'rgba(56, 189, 248, 0.14)', color: '#7dd3fc', border: '1px solid rgba(56, 189, 248, 0.4)' }
      : { background: 'rgba(16, 185, 129, 0.14)', color: '#6ee7b7', border: '1px solid rgba(16, 185, 129, 0.4)' };

  return (
    <span
      className={`badge ${low ? 'badge-low-confidence' : 'badge-confidence'}`}
      style={{ display: 'inline-flex', alignItems: 'center', gap: 4, fontWeight: 700, ...style }}
      title={`Confidence ${c.toFixed(4)} — ${low
        ? `below the ${CONFIDENCE_MIN} admission threshold; treat as weak evidence`
        : moderate ? 'moderate evidence' : 'strong evidence'}`}
    >
      <ShieldQuestion size={12} />
      {compact ? `conf ${pct}%` : `Confidence ${pct}%`}
      {low && <span style={{ opacity: 0.9 }}>· low</span>}
    </span>
  );
}

/**
 * ZeroConfidenceFallbackBadge — explicit marker for a fixed safety default.
 * Must never be hidden.
 */
export function ZeroConfidenceFallbackBadge({ info, compact = false }) {
  if (!isZeroConfidence(info)) return null;
  return (
    <span
      className="badge badge-zero-confidence"
      title="Standard safety fallback: this score is a fixed default, not an estimate from evidence."
      style={{
        display: 'inline-flex', alignItems: 'center', gap: 5,
        background: 'rgba(239, 68, 68, 0.16)', color: '#fca5a5',
        border: '1px solid rgba(239, 68, 68, 0.45)', fontWeight: 700
      }}
    >
      <AlertTriangle size={12} />
      {compact ? 'Safety default · 0 confidence' : 'Safety default · zero confidence'}
    </span>
  );
}

/**
 * ProvisionalRelaxationBadge — Stage 9 finding: multi-signal verification can relax a
 * behavioural-only High risk band (penalty 0.2 -> 0.75) on marginal confidence. Surface it.
 */
export function ProvisionalRelaxationBadge({ info }) {
  if (!isProvisionalRelaxation(info)) return null;
  const from = info.phase1_risk_level || '?';
  const to = info.risk_level || '?';
  const conf = info.confidence != null ? `${(Number(info.confidence) * 100).toFixed(0)}%` : 'n/a';
  return (
    <span
      className="badge badge-provisional"
      title={`Multi-signal verification lowered this brand's risk band from ${from} to ${to} on confidence ${conf}, below the ${(RELAXATION_SUPPORT_MIN * 100).toFixed(0)}% support bar. Treat the lower band as provisional.`}
      style={{
        display: 'inline-flex', alignItems: 'center', gap: 5,
        background: 'rgba(168, 85, 247, 0.18)', color: '#d8b4fe',
        border: '1px solid rgba(168, 85, 247, 0.5)', fontWeight: 700
      }}
    >
      <Info size={12} />
      PROVISIONAL · risk band {from} → {to} · conf {conf}
    </span>
  );
}

/**
 * TrustScoreBlock — the canonical rendering of a trust score + mandatory
 * badges. Any admin trust display should use this so the constraints hold.
 */
export function TrustScoreBlock({ info, size = 'md' }) {
  if (!info) return null;
  const score = info.trust_score;
  const sizeMap = { sm: '0.9rem', md: '1.25rem', lg: '1.5rem', xl: '2rem' };
  const zero = isZeroConfidence(info);
  const provisional = isProvisionalRelaxation(info);
  const color = zero
    ? '#9ca3af'
    : provisional
      ? '#d8b4fe'
      : info.risk_level === 'High'
        ? '#f87171'
        : info.risk_level === 'Medium'
          ? '#fbbf24'
          : '#34d399';

  return (
    <span style={{ display: 'inline-flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
      <strong
        className="trust-score-value"
        style={{ color, fontFamily: 'var(--font-mono)', fontSize: sizeMap[size] || sizeMap.md, fontWeight: 800 }}
      >
        {score != null ? Number(score).toFixed(4) : '—'}
      </strong>
      {/* Exactly one confidence badge: the fallback marker when the score is a
          policy constant, otherwise the confidence estimate (or "not reported"). */}
      {zero
        ? <ZeroConfidenceFallbackBadge info={info} compact={size === 'sm'} />
        : <ConfidenceBadge confidence={info.confidence} info={info} compact={size === 'sm'} />}
      <ProvisionalRelaxationBadge info={info} />
    </span>
  );
}

export { TRUST_UI_THRESHOLDS };
