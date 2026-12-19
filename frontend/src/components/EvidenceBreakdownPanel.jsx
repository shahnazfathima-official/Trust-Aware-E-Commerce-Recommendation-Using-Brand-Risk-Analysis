/**
 * EvidenceBreakdownPanel.jsx
 * Stage 10 - admin-only Model 1 evidence decomposition (multi-signal verification).
 *
 * Shows the four risk components, their reliability-proportional weights, the
 * evidence coverage, and which sources were actually available.
 *
 * Critical rule: a MISSING modality is rendered as "not available", never as
 * zero risk and never as suspicious. Missing evidence lowers confidence; it
 * never invents a risk value.
 */

import React from 'react';
import { Layers, Info, CheckCircle2, MinusCircle } from 'lucide-react';
import { ConfidenceBadge, ZeroConfidenceFallbackBadge } from './TrustBadges';
import { isZeroConfidence, sourceLabel, statusLabel } from '../services/trustLogic';

const SOURCE_META = [
  { key: 'review', label: 'Review authenticity', riskKey: 'review_risk', desc: 'Model 2 multimodal review risk' },
  { key: 'sentiment', label: 'Review sentiment', riskKey: 'sentiment_risk', desc: 'Sentiment polarity risk (1 − positivity)' },
  { key: 'behavior', label: 'Clickstream behaviour', riskKey: 'behavior_risk', desc: 'Clickstream behavioural anomaly risk' },
  { key: 'reputation', label: 'Brand reputation', riskKey: 'reputation_risk', desc: 'Prior trust prior / reputation risk' },
];

function RiskBar({ value }) {
  if (value == null) {
    return (
      <div style={{ height: 6, background: 'rgba(255,255,255,0.06)', borderRadius: 3, overflow: 'hidden' }}>
        <div style={{ width: '100%', height: '100%', backgroundImage: 'repeating-linear-gradient(45deg, rgba(148,163,184,0.25) 0 4px, transparent 4px 8px)' }} />
      </div>
    );
  }
  const pct = Math.max(0, Math.min(1, Number(value))) * 100;
  const color = value >= 0.67 ? '#f87171' : value >= 0.33 ? '#fbbf24' : '#34d399';
  return (
    <div style={{ height: 6, background: 'rgba(255,255,255,0.06)', borderRadius: 3, overflow: 'hidden' }}>
      <div style={{ width: `${pct}%`, height: '100%', background: color, transition: 'width 0.3s ease' }} />
    </div>
  );
}

export default function EvidenceBreakdownPanel({ info, evidence }) {
  if (!info) return null;

  const comp = info.components || {};
  const available = (evidence && evidence.available_sources) || null;
  const weights = (evidence && evidence.weights) || null;
  const counts = (evidence && evidence.counts) || null;
  const zero = isZeroConfidence(info);
  const coverage = info.evidence_coverage;
  // A behavioural-only score reports a single component and no coverage figure,
  // so derive the source count from the components themselves rather than
  // claiming "no evidence".
  const componentSources = [
    'review_risk', 'sentiment_risk', 'behavior_risk', 'reputation_risk'
  ].filter((k) => comp[k] != null);
  const nSources = available
    ? available.length
    : coverage != null
      ? Math.round(coverage * 4)
      : componentSources.length;
  const coverageReported = coverage != null;
  const phase1Only = info.trust_source === 'phase1';

  return (
    <div className="dash-card" style={{ marginBottom: 24 }}>
      <div className="dash-card-header">
        <div className="dash-card-title">
          <Layers size={18} color="#a78bfa" />
          <span>Trust Evidence Breakdown</span>
        </div>
        <ConfidenceBadge confidence={info.confidence} info={info} />
      </div>

      {phase1Only && (
        <div style={{
          background: 'rgba(148, 163, 184, 0.08)', border: '1px solid rgba(148, 163, 184, 0.3)',
          borderRadius: 8, padding: 12, marginBottom: 16, fontSize: '0.78rem', color: '#cbd5e1', lineHeight: 1.55
        }}>
          <strong>Behavioural score only.</strong> This brand was scored by the clickstream
          behavioural model; review and image evidence were not available, and that model does not
          report a confidence estimate. The score below is real evidence, not a safety default, but it
          is uncalibrated — treat confidence as unknown rather than high.
        </div>
      )}

      {/* Coverage summary */}
      <div
        style={{
          display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
          gap: 12, marginBottom: 18
        }}
      >
        <div style={{ background: '#1e293b', padding: 12, borderRadius: 8 }}>
          <div style={{ fontSize: '0.7rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 600 }}>Evidence Coverage</div>
          <div style={{ fontSize: '1.15rem', fontWeight: 800, color: '#e2e8f0', fontFamily: 'var(--font-mono)' }}>
            {zero ? '—' : coverageReported ? `${(coverage * 100).toFixed(0)}%` : 'not reported'}
          </div>
          <div style={{ fontSize: '0.7rem', color: '#64748b' }}>
            {zero ? 'no evidence' : nSources > 0 ? `${nSources} of 4 sources` : 'no evidence'}
          </div>
        </div>
        <div style={{ background: '#1e293b', padding: 12, borderRadius: 8 }}>
          <div style={{ fontSize: '0.7rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 600 }}>Scoring Status</div>
          <div style={{ fontSize: '0.85rem', fontWeight: 700, color: '#e2e8f0', marginTop: 4, wordBreak: 'break-word' }}>
            {statusLabel(info)}
          </div>
          <div style={{ fontSize: '0.7rem', color: '#64748b' }}>source: {sourceLabel(info)}</div>
        </div>
        <div style={{ background: '#1e293b', padding: 12, borderRadius: 8 }}>
          <div style={{ fontSize: '0.7rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 600 }}>Penalty ψ</div>
          <div style={{ fontSize: '1.15rem', fontWeight: 800, color: '#e2e8f0', fontFamily: 'var(--font-mono)' }}>
            {info.penalty_multiplier != null ? Number(info.penalty_multiplier).toFixed(2) : '—'}
          </div>
          <div style={{ fontSize: '0.7rem', color: '#64748b' }}>{info.risk_level} risk band</div>
        </div>
        {counts && (
          <div style={{ background: '#1e293b', padding: 12, borderRadius: 8 }}>
            <div style={{ fontSize: '0.7rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 600 }}>Evidence Counts</div>
            <div style={{ fontSize: '0.75rem', color: '#cbd5e1', marginTop: 4, lineHeight: 1.5 }}>
              <div>reviews: {counts.n_reviews ?? 0}</div>
              <div>with image: {counts.n_with_image ?? 0}</div>
              <div>behavior events: {counts.n_behavior_events != null ? Number(counts.n_behavior_events).toLocaleString() : '—'}</div>
            </div>
          </div>
        )}
      </div>

      {zero && (
        <div style={{
          background: 'rgba(239, 68, 68, 0.08)', border: '1px solid rgba(239, 68, 68, 0.3)',
          borderRadius: 8, padding: 12, marginBottom: 16, display: 'flex', gap: 10, alignItems: 'flex-start'
        }}>
          <Info size={16} color="#fca5a5" style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ fontSize: '0.8rem', color: '#fca5a5', lineHeight: 1.5 }}>
            <strong>No evidence decomposition available.</strong> This brand resolves to a fixed safety default
            (trust {info.trust_score != null ? Number(info.trust_score).toFixed(4) : '—'}). The number is a
            policy constant, not a measurement. <ZeroConfidenceFallbackBadge info={info} />
          </div>
        </div>
      )}

      {!zero && (
        <>
          <div style={{ fontSize: '0.75rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 700, marginBottom: 10 }}>
            Risk Components
          </div>
          <div style={{ display: 'grid', gap: 12 }}>
            {SOURCE_META.map(({ key, label, riskKey, desc }) => {
              const val = comp[riskKey];
              const isAvailable = available ? available.includes(key) : val != null;
              const weight = weights ? weights[key] : null;
              return (
                <div key={key} style={{ background: '#1e293b', padding: 12, borderRadius: 8 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      {isAvailable ? <CheckCircle2 size={14} color="#34d399" /> : <MinusCircle size={14} color="#64748b" />}
                      <span style={{ fontSize: '0.85rem', fontWeight: 700, color: isAvailable ? '#ffffff' : '#94a3b8' }}>
                        {label}
                      </span>
                    </div>
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85rem', fontWeight: 700, color: isAvailable ? '#e2e8f0' : '#64748b' }}>
                      {val != null ? Number(val).toFixed(4) : 'not available'}
                    </span>
                  </div>
                  <RiskBar value={isAvailable ? val : null} />
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 5, fontSize: '0.68rem', color: '#64748b' }}>
                    <span>{desc}</span>
                    <span>{weight != null ? `weight ${Number(weight).toFixed(3)}` : ''}</span>
                  </div>
                </div>
              );
            })}
          </div>
          <div style={{ fontSize: '0.7rem', color: '#64748b', marginTop: 12, lineHeight: 1.6 }}>
            Components are combined by reliability-proportional weights (`1 − weighted risk`). A source shown as
            <em> not available</em> is masked, not zero-filled: missing evidence lowers confidence and never makes a
            brand look suspicious.
          </div>
        </>
      )}

      {info.risk_band_changed_vs_phase1 && info.risk_band_relaxation_provisional && (
        <div style={{
          background: 'rgba(168, 85, 247, 0.08)', border: '1px solid rgba(168, 85, 247, 0.35)',
          borderRadius: 8, padding: 12, marginTop: 16, fontSize: '0.78rem', color: '#d8b4fe', lineHeight: 1.55
        }}>
          <strong>Provisional risk-band relaxation.</strong> The behavioural-only model classified this brand as{' '}
          <strong>{info.phase1_risk_level}</strong> risk; multi-signal verification lowers it to <strong>{info.risk_level}</strong>,
          which raises the ranking penalty multiplier from 0.20 to 0.75. Confidence is{' '}
          {info.confidence != null ? Number(info.confidence).toFixed(4) : 'n/a'}, below the 0.60 support bar,
          so treat the lowered band as provisional and review the underlying reviews.
        </div>
      )}
    </div>
  );
}
