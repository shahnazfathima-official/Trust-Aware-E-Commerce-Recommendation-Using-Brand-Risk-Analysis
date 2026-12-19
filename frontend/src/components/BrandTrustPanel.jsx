/**
 * BrandTrustPanel.jsx
 * Stage 10 - admin-only brand trust card for the current session brand,
 * plus the candidate-pool brand cards.
 *
 * The trust score is ALWAYS rendered through TrustScoreBlock so the
 * confidence / zero-confidence / provisional badges cannot be dropped.
 */

import React from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { TrustScoreBlock, ConfidenceBadge } from './TrustBadges';
import { isZeroConfidence, isProvisionalRelaxation, sourceLabel, humanizeTrustText } from '../services/trustLogic';

function SourceChips({ info }) {
  if (!info || isZeroConfidence(info)) return null;
  const comp = info.components || {};
  const items = [
    { k: 'review_risk', label: 'review' },
    { k: 'sentiment_risk', label: 'sentiment' },
    { k: 'behavior_risk', label: 'behaviour' },
    { k: 'reputation_risk', label: 'reputation' },
  ];
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, marginTop: 8 }}>
      {items.map(({ k, label }) => {
        const v = comp[k];
        const present = v != null;
        const color = !present ? '#475569' : v >= 0.67 ? '#f87171' : v >= 0.33 ? '#fbbf24' : '#34d399';
        return (
          <span key={k} title={present ? `${label} risk ${Number(v).toFixed(4)}` : `${label}: not available (masked, not zero-filled)`}
            style={{
              fontSize: '0.62rem', padding: '2px 6px', borderRadius: 4, fontFamily: 'var(--font-mono)',
              background: present ? 'rgba(255,255,255,0.05)' : 'rgba(255,255,255,0.02)',
              border: `1px solid ${present ? 'rgba(255,255,255,0.08)' : 'rgba(255,255,255,0.04)'}`,
              color, textDecoration: present ? 'none' : 'line-through'
            }}>
            {label} {present ? Number(v).toFixed(2) : 'n/a'}
          </span>
        );
      })}
    </div>
  );
}

export function CurrentBrandCard({ info }) {
  if (!info) return null;
  const zero = isZeroConfidence(info);
  const provisional = isProvisionalRelaxation(info);

  return (
    <div style={{
      background: '#1e293b', borderRadius: 8, padding: 16,
      border: `1px solid ${provisional ? 'rgba(168, 85, 247, 0.4)' : zero ? 'rgba(239, 68, 68, 0.3)' : 'rgba(255, 255, 255, 0.08)'}`,
      marginBottom: 16
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
        <span style={{ fontSize: '0.8rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 600 }}>
          Current Brand
        </span>
        <span style={{
          fontSize: '0.62rem', fontWeight: 700, padding: '2px 6px', borderRadius: 4,
          background: 'rgba(99, 102, 241, 0.15)', color: '#a5b4fc'
        }}>
          {(sourceLabel(info)).toUpperCase()}
        </span>
      </div>
      <div style={{ fontSize: '1.5rem', fontWeight: 800, color: '#ffffff', textTransform: 'capitalize', marginBottom: 12 }}>
        {info.brand || info.current_brand}
      </div>

      <div style={{ marginBottom: 10 }}>
        <span style={{ fontSize: '0.75rem', color: '#9ca3af', display: 'block', marginBottom: 4 }}>Trust Score</span>
        <TrustScoreBlock info={info} size="lg" />
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, fontSize: '0.82rem' }}>
        <div>
          <span style={{ color: '#9ca3af' }}>Suspiciousness: </span>
          <strong style={{ color: '#94a3b8' }}>
            {info.suspiciousness_score != null ? Number(info.suspiciousness_score).toFixed(4) : '—'}
          </strong>
        </div>
        <div>
          <span style={{ color: '#9ca3af' }}>Penalty ψ: </span>
          <strong style={{ color: '#94a3b8' }}>
            {info.penalty_multiplier != null ? Number(info.penalty_multiplier).toFixed(2) : '—'}
          </strong>
        </div>
        <div style={{ gridColumn: 'span 2' }}>
          <span style={{ color: '#9ca3af' }}>Category: </span>
          <span style={{ color: '#cbd5e1', fontWeight: 600 }}>{info.trust_category || 'Standard Trust'}</span>
        </div>
      </div>

      <SourceChips info={info} />

      {info.interpretation && (
        <div style={{ fontSize: '0.72rem', color: '#94a3b8', marginTop: 10, lineHeight: 1.6, borderTop: '1px solid rgba(255,255,255,0.06)', paddingTop: 8 }}>
          {humanizeTrustText(info.interpretation)}
        </div>
      )}
    </div>
  );
}

export function BrandTrustCards({ cards, limit = 6 }) {
  const [showAll, setShowAll] = React.useState(false);
  if (!cards || cards.length === 0) return null;

  const shown = showAll ? cards : cards.slice(0, limit);

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <span style={{ fontSize: '0.8rem', color: '#9ca3af', fontWeight: 600, textTransform: 'uppercase' }}>
          Candidate Brands Evaluated ({cards.length})
        </span>
        {cards.length > limit && (
          <button
            onClick={() => setShowAll(!showAll)}
            style={{
              background: 'none', border: 'none', color: '#a5b4fc', cursor: 'pointer',
              fontSize: '0.72rem', display: 'inline-flex', alignItems: 'center', gap: 3, fontWeight: 600
            }}
          >
            {showAll ? <>Show less <ChevronUp size={12} /></> : <>Show all {cards.length} <ChevronDown size={12} /></>}
          </button>
        )}
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
        {shown.map((c) => {
          const zero = isZeroConfidence(c);
          const provisional = isProvisionalRelaxation(c);
          return (
            <div
              key={c.brand}
              style={{
                background: '#1e293b', padding: 10, borderRadius: 6,
                border: provisional ? '1px solid rgba(168, 85, 247, 0.35)' : '1px solid transparent'
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <strong style={{ color: '#ffffff', textTransform: 'capitalize', fontSize: '0.85rem' }}>{c.brand}</strong>
                <span
                  className={`badge ${c.risk_level === 'Low' ? 'badge-emerald' : c.risk_level === 'High' ? 'badge-rose' : 'badge-amber'}`}
                  style={{ fontSize: '0.6rem' }}
                >
                  {c.risk_level} Risk
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: '0.78rem', color: '#9ca3af' }}>Trust:</span>
                <span style={{
                  fontFamily: 'var(--font-mono)', fontWeight: 800, fontSize: '0.85rem',
                  color: zero ? '#9ca3af' : provisional ? '#d8b4fe' : c.risk_level === 'High' ? '#f87171' : c.risk_level === 'Medium' ? '#fbbf24' : '#34d399'
                }}>
                  {c.trust_score != null ? Number(c.trust_score).toFixed(4) : '—'}
                </span>
              </div>
              <div style={{ marginTop: 5 }}>
                <ConfidenceBadge confidence={c.confidence} info={c} compact />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
