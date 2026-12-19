/**
 * ReviewAuthenticityPanel.jsx
 * Stage 10 - admin-only Model 2 multimodal review-authenticity sample.
 *
 * Served from a precomputed CSV via /api/products/{id}/reviews. No live
 * inference. Each review shows authenticity risk, confidence, the dominant
 * signal, and explicit modality presence.
 *
 * Rule: a missing modality is shown as "no image" / "no text", never as a
 * suspicious finding, and a brand with no matched sample shows an explicit
 * empty state rather than a blank table or a fabricated result.
 */

import React, { useState } from 'react';
import { MessageSquare, ImageOff, AlertTriangle, CheckCircle2, HelpCircle, FileSearch } from 'lucide-react';

const FLAG_THRESHOLD = 0.60;

function riskColor(r) {
  if (r == null) return '#94a3b8';
  if (r >= FLAG_THRESHOLD) return '#f87171';
  if (r >= 0.33) return '#fbbf24';
  return '#34d399';
}

function SignalLabel({ signal }) {
  const map = {
    consistent_low_risk: 'consistent · low risk',
    rating_sentiment_gap: 'rating/sentiment gap',
    text_authenticity: 'text authenticity',
    image_reuse: 'image reuse',
    low_text_image_match: 'text/image mismatch',
  };
  const flagged = ['rating_sentiment_gap', 'text_authenticity', 'image_reuse', 'low_text_image_match'].includes(signal);
  return (
    <span style={{
      fontSize: '0.68rem', fontWeight: 700, padding: '2px 6px', borderRadius: 4,
      background: flagged ? 'rgba(248, 113, 113, 0.14)' : 'rgba(52, 211, 153, 0.12)',
      color: flagged ? '#fca5a5' : '#6ee7b7'
    }}>
      {map[signal] || signal}
    </span>
  );
}

export default function ReviewAuthenticityPanel({ data, loading = false, productTitle, productId }) {
  const [expanded, setExpanded] = useState(null);

  if (loading) {
    return (
      <div className="dash-card" style={{ marginBottom: 24 }}>
        <div className="dash-card-header">
          <div className="dash-card-title">
            <MessageSquare size={18} color="#38bdf8" />
            <span>Review Authenticity Evidence</span>
          </div>
        </div>
        <div style={{ padding: 20, textAlign: 'center', color: '#64748b', fontSize: '0.85rem' }}>
          Loading review sample…
        </div>
      </div>
    );
  }

  const available = data && data.available;
  const reviews = (data && data.reviews) || [];
  const modality = (data && data.modality) || {};

  return (
    <div className="dash-card" style={{ marginBottom: 24 }}>
      <div className="dash-card-header">
        <div className="dash-card-title">
          <MessageSquare size={18} color="#38bdf8" />
          <span>Review Authenticity Evidence</span>
        </div>
        {available && (
          <span className="badge badge-cyan" style={{ fontSize: '0.68rem' }}>
            {data.n_reviews_sampled} sampled · {data.n_flagged} flagged
          </span>
        )}
      </div>

      {(productTitle || productId) && (
        <div style={{ fontSize: '0.72rem', color: '#64748b', marginBottom: 12 }}>
          Sample for product {productId != null ? `#${productId}` : ''}
          {data?.brand ? ` · brand ${data.brand}` : ''}
          {productTitle ? ` — ${productTitle}` : ''}
        </div>
      )}

      {!available ? (
        <div style={{ padding: '20px 16px', display: 'flex', gap: 12, alignItems: 'flex-start' }}>
          <FileSearch size={20} color="#64748b" style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ fontSize: '0.82rem', color: '#94a3b8', lineHeight: 1.6 }}>
            <strong style={{ color: '#cbd5e1' }}>No review-authenticity sample matched this brand.</strong>
            <div style={{ marginTop: 4 }}>
              This means no labelled reviews were available for this brand in the Model 2 sample.
              It is <strong>not</strong> evidence of authenticity problems.
            </div>
            {data?.note && data.note !== 'No review-authenticity sample matched this brand.' && (
              <div style={{ marginTop: 4, color: '#64748b' }}>{data.note}</div>
            )}
          </div>
        </div>
      ) : (
        <>
          {/* Summary strip */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 12, marginBottom: 16 }}>
            <div style={{ background: '#1e293b', padding: 12, borderRadius: 8 }}>
              <div style={{ fontSize: '0.68rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 600 }}>Mean Review Risk</div>
              <div style={{ fontSize: '1.1rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: riskColor(data.mean_review_risk) }}>
                {data.mean_review_risk != null ? Number(data.mean_review_risk).toFixed(4) : '—'}
              </div>
            </div>
            <div style={{ background: '#1e293b', padding: 12, borderRadius: 8 }}>
              <div style={{ fontSize: '0.68rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 600 }}>Mean Confidence</div>
              <div style={{ fontSize: '1.1rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: '#e2e8f0' }}>
                {data.mean_review_confidence != null ? Number(data.mean_review_confidence).toFixed(4) : '—'}
              </div>
            </div>
            <div style={{ background: '#1e293b', padding: 12, borderRadius: 8 }}>
              <div style={{ fontSize: '0.68rem', color: '#9ca3af', textTransform: 'uppercase', fontWeight: 600 }}>Modalities</div>
              <div style={{ fontSize: '0.72rem', color: '#cbd5e1', marginTop: 4, lineHeight: 1.6 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                  <CheckCircle2 size={11} color="#34d399" /> text: {modality.with_text ?? 0}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                  <CheckCircle2 size={11} color="#34d399" /> image: {modality.with_image ?? 0}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5, color: '#64748b' }}>
                  <ImageOff size={11} /> no image: {modality.image_missing ?? 0}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5, color: '#64748b' }}>
                  <HelpCircle size={11} /> no text: {modality.text_missing ?? 0}
                </div>
              </div>
            </div>
          </div>

          {/* Review list */}
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Risk</th>
                  <th>Conf.</th>
                  <th>Rating</th>
                  <th>Signal</th>
                  <th>Modality</th>
                  <th>Excerpt</th>
                </tr>
              </thead>
              <tbody>
                {reviews.map((r) => (
                  <React.Fragment key={r.review_id}>
                    <tr
                      onClick={() => setExpanded(expanded === r.review_id ? null : r.review_id)}
                      style={{ cursor: 'pointer' }}
                    >
                      <td>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontFamily: 'var(--font-mono)', fontWeight: 700, color: riskColor(r.review_risk) }}>
                          {r.flagged && <AlertTriangle size={12} />}
                          {r.review_risk != null ? Number(r.review_risk).toFixed(3) : '—'}
                        </span>
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)', color: '#cbd5e1', fontSize: '0.82rem' }}>
                        {r.review_confidence != null ? Number(r.review_confidence).toFixed(2) : '—'}
                      </td>
                      <td style={{ color: '#cbd5e1' }}>{r.rating != null ? `${r.rating}★` : '—'}</td>
                      <td><SignalLabel signal={r.top_signal} /></td>
                      <td style={{ fontSize: '0.7rem', color: '#94a3b8' }}>
                        <span style={{ display: 'inline-flex', gap: 6 }}>
                          <span title={r.has_text ? 'has review text' : 'no review text'}>{r.has_text ? '📝' : '—'}</span>
                          <span title={r.has_image ? 'has image' : 'no image'}>{r.has_image ? '🖼️' : '—'}</span>
                        </span>
                      </td>
                      <td style={{ fontSize: '0.78rem', color: '#cbd5e1', maxWidth: 260, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {r.title_excerpt ? <strong>{r.title_excerpt}</strong> : null}
                        {r.text_excerpt ? ` — ${r.text_excerpt}` : <span style={{ color: '#64748b' }}> (no text)</span>}
                      </td>
                    </tr>
                    {expanded === r.review_id && (
                      <tr>
                        <td colSpan={6} style={{ background: '#0f172a', padding: 14 }}>
                          <div style={{ fontSize: '0.78rem', color: '#cbd5e1', lineHeight: 1.7 }}>
                            <div><strong style={{ color: '#e2e8f0' }}>Review ID:</strong> {r.review_id}</div>
                            <div><strong style={{ color: '#e2e8f0' }}>Amazon ASIN:</strong> {r.amazon_product_asin || '—'} <span style={{ color: '#64748b' }}>(sample source, not a catalog product ID)</span></div>
                            <div><strong style={{ color: '#e2e8f0' }}>Date:</strong> {r.review_time || '—'} · <strong style={{ color: '#e2e8f0' }}>Sentiment:</strong> {r.sentiment || '—'}</div>
                            <div><strong style={{ color: '#e2e8f0' }}>Modality:</strong> text {r.has_text ? 'present' : 'missing'} · image {r.has_image ? 'present' : 'missing'}{' '}
                              <span style={{ color: '#64748b' }}>(missing modality is masked, not treated as suspicious)</span>
                            </div>
                            <div style={{ marginTop: 8, padding: 10, background: 'rgba(255,255,255,0.03)', borderRadius: 6 }}>
                              {r.text_excerpt || <em style={{ color: '#64748b' }}>No review text available for this review.</em>}
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                ))}
              </tbody>
            </table>
          </div>
          <div style={{ fontSize: '0.7rem', color: '#64748b', marginTop: 10, lineHeight: 1.6 }}>
            Static demonstration sample (highest-risk reviews plus a random remainder per brand), generated by
            <code style={{ margin: '0 4px', color: '#94a3b8' }}>brand-trust-fusion/src/export_review_samples.py</code>.
            Not a representative or complete review set; never used for live inference. Reviews are matched by
            <strong> brand</strong>, because the demo catalog uses a different product identifier scheme.
          </div>
        </>
      )}
    </div>
  );
}
