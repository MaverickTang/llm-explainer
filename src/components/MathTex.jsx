import { useMemo } from 'react';
import katex from 'katex';

/**
 * Offline KaTeX math renderer (inline or display).
 */
export default function MathTex({ tex, display = false, className = '' }) {
  const html = useMemo(
    () =>
      katex.renderToString(String(tex || ''), {
        displayMode: display,
        throwOnError: false,
        strict: 'ignore',
        output: 'htmlAndMathml',
      }),
    [tex, display],
  );

  if (display) {
    return (
      <div
        className={`math-tex-display ${className}`.trim()}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }

  return (
    <span
      className={`math-tex-inline ${className}`.trim()}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

const TONE_BORDER = {
  accent: 'var(--accent)',
  q: 'var(--q-color)',
  k: 'var(--k-color)',
  v: 'var(--v-color)',
  w: 'var(--w-color)',
  kv: 'var(--kv-color)',
  hot: 'var(--hot-color)',
  ok: 'var(--ok-color)',
};

/**
 * Formula card: optional title + centered KaTeX + 1-line purpose + optional live value strip
 * + optional symbol-by-symbol & operation-by-operation plain-language breakdowns.
 */
export function FormulaCard({
  title,
  tex,
  caption,
  tone = 'accent',
  liveText,
  symbols = [],
  ops = [],
  className = '',
}) {
  const accentColor = TONE_BORDER[tone] || 'var(--accent)';
  return (
    <div
      className={`formula-card ${className}`.trim()}
      style={{ '--formula-tone': accentColor }}
    >
      {title && <div className="formula-card-title">{title}</div>}
      <MathTex tex={tex} display />
      {caption && <div className="formula-card-caption">{caption}</div>}
      {liveText && <div className="formula-card-live mono">{liveText}</div>}

      {symbols.length > 0 && (
        <div className="formula-breakdown">
          <div className="formula-breakdown-title mono">符号逐个看懂</div>
          <ul className="formula-sym-list">
            {symbols.map((item) => (
              <li key={item.sym} className="formula-sym-item">
                <span className="formula-sym-badge">
                  <MathTex tex={item.sym} />
                </span>
                <span className="formula-sym-text">
                  <strong>{item.name}</strong>：{item.desc}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {ops.length > 0 && (
        <div className="formula-breakdown">
          <div className="formula-breakdown-title mono">每步计算是什么意思</div>
          <ul className="formula-op-list">
            {ops.map((item) => (
              <li key={item.expr} className="formula-op-item">
                <span className="formula-op-badge">
                  <MathTex tex={item.expr} />
                </span>
                <span className="formula-op-text">{item.desc}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
