import { useEffect, useId, useMemo, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';

const TOKENS = ['我', '爱', '深度', '学习'];
const DIM_LABELS = ['人称', '动作', '语义'];

// 4 tokens × 3 feature dimensions ([4, 3])
const X_MAT = [
  [1.0, 0.1, 0.0],
  [0.3, 1.0, 0.1],
  [0.0, 0.2, 1.0],
  [0.2, 0.6, 0.9],
];

// Projection weight matrices ([3, 3])
const WQ_MAT = [
  [0.9, 0.1, 0.0],
  [0.2, 0.8, 0.3],
  [0.0, 0.2, 1.0],
];

const WK_MAT = [
  [1.0, 0.1, 0.0],
  [0.1, 0.9, 0.2],
  [0.0, 0.3, 1.0],
];

const WV_MAT = [
  [1.0, 0.0, 0.1],
  [0.1, 1.0, 0.2],
  [0.0, 0.2, 1.0],
];

const STEPS = [
  {
    short: '投影 Q/K/V',
    title: '1. 把输入 X [4, 3] 分别乘以权重矩阵，变成 Q、K、V 三个角色',
    desc: '就像去图书馆查资料：Query (Q) 是“我要找什么”，Key (K) 是“每本书的索引标签”，Value (V) 是“书里的实际内容”。三者形状都是 [4 个词, 3 维特征]。',
  },
  {
    short: '点积 Q·Kᵀ',
    title: '2. 算关联度：为什么是 Q × Kᵀ（转置后相乘）？',
    desc: '把 K [4, 3] 转置成 Kᵀ [3, 4] 后，每个词从“1 行”翻面成“1 列”。做矩阵乘法 [4, 3] × [3, 4] = [4, 4]，恰好把每个词的 Q 和所有词的 K 一一做点积，得到 4×4 关联度总表！',
  },
  {
    short: '缩放 ÷√d',
    title: '3. 为什么要除以 √d（这里 √3 ≈ 1.73）？',
    desc: '特征维度 d 越大，点积累加项越多、数值越容易暴涨，直接送进 Softmax 会把注意力逼成“99.9% 死盯 1 个词”。除以 √d 能把数值拉回温和区间！',
  },
  {
    short: '因果掩码',
    title: '4. 盖上因果掩码（Causal Mask）：不准提前偷看后面的词！',
    desc: '无论训练还是预测，GPU 都会把 4 个词一次性并行送入，每一行对应一个先后时间点 t=0..3；把右上角未来词盖成 -∞，训练时防抄答案，推理时保规律一致并让 KV Cache 生效。',
  },
  {
    short: 'Softmax 归一',
    title: '5. 对每一行做 Softmax：把打分变成相加为 100% 的注意力比重',
    desc: '-∞ 经过指数函数 eˣ 自动变成 0%，剩下的历史词权重相加正好 100%——关联越强的词分到的注意力越多。',
  },
  {
    short: '加权融合 V',
    title: '6. 按比重融合内容：Output [4, 3] = Weights [4, 4] × V [4, 3]',
    desc: '每个词把之前看到的 Value 按注意力百分比加权混合（比如“学习”重点吸收“深度”），变成理解了上下文的全新 3 维表达！',
  },
];

const PIPELINE_NOTES = [
  '进入 Self-Attention：输入矩阵 X 先通过线性投影分化出 Q、K、V',
  'Self-Attention 核心：Q × Kᵀ 一次性算出所有词对词的原始相似度分数',
  'Self-Attention 稳定器：分数除以 √d，防止高维点积爆炸导致梯度消失',
  'Self-Attention 规则约束：上三角 Mask 屏蔽未来词，保证自回归生成秩序',
  'Self-Attention 概率化：Softmax 把每行打分转换成相加为 100% 的权重',
  'Self-Attention 输出：Weights × V 融合上下文信息，送往下一层残差与 FFN',
];

function round2(n) {
  return Math.round(n * 100) / 100;
}

function matMul(a, b, roundResult = false) {
  const rows = a.length;
  const cols = b[0].length;
  const inner = b.length;
  return Array.from({ length: rows }, (_, i) =>
    Array.from({ length: cols }, (_, j) => {
      let sum = 0;
      for (let k = 0; k < inner; k += 1) {
        sum += a[i][k] * b[k][j];
      }
      return roundResult ? round2(sum) : sum;
    }),
  );
}

function transpose(m) {
  return m[0].map((_, j) => m.map((row) => row[j]));
}

function softmaxRow(arr) {
  const finite = arr.filter((x) => Number.isFinite(x));
  const maxV = Math.max(...finite);
  const exps = arr.map((x) => (Number.isFinite(x) ? Math.exp(x - maxV) : 0));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export default function AttentionStage({ onStepVisited, onJumpChapter, globalExpanded }) {
  const uid = useId().replace(/:/g, '');
  const attArrId = `att-arr-${uid}`;
  const vecQId = `vec-q-${uid}`;
  const vecKId = `vec-k-${uid}`;
  const mhaArrId = `mha-arr-${uid}`;

  const [step, setStep] = useState(0);
  const [cell, setCell] = useState({ i: 3, j: 2 }); // Default: Q["学习"] × K["深度"]
  const [showUntransposed, setShowUntransposed] = useState(false);
  const [angleDeg, setAngleDeg] = useState(25);
  const [simD, setSimD] = useState(64);
  const [attnArch, setAttnArch] = useState('gqa');
  const [maskContext, setMaskContext] = useState('train');

  useEffect(() => {
    if (step === STEPS.length - 1 && onStepVisited) onStepVisited();
  }, [step, onStepVisited]);

  const handleStep = (nextOrFn) => {
    setStep((prev) => (typeof nextOrFn === 'function' ? nextOrFn(prev) : nextOrFn));
  };

  const math = useMemo(() => {
    const Q = matMul(X_MAT, WQ_MAT, true);
    const K = matMul(X_MAT, WK_MAT, true);
    const V = matMul(X_MAT, WV_MAT, true);
    const KT = transpose(K);
    const rawScores = matMul(Q, KT);
    const sqrtD = Math.sqrt(3);
    const scaledScores = rawScores.map((row) => row.map((v) => v / sqrtD));
    const maskedScores = scaledScores.map((row, i) =>
      row.map((val, j) => (j > i ? -Infinity : val)),
    );
    const weights = maskedScores.map((row) => softmaxRow(row));
    const outputs = matMul(weights, V);
    return { Q, K, KT, V, rawScores, sqrtD, scaledScores, maskedScores, weights, outputs };
  }, []);

  const shapes = [
    { label: 'Q: [4, 3]', tone: 'q' },
    { label: step === 1 && !showUntransposed ? 'Kᵀ: [3, 4]' : 'K: [4, 3]', tone: 'k' },
    ...(step === 0 || step === 5 ? [{ label: 'V: [4, 3]', tone: 'v' }] : []),
    ...(step >= 1 && step < 5 ? [{ label: 'Scores: [4, 4]', tone: 'w' }] : []),
    ...(step === 5 ? [{ label: 'Output: [4, 3]', tone: 'kv' }] : []),
  ];

  const activeQ = math.Q[cell.i];
  const activeK = math.K[cell.j];
  const activeRaw = math.rawScores[cell.i][cell.j];
  const activeScaled = math.scaledScores[cell.i][cell.j];
  const isMasked = step >= 3 && cell.j > cell.i;

  // Step 1: 2D Dot Product Geometry Lab calculations
  const rad = (angleDeg * Math.PI) / 180;
  const kx2d = Math.cos(rad);
  const ky2d = Math.sin(rad);
  const dot2d = 1 * kx2d + 0 * ky2d;

  // Step 2: Scaling simulation for dimension d in {3, 16, 64, 128}
  // Baseline scaledScores already represent ÷√3; unscaled at dimension d scales std dev by √(d) relative to scaledScores * √3
  const simRowIdx = cell.i;
  const simBaseScaled = math.scaledScores[simRowIdx].slice(0, simRowIdx + 1);
  const scaleFactor = Math.sqrt(simD);
  const simUnscaledLogits = simBaseScaled.map((v) => v * scaleFactor);
  const simUnscaledProbs = softmaxRow(simUnscaledLogits);
  const simScaledProbs = softmaxRow(simBaseScaled);
  const maxUnscaledProb = Math.max(...simUnscaledProbs);

  // Step 4: Direct exp(s_ij) terms for the selected row so learners can verify on a calculator
  const rowScaledMasked = math.maskedScores[cell.i];
  const rowDirectExps = rowScaledMasked.map((val) => (Number.isFinite(val) ? Math.exp(val) : 0));
  const rowDirectExpSum = rowDirectExps.reduce((a, b) => a + b, 0);

  const subStages = [
    { id: 0, label: '① 投影 Q/K/V', sub: '[4,3]' },
    { id: 1, label: '② 点积 Q·Kᵀ', sub: '[4,4]' },
    { id: 2, label: '③ 缩放 ÷√3', sub: '稳方差' },
    { id: 3, label: '④ Mask -∞', sub: '遮未来' },
    { id: 4, label: '⑤ Softmax', sub: '归一100%' },
    { id: 5, label: '⑥ ×V 输出', sub: '[4,3]' },
  ];

  return (
    <div>
      <StepControls
        steps={STEPS}
        stepIndex={step}
        onStepChange={handleStep}
        shapes={shapes}
        pipelineNodes={['attention']}
        pipelineNote={PIPELINE_NOTES[step]}
        onJumpChapter={onJumpChapter}
        globalExpanded={globalExpanded}
      >
        {/* Local Self-Attention Micro-Flowchart */}
        <div className="sub-pipeline-bar" role="tablist" aria-label="Self-Attention 内部六步流水线">
          <span className="sub-pipeline-tag">Self-Attention 内部流水线：X [4,3]</span>
          <div className="sub-pipeline-nodes">
            {subStages.map((st, idx) => (
              <div key={st.id} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                {idx > 0 && <span style={{ color: 'var(--ink-subtle)', fontSize: 12 }}>→</span>}
                <button
                  type="button"
                  role="tab"
                  aria-selected={step === st.id}
                  onClick={() => handleStep(st.id)}
                  className={`sub-pipe-btn ${step === st.id ? 'active' : step > st.id ? 'passed' : ''}`}
                >
                  <span>{st.label}</span>
                  <span className="mono" style={{ fontSize: 10, opacity: 0.85 }}>{st.sub}</span>
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* STEP 0: Projection X -> Q, K, V */}
        {step === 0 && (
          <div className="anim-pop">
            <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>局部流程图：同一份输入矩阵 X [4, 3] 如何乘以三套权重变成 Q、K、V</span>
                <span className="shape-badge q">点击任意词行同步高亮</span>
              </div>
              <div className="global-pipeline-scroll">
              <svg viewBox="0 0 740 124" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                <defs>
                  <marker id={attArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b" />
                  </marker>
                </defs>
                <rect x="14" y="34" width="150" height="56" rx="10" fill="#f4f2ec" stroke="#d4cfc4" strokeWidth="1.5" />
                <text x="89" y="57" textAnchor="middle" fontSize="12" fontWeight="700" fill="#18181b">
                  输入词向量矩阵 X
                </text>
                <text x="89" y="75" textAnchor="middle" fontSize="11" fill="#52525b">
                  4 个词 × 3 维特征 [4, 3]
                </text>

                {/* Branch arrows routed cleanly without crossing labels */}
                <path d="M 164 44 C 202 44, 202 22, 232 22 L 315 22" fill="none" stroke="#2563eb" strokeWidth="1.6" markerEnd={`url(#${attArrId})`} />
                <line x1="164" y1="62" x2="315" y2="62" stroke="#059669" strokeWidth="1.6" markerEnd={`url(#${attArrId})`} />
                <path d="M 164 80 C 202 80, 202 102, 232 102 L 315 102" fill="none" stroke="#d97706" strokeWidth="1.6" markerEnd={`url(#${attArrId})`} />

                <rect x="224" y="11" width="78" height="20" rx="6" fill="#ffffff" stroke="#bfdbfe" strokeWidth="1.1" />
                <text x="263" y="25" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#2563eb">× W_Q [3,3]</text>

                <rect x="224" y="52" width="78" height="20" rx="6" fill="#ffffff" stroke="#a7f3d0" strokeWidth="1.1" />
                <text x="263" y="66" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#059669">× W_K [3,3]</text>

                <rect x="224" y="92" width="78" height="20" rx="6" fill="#ffffff" stroke="#fde68a" strokeWidth="1.1" />
                <text x="263" y="106" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#d97706">× W_V [3,3]</text>

                <rect x="320" y="6" width="404" height="32" rx="8" fill="#eff6ff" stroke="#93c5fd" />
                <text x="336" y="26" fontSize="11.5" fontWeight="700" fill="#1d4ed8">
                  Q [4, 3]（Query 查询）：我想从上下文找什么信息？
                </text>

                <rect x="320" y="46" width="404" height="32" rx="8" fill="#ecfdf5" stroke="#a7f3d0" />
                <text x="336" y="66" fontSize="11.5" fontWeight="700" fill="#047857">
                  K [4, 3]（Key 索引键）：我能被别人按什么关键词检索到？
                </text>

                <rect x="320" y="86" width="404" height="32" rx="8" fill="#fffbeb" stroke="#fde68a" />
                <text x="336" y="106" fontSize="11.5" fontWeight="700" fill="#b45309">
                  V [4, 3]（Value 内容值）：被选中后我贡献出什么实际语义？
                </text>
              </svg>
              </div>
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>输入矩阵 X [4, 3]（点击选词）</span>
                  <span className="shape-badge">[{DIM_LABELS.join(' · ')}]</span>
                </div>
                <div className="matrix-grid">
                  {X_MAT.map((row, i) => (
                    <button
                      key={TOKENS[i]}
                      type="button"
                      onClick={() => setCell((c) => ({ ...c, i }))}
                      className={`matrix-row ${cell.i === i ? 'q-row active' : ''}`}
                      style={{ cursor: 'pointer', textAlign: 'left' }}
                    >
                      <span className="row-label">{TOKENS[i]}</span>
                      <div className="vec-cells">
                        {row.map((v, d) => (
                          <span key={d} className="vec-cell">
                            {v.toFixed(1)}
                          </span>
                        ))}
                      </div>
                    </button>
                  ))}
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {[
                  { name: 'Query (Q)', mat: math.Q, cls: 'q' },
                  { name: 'Key (K)', mat: math.K, cls: 'k' },
                  { name: 'Value (V)', mat: math.V, cls: 'v' },
                ].map((block) => (
                  <div key={block.name} className="panel-card" style={{ padding: 10 }}>
                    <div className="panel-title" style={{ marginBottom: 6 }}>
                      <span style={{ color: `var(--${block.cls}-color)` }}>{block.name} [4, 3]</span>
                      <span className="mono" style={{ fontSize: 11 }}>已高亮: “{TOKENS[cell.i]}”</span>
                    </div>
                    <div className="matrix-grid">
                      {block.mat.map((row, i) => (
                        <div
                          key={i}
                          onClick={() => setCell((c) => ({ ...c, i }))}
                          className={`matrix-row ${cell.i === i ? 'active' : ''}`}
                          style={{
                            cursor: 'pointer',
                            borderColor: cell.i === i ? `var(--${block.cls}-color)` : undefined,
                            background: cell.i === i ? `var(--${block.cls}-bg)` : undefined,
                          }}
                        >
                          <span className="row-label" style={{ minWidth: 44 }}>{TOKENS[i]}</span>
                          <div className="vec-cells">
                            {row.map((x, d) => (
                              <span key={d} className={`vec-cell ${block.cls}`}>
                                {x.toFixed(2)}
                              </span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <MathDeepDive title={`展开 Q = X × W_Q 逐项计算（当前行：“${TOKENS[cell.i]}”）`} badge="[1,3] × [3,3]">
              <p style={{ marginTop: 0 }}>
                为什么不直接拿原始词向量 <code className="mono">X</code> 去算关联度，而要先乘以训练好的权重矩阵 <code className="mono">W_Q / W_K / W_V</code>？因为同一个词“我提问别人”和“我被别人检索”需要关注不同的特征侧面，线性投影让模型学会分工：
              </p>
              <div className="formula-box">
                X[“{TOKENS[cell.i]}”] = [{X_MAT[cell.i].map((v) => v.toFixed(1)).join(', ')}]
                <br />
                W_Q [3, 3] = [ [{WQ_MAT[0].join(', ')}], [{WQ_MAT[1].join(', ')}], [{WQ_MAT[2].join(', ')}] ]
                <br />
                <br />
                {[0, 1, 2].map((col) => (
                  <div key={col}>
                    Q[“{TOKENS[cell.i]}”][{col}] ={' '}
                    {X_MAT[cell.i].map((xv, k) => `(${xv.toFixed(1)}×${WQ_MAT[k][col].toFixed(1)})`).join(' + ')}
                    {' = '}
                    <strong>{math.Q[cell.i][col].toFixed(2)}</strong>
                  </div>
                ))}
              </div>
            </MathDeepDive>
          </div>
        )}

        {/* STEP 1: Q × Kᵀ 3-Matrix Explorer + 2D Dot Product Geometry Lab */}
        {step === 1 && (
          <div className="anim-pop">
            <div className="panel-card" style={{ marginBottom: 14 }}>
              <div className="panel-title">
                <span>三矩阵并排透视：Q [4, 3] × Kᵀ [3, 4] ＝ 相似度矩阵 [4, 4]</span>
                <button
                  type="button"
                  className={`seg-btn ${showUntransposed ? 'active' : ''}`}
                  onClick={() => setShowUntransposed((v) => !v)}
                >
                  {showUntransposed ? '切回转置后 Kᵀ [3, 4] ✓' : '对比查看：转置前 K [4, 3]'}
                </button>
              </div>

              {showUntransposed && (
                <div
                  style={{
                    marginBottom: 12,
                    padding: '9px 12px',
                    borderRadius: 9,
                    background: 'var(--hot-bg)',
                    border: '1px solid var(--hot-border)',
                    color: 'var(--hot-color)',
                    fontSize: 12.5,
                    fontWeight: 600,
                  }}
                >
                  ⚠ 维度对不上！如果不转置，Q [4, 3] 乘以 K [4, 3] 时中间分别是 3 和 4（3 ≠ 4），矩阵乘法根本无法成立！把 K 转置成 Kᵀ [3, 4] 后，每个词从“行”翻面成“列”，才变成 [4, 3] × [3, 4] = [4, 4]（4 个提问词 × 4 个被查词）。
                </div>
              )}

              <div className="matrix-mul-3col">
                {/* Matrix Q [4, 3] */}
                <div className="mm-block" style={{ flex: '1 1 224px' }}>
                  <div className="mm-label" style={{ color: 'var(--q-color)' }}>
                    Q [4, 3]（取第 {cell.i} 行）
                  </div>
                  <div className="matrix-scroll-x">
                    <div className="matrix-grid" style={{ minWidth: 204 }}>
                      {math.Q.map((row, i) => (
                        <div
                          key={i}
                          onClick={() => setCell((c) => ({ ...c, i }))}
                          className={`matrix-row ${cell.i === i ? 'q-row active' : ''}`}
                          style={{ cursor: 'pointer', padding: '4px 6px' }}
                        >
                          <span className="row-label" style={{ minWidth: 38, fontSize: 11.5 }}>{TOKENS[i]}</span>
                          <div className="vec-cells">
                            {row.map((v, d) => (
                              <span key={d} className={`vec-cell ${cell.i === i ? 'q' : ''}`}>
                                {v.toFixed(2)}
                              </span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="mm-sub">每行 = 1 个词的 Q 向量</div>
                </div>

                <div className="mm-op">×</div>

                {/* Middle: Kᵀ [3, 4] or un-transposed K [4, 3] */}
                <div className="mm-block" style={{ flex: '1.15 1 260px' }}>
                  <div className="mm-label" style={{ color: showUntransposed ? 'var(--hot-color)' : 'var(--k-color)' }}>
                    {showUntransposed ? '转置前 K [4, 3]（无法对齐）' : `Kᵀ [3, 4]（取第 ${cell.j} 列）`}
                  </div>
                  {showUntransposed ? (
                    <div className="matrix-scroll-x">
                      <div className="matrix-grid" style={{ minWidth: 204 }}>
                        {math.K.map((row, j) => (
                          <div
                            key={j}
                            onClick={() => setCell((c) => ({ ...c, j }))}
                            className={`matrix-row ${cell.j === j ? 'k-row active' : ''}`}
                            style={{ cursor: 'pointer', padding: '4px 6px' }}
                          >
                            <span className="row-label" style={{ minWidth: 38, fontSize: 11.5 }}>{TOKENS[j]}</span>
                            <div className="vec-cells">
                              {row.map((v, d) => (
                                <span key={d} className={`vec-cell ${cell.j === j ? 'k' : ''}`}>
                                  {v.toFixed(2)}
                                </span>
                              ))}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <div className="matrix-scroll-x">
                      <div
                        style={{
                          display: 'grid',
                          gridTemplateColumns: '38px repeat(4, minmax(46px, 1fr))',
                          gap: 4,
                          alignItems: 'center',
                          minWidth: 238,
                        }}
                      >
                        <div />
                        {TOKENS.map((t, j) => (
                          <div
                            key={t}
                            onClick={() => setCell((c) => ({ ...c, j }))}
                            style={{
                              textAlign: 'center',
                              fontSize: 11,
                              fontWeight: 700,
                              cursor: 'pointer',
                              whiteSpace: 'nowrap',
                              color: cell.j === j ? 'var(--k-color)' : 'var(--ink-subtle)',
                            }}
                          >
                            {t}
                          </div>
                        ))}
                        {math.KT.map((row, d) => (
                          <div key={`kt-${d}`} style={{ display: 'contents' }}>
                            <div style={{ fontSize: 10.5, fontWeight: 600, color: 'var(--ink-subtle)', whiteSpace: 'nowrap' }}>
                              {DIM_LABELS[d]}
                            </div>
                            {row.map((val, j) => (
                              <button
                                key={`kt-${d}-${j}`}
                                type="button"
                                onClick={() => setCell((c) => ({ ...c, j }))}
                                className="mono"
                                style={{
                                  padding: '5px 2px',
                                  borderRadius: 5,
                                  cursor: 'pointer',
                                  fontSize: 11,
                                  whiteSpace: 'nowrap',
                                  fontWeight: cell.j === j ? 800 : 500,
                                  border: cell.j === j ? '1.5px solid var(--k-color)' : '1px solid var(--border)',
                                  background: cell.j === j ? 'var(--k-bg)' : '#fdfcfa',
                                  color: cell.j === j ? 'var(--k-color)' : 'var(--ink)',
                                }}
                              >
                                {val.toFixed(2)}
                              </button>
                            ))}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                  <div className="mm-sub">
                    {showUntransposed ? '每行是 1 个词，无法与 Q 的 3 维点乘' : '转置后每列 = 1 个词的 K 向量'}
                  </div>
                </div>

                <div className="mm-op">=</div>

                {/* Right: Raw Score Matrix [4, 4] */}
                <div className="mm-block" style={{ flex: '1.2 1 272px' }}>
                  <div className="mm-label" style={{ color: 'var(--w-color)' }}>
                    关联度矩阵 Q·Kᵀ [4, 4]（点选格子）
                  </div>
                  <div className="matrix-scroll-x">
                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: '44px repeat(4, minmax(46px, 1fr))',
                        gap: 4,
                        alignItems: 'center',
                        minWidth: 244,
                      }}
                    >
                      <div />
                      {TOKENS.map((t, j) => (
                        <div key={`h-${j}`} style={{ textAlign: 'center', fontSize: 10.5, fontWeight: 700, color: 'var(--k-color)', whiteSpace: 'nowrap' }}>
                          K:{t}
                        </div>
                      ))}
                      {TOKENS.map((tRow, i) => (
                        <div key={`sr-${i}`} style={{ display: 'contents' }}>
                          <div style={{ fontSize: 10.5, fontWeight: 700, color: 'var(--q-color)', whiteSpace: 'nowrap' }}>Q:{tRow}</div>
                          {TOKENS.map((_, j) => {
                            const selected = cell.i === i && cell.j === j;
                            const val = math.rawScores[i][j];
                            const alpha = Math.min(0.8, 0.1 + Math.max(0, val) * 0.35);
                            return (
                              <button
                                key={`sc-${i}-${j}`}
                                type="button"
                                onClick={() => setCell({ i, j })}
                                className="mono"
                                style={{
                                  padding: '7px 2px',
                                  borderRadius: 6,
                                  cursor: 'pointer',
                                  fontSize: 11.5,
                                  whiteSpace: 'nowrap',
                                  fontWeight: selected ? 800 : 600,
                                  border: selected ? '2px solid var(--ink)' : '1px solid var(--border)',
                                  background: `rgba(124, 58, 237, ${alpha.toFixed(2)})`,
                                  color: alpha > 0.45 ? '#ffffff' : 'var(--ink)',
                                }}
                              >
                                {val.toFixed(2)}
                              </button>
                            );
                          })}
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="mm-sub">行=提问词 Q，列=被查词 K</div>
                </div>
              </div>

              {/* Live Dot Product Equation */}
              <div
                className="mono"
                style={{
                  marginTop: 12,
                  padding: '10px 12px',
                  borderRadius: 9,
                  background: 'var(--surface-muted)',
                  border: '1px solid var(--border)',
                  fontSize: 12.5,
                  lineHeight: 1.7,
                }}
              >
                <strong style={{ color: 'var(--w-color)' }}>
                  格子 ({cell.i}, {cell.j}) = Q[“{TOKENS[cell.i]}”] · K[“{TOKENS[cell.j]}”]：
                </strong>
                <br />
                {activeQ
                  .map((qv, d) => `(${qv.toFixed(2)} × ${activeK[d].toFixed(2)})`)
                  .join(' + ')}
                {' = '}
                {activeQ.map((qv, d) => (qv * activeK[d]).toFixed(3)).join(' + ')}
                {' = '}
                <strong style={{ color: 'var(--w-color)' }}>{activeRaw.toFixed(2)}</strong>
              </div>
            </div>

            {/* Interactive 2D Dot-Product Geometry Lab */}
            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>几何直觉实验：为什么“对应相乘再相加（点积）”等于关联度？</span>
                  <span className="shape-badge w">夹角 θ = {angleDeg}°</span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 8 }}>
                  <button type="button" className="seg-btn" onClick={() => setAngleDeg(0)}>
                    方向相同 (0°)
                  </button>
                  <button type="button" className="seg-btn" onClick={() => setAngleDeg(90)}>
                    毫无关系/垂直 (90°)
                  </button>
                  <button type="button" className="seg-btn" onClick={() => setAngleDeg(180)}>
                    方向相反 (180°)
                  </button>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10, fontSize: 12.5 }}>
                  <span>旋转 K 向量夹角：</span>
                  <input
                    type="range"
                    min="0"
                    max="180"
                    value={angleDeg}
                    onChange={(e) => setAngleDeg(Number(e.target.value))}
                    style={{ flex: 1 }}
                  />
                </div>

                <svg viewBox="0 0 320 185" style={{ width: '100%', height: 178, display: 'block', background: '#fcfbf8', borderRadius: 10, border: '1px solid var(--border)' }}>
                  <defs>
                    <marker id={vecQId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb" />
                    </marker>
                    <marker id={vecKId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#059669" />
                    </marker>
                  </defs>
                  {/* Axes */}
                  <line x1="36" y1="130" x2="284" y2="130" stroke="#cbd5e1" strokeWidth="1.2" />
                  <line x1="160" y1="22" x2="160" y2="168" stroke="#cbd5e1" strokeWidth="1.2" />
                  <circle cx="160" cy="130" r="76" fill="none" stroke="#e2e8f0" strokeDasharray="4 4" />

                  {/* Fixed Vector Q = (1, 0) */}
                  <line x1="160" y1="130" x2="232" y2="130" stroke="#2563eb" strokeWidth="2.8" markerEnd={`url(#${vecQId})`} />
                  <text x="220" y="150" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#2563eb">
                    Q (1.0, 0.0)
                  </text>

                  {/* Rotating Vector K = (cos θ, sin θ) */}
                  <line
                    x1="160"
                    y1="130"
                    x2={160 + kx2d * 72}
                    y2={130 - ky2d * 72}
                    stroke="#059669"
                    strokeWidth="2.8"
                    markerEnd={`url(#${vecKId})`}
                  />
                  <text
                    x={Math.max(66, Math.min(254, 160 + kx2d * 84))}
                    y={Math.max(20, 128 - ky2d * 84 - 8)}
                    textAnchor="middle"
                    fontSize="11.5"
                    fontWeight="700"
                    fill="#059669"
                  >
                    K ({kx2d.toFixed(2)}, {ky2d.toFixed(2)})
                  </text>
                  <circle cx="160" cy="130" r="3.5" fill="#18181b" />
                </svg>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>实时点积读数与直觉结论</span>
                  <span
                    className={`shape-badge ${dot2d > 0.2 ? 'kv' : dot2d < -0.2 ? 'hot' : ''}`}
                  >
                    Q · K = {dot2d.toFixed(2)}
                  </span>
                </div>
                <div className="formula-box" style={{ marginTop: 0 }}>
                  Q · K = (1.00 × {kx2d.toFixed(2)}) + (0.00 × {ky2d.toFixed(2)}) ={' '}
                  <strong>{dot2d.toFixed(2)}</strong>
                  <br />
                  等价几何公式：|Q| · |K| · cos({angleDeg}°)
                </div>
                <p style={{ fontSize: 13.5, color: 'var(--ink-muted)', marginBottom: 0 }}>
                  {angleDeg <= 35 &&
                    '✅ 两个箭头几乎指着同一方向（余弦接近 +1）：说明词的“需求特征 Q”和“索引特征 K”高度契合，点积给出很大的正分！'}
                  {angleDeg > 35 &&
                    angleDeg < 120 &&
                    '➖ 两个箭头趋近垂直（余弦接近 0）：说明两者的特征方向互不相关，点积跌到 0 附近，几乎不分注意力。'}
                  {angleDeg >= 120 &&
                    '❌ 两个箭头方向相反（余弦为负）：点积得出负数！待会儿经过 Softmax 的指数函数，负分会被压成接近 0% 的权重。'}
                </p>
              </div>
            </div>

            <MathDeepDive title="展开总结：为什么一次 Q × Kᵀ 就能算完 16 对关联度？" badge="矩阵乘法意义">
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                <li>
                  <strong>点积是“特征共鸣器”</strong>：如果 <code className="mono">Q</code> 和 <code className="mono">K</code> 在第 3 维（语义）数值都很大（正正得正），乘积就大；一正一负则相互抵消。
                </li>
                <li>
                  <strong>转置 <code className="mono">Kᵀ</code> 是为了对齐行列</strong>：原本 4 个词按行叠成 <code className="mono">[4, 3]</code>；转置后 <code className="mono">Kᵀ</code> 变成 <code className="mono">[3, 4]</code>（4 列对应 4 个词）。于是 <code className="mono">[4, 3] × [3, 4]</code> 一次并行算完 4×4 = 16 对点积！
                </li>
              </ul>
            </MathDeepDive>
          </div>
        )}

        {/* STEP 2: Scaling ÷ √d & Softmax Polarization Lab */}
        {step === 2 && (
          <div className="anim-pop">
            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>当前句子的缩放前后对比（以“{TOKENS[simRowIdx]}”行为例）</span>
                  <span className="shape-badge w">÷ √3 (≈ 1.73)</span>
                </div>
                <div className="matrix-grid">
                  {TOKENS.slice(0, simRowIdx + 1).map((tok, j) => {
                    const raw = math.rawScores[simRowIdx][j];
                    const scaled = math.scaledScores[simRowIdx][j];
                    return (
                      <div key={tok} className="matrix-row">
                        <span className="row-label" style={{ minWidth: 88 }}>
                          看 “{tok}”
                        </span>
                        <div className="vec-cells">
                          <span className="vec-cell">原始 {raw.toFixed(2)}</span>
                          <span className="vec-cell w" style={{ fontWeight: 700 }}>
                            ÷√3 → {scaled.toFixed(2)}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
                <div className="callout-strip">
                  在咱们这个 3 维小例子里数字还不算夸张；但真实大模型每行有 <strong>64 或 128 维</strong>！点击右侧模拟高维时的“灾难现场”。
                </div>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>互动实验：维度 d 变大时，不除以 √d 会发生什么？</span>
                  <span className={`shape-badge ${maxUnscaledProb > 0.9 ? 'hot' : 'kv'}`}>
                    {maxUnscaledProb > 0.9 ? '⚠ 极端化警报' : '分布健康'}
                  </span>
                </div>

                <div className="sub-toolbar">
                  <span style={{ fontSize: 12.5, fontWeight: 600 }}>切换特征维度 d：</span>
                  {[3, 16, 64, 128].map((dVal) => (
                    <button
                      key={dVal}
                      type="button"
                      className={`seg-btn ${simD === dVal ? 'active' : ''}`}
                      onClick={() => setSimD(dVal)}
                    >
                      d = {dVal}
                    </button>
                  ))}
                </div>

                <div className="grid-2" style={{ gap: 10 }}>
                  <div style={{ padding: 10, borderRadius: 9, background: 'var(--hot-bg)', border: '1px solid var(--hot-border)' }}>
                    <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--hot-color)', marginBottom: 6 }}>
                      ❌ 不除以 √{simD} (≈{scaleFactor.toFixed(1)})
                    </div>
                    {simUnscaledProbs.map((p, j) => (
                      <div key={j} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 5, fontSize: 11.5 }}>
                        <span style={{ width: 32, fontWeight: 700 }}>{TOKENS[j]}</span>
                        <div style={{ flex: 1, height: 10, borderRadius: 4, background: '#fff' }}>
                          <div style={{ width: `${Math.max(2, p * 100)}%`, height: '100%', borderRadius: 4, background: 'var(--hot-color)' }} />
                        </div>
                        <span className="mono" style={{ width: 42, textAlign: 'right' }}>{(p * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>

                  <div style={{ padding: 10, borderRadius: 9, background: 'var(--ok-bg)', border: '1px solid var(--ok-border)' }}>
                    <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--ok-color)', marginBottom: 6 }}>
                      ✅ 除以 √{simD} 缩放后
                    </div>
                    {simScaledProbs.map((p, j) => (
                      <div key={j} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 5, fontSize: 11.5 }}>
                        <span style={{ width: 32, fontWeight: 700 }}>{TOKENS[j]}</span>
                        <div style={{ flex: 1, height: 10, borderRadius: 4, background: '#fff' }}>
                          <div style={{ width: `${Math.max(2, p * 100)}%`, height: '100%', borderRadius: 4, background: 'var(--ok-color)' }} />
                        </div>
                        <span className="mono" style={{ width: 42, textAlign: 'right' }}>{(p * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>

                {maxUnscaledProb > 0.9 && (
                  <div style={{ marginTop: 10, fontSize: 12.5, color: 'var(--hot-color)', fontWeight: 600 }}>
                    ⚠ d={simD} 时不缩放，最高权重已被 eˣ 放大到 {(maxUnscaledProb * 100).toFixed(1)}%（极端化：模型死盯 1 个词且训练梯度趋近于 0）！
                  </div>
                )}
              </div>
            </div>

            <MathDeepDive title="为什么是除以 √d，而不是直接除以 d？" badge="方差数学推导">
              <p style={{ marginTop: 0 }}>
                假设 <code className="mono">q</code> 和 <code className="mono">k</code> 里的每一维都是均值为 0、方差为 1 的独立随机数字：
              </p>
              <div className="formula-box">
                每一项乘积 qᵢ·kᵢ 的方差 = 1
                <br />
                把 d 项全部加起来：点积 Q·K 的方差 = d（比如 d=64 时方差膨胀 64 倍）
                <br />
                标准差（数值波动幅度） = √方差 = √d
              </div>
              <p style={{ marginBottom: 0 }}>
                所以只要把点积除以 <strong>√d</strong>，标准差就恰好被缩回 1（方差回到 1），无论模型维度设计得多大，送进 Softmax 的分数尺度永远保持稳定；如果误除以 d，数值反而会被压得太扁。
              </p>
            </MathDeepDive>
          </div>
        )}

        {/* STEP 3 & 4: Causal Mask & Softmax 4x4 Interactive Heatmap */}
        {(step === 3 || step === 4) && (
          <div className="anim-pop">
            {step === 3 && (
              <div className="panel-card" style={{ marginBottom: 14 }}>
                <div className="panel-title">
                  <span>新手必看：这发生在训练还是预测？“我爱深度学习”是什么？</span>
                  <span className="shape-badge q">4 行 = 4 个时间点 t=0..3 并行算</span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 10 }}>
                  <button
                    type="button"
                    className={`seg-btn ${maskContext === 'train' ? 'active' : ''}`}
                    onClick={() => setMaskContext('train')}
                  >
                    训练阶段（把“我爱深度学习”当教材例句，防抄答案）
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${maskContext === 'infer' ? 'active' : ''}`}
                    onClick={() => setMaskContext('infer')}
                  >
                    预测/推理阶段（把“我爱深度学习”当用户提问，保缓存复用）
                  </button>
                </div>

                <p style={{ margin: '0 0 10px', fontSize: 13.5, color: 'var(--ink-muted)' }}>
                  {maskContext === 'train' ? (
                    <>
                      <strong>在训练阶段：</strong>“我爱深度学习”是书库里的<strong>标准教材例句</strong>。为了不一个字一个字慢算，GPU 把 4 个词一次送入、相当于同时出 4 道接龙填空题；如果不把右上角遮成 <code className="mono">-∞</code>，第 0 行猜“爱”时就会直接偷看到右边的答案，学不到任何真本事！
                    </>
                  ) : (
                    <>
                      <strong>在预测/推理阶段（第 5 章 Prefill）：</strong>“我爱深度学习”是<strong>用户刚输入的提问</strong>。虽然提问已经全发给模型了，但仍必须盖上同样的掩码——既是为了和训练时“只看左边”的习惯保持一致，也是为了让前几个词的计算结果不依赖后面，从而永久存进 <strong>KV Cache</strong> 复用！
                    </>
                  )}
                </p>

                <div className="callout-strip" style={{ marginTop: 0 }}>
                  <strong>当前选中行（时间点 t = {cell.i}）：</strong>
                  此时已出现的上文是“<strong>{TOKENS.slice(0, cell.i + 1).join('')}</strong>”，只能看见{' '}
                  <span style={{ color: 'var(--ok-color)', fontWeight: 700 }}>
                    {TOKENS.slice(0, cell.i + 1).map((t) => `“${t}”`).join('、')}
                  </span>
                  {cell.i < TOKENS.length - 1 ? (
                    <>
                      ；右边未来词{' '}
                      <span style={{ color: 'var(--hot-color)', fontWeight: 700 }}>
                        {TOKENS.slice(cell.i + 1).map((t) => `“${t}”`).join('、')}
                      </span>{' '}
                      被掩码挡成 <code className="mono">-∞</code>（完全不可见）。
                    </>
                  ) : (
                    <>；它处于整句最后一位，前面所有词都可见，准备预测第 5 个新词！</>
                  )}{' '}
                  {maskContext === 'train'
                    ? cell.i < TOKENS.length - 1
                      ? `（训练任务：看“${TOKENS.slice(0, cell.i + 1).join('')}”猜出下一个词“${TOKENS[cell.i + 1]}”）`
                      : '（训练任务：看完整句猜后面的标点或下一词）'
                    : cell.i < TOKENS.length - 1
                      ? `（推理作用：算好“${TOKENS[cell.i]}”的 K/V 并写进缓存，永远不依赖后面的词）`
                      : '（推理作用：用这行向量去词表打分，吐出第 1 个新字！）'}
                </div>
              </div>
            )}

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>
                    {step === 3
                      ? '加上因果掩码（右上三角锁定为 -∞）'
                      : 'Softmax 注意力权重（每行相加 = 100%）'}
                  </span>
                  <span style={{ fontSize: 11 }}>点击任意格子查看算式</span>
                </div>

                <div className="matrix-scroll-x">
                  <div
                    style={{
                      display: 'grid',
                      gridTemplateColumns: '64px repeat(4, minmax(48px, 1fr))',
                      gap: 6,
                      alignItems: 'center',
                      minWidth: 274,
                    }}
                  >
                    <div />
                    {TOKENS.map((t, j) => (
                      <div
                        key={`col-${j}`}
                        style={{ textAlign: 'center', fontSize: 12, fontWeight: 700, color: 'var(--k-color)', whiteSpace: 'nowrap' }}
                      >
                        K:{t}
                      </div>
                    ))}

                    {TOKENS.map((tRow, i) => (
                      <div key={`row-wrap-${i}`} style={{ display: 'contents' }}>
                        <div style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--q-color)', whiteSpace: 'nowrap' }}>
                          t{i} · Q:{tRow}
                        </div>
                        {TOKENS.map((_, j) => {
                          const future = j > i;
                          const selected = cell.i === i && cell.j === j;
                          const val =
                            step === 4
                              ? `${Math.round(math.weights[i][j] * 100)}%`
                              : future
                                ? '-∞'
                                : math.scaledScores[i][j].toFixed(2);
                          const alpha = future
                            ? 0
                            : step === 4
                              ? Math.min(0.85, 0.12 + math.weights[i][j] * 1.1)
                              : Math.min(0.75, 0.1 + Math.max(0, math.scaledScores[i][j]) * 0.55);

                          return (
                            <button
                              key={`c-${i}-${j}`}
                              type="button"
                              onClick={() => setCell({ i, j })}
                              className="mono"
                              style={{
                                padding: '10px 4px',
                                borderRadius: 8,
                                cursor: 'pointer',
                                fontSize: 12.5,
                                whiteSpace: 'nowrap',
                                fontWeight: selected ? 800 : 600,
                                border: selected ? '2px solid var(--ink)' : '1px solid var(--border)',
                                background: future ? '#f4f2ec' : `rgba(124, 58, 237, ${alpha.toFixed(2)})`,
                                color: future ? '#a1a1aa' : alpha > 0.45 ? '#ffffff' : 'var(--ink)',
                                transition: 'all 0.25s ease',
                              }}
                            >
                              {val}
                            </button>
                          );
                        })}
                      </div>
                    ))}
                  </div>
                </div>

                <div className="callout-strip" style={{ marginTop: 12 }}>
                  <div style={{ fontWeight: 700, color: 'var(--ink)', marginBottom: 4 }}>
                    这张 4×4 矩阵在干什么？（不是在挑下一个词！）
                  </div>
                  <div style={{ fontSize: 12.5, lineHeight: 1.65 }}>
                    挑“下一个词”是第 4 章末尾（LM Head）才干的事；这里是在给句子里已有的每个词算一份<strong>「语境吸收配方」</strong>来更新自己的含义（例如“苹果”看到前面的“吃”就升级成水果，看到“买了一台”就升级成手机）：
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 6, fontSize: 12 }}>
                    <div>
                      <span className="shape-badge kv" style={{ padding: '1px 6px', fontSize: 11 }}>主对角线 (自己×自己)</span>{' '}
                      保留自己原本的意思（不能因为吸收语境忘了自己是谁）。
                    </div>
                    <div>
                      <span className="shape-badge w" style={{ padding: '1px 6px', fontSize: 11 }}>左下三角 (看前面词)</span>{' '}
                      吸收前面历史词提供的语境线索（分越高吸得越多）。
                    </div>
                    <div>
                      <span className="shape-badge hot" style={{ padding: '1px 6px', fontSize: 11 }}>右上三角 (-∞)</span>{' '}
                      屏蔽未来的词，权重严格为 0%。
                    </div>
                  </div>
                </div>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>格子详情：Q(“{TOKENS[cell.i]}”) × K(“{TOKENS[cell.j]}”)</span>
                  <span className="shape-badge w">row={cell.i}, col={cell.j}</span>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div className="matrix-row q-row active">
                    <span className="row-label">Q[{TOKENS[cell.i]}]</span>
                    <div className="vec-cells">
                      {activeQ.map((v, idx) => (
                        <span key={idx} className="vec-cell q">{v.toFixed(2)}</span>
                      ))}
                    </div>
                  </div>
                  <div className="matrix-row k-row active">
                    <span className="row-label">K[{TOKENS[cell.j]}]</span>
                    <div className="vec-cells">
                      {activeK.map((v, idx) => (
                        <span key={idx} className="vec-cell k">{v.toFixed(2)}</span>
                      ))}
                    </div>
                  </div>
                  <div
                    className="mono"
                    style={{
                      padding: 10,
                      borderRadius: 8,
                      background: 'var(--surface-muted)',
                      fontSize: 12,
                      lineHeight: 1.7,
                    }}
                  >
                    <div>
                      点积 = {activeQ.map((v, idx) => `(${v.toFixed(2)}×${activeK[idx].toFixed(2)})`).join(' + ')} ={' '}
                      <strong>{activeRaw.toFixed(2)}</strong>
                    </div>
                    <div>
                      除以 √3 (≈1.732) 缩放得：<strong>{activeScaled.toFixed(2)}</strong>
                    </div>
                    {isMasked && (
                      <div style={{ color: 'var(--hot-color)', fontWeight: 700 }}>
                        因为 j ({cell.j}) &gt; i ({cell.i})，“{TOKENS[cell.i]}”在未来词“{TOKENS[cell.j]}”之前，被 Mask 遮蔽为 -∞（权重 0%）。
                      </div>
                    )}
                    {step === 4 && !isMasked && (
                      <div style={{ color: 'var(--w-color)', fontWeight: 700 }}>
                        本行 Softmax 后权重：{(math.weights[cell.i][cell.j] * 100).toFixed(1)}%
                      </div>
                    )}
                    {!isMasked && cell.i === cell.j && (
                      <div style={{ color: 'var(--kv-color)', fontWeight: 700, marginTop: 4 }}>
                        ↘ 主对角线（自己 × 自己）：代表融合语境时保留“{TOKENS[cell.i]}”自身原本含义的比重
                        {cell.i === 0 ? '（位于句首没有上文，所以 100% 保留自己）' : ''}。
                      </div>
                    )}
                    {!isMasked && cell.j < cell.i && (
                      <div style={{ color: 'var(--q-color)', fontWeight: 700, marginTop: 4 }}>
                        ↙ 左下三角（吸收历史语境）：当前词“{TOKENS[cell.i]}”正在从前面词“{TOKENS[cell.j]}”借取上下文线索。
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>

            {step === 3 ? (
              <MathDeepDive title="为什么因果掩码要设成 -∞，而不是直接设成 0？" badge="掩码原理">
                <p style={{ margin: 0 }}>
                  因为下一步要经过指数函数 <code className="mono">eˣ</code>！如果把未来词设成 <code className="mono">0</code>，算出来的指数是 <code className="mono">e⁰ = 1</code>，未来词照样会分到很大一块注意力；只有设成 <strong>-∞</strong>，<code className="mono">e⁻∞ = 0</code> 才能彻底把未来词的权重清零。
                </p>
              </MathDeepDive>
            ) : (
              <MathDeepDive title={`展开第 ${cell.i} 行（“${TOKENS[cell.i]}”）Softmax 逐项指数算式`} badge="手算可验证">
                <div className="formula-box" style={{ marginTop: 0 }}>
                  {TOKENS.map((tok, j) => {
                    const s = rowScaledMasked[j];
                    if (!Number.isFinite(s)) {
                      return (
                        <div key={tok}>
                          看“{tok}”: exp(-∞) = 0.000 → 权重 0.0%
                        </div>
                      );
                    }
                    const eVal = rowDirectExps[j];
                    const pct = (eVal / rowDirectExpSum) * 100;
                    return (
                      <div key={tok}>
                        看“{tok}”: exp({s.toFixed(2)}) = {eVal.toFixed(3)} → {eVal.toFixed(3)} / {rowDirectExpSum.toFixed(3)} ={' '}
                        <strong>{pct.toFixed(1)}%</strong>
                      </div>
                    );
                  })}
                  <div style={{ marginTop: 6, borderTop: '1px dashed var(--border-strong)', paddingTop: 6 }}>
                    分母总和 Σ exp = {rowDirectExpSum.toFixed(3)}（全部可见词权重相加正好 = 100.0%）
                  </div>
                </div>
              </MathDeepDive>
            )}
          </div>
        )}

        {/* STEP 5: Weights × V = Output */}
        {step === 5 && (
          <div className="anim-pop">
            <div className="panel-card">
              <div className="panel-title">
                <span>最后一步：Weights [4, 4] × V [4, 3] ＝ Output [4, 3]（点击任意输出行拆解）</span>
                <span className="shape-badge kv">当前查看：“{TOKENS[cell.i]}”</span>
              </div>

              <div className="matrix-mul-3col" style={{ alignItems: 'center' }}>
                {/* Weights row i as TRUE horizontal 1 row × 4 columns */}
                <div className="mm-block" style={{ flex: '1.15 1 255px' }}>
                  <div className="mm-label" style={{ color: 'var(--w-color)' }}>
                    第 {cell.i} 行注意力权重 [1, 4]（1 行 × 4 列）
                  </div>
                  <div className="matrix-scroll-x">
                    <div
                      className="matrix-row"
                      style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(4, minmax(52px, 1fr))',
                        gap: 5,
                        padding: 7,
                        minWidth: 228,
                        borderColor: 'var(--w-border)',
                        background: '#faf8ff',
                      }}
                    >
                      {TOKENS.map((tok, j) => {
                        const w = math.weights[cell.i][j];
                        const visible = j <= cell.i;
                        return (
                          <div
                            key={tok}
                            style={{
                              display: 'flex',
                              flexDirection: 'column',
                              alignItems: 'center',
                              gap: 3,
                              opacity: visible ? 1 : 0.38,
                            }}
                          >
                            <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--ink-muted)', whiteSpace: 'nowrap' }}>
                              {tok}
                            </span>
                            <span className="vec-cell w" style={{ width: '100%', fontWeight: 700 }}>
                              {(w * 100).toFixed(1)}%
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                  <div className="mm-sub">1 行 × 4 列（“{TOKENS[cell.i]}”分配给各词的比重）</div>
                </div>

                <div className="mm-op">×</div>

                {/* V [4, 3] */}
                <div className="mm-block" style={{ flex: '1 1 224px' }}>
                  <div className="mm-label" style={{ color: 'var(--v-color)' }}>
                    V [4, 3]（实际语义内容）
                  </div>
                  <div className="matrix-scroll-x">
                    <div className="matrix-grid" style={{ minWidth: 204 }}>
                      {math.V.map((row, j) => (
                        <div
                          key={j}
                          className="matrix-row"
                          style={{
                            opacity: j <= cell.i ? 1 : 0.35,
                            borderColor: j <= cell.i ? 'var(--v-border)' : undefined,
                            background: j <= cell.i ? 'var(--v-bg)' : undefined,
                            padding: '4px 6px',
                          }}
                        >
                          <span className="row-label" style={{ minWidth: 38 }}>{TOKENS[j]}</span>
                          <div className="vec-cells">
                            {row.map((num, d) => (
                              <span key={d} className="vec-cell v">{num.toFixed(2)}</span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="mm-sub">4 行语义内容 × 3 维特征</div>
                </div>

                <div className="mm-op">=</div>

                {/* Output [4, 3] */}
                <div className="mm-block" style={{ flex: '1 1 232px' }}>
                  <div className="mm-label" style={{ color: 'var(--kv-color)' }}>
                    Output [4, 3]（点击切换行）
                  </div>
                  <div className="matrix-scroll-x">
                    <div className="matrix-grid" style={{ minWidth: 214 }}>
                      {math.outputs.map((row, i) => (
                        <div
                          key={i}
                          className={`matrix-row ${i === cell.i ? 'ok-row active' : ''}`}
                          onClick={() => setCell((c) => ({ ...c, i }))}
                          style={{ cursor: 'pointer', padding: '4px 6px' }}
                        >
                          <span className="row-label" style={{ minWidth: 46 }}>Out[{TOKENS[i]}]</span>
                          <div className="vec-cells">
                            {row.map((num, d) => (
                              <span key={d} className="vec-cell kv">{num.toFixed(2)}</span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="mm-sub">高亮行即当前 [1, 4] × [4, 3] 的 [1, 3] 结果</div>
                </div>
              </div>

              <div className="callout-strip">
                <strong>混合结果：</strong>第 {cell.i} 行（“{TOKENS[cell.i]}”）的新表达，正是由前 {cell.i + 1} 个词的 Value 按{' '}
                {math.weights[cell.i]
                  .slice(0, cell.i + 1)
                  .map((w, j) => `${TOKENS[j]}(${(w * 100).toFixed(1)}%)`)
                  .join(' + ')}{' '}
                融合而成。
              </div>
            </div>

            <MathDeepDive title={`展开 Out[“${TOKENS[cell.i]}”] 三个特征维的逐维加权求和`} badge="[1,4] × [4,3]">
              <div className="formula-box" style={{ marginTop: 0 }}>
                {[0, 1, 2].map((d) => (
                  <div key={d}>
                    第 {d} 维（{DIM_LABELS[d]}） ={' '}
                    {TOKENS.slice(0, cell.i + 1)
                      .map((_, j) => `(${math.weights[cell.i][j].toFixed(3)} × ${math.V[j][d].toFixed(2)})`)
                      .join(' + ')}
                    {' = '}
                    <strong>{math.outputs[cell.i][d].toFixed(2)}</strong>
                  </div>
                ))}
              </div>
            </MathDeepDive>
          </div>
        )}
      </StepControls>

      <div className="mha-gqa-box">
        <div className="panel-title">
          <span>现代架构进阶：多头注意力（MHA）vs 分组查询注意力（GQA）</span>
          <div className="sub-toolbar" style={{ marginBottom: 0 }}>
            <button
              type="button"
              className={`seg-btn ${attnArch === 'mha' ? 'active' : ''}`}
              onClick={() => setAttnArch('mha')}
            >
              MHA 多头（4 Q / 4 KV）
            </button>
            <button
              type="button"
              className={`seg-btn ${attnArch === 'gqa' ? 'active' : ''}`}
              onClick={() => setAttnArch('gqa')}
            >
              GQA 分组共享（4 Q / 1 KV · 省 75% 显存）
            </button>
          </div>
        </div>

        <div className="global-pipeline-scroll">
          <svg viewBox="0 0 720 144" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
            <defs>
              <marker id={mhaArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b" />
              </marker>
            </defs>

            {/* Left: Input d */}
            <rect x="12" y="42" width="110" height="60" rx="10" fill="#f4f2ec" stroke="#d4cfc4" />
            <text x="67" y="67" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#18181b">输入向量</text>
            <text x="67" y="85" textAnchor="middle" fontSize="10.5" fill="#52525b">拆分 4 个专家头</text>

            {/* 4 Query Heads */}
            {[
              { y: 12, label: '头 1 · 语法搭配' },
              { y: 44, label: '头 2 · 人称指代' },
              { y: 76, label: '头 3 · 修饰关系' },
              { y: 108, label: '头 4 · 情感语气' },
            ].map((h, idx) => (
              <g key={h.label}>
                <path d={`M 122 72 C 150 72, 150 ${h.y + 13}, 178 ${h.y + 13}`} fill="none" stroke="#2563eb" strokeWidth="1.3" markerEnd={`url(#${mhaArrId})`} />
                <rect x="182" y={h.y} width="128" height="26" rx="7" fill="#eff6ff" stroke="#93c5fd" />
                <text x="246" y={h.y + 17} textAnchor="middle" fontSize="11" fontWeight="700" fill="#1d4ed8">
                  Q{idx + 1}: {h.label.split(' · ')[1]}
                </text>

                {attnArch === 'mha' ? (
                  <>
                    <line x1="310" y1={h.y + 13} x2="352" y2={h.y + 13} stroke="#64748b" strokeWidth="1.3" markerEnd={`url(#${mhaArrId})`} />
                    <rect x="356" y={h.y} width="146" height="26" rx="7" fill="#f0fdfa" stroke="#5eead4" />
                    <text x="429" y={h.y + 17} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0f766e">
                      专属 K{idx + 1} / V{idx + 1}（4 份缓存）
                    </text>
                    <path d={`M 502 ${h.y + 13} C 538 ${h.y + 13}, 538 72, 574 72`} fill="none" stroke="#7c3aed" strokeWidth="1.3" markerEnd={`url(#${mhaArrId})`} />
                  </>
                ) : (
                  <path d={`M 310 ${h.y + 13} C 334 ${h.y + 13}, 334 72, 360 72`} fill="none" stroke="#0d9488" strokeWidth="1.5" markerEnd={`url(#${mhaArrId})`} />
                )}
              </g>
            ))}

            {attnArch === 'gqa' && (
              <g>
                <rect x="364" y="38" width="144" height="68" rx="10" fill="#ccfbf1" stroke="#0d9488" strokeWidth="2" />
                <text x="436" y="65" textAnchor="middle" fontSize="12" fontWeight="800" fill="#0f766e">
                  共享同一组 K / V
                </text>
                <text x="436" y="84" textAnchor="middle" fontSize="10.5" fill="#115e59">
                  KV Cache 显存降为 1/4！
                </text>
                <line x1="508" y1="72" x2="574" y2="72" stroke="#7c3aed" strokeWidth="1.6" markerEnd={`url(#${mhaArrId})`} />
              </g>
            )}

            {/* Right: Concat Output */}
            <rect x="578" y="40" width="130" height="64" rx="10" fill="#f5f3ff" stroke="#c4b5fd" strokeWidth="1.5" />
            <text x="643" y="66" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#6d28d9">
              拼接合并 Concat
            </text>
            <text x="643" y="86" textAnchor="middle" fontSize="10.5" fill="#4c1d95">
              × W_O 回到 [N, d]
            </text>
          </svg>
        </div>

        <p style={{ margin: '8px 0 0', fontSize: 13, color: 'var(--ink-muted)' }}>
          {attnArch === 'mha'
            ? '传统 MHA（多头注意力）给 4 个视角各自配备独立的一套 K 和 V，表达力极强但第 5 章的 KV Cache 显存占用会成倍暴涨。'
            : '现代大模型（如 Llama / Qwen / DeepSeek）普遍采用 GQA：4 个 Query 专家头继续各自提问，但共享同一组 Key/Value，几乎不损精度却把第 5 章的 KV Cache 显存直接压缩 75%！'}
        </p>
      </div>

      <div
        className="panel-card"
        style={{
          marginTop: 16,
          borderColor: 'var(--q-border)',
          background: '#f8fbff',
        }}
      >
        <div className="panel-title">
          <span style={{ color: 'var(--q-color)' }}>
            本章核心总结：把句意理解、Q/K/V 与训练/推理彻底串起来
          </span>
          <span className="shape-badge q">零基础必背心法</span>
        </div>

        <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13.5, color: 'var(--ink-muted)', lineHeight: 1.75 }}>
          <li>
            <strong>1. 每一层都在升级理解句意：</strong>Self-Attention 会在第 4 章的 32～80 层里反复执行，让每个词从<strong>“自己的视角”</strong>通过点积衡量前面哪些词对理解我最重要（重要程度因词而异，所以才需要一张 <code className="mono">N × N</code> 二维矩阵）。
          </li>
          <li>
            <strong>2. 分清「临时半成品」与「永久权重」：</strong><code className="mono">Q、K、V</code> 不是存下来的参数，换一句话就会全部重新算一遍；真正被训练修改、并永久存进模型文件里的，是全网共用的<strong>权重矩阵</strong>——包括词向量表 <code className="mono">E</code>、每层生成 Q/K/V 的加工矩阵 <code className="mono">W_Q / W_K / W_V / W_O</code>、占大模型约 <strong>2/3 参数量</strong>的 <code className="mono">FFN</code> 知识仓库，以及 <code className="mono">RMSNorm</code> 与末尾 <code className="mono">LM Head</code>。
          </li>
        </ul>

        <div className="callout-strip" style={{ marginTop: 12, background: '#ffffff' }}>
          <div>
            <strong>一句话串联全流程：</strong>
          </div>
          <div style={{ marginTop: 4 }}>
            • <strong>训练时：</strong>把海量句子一次性送入并盖上<strong>因果遮罩</strong>（逼每个位置只看左边猜下一个词），按猜错的误差反向传播微调全网几十亿个通用权重矩阵。
          </div>
          <div style={{ marginTop: 3 }}>
            • <strong>推理时：</strong>权重全部冻结只读，每轮通过几十层 Self-Attention 与 FFN 吃透当前句意，最后交给第 4 章的 LM Head 猜出下一个词！
          </div>
        </div>
      </div>
    </div>
  );
}
