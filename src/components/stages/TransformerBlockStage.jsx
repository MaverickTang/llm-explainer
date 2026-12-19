import { useEffect, useId, useMemo, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';

const CANDIDATES = [
  { token: '天气', logit: 8.4 },
  { token: '心情', logit: 7.9 },
  { token: '阳光', logit: 6.1 },
  { token: '适合', logit: 4.5 },
  { token: '下雨', logit: 2.2 },
];

const STEPS = [
  {
    short: 'RMSNorm 归一化',
    title: '1. 归一化（RMSNorm）：先把向量数值拉回稳定尺度',
    desc: '防止向量经过几十层计算后数字变得过大或过小，让每一层计算稳定可控。右侧可拖动滑块体验 RMSNorm 的“自动稳压”效果！',
  },
  {
    short: 'Attention + 残差',
    title: '2. Self-Attention（横向交流）+ 残差高速公路（+）',
    desc: 'Attention 算出要补充的上下文增量 Δ，再直接加回原始输入 x。右侧可开关残差，看 30 层传递后原始信号是否消失！',
  },
  {
    short: 'FFN + 残差',
    title: '3. 前馈网络 FFN（纵向思考）+ 残差（+）',
    desc: '每个词各自把向量升维到更宽的隐藏层（如 d → 4d → d），点亮与当前语境相关的知识神经元、熄灭无关神经元，再压缩回原维度并加上残差。',
  },
  {
    short: '堆叠几十层',
    title: '4. 把上述“Attention + FFN”模块重复堆叠几十层（如 32～80 层）',
    desc: '浅层抓词组与语法，中层消除歧义并锁定指代，深层凝聚整句意图。右侧拖动层数滑块观察句子的理解如何层层升级！',
  },
  {
    short: 'LM Head 选词',
    title: '5. 末尾投影到整本词表（Logits）并决定选哪个字',
    desc: '取最后一行向量乘以词表权重，为词典里的候选词打分（Logits）。右侧可体验 Greedy、Temperature 温度与 Top-p 核采样！',
  },
];

// Step 2 FFN real matrices: x [1, 3] × W_up [3, 6] -> ReLU -> × W_down [6, 3]
const FFN_TOPICS = {
  apple_phone: {
    label: '语境 A：“买了一台苹果”',
    hint: '点亮「科技 / 购物 / 语法」，熄灭「水果 / 地理 / 历史」',
    x: [0.2, 0.9, 0.7],
  },
  beijing: {
    label: '语境 B：“北京是首都”',
    hint: '点亮「地理 / 历史 / 语法」，熄灭「水果 / 科技 / 购物」',
    x: [0.9, 0.1, 0.8],
  },
};

const FFN_NEURONS = ['N₁ 水果', 'N₂ 科技', 'N₃ 购物', 'N₄ 地理', 'N₅ 历史', 'N₆ 语法'];

const W_UP = [
  [-0.8, -0.7, -0.6, 1.1, 0.9, 0.3],
  [-0.5, 1.2, 1.0, -0.9, -0.8, 0.2],
  [-0.3, 0.2, 0.1, 0.3, 0.2, 0.4],
];

const W_DOWN = [
  [0.5, -0.3, 0.2],
  [-0.2, 0.6, 0.3],
  [0.1, 0.4, 0.2],
  [0.6, -0.2, 0.3],
  [0.4, 0.1, 0.2],
  [0.1, 0.1, 0.3],
];

// Step 3 Depth evolution tokens
const DEPTH_TOKENS = ['小明', '买', '了', '一台', '苹果', '，', '它', '很', '好用'];

function computeSoftmax(candidates, t) {
  const maxL = Math.max(...candidates.map((c) => c.logit));
  const exps = candidates.map((c) => Math.exp((c.logit - maxL) / t));
  const sum = exps.reduce((a, b) => a + b, 0);
  return candidates.map((c, idx) => ({
    ...c,
    expVal: Math.exp(c.logit / t),
    prob: exps[idx] / sum,
  }));
}

export default function TransformerBlockStage({ onStepVisited, onJumpChapter, globalExpanded }) {
  const uid = useId().replace(/:/g, '');
  const blkArrId = `blk-arr-${uid}`;
  const resBlueId = `res-b-${uid}`;
  const resAmberId = `res-a-${uid}`;
  const ffnArrId = `ffn-arr-${uid}`;

  const [step, setStep] = useState(0);
  // Step 0: RMSNorm scale
  const [normScale, setNormScale] = useState(4);
  // Step 1: Residual toggle
  const [useResidual, setUseResidual] = useState(true);
  // Step 2: FFN topic
  const [ffnTopic, setFfnTopic] = useState('apple_phone');
  // Step 3: Layer depth slider (1..32)
  const [layerNum, setLayerNum] = useState(16);
  // Step 4: Sampling controls
  const [mode, setMode] = useState('greedy');
  const [temp, setTemp] = useState(0.8);
  const [useTopP, setUseTopP] = useState(false);

  useEffect(() => {
    if (step === STEPS.length - 1 && onStepVisited) onStepVisited();
  }, [step, onStepVisited]);

  const handleStep = (nextOrFn) => {
    setStep((prev) => (typeof nextOrFn === 'function' ? nextOrFn(prev) : nextOrFn));
  };

  // Step 0 math: RMSNorm
  const rawVec = [1.0 * normScale, -0.5 * normScale, 1.0 * normScale];
  const meanSq = rawVec.reduce((acc, v) => acc + v * v, 0) / rawVec.length;
  const rmsVal = Math.sqrt(meanSq);
  const normVec = rawVec.map((v) => v / rmsVal);

  // Step 1 math: Residual add + 30-layer attenuation
  const resX = [0.8, -0.3, 0.5];
  const resDelta = [0.15, 0.42, -0.1];
  const resOut = resX.map((v, i) => (useResidual ? v + resDelta[i] : resDelta[i]));
  const retentionPoints = [1, 10, 20, 30].map((L) => ({
    layer: L,
    keepOn: 100,
    keepOff: Math.pow(0.8, L) * 100,
  }));

  // Step 2 math: FFN 3 -> 6 -> 3
  const ffnData = useMemo(() => {
    const x = FFN_TOPICS[ffnTopic].x;
    const hRaw = FFN_NEURONS.map((_, j) =>
      x.reduce((acc, xv, k) => acc + xv * W_UP[k][j], 0),
    );
    const hAct = hRaw.map((v) => Math.max(0, v));
    const out = [0, 1, 2].map((d) =>
      hAct.reduce((acc, hv, j) => acc + hv * W_DOWN[j][d], 0),
    );
    const withRes = x.map((xv, d) => xv + out[d]);
    return { x, hRaw, hAct, out, withRes };
  }, [ffnTopic]);

  // Step 3 depth stage
  const depthStage = layerNum <= 8 ? 'shallow' : layerNum <= 20 ? 'middle' : 'deep';

  // Step 4 math: Sampling
  const samplingData = useMemo(() => {
    const effectiveT = mode === 'greedy' ? 1.0 : temp;
    const rawList = computeSoftmax(CANDIDATES, effectiveT);
    const topPThreshold = 0.9;

    if (mode === 'greedy' || !useTopP) {
      return rawList.map((c, idx) => ({
        ...c,
        rawProb: c.prob,
        finalProb: c.prob,
        kept: mode === 'greedy' ? idx === 0 : true,
        filteredByTopP: false,
      }));
    }

    let cum = 0;
    const withKept = rawList.map((c, idx) => {
      const keep = idx === 0 || cum < topPThreshold;
      cum += c.prob;
      return { ...c, keep };
    });
    const keptSum = withKept.reduce((acc, c) => acc + (c.keep ? c.prob : 0), 0);
    return withKept.map((c) => ({
      ...c,
      rawProb: c.prob,
      finalProb: c.keep ? c.prob / keptSum : 0,
      kept: c.keep,
      filteredByTopP: !c.keep,
    }));
  }, [mode, temp, useTopP]);

  const shapes =
    step === 0
      ? [
          { label: `输入放大: ${normScale}×`, tone: normScale >= 5 ? 'hot' : 'q' },
          { label: `RMS = ${rmsVal.toFixed(2)} → 输出稳态`, tone: 'kv' },
        ]
      : step === 1
        ? [
            { label: 'Hidden: [seq, d]', tone: 'q' },
            { label: useResidual ? '残差: 开启 (+x)' : '残差: 关闭 (覆盖!)', tone: useResidual ? 'kv' : 'hot' },
          ]
        : step === 2
          ? [
              { label: 'FFN: 3 → 6 → 3 (真实 d → 4d → d)', tone: 'v' },
              {
                label: `点亮 ${ffnData.hAct.filter((v) => v > 0).length}/6 个神经元`,
                tone: 'kv',
              },
            ]
          : step === 3
            ? [
                { label: `当前第 ${layerNum} / 32 层`, tone: 'kv' },
                {
                  label:
                    depthStage === 'shallow'
                      ? '浅层: 词组与语法'
                      : depthStage === 'middle'
                        ? '中层: 消歧与指代'
                        : '深层: 凝聚整句意图',
                  tone: depthStage === 'deep' ? 'hot' : 'w',
                },
              ]
            : [
                { label: 'Logits: [1, Vocab_Size]', tone: 'hot' },
                {
                  label:
                    mode === 'greedy'
                      ? 'Greedy argmax 锁定第 1 名'
                      : `Temp=${temp}${useTopP ? ' · Top-p=0.9' : ''}`,
                  tone: 'w',
                },
              ];

  const stateBadge = (id) => (step === id ? '执行中' : step > id ? '已完成' : '待执行');
  const boxColors = (id, activeFill, activeStroke, activeText) => {
    if (step === id) return { fill: activeFill, stroke: activeStroke, sw: 2.2, text: activeText };
    if (step > id) return { fill: '#0f2222', stroke: '#24635f', sw: 1.4, text: '#4fd1c5' };
    return { fill: '#17171a', stroke: '#2d2d33', sw: 1.3, text: '#a19f9a' };
  };

  const c0 = boxColors(0, '#131c2b', '#7ab3f8', '#7ab3f8');
  const c1 = boxColors(1, '#1b1629', '#b497f8', '#b497f8');
  const c2 = boxColors(2, '#211b10', '#eab354', '#eab354');
  const c3 = boxColors(3, '#0f2222', '#4fd1c5', '#4fd1c5');
  const c4 = boxColors(4, '#261614', '#d4735e', '#d4735e');

  return (
    <div>
      <StepControls
        steps={STEPS}
        stepIndex={step}
        onStepChange={handleStep}
        shapes={shapes}
        pipelineNodes={
          step === 0
            ? ['rmsnorm']
            : step === 1
              ? ['attention', 'residual']
              : step === 2
                ? ['ffn', 'residual']
                : step === 3
                  ? ['rmsnorm', 'attention', 'residual', 'ffn']
                  : ['lmhead']
        }
        pipelineNote={`主干计算与选词：${STEPS[step].title}`}
        onJumpChapter={onJumpChapter}
        globalExpanded={globalExpanded}
      >
        <div className="grid-2" style={{ alignItems: 'start' }}>
          {/* Left: Clickable Transformer Block Architecture SVG (Top-arrow overlap fixed!) */}
          <div className="panel-card">
            <div className="panel-title">
              <span>Transformer Block 内部架构图（点击切换步）</span>
              <span className="shape-badge q">第 {step + 1}/5 环</span>
            </div>
            <svg viewBox="0 0 380 422" style={{ width: '100%', height: 'auto', display: 'block', background: '#121214', borderRadius: 10, border: '1px solid var(--border)' }}>
              <defs>
                <marker id={blkArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                </marker>
                <marker id={resBlueId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7ab3f8" />
                </marker>
                <marker id={resAmberId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#eab354" />
                </marker>
              </defs>

              {/* Input node */}
              <rect x="115" y="8" width="196" height="26" rx="8" fill="#17171a" stroke="#2d2d33" />
              <text x="213" y="25" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#f2efe9">
                输入向量 X [seq, d]
              </text>

              {/* Outer Layer Stack Container (Step 3) — title split left/right cleanly away from x=213 arrow */}
              <g style={{ cursor: 'pointer' }} onClick={() => handleStep(3)}>
                <rect
                  x="18"
                  y="56"
                  width="346"
                  height="286"
                  rx="14"
                  fill={step === 3 ? '#0f2222' : '#0f0f11'}
                  fillOpacity={step === 3 ? '0.65' : '0.8'}
                  stroke={c3.stroke}
                  strokeWidth={step === 3 ? '2.2' : '1.4'}
                  strokeDasharray="6 4"
                />
                <text x="28" y="49" textAnchor="start" fontSize="10.5" fontWeight="700" fill={c3.text}>
                  ④ 重复堆叠 × 32~80 层
                </text>
                <text x="360" y="49" textAnchor="end" fontSize="10.5" fontWeight="700" fill={c3.text}>
                  （{stateBadge(3)}）
                </text>
              </g>

              {/* Vertical entry arrow cleanly passing between the left/right header texts */}
              <line x1="213" y1="34" x2="213" y2="75" stroke="#7a7873" strokeWidth="1.5" markerEnd={`url(#${blkArrId})`} />

              {/* Residual 1 Bypass Arc (Left side) */}
              <path
                d="M 213 64 L 68 64 Q 56 64 56 76 L 56 192 Q 56 204 68 204 L 195 204"
                fill="none"
                stroke="#7ab3f8"
                strokeWidth={step === 1 ? '2.2' : '1.5'}
                strokeDasharray="4 3"
                markerEnd={`url(#${resBlueId})`}
              />
              <rect x="30" y="124" width="52" height="22" rx="8" fill="#131c2b" stroke="#355582" />
              <text x="56" y="139" textAnchor="middle" fontSize="10" fontWeight="700" fill="#7ab3f8">
                残差 +x
              </text>

              {/* Step 0: RMSNorm */}
              <g style={{ cursor: 'pointer' }} onClick={() => handleStep(0)}>
                <rect x="115" y="80" width="196" height="40" rx="9" fill={c0.fill} stroke={c0.stroke} strokeWidth={c0.sw} />
                <text x="213" y="97" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={c0.text}>
                  ① RMSNorm 归一化（{stateBadge(0)}）
                </text>
                <text x="213" y="112" textAnchor="middle" fontSize="10" fill="#7a7873">
                  数值尺度拉回稳定，防越算越炸
                </text>
              </g>
              <line x1="213" y1="120" x2="213" y2="134" stroke="#7a7873" strokeWidth="1.5" markerEnd={`url(#${blkArrId})`} />

              {/* Step 1: Self-Attention */}
              <g style={{ cursor: 'pointer' }} onClick={() => handleStep(1)}>
                <rect x="115" y="138" width="196" height="44" rx="9" fill={c1.fill} stroke={c1.stroke} strokeWidth={c1.sw} />
                <text x="213" y="157" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={c1.text}>
                  ② Self-Attention（{stateBadge(1)}）
                </text>
                <text x="213" y="173" textAnchor="middle" fontSize="10" fill="#7a7873">
                  词与词横向开会交流上下文
                </text>
              </g>
              <line x1="213" y1="182" x2="213" y2="190" stroke="#7a7873" strokeWidth="1.5" />

              {/* Residual 1 (+) circle */}
              <circle cx="213" cy="204" r="12" fill="#131c2b" stroke="#7ab3f8" strokeWidth="1.8" />
              <text x="213" y="209" textAnchor="middle" fontSize="14" fontWeight="800" fill="#7ab3f8">+</text>
              <line x1="213" y1="216" x2="213" y2="230" stroke="#7a7873" strokeWidth="1.5" markerEnd={`url(#${blkArrId})`} />

              {/* Residual 2 Bypass Arc (Left side) */}
              <path
                d="M 213 222 L 76 222 Q 64 222 64 234 L 64 300 Q 64 312 76 312 L 195 312"
                fill="none"
                stroke="#eab354"
                strokeWidth={step === 2 ? '2.2' : '1.5'}
                strokeDasharray="4 3"
                markerEnd={`url(#${resAmberId})`}
              />
              <rect x="36" y="256" width="52" height="22" rx="8" fill="#211b10" stroke="#6e5222" />
              <text x="62" y="271" textAnchor="middle" fontSize="10" fontWeight="700" fill="#eab354">
                残差 +x
              </text>

              {/* Step 2: RMSNorm + FFN (d -> 4d -> d) */}
              <g style={{ cursor: 'pointer' }} onClick={() => handleStep(2)}>
                <rect x="115" y="234" width="196" height="54" rx="10" fill={c2.fill} stroke={c2.stroke} strokeWidth={c2.sw} />
                <text x="213" y="253" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={c2.text}>
                  ③ RMSNorm → FFN（{stateBadge(2)}）
                </text>
                <text x="213" y="269" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#c9a566">
                  升维再降维：d → 4d → d
                </text>
                <text x="213" y="282" textAnchor="middle" fontSize="9.5" fill="#c9a566">
                  每个词闭门消化并检索参数知识
                </text>
              </g>
              <line x1="213" y1="288" x2="213" y2="298" stroke="#7a7873" strokeWidth="1.5" />

              {/* Residual 2 (+) circle */}
              <circle cx="213" cy="312" r="12" fill="#211b10" stroke="#eab354" strokeWidth="1.8" />
              <text x="213" y="317" textAnchor="middle" fontSize="14" fontWeight="800" fill="#eab354">+</text>

              {/* Exit to LM Head */}
              <line x1="213" y1="324" x2="213" y2="358" stroke="#7a7873" strokeWidth="1.6" markerEnd={`url(#${blkArrId})`} />

              {/* Step 4: LM Head */}
              <g style={{ cursor: 'pointer' }} onClick={() => handleStep(4)}>
                <rect x="85" y="362" width="256" height="48" rx="10" fill={c4.fill} stroke={c4.stroke} strokeWidth={c4.sw} />
                <text x="213" y="382" textAnchor="middle" fontSize="12" fontWeight="700" fill={c4.text}>
                  ⑤ LM Head → 整本词表打分（{stateBadge(4)}）
                </text>
                <text x="213" y="400" textAnchor="middle" fontSize="10" fill="#c98c7e">
                  取最后一行乘词表矩阵 [d, Vocab] → 选词输出
                </text>
              </g>
            </svg>
          </div>

          {/* Right: Step-Synced Dedicated Micro-Laboratory */}
          <div className="panel-card anim-pop" key={`lab-${step}`}>
            {/* LAB 0: RMSNorm Auto-Leveler */}
            {step === 0 && (
              <>
                <div className="panel-title">
                  <span>第 1 层实验室：RMSNorm“自动稳压器”</span>
                  <span className={`shape-badge ${normScale >= 5 ? 'hot' : 'kv'}`}>
                    当前输入放大 {normScale}×
                  </span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 10 }}>
                  {[
                    { s: 1, label: '1× 正常' },
                    { s: 5, label: '5× 偏大' },
                    { s: 10, label: '10× 数值爆炸' },
                  ].map((p) => (
                    <button
                      key={p.s}
                      type="button"
                      className={`seg-btn ${normScale === p.s ? 'active' : ''}`}
                      onClick={() => setNormScale(p.s)}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12, fontSize: 12.5 }}>
                  <span style={{ fontWeight: 600, whiteSpace: 'nowrap' }}>放大倍数 {normScale}×</span>
                  <input
                    type="range"
                    min="1"
                    max="10"
                    step="0.5"
                    value={normScale}
                    onChange={(e) => setNormScale(Number(e.target.value))}
                    style={{ flex: 1, minWidth: 0 }}
                  />
                </div>

                <div style={{ padding: 11, borderRadius: 10, background: normScale >= 5 ? 'var(--hot-bg)' : 'var(--surface-muted)', border: `1px solid ${normScale >= 5 ? 'var(--hot-border)' : 'var(--border)'}`, marginBottom: 10 }}>
                  <div style={{ fontSize: 12, fontWeight: 700, color: normScale >= 5 ? 'var(--hot-color)' : 'var(--ink-muted)', marginBottom: 7 }}>
                    归一化前（原始向量 x）{normScale >= 5 ? '⚠ 数值飙升！' : ''}
                  </div>
                  {rawVec.map((val, d) => (
                    <div key={d} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 5 }}>
                      <span className="mono" style={{ width: 42, fontSize: 11.5 }}>维度 {d}</span>
                      <div style={{ flex: 1, height: 14, borderRadius: 5, background: '#0f0f11', overflow: 'hidden' }}>
                        <div
                          style={{
                            width: `${Math.min(100, (Math.abs(val) / 10) * 100)}%`,
                            height: '100%',
                            background: normScale >= 5 ? 'var(--hot-color)' : 'var(--q-color)',
                            transition: 'width 0.25s ease',
                          }}
                        />
                      </div>
                      <span className="mono" style={{ width: 52, textAlign: 'right', fontSize: 12, fontWeight: 700 }}>
                        {val >= 0 ? `+${val.toFixed(2)}` : val.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>

                <div style={{ padding: 11, borderRadius: 10, background: 'var(--kv-bg)', border: '1px solid var(--kv-border)' }}>
                  <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--kv-color)', marginBottom: 7 }}>
                    归一化后（RMSNorm 输出：x ÷ RMS={rmsVal.toFixed(2)}）✅ 永远稳在安全区间！
                  </div>
                  {normVec.map((val, d) => (
                    <div key={d} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 5 }}>
                      <span className="mono" style={{ width: 42, fontSize: 11.5 }}>维度 {d}</span>
                      <div style={{ flex: 1, height: 14, borderRadius: 5, background: '#0f0f11', overflow: 'hidden' }}>
                        <div
                          style={{
                            width: `${(Math.abs(val) / 2.0) * 100}%`,
                            height: '100%',
                            background: 'var(--kv-color)',
                          }}
                        />
                      </div>
                      <span className="mono" style={{ width: 52, textAlign: 'right', fontSize: 12, fontWeight: 700, color: 'var(--kv-color)' }}>
                        {val >= 0 ? `+${val.toFixed(2)}` : val.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>

                <div className="callout-strip">
                  <strong>你发现了什么？</strong>不管输入被放大 1 倍还是 10 倍，输出始终稳稳停在 <strong>[+1.15, -0.58, +1.15]</strong>——压住了失控的音量，同时完美保留“维度 0 和 2 一样大、维度 1 相反且一半大小”的语义比例！
                </div>
              </>
            )}

            {/* LAB 1: Residual Connection + 30-layer Signal Decay */}
            {step === 1 && (
              <>
                <div className="panel-title">
                  <span>第 2 环实验室：残差连接（+x）如何拯救深层网络？</span>
                  <span className={`shape-badge ${useResidual ? 'kv' : 'hot'}`}>
                    {useResidual ? '直通捷径开启' : '无残差覆盖'}
                  </span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 12 }}>
                  <button
                    type="button"
                    className={`seg-btn ${useResidual ? 'active' : ''}`}
                    onClick={() => setUseResidual(true)}
                  >
                    ✅ 开启残差（输出 = x + Δ）
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${!useResidual ? 'active' : ''}`}
                    onClick={() => setUseResidual(false)}
                  >
                    ❌ 关闭残差（输出 = Δ 直接覆盖）
                  </button>
                </div>

                <div className="matrix-grid" style={{ marginBottom: 12 }}>
                  <div className="matrix-row q-row active">
                    <span className="row-label" style={{ minWidth: 86 }}>原向量 x</span>
                    <div className="vec-cells">
                      {resX.map((v, i) => (
                        <span key={i} className="vec-cell q">{v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}</span>
                      ))}
                    </div>
                  </div>
                  <div className="matrix-row">
                    <span className="row-label" style={{ minWidth: 86 }}>Attn 增量 Δ</span>
                    <div className="vec-cells">
                      {resDelta.map((v, i) => (
                        <span key={i} className="vec-cell w">{v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}</span>
                      ))}
                    </div>
                  </div>
                  <div className={`matrix-row ${useResidual ? 'ok-row' : 'hot-row'}`}>
                    <span className="row-label" style={{ minWidth: 86 }}>
                      {useResidual ? '输出 x + Δ' : '输出仅剩 Δ'}
                    </span>
                    <div className="vec-cells">
                      {resOut.map((v, i) => (
                        <span key={i} className={`vec-cell ${useResidual ? 'kv' : 'hot'}`} style={{ fontWeight: 700 }}>
                          {v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>

                <div style={{ padding: 11, borderRadius: 10, background: 'var(--surface-muted)', border: '1px solid var(--border)' }}>
                  <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--ink-muted)', marginBottom: 8 }}>
                    经过 30 层接力传递后，最初的“原始词义信号”还剩多少？
                  </div>
                  {retentionPoints.map((pt) => {
                    const pct = useResidual ? pt.keepOn : pt.keepOff;
                    return (
                      <div key={pt.layer} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                        <span className="mono" style={{ width: 52, fontSize: 11.5 }}>第 {pt.layer} 层</span>
                        <div style={{ flex: 1, height: 14, borderRadius: 5, background: '#0f0f11', overflow: 'hidden' }}>
                          <div
                            style={{
                              width: `${Math.max(2, pct)}%`,
                              height: '100%',
                              background: useResidual ? 'var(--ok-color)' : 'var(--hot-color)',
                              transition: 'width 0.3s ease',
                            }}
                          />
                        </div>
                        <span className="mono" style={{ width: 48, textAlign: 'right', fontSize: 11.5, fontWeight: 700, color: useResidual ? 'var(--ok-color)' : 'var(--hot-color)' }}>
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                    );
                  })}
                </div>

                <div className="callout-strip">
                  {useResidual
                    ? '开启残差后，每一层不需要从零重写整个词向量，只需打一个“微调补丁 Δ”加回原主干——就像接力赛里保留了原始信件，只在末尾批注新线索！'
                    : '⚠️ 关闭残差后，如果每层衰减到 80%，传递 30 层后原始语义只剩 0.8³⁰ ≈ 0.1%，深层彻底“忘了开头在说什么”，训练时也根本传不回梯度！'}
                </div>
              </>
            )}

            {/* LAB 2: FFN d -> 4d -> d Neural Knowledge Retrieval SVG */}
            {step === 2 && (
              <>
                <div className="panel-title">
                  <span>第 3 环实验室：FFN 升维点亮“参数知识神经元”</span>
                  <span className="shape-badge v">d=3 → 6 → 3</span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 10 }}>
                  {Object.entries(FFN_TOPICS).map(([key, item]) => (
                    <button
                      key={key}
                      type="button"
                      className={`seg-btn ${ffnTopic === key ? 'active' : ''}`}
                      onClick={() => setFfnTopic(key)}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>

                <div className="global-pipeline-scroll">
                  <svg viewBox="0 0 430 236" style={{ width: '100%', minWidth: 320, height: 'auto', display: 'block', background: '#121214', borderRadius: 10, border: '1px solid var(--border)' }}>
                    <defs>
                      <marker id={ffnArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                      </marker>
                    </defs>

                    <text x="52" y="18" textAnchor="middle" fontSize="10" fontWeight="700" fill="#7ab3f8">输入 d=3</text>
                    <text x="215" y="18" textAnchor="middle" fontSize="10" fontWeight="700" fill="#eab354">升维隐藏层（演示 2d=6，真实 4d）</text>
                    <text x="378" y="18" textAnchor="middle" fontSize="10" fontWeight="700" fill="#4fd1c5">压缩回 d=3</text>

                    {/* Connections Input -> Hidden */}
                    {ffnData.x.map((_, i) =>
                      ffnData.hAct.map((hv, j) => {
                        const y1 = 62 + i * 62;
                        const y2 = 42 + j * 31;
                        const lit = hv > 0;
                        return (
                          <line
                            key={`in-${i}-${j}`}
                            x1="82"
                            y1={y1}
                            x2="152"
                            y2={y2}
                            stroke={lit ? '#eab354' : '#2d2d33'}
                            strokeWidth={lit ? '1.3' : '0.8'}
                            strokeOpacity={lit ? '0.65' : '0.6'}
                          />
                        );
                      }),
                    )}

                    {/* Connections Hidden -> Output */}
                    {ffnData.hAct.map((hv, j) =>
                      ffnData.out.map((_, d) => {
                        const y1 = 42 + j * 31;
                        const y2 = 62 + d * 62;
                        const lit = hv > 0;
                        return (
                          <line
                            key={`out-${j}-${d}`}
                            x1="278"
                            y1={y1}
                            x2="346"
                            y2={y2}
                            stroke={lit ? '#4fd1c5' : '#2d2d33'}
                            strokeWidth={lit ? '1.3' : '0.8'}
                            strokeOpacity={lit ? '0.65' : '0.6'}
                          />
                        );
                      }),
                    )}

                    {/* Left Input Nodes */}
                    {ffnData.x.map((xv, i) => (
                      <g key={`xi-${i}`}>
                        <rect x="20" y={46 + i * 62} width="62" height="32" rx="8" fill="#131c2b" stroke="#355582" strokeWidth="1.4" />
                        <text x="51" y={60 + i * 62} textAnchor="middle" fontSize="9.5" fill="#7ab3f8">特征 x{i + 1}</text>
                        <text x="51" y={73 + i * 62} textAnchor="middle" fontSize="11" fontWeight="700" fill="#f2efe9">{xv.toFixed(1)}</text>
                      </g>
                    ))}

                    {/* Center Expanded Knowledge Neurons */}
                    {FFN_NEURONS.map((label, j) => {
                      const val = ffnData.hAct[j];
                      const lit = val > 0;
                      return (
                        <g key={label}>
                          <rect
                            x="154"
                            y={29 + j * 31}
                            width="124"
                            height="25"
                            rx="7"
                            fill={lit ? '#2e2413' : '#17171a'}
                            stroke={lit ? '#eab354' : '#2d2d33'}
                            strokeWidth={lit ? '1.8' : '1.1'}
                          />
                          <text
                            x="164"
                            y={45 + j * 31}
                            fontSize="10.5"
                            fontWeight={lit ? '700' : '500'}
                            fill={lit ? '#c9a566' : '#7a7873'}
                          >
                            {label}
                          </text>
                          <text
                            x="270"
                            y={45 + j * 31}
                            textAnchor="end"
                            fontSize="10.5"
                            fontWeight="700"
                            fill={lit ? '#eab354' : '#7a7873'}
                          >
                            {lit ? val.toFixed(2) : '0.00'}
                          </text>
                        </g>
                      );
                    })}

                    {/* Right Output Nodes */}
                    {ffnData.out.map((ov, d) => (
                      <g key={`xo-${d}`}>
                        <rect x="348" y={46 + d * 62} width="64" height="32" rx="8" fill="#0f2222" stroke="#24635f" strokeWidth="1.4" />
                        <text x="380" y={60 + d * 62} textAnchor="middle" fontSize="9.5" fill="#4fd1c5">知识增量</text>
                        <text x="380" y={73 + d * 62} textAnchor="middle" fontSize="11" fontWeight="700" fill="#f2efe9">
                          {ov >= 0 ? `+${ov.toFixed(2)}` : ov.toFixed(2)}
                        </text>
                      </g>
                    ))}
                  </svg>
                </div>

                <div className="callout-strip">
                  <strong>当前触发：</strong>{FFN_TOPICS[ffnTopic].hint}。
                  <br />
                  大模型大约 <strong>2/3 的参数量都住在 FFN 里</strong>——Self-Attention 负责把前面的线索搬过来，FFN 则像打开一座 4 倍宽的档案室，按线索点亮对应的记忆神经元，再加回主干（残差 +x）！
                </div>
              </>
            )}

            {/* LAB 3: 32-Layer Depth Progression Slider */}
            {step === 3 && (
              <>
                <div className="panel-title">
                  <span>第 4 环实验室：第 1 层 → 第 32 层，句意如何层层提炼？</span>
                  <span className="shape-badge kv">第 {layerNum} 层</span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 10 }}>
                  <button type="button" className={`seg-btn ${depthStage === 'shallow' ? 'active' : ''}`} onClick={() => setLayerNum(4)}>
                    浅层（第 4 层）
                  </button>
                  <button type="button" className={`seg-btn ${depthStage === 'middle' ? 'active' : ''}`} onClick={() => setLayerNum(16)}>
                    中层（第 16 层）
                  </button>
                  <button type="button" className={`seg-btn ${depthStage === 'deep' ? 'active' : ''}`} onClick={() => setLayerNum(32)}>
                    深层（第 32 层）
                  </button>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12, fontSize: 12.5 }}>
                  <span style={{ fontWeight: 600, whiteSpace: 'nowrap' }}>层数深度：{layerNum} / 32</span>
                  <input
                    type="range"
                    min="1"
                    max="32"
                    value={layerNum}
                    onChange={(e) => setLayerNum(Number(e.target.value))}
                    style={{ flex: 1, minWidth: 0 }}
                  />
                </div>

                {/* Sentence token pills highlighting different layers' focus */}
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 12 }}>
                  {DEPTH_TOKENS.map((tok, i) => {
                    let bg = 'var(--surface)';
                    let border = 'var(--border)';
                    let color = 'var(--ink)';
                    if (depthStage === 'shallow' && (i === 1 || i === 2 || i === 3 || i === 4)) {
                      bg = 'var(--q-bg)';
                      border = 'var(--q-color)';
                      color = 'var(--q-color)';
                    } else if (depthStage === 'middle' && (i === 3 || i === 4 || i === 6)) {
                      bg = 'var(--w-bg)';
                      border = 'var(--w-color)';
                      color = 'var(--w-color)';
                    } else if (depthStage === 'deep' && i === DEPTH_TOKENS.length - 1) {
                      bg = 'var(--hot-bg)';
                      border = 'var(--hot-color)';
                      color = 'var(--hot-color)';
                    }
                    return (
                      <span
                        key={`${tok}-${i}`}
                        style={{
                          padding: '6px 9px',
                          borderRadius: 8,
                          border: `1.8px solid ${border}`,
                          background: bg,
                          color,
                          fontSize: 13,
                          fontWeight: 700,
                          transition: 'all 0.25s ease',
                        }}
                      >
                        {tok}
                      </span>
                    );
                  })}
                </div>

                <div
                  style={{
                    padding: 12,
                    borderRadius: 10,
                    background:
                      depthStage === 'shallow'
                        ? 'var(--q-bg)'
                        : depthStage === 'middle'
                          ? 'var(--w-bg)'
                          : 'var(--ok-bg)',
                    border: `1px solid ${
                      depthStage === 'shallow'
                        ? 'var(--q-border)'
                        : depthStage === 'middle'
                          ? 'var(--w-border)'
                          : 'var(--ok-border)'
                    }`,
                    fontSize: 13,
                    lineHeight: 1.7,
                  }}
                >
                  {depthStage === 'shallow' && (
                    <>
                      <strong>浅层（第 1～8 层）：识别词组与基础语法</strong>
                      <br />
                      刚认出 <strong>「买 + 了」</strong> 是动词搭配、<strong>「一台 + 苹果」</strong> 是量词加名词。但此时模型还没想透：这个“苹果”到底是水果还是手机？“它”又是指谁？
                    </>
                  )}
                  {depthStage === 'middle' && (
                    <>
                      <strong>中层（第 9～20 层）：消除歧义与跨词指代</strong>
                      <br />
                      通过多轮 Self-Attention + FFN：<strong>「苹果」</strong>结合量词「一台」与动词「买」，彻底消歧为<strong>“手机/电脑”</strong>；<strong>「它」</strong>则顺着注意力连回<strong>「苹果」</strong>，完成指代绑定！
                    </>
                  )}
                  {depthStage === 'deep' && (
                    <>
                      <strong>深层（第 21～32 层）：全部信息汇入最后一行「好用」</strong>
                      <br />
                      经过几十层接力，最后一行向量<strong>「好用」</strong>已经融合了整句“小明买了苹果电子产品并给予好评”的全部含义——下一步直接把它送进 <strong>LM Head</strong> 预测下一词（如 “。”、“，值得买”）！
                    </>
                  )}
                </div>

                <div className="callout-strip">
                  <strong>为什么最后只取最后一行向量给 LM Head？</strong> 因为只有最后一行（“好用”）能看到前面全部 8 个词并完成整句汇总；前面几行的向量只用来帮助后面的词吸收语境，猜下一个词时直接用最后一行就够了！
                </div>

                <div
                  style={{
                    marginTop: 10,
                    padding: 11,
                    borderRadius: 10,
                    background: '#131c2b',
                    border: '1px solid var(--q-border)',
                    fontSize: 12.5,
                    lineHeight: 1.7,
                    color: 'var(--ink-muted)',
                  }}
                >
                  <div style={{ fontWeight: 700, color: 'var(--q-color)', marginBottom: 3 }}>
                    填平断层：前 32 层不只是在“理解上文”，更是在把最后一行推向「下一词的方向」！
                  </div>
                  第 1 层刚进来时，最后一行向量还停留在当前词自己的坐标上；经过几十层的 <strong>Attention（汇集上文线索）+ FFN（检索知识并用残差 +Δ 推动坐标）</strong>，它被一步步“塑形”成<strong>理想中下一个词应该在的语义方向（目标画像）</strong>。之所以会自动学会往那里推，是因为训练时的反向传播每次都按“猜中下一词”来考它！
                </div>
              </>
            )}

            {/* LAB 4: LM Head Logits + Greedy / Temperature / Top-p */}
            {step === 4 && (
              <>
                <div className="panel-title">
                  <span>第 5 环实验室：词表打分（Logits）与选词策略</span>
                  <span className="shape-badge hot">Top-5 演示</span>
                </div>

                <div
                  style={{
                    padding: 10,
                    borderRadius: 9,
                    background: '#131c2b',
                    border: '1px solid var(--q-border)',
                    fontSize: 12,
                    lineHeight: 1.65,
                    color: 'var(--ink-muted)',
                    marginBottom: 10,
                  }}
                >
                  <div>
                    <strong style={{ color: 'var(--q-color)' }}>① 前 32 层已完成“思考”：</strong>
                    结合前面的词，通过 Attention 汇线索 + FFN 推方向，把最后一行向量塑形成<strong>「下一个词的目标方向画像」[1, d]</strong>。
                  </div>
                  <div style={{ marginTop: 3 }}>
                    <strong style={{ color: 'var(--hot-color)' }}>② LM Head 只做“比对”：</strong>
                    用<strong>点积</strong>把这张画像和整本词库向量逐一比对，谁的方向最接近，得分（Logit）就最高！
                    （很多大模型里 LM Head 甚至直接复用第 2 章的 Embedding 词表，叫<strong>权重共享 Weight Tying</strong>。）
                  </div>
                </div>

                <div className="formula-box" style={{ marginTop: 0, marginBottom: 10 }}>
                  目标方向画像 [1, d] × 词表向量矩阵 [d, Vocab] ＝ Logits [1, Vocab]（每个候选词做 1 次点积比对）
                </div>

                <div
                  style={{
                    padding: '7px 10px',
                    borderRadius: 8,
                    background: 'var(--q-bg)',
                    border: '1px solid var(--q-border)',
                    fontSize: 12.5,
                    marginBottom: 10,
                    color: 'var(--ink)',
                  }}
                >
                  <strong>当前上文：</strong>“今天的<span style={{ color: 'var(--hot-color)', fontWeight: 700 }}>___</span>” → 为候选词打分
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 10 }}>
                  <button
                    type="button"
                    className={`seg-btn ${mode === 'greedy' ? 'active' : ''}`}
                    onClick={() => setMode('greedy')}
                  >
                    Greedy 贪心（总选第 1 名）
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${mode === 'sample' ? 'active' : ''}`}
                    onClick={() => setMode('sample')}
                  >
                    Temperature 温度采样
                  </button>
                </div>

                {mode === 'sample' && (
                  <div style={{ marginBottom: 12 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8, fontSize: 12.5 }}>
                      <span style={{ fontWeight: 600 }}>温度 T = {temp.toFixed(1)}</span>
                      <input
                        type="range"
                        min="0.2"
                        max="2.0"
                        step="0.1"
                        value={temp}
                        onChange={(e) => setTemp(Number(e.target.value))}
                        style={{ flex: 1, minWidth: 0 }}
                      />
                      <span style={{ color: 'var(--ink-subtle)', fontSize: 11.5 }}>
                        {temp < 0.5 ? '稳妥严谨' : temp > 1.2 ? '更有创意' : '均衡'}
                      </span>
                    </div>

                    <div className="sub-toolbar" style={{ marginBottom: 0 }}>
                      <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--ink-muted)' }}>
                        Top-p 核采样过滤：
                      </span>
                      <button
                        type="button"
                        className={`seg-btn ${!useTopP ? 'active' : ''}`}
                        onClick={() => setUseTopP(false)}
                      >
                        关闭（全词表抽样）
                      </button>
                      <button
                        type="button"
                        className={`seg-btn ${useTopP ? 'active' : ''}`}
                        onClick={() => setUseTopP(true)}
                      >
                        开启 Top-p = 0.90
                      </button>
                    </div>
                  </div>
                )}

                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {samplingData.map((c, idx) => {
                    const pct = (c.finalProb * 100).toFixed(1);
                    const isWinner = idx === 0 && mode === 'greedy';
                    return (
                      <div
                        key={c.token}
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          gap: 8,
                          opacity: c.filteredByTopP ? 0.42 : 1,
                          textDecoration: c.filteredByTopP ? 'line-through' : 'none',
                          transition: 'opacity 0.25s ease',
                        }}
                      >
                        <span style={{ width: 52, fontSize: 13, fontWeight: 700, color: isWinner ? 'var(--hot-color)' : 'var(--ink)' }}>
                          {c.token}{isWinner ? ' ★' : ''}
                        </span>
                        <span className="mono" style={{ width: 38, fontSize: 11.5, color: 'var(--ink-subtle)' }}>
                          {c.logit.toFixed(1)}
                        </span>
                        <div style={{ flex: 1, minWidth: 72, height: 18, borderRadius: 6, background: 'var(--surface-muted)', overflow: 'hidden' }}>
                          <div
                            style={{
                              width: `${c.filteredByTopP ? 0 : Math.max(3, c.finalProb * 100)}%`,
                              height: '100%',
                              background: isWinner ? 'var(--hot-color)' : idx === 0 ? 'var(--q-color)' : 'var(--w-color)',
                              transition: 'width 0.3s ease',
                            }}
                          />
                        </div>
                        <span className="mono" style={{ width: 48, textAlign: 'right', fontSize: 12 }}>
                          {c.filteredByTopP ? '0% 裁' : `${pct}%`}
                        </span>
                      </div>
                    );
                  })}
                </div>

                {mode === 'greedy' && (
                  <div style={{ marginTop: 8 }}>
                    <span className="shape-badge hot" style={{ fontSize: 11 }}>
                      ★ Greedy 模式：argmax 直接锁定第 1 名“天气”
                    </span>
                  </div>
                )}

                <div className="callout-strip">
                  {mode === 'greedy' ? (
                    <>
                      <strong>Greedy 贪心解码（argmax）：</strong>
                      模型依然会算出正常的概率分布（上面展示的是 <code className="mono">T=1.0</code> 真实概率），只是选词时不做随机抽样，而是<strong>直接锁定分数最高的第一名“天气”</strong>——写代码、做数学题最常用。
                    </>
                  ) : (
                    <>
                      <strong>Temperature 温度 + Top-p 核采样：</strong>
                      温度先把分差除以 <code className="mono">T</code>（温度越高分布越平缓）；开启 <strong>Top-p = 0.90</strong> 后，系统只保留累计概率达到 90% 的头部候选词并踢掉长尾荒谬词，既保留创意又防止胡说八道。
                    </>
                  )}
                </div>
              </>
            )}
          </div>
        </div>

        {/* Step-specific MathDeepDive */}
        {step === 0 && (
          <MathDeepDive title={`展开当前 RMSNorm 实时算式（放大倍数 ${normScale}×）`} badge="数值归一化">
            <div className="formula-box" style={{ marginTop: 0 }}>
              1. 当前输入 x = [{rawVec.map((v) => v.toFixed(2)).join(', ')}]
              <br />
              2. 平方求平均 = ({rawVec.map((v) => (v * v).toFixed(2)).join(' + ')}) / 3 = {meanSq.toFixed(2)}
              <br />
              3. 开根号得 RMS = √{meanSq.toFixed(2)} = <strong>{rmsVal.toFixed(3)}</strong>
              <br />
              4. 逐项除以 RMS = [{normVec.map((v) => v.toFixed(2)).join(', ')}]（实际还会乘一个可学缩放系数 γ）
            </div>
          </MathDeepDive>
        )}

        {step === 1 && (
          <MathDeepDive title="展开残差连接数学公式：为什么它能同时保护“前向信号”和“反向梯度”？" badge="恒等捷径">
            <div className="formula-box" style={{ marginTop: 0 }}>
              前向公式：h = x + Attention(RMSNorm(x))
              <br />
              反向求导：∂h / ∂x = 1 + ∂Attention / ∂x （哪怕右边趋近 0，依然有常数“1”保底把梯度送回浅层！）
            </div>
          </MathDeepDive>
        )}

        {step === 2 && (
          <MathDeepDive title={`展开 FFN 两次矩阵乘法实时算式（${FFN_TOPICS[ffnTopic].label}）`} badge="[1,3]×[3,6]×[6,3]">
            <div className="formula-box" style={{ marginTop: 0 }}>
              输入 x [1, 3] = [{ffnData.x.map((v) => v.toFixed(1)).join(', ')}]
              <br />
              1. 升维 x × W_up [3, 6] = [{ffnData.hRaw.map((v) => v.toFixed(2)).join(', ')}]
              <br />
              2. 过 ReLU 开关（负值熄灭为 0）= [{ffnData.hAct.map((v) => v.toFixed(2)).join(', ')}]
              <br />
              3. 降维 h_act × W_down [6, 3] = 知识增量 [{ffnData.out.map((v) => v.toFixed(2)).join(', ')}]
              <br />
              4. 叠加残差 x + 知识增量 = [{ffnData.withRes.map((v) => v.toFixed(2)).join(', ')}]
            </div>
          </MathDeepDive>
        )}

        {step === 3 && (
          <MathDeepDive title="为什么大模型要堆叠 32～80 层，而不是做 1 个超级宽的层？" badge="深度抽象">
            <p style={{ margin: 0 }}>
              就像人读复杂文章要反复咀嚼好几遍：第 1～8 层刚认出“一台 + 苹果”是一个词组；第 9～20 层通过 Attention 把歧义词消歧、把代词“它”连回前面的主语；第 21～32 层才结合 FFN 里的世界知识完成推理。多层接力比单层硬算省参数得多，表达能力也呈指数级提升。
            </p>
          </MathDeepDive>
        )}

        {step === 4 && (
          <MathDeepDive
            title={`展开实时 Softmax(Logit / T) 算式（当前 T = ${(mode === 'greedy' ? 1.0 : temp).toFixed(1)}）`}
            badge="实时公式"
          >
            <div className="formula-box" style={{ marginTop: 0 }}>
              {samplingData.map((c) => {
                const effT = mode === 'greedy' ? 1.0 : temp;
                const scaled = (c.logit / effT).toFixed(2);
                return (
                  <div key={c.token}>
                    “{c.token}”: z={c.logit.toFixed(1)} → z/T={scaled} → 原始概率 {(c.rawProb * 100).toFixed(1)}%
                    {useTopP && mode === 'sample'
                      ? c.filteredByTopP
                        ? ' → 已被 Top-p=0.90 过滤掉'
                        : ` → 核内重归一 ${(c.finalProb * 100).toFixed(1)}%`
                      : ''}
                  </div>
                );
              })}
            </div>
          </MathDeepDive>
        )}
      </StepControls>
    </div>
  );
}
