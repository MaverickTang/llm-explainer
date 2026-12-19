import { useEffect, useId, useMemo, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';

const SOLITAIRE_STEPS = [
  {
    input: '天空是蓝色的，草地是',
    pred: '绿',
    prob: '92%',
    top3: [
      { tok: '绿', p: 92 },
      { tok: '青', p: 5 },
      { tok: '黄', p: 2 },
    ],
  },
  {
    input: '天空是蓝色的，草地是绿',
    pred: '色',
    prob: '88%',
    top3: [
      { tok: '色', p: 88 },
      { tok: '油', p: 7 },
      { tok: '意', p: 3 },
    ],
  },
  {
    input: '天空是蓝色的，草地是绿色',
    pred: '的',
    prob: '95%',
    top3: [
      { tok: '的', p: 95 },
      { tok: '，', p: 3 },
      { tok: '啊', p: 1 },
    ],
  },
  {
    input: '天空是蓝色的，草地是绿色的',
    pred: '。',
    prob: '79%',
    top3: [
      { tok: '。', p: 79 },
      { tok: '！', p: 14 },
      { tok: '，', p: 5 },
    ],
  },
];

const STEPS = [
  {
    short: '文字接龙',
    title: '1. 大语言模型的本质：超级“文字接龙”机器',
    desc: '不管 AI 看起来多聪明，它内部每次只做一件事：根据已经出现的上文，算出词典里每个候选字的概率，挑出下一个字并接回末尾继续猜（自回归循环）。',
  },
  {
    short: '神经元与权重',
    title: '2. 神经网络的最小积木：人工神经元与“权重（Weights）”',
    desc: '每个神经元接收数字信号，分别乘上代表重要程度的“权重 w”，加起来再过一个非线性开关。所谓的“7B = 70 亿参数”，就是几十亿个这样的权重数字！',
  },
  {
    short: '为什么是矩阵',
    title: '3. 为什么总说“矩阵乘法”？把多个神经元并排打包同时算',
    desc: '1 个神经元只是把 1 列权重乘输入再求和；把 4 个神经元并排成 4 列（构成权重矩阵 W [3, 4]），就能通过 1 次矩阵乘法并行算出 4 个结果！',
  },
  {
    short: '训练 vs 推理',
    title: '4. 分清两个阶段：训练（学出权重）vs 推理（用权重干活）',
    desc: '“训练”像学生刷海量真题反复纠错改权重；模型上线后权重就冻结不动了——之后每次回答你的提问，都叫做“推理（Inference）”。',
  },
];

const PIPELINE_LOCATIONS = [
  {
    nodes: ['foundation', 'decode_loop'],
    note: '俯瞰大模型外层循环：每次预测 1 个概率最高的字，拼回末尾继续下一轮',
  },
  {
    nodes: ['foundation'],
    note: '放大最小积木：1 个神经元如何把输入信号乘上权重、求和再过激活开关',
  },
  {
    nodes: ['foundation'],
    note: '把 4 个神经元并排打包成权重矩阵 W [3, 4]，一次矩阵乘法并行算出 4 个结果',
  },
  {
    nodes: ['foundation', 'training'],
    note: '分清「训练改权重」与「推理冻结权重」：接下来第 2～5 章都在拆解冻结后的推理',
  },
];

// Step 2 exact matrix multiplication data: X [1, 3] × W [3, 4] = Y [1, 4]
const X_FEATURES = [
  { label: '晴天 x₁', val: 0.9 },
  { label: '温度 x₂', val: 0.8 },
  { label: '下雨 x₃', val: 0.2 },
];

const NEURON_NAMES = ['N₁ 野餐', 'N₂ 爬山', 'N₃ 宅家', 'N₄ 带伞'];

const W_MATRIX = [
  [1.2, 0.9, -0.8, -0.5], // x₁ 晴天 对 4 个神经元的权重
  [0.8, 0.6, -0.4, -0.1], // x₂ 温度 对 4 个神经元的权重
  [-1.5, -1.2, 1.4, 1.8], // x₃ 下雨 对 4 个神经元的权重
];

export default function NeuralBasicsStage({ onStepVisited, onJumpChapter, globalExpanded }) {
  const uid = useId().replace(/:/g, '');
  const ch1ArrId = `ch1-arr-${uid}`;
  const ch1TealId = `ch1-arr-teal-${uid}`;
  const nArrId = `n-arr-${uid}`;
  const tArrVId = `t-arr-v-${uid}`;
  const tArrKvId = `t-arr-kv-${uid}`;

  const [step, setStep] = useState(0);
  const [round, setRound] = useState(0);

  // Toy neuron weights for Step 1
  const [w1, setW1] = useState(1.2);
  const [w2, setW2] = useState(0.8);
  const [w3, setW3] = useState(-1.5);

  // Selected output neuron column in Step 2
  const [selectedNeuron, setSelectedNeuron] = useState(0);

  // Mini gradient descent step demo in Step 3
  const [gradStepCount, setGradStepCount] = useState(0);
  const [demoW, setDemoW] = useState(0.5);

  useEffect(() => {
    if (step === STEPS.length - 1 && onStepVisited) onStepVisited();
  }, [step, onStepVisited]);

  const handleStep = (nextOrFn) => {
    setStep((prev) => (typeof nextOrFn === 'function' ? nextOrFn(prev) : nextOrFn));
  };

  // Step 1 math
  const x1 = 0.9;
  const x2 = 0.8;
  const x3 = 0.2;
  const bias = -0.3;
  const p1 = x1 * w1;
  const p2 = x2 * w2;
  const p3 = x3 * w3;
  const z = p1 + p2 + p3 + bias;
  const activated = Math.max(0, z);

  // Step 2 math: Y[j] = sum_k X[k] * W[k][j]
  const yOutputs = useMemo(
    () =>
      NEURON_NAMES.map((_, j) =>
        X_FEATURES.reduce((acc, feat, k) => acc + feat.val * W_MATRIX[k][j], 0),
      ),
    [],
  );

  // Step 3 gradient step math: x = 1.0, y_true = 1.0, lr = 0.25
  const demoX = 1.0;
  const demoTarget = 1.0;
  const demoLr = 0.25;
  const demoPred = demoW * demoX;
  const demoErr = demoPred - demoTarget;
  const demoLoss = demoErr * demoErr;
  const demoGrad = 2 * demoErr * demoX;

  const shapes =
    step === 0
      ? [
          { label: `接龙轮次 ${round + 1}/4`, tone: 'q' },
          { label: '自回归循环', tone: 'kv' },
        ]
      : step === 1
        ? [
            { label: '3 个权重参数', tone: 'v' },
            { label: `净输入 z = ${z.toFixed(2)}`, tone: 'q' },
            { label: `输出 y = ${activated.toFixed(2)}`, tone: activated > 0.5 ? 'kv' : 'hot' },
          ]
        : step === 2
          ? [
              { label: 'X: [1, 3]', tone: 'q' },
              { label: 'W: [3, 4]', tone: 'v' },
              { label: 'Y: [1, 4]', tone: 'kv' },
            ]
          : [
              { label: '训练: 更新权重', tone: 'v' },
              { label: '推理: 权重只读冻结', tone: 'kv' },
            ];

  const currentSolitaire = SOLITAIRE_STEPS[round];
  const loc = PIPELINE_LOCATIONS[step] || PIPELINE_LOCATIONS[0];

  // SVG ReLU dot coordinates in Step 1 (box x: 384..514, y: 34..152)
  const clampedZ = Math.max(-2.5, Math.min(2.5, z));
  const reluOriginX = 449;
  const reluOriginY = 128;
  const dotX = reluOriginX + (clampedZ / 2.5) * 48;
  const dotY = reluOriginY - (Math.max(0, clampedZ) / 2.5) * 62;

  return (
    <div>
      <StepControls
        steps={STEPS}
        stepIndex={step}
        onStepChange={handleStep}
        shapes={shapes}
        pipelineNodes={loc.nodes}
        pipelineNote={loc.note}
        onJumpChapter={onJumpChapter}
        globalExpanded={globalExpanded}
      >
        {/* STEP 0: Autoregressive text solitaire */}
        {step === 0 && (
          <div className="anim-pop">
            <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>局部流程图：大模型的“自回归文字接龙”闭环</span>
                <span className="shape-badge kv">第 {round + 1} 轮演示中</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 760 132" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                <defs>
                  <marker id={ch1ArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b" />
                  </marker>
                  <marker id={ch1TealId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d9488" />
                  </marker>
                </defs>

                {/* Feedback loop arrow */}
                <path
                  d="M 678 80 L 678 114 Q 678 120 670 120 L 112 120 Q 104 120 104 114 L 104 84"
                  fill="none"
                  stroke="#0d9488"
                  strokeWidth="1.8"
                  strokeDasharray="5 4"
                  markerEnd={`url(#${ch1TealId})`}
                />
                <text x="391" y="104" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0f766e">
                  将选中的新字“{currentSolitaire.pred}”拼回上文末尾 → 开始第 {Math.min(4, round + 2)} 轮
                </text>

                {/* Box 1: Current context */}
                <rect x="12" y="20" width="184" height="60" rx="10" fill="#eff6ff" stroke="#93c5fd" strokeWidth="1.4" />
                <text x="104" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#1d4ed8">
                  ① 当前上文（输入）
                </text>
                <text x="104" y="63" textAnchor="middle" fontSize="11" fill="#1e293b">
                  “{currentSolitaire.input.slice(-8)}”
                </text>

                <line x1="196" y1="50" x2="224" y2="50" stroke="#64748b" strokeWidth="1.6" markerEnd={`url(#${ch1ArrId})`} />

                {/* Box 2: Neural Net */}
                <rect x="228" y="20" width="170" height="60" rx="10" fill="#fffbeb" stroke="#fcd34d" strokeWidth="1.4" />
                <text x="313" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#b45309">
                  ② LLM 神经网络
                </text>
                <text x="313" y="62" textAnchor="middle" fontSize="10.5" fill="#78350f">
                  几十亿冻结权重协同打分
                </text>

                <line x1="398" y1="50" x2="426" y2="50" stroke="#64748b" strokeWidth="1.6" markerEnd={`url(#${ch1ArrId})`} />

                {/* Box 3: Probability table */}
                <rect x="430" y="20" width="150" height="60" rx="10" fill="#f5f3ff" stroke="#c4b5fd" strokeWidth="1.4" />
                <text x="505" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#6d28d9">
                  ③ 词表概率分布
                </text>
                <text x="505" y="62" textAnchor="middle" fontSize="10.5" fill="#4c1d95">
                  给几万个候选字算概率
                </text>

                <line x1="580" y1="50" x2="606" y2="50" stroke="#64748b" strokeWidth="1.6" markerEnd={`url(#${ch1ArrId})`} />

                {/* Box 4: Picked word */}
                <rect x="610" y="20" width="136" height="60" rx="10" fill="#f0fdf4" stroke="#86efac" strokeWidth="1.6" />
                <text x="678" y="41" textAnchor="middle" fontSize="11" fontWeight="700" fill="#15803d">
                  ④ 选中下 1 个字
                </text>
                <text x="678" y="64" textAnchor="middle" fontSize="15" fontWeight="800" fill="#166534">
                  “{currentSolitaire.pred}” ({currentSolitaire.prob})
                </text>
              </svg>
              </div>
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>点击轮次，看“文字接龙”如何滚雪球</span>
                  <span className="shape-badge q">每次只吐 1 个词</span>
                </div>

                <div className="sub-toolbar">
                  {SOLITAIRE_STEPS.map((_, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`seg-btn ${round === idx ? 'active' : ''}`}
                      onClick={() => setRound(idx)}
                    >
                      第 {idx + 1} 轮
                    </button>
                  ))}
                </div>

                <div
                  style={{
                    padding: 16,
                    borderRadius: 10,
                    background: 'var(--surface-muted)',
                    border: '1px solid var(--border)',
                  }}
                >
                  <div style={{ fontSize: 12, color: 'var(--ink-subtle)', marginBottom: 4 }}>
                    送入模型的当前上文：
                  </div>
                  <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--ink)' }}>
                    “{currentSolitaire.input}
                    <span
                      style={{
                        display: 'inline-block',
                        marginLeft: 4,
                        padding: '0 8px',
                        borderRadius: 6,
                        background: 'var(--hot-bg)',
                        border: '1.5px dashed var(--hot-color)',
                        color: 'var(--hot-color)',
                      }}
                    >
                      ？
                    </span>
                    ”
                  </div>
                </div>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>本轮词表 Top-3 概率打分</span>
                  <span className="shape-badge kv">最高分 {currentSolitaire.prob}</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
                  {currentSolitaire.top3.map((cand, idx) => (
                    <div key={cand.tok} style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span
                        style={{
                          width: 38,
                          fontWeight: 800,
                          fontSize: 15,
                          color: idx === 0 ? 'var(--ok-color)' : 'var(--ink-muted)',
                        }}
                      >
                        “{cand.tok}”
                      </span>
                      <div
                        style={{
                          flex: 1,
                          height: 18,
                          borderRadius: 6,
                          background: 'var(--surface-muted)',
                          overflow: 'hidden',
                        }}
                      >
                        <div
                          style={{
                            width: `${cand.p}%`,
                            height: '100%',
                            background: idx === 0 ? 'var(--ok-color)' : 'var(--w-color)',
                            transition: 'width 0.3s ease',
                          }}
                        />
                      </div>
                      <span className="mono" style={{ width: 42, textAlign: 'right', fontSize: 12.5, fontWeight: 700 }}>
                        {cand.p}%
                      </span>
                    </div>
                  ))}
                </div>
                <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', marginTop: 10 }}>
                  下一轮就会把“<strong>{currentSolitaire.pred}</strong>”拼回上文末尾，继续预测再下一个字！
                </div>
              </div>
            </div>

            <MathDeepDive title="展开核心公式：自回归条件概率 P(wₜ | w₁…wₜ₋₁)" badge="概率直觉">
              <p style={{ marginTop: 0 }}>
                大语言模型在数学上只干一件事：给定前面已经出现的所有词 <code className="mono">w₁, w₂, …, wₜ₋₁</code>，估算词典里每一个字成为第 <code className="mono">t</code> 个字的条件概率：
              </p>
              <div className="formula-box">
                P(w₁, w₂, …, wₙ) = P(w₁) × P(w₂ | w₁) × P(w₃ | w₁, w₂) × … × P(wₙ | w₁…wₙ₋₁)
              </div>
              <p style={{ marginBottom: 0 }}>
                把一句长话拆成一连串“给定上文猜下一个字”的概率连乘，这就是为什么无论是写诗、翻译还是写代码，LLM 底层全都在跑同一个文字接龙循环。
              </p>
            </MathDeepDive>
          </div>
        )}

        {/* STEP 1: Live SVG Artificial Neuron Topology + ReLU Curve */}
        {step === 1 && (
          <div className="anim-pop">
            <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>实时神经网络拓扑图：拖动下方滑块，观察线条粗细、颜色与 ReLU 红点联动</span>
                <span className="shape-badge kv">输出 y = {activated.toFixed(2)}</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 660 192" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                <defs>
                  <marker id={nArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b" />
                  </marker>
                </defs>

                {/* Synaptic connections with live thickness & sign color */}
                {[
                  { y1: 35, x: x1, w: w1, prod: p1, name: 'w₁', label: '阳光' },
                  { y1: 92, x: x2, w: w2, prod: p2, name: 'w₂', label: '温度' },
                  { y1: 149, x: x3, w: w3, prod: p3, name: 'w₃', label: '下雨' },
                ].map((conn, idx) => {
                  const pos = conn.w >= 0;
                  const strokeColor = pos ? '#2563eb' : '#e11d48';
                  const strokeW = 1.4 + Math.abs(conn.w) * 2.2;
                  const midX = 200;
                  const midY = (conn.y1 + 92) / 2;
                  return (
                    <g key={conn.name}>
                      <line
                        x1="120"
                        y1={conn.y1}
                        x2="283"
                        y2="92"
                        stroke={strokeColor}
                        strokeWidth={strokeW.toFixed(1)}
                        strokeOpacity="0.72"
                      />
                      <rect
                        x={midX - 58}
                        y={midY - 12}
                        width="116"
                        height="22"
                        rx="6"
                        fill="#ffffff"
                        stroke={pos ? '#bfdbfe' : '#fecdd3'}
                        strokeWidth="1.2"
                      />
                      <text
                        x={midX}
                        y={midY + 3}
                        textAnchor="middle"
                        fontSize="10.5"
                        fontWeight="700"
                        fill={strokeColor}
                      >
                        {conn.name}={conn.w.toFixed(1)} → {conn.prod >= 0 ? `+${conn.prod.toFixed(2)}` : conn.prod.toFixed(2)}
                      </text>

                      {/* Input Node */}
                      <rect
                        x="16"
                        y={conn.y1 - 19}
                        width="104"
                        height="38"
                        rx="10"
                        fill="#eff6ff"
                        stroke="#93c5fd"
                        strokeWidth="1.4"
                      />
                      <text x="68" y={conn.y1 - 2} textAnchor="middle" fontSize="11" fontWeight="700" fill="#1d4ed8">
                        {conn.label} x{idx + 1}
                      </text>
                      <text x="68" y={conn.y1 + 12} textAnchor="middle" fontSize="11" fontWeight="700" fill="#1e293b">
                        {conn.x.toFixed(1)}
                      </text>
                    </g>
                  );
                })}

                {/* Center Summation Node (Σ) */}
                <circle cx="315" cy="92" r="32" fill="#fffbeb" stroke="#d97706" strokeWidth="2" />
                <text x="315" y="84" textAnchor="middle" fontSize="15" fontWeight="800" fill="#b45309">
                  Σ + b
                </text>
                <text x="315" y="102" textAnchor="middle" fontSize="11" fontWeight="700" fill="#78350f">
                  z={z.toFixed(2)}
                </text>
                <text x="315" y="142" textAnchor="middle" fontSize="10" fill="#71717a">
                  偏置 b = -0.3
                </text>

                {/* Arrow Sum -> ReLU */}
                <line x1="347" y1="92" x2="380" y2="92" stroke="#64748b" strokeWidth="1.6" markerEnd={`url(#${nArrId})`} />

                {/* Live ReLU Mini-Graph (x: 384..514, y: 34..152) */}
                <rect x="384" y="34" width="130" height="118" rx="10" fill="#ffffff" stroke="#d4cfc4" strokeWidth="1.3" />
                <text x="449" y="50" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#475569">
                  ReLU(z) = max(0, z)
                </text>
                {/* Axes */}
                <line x1="396" y1={reluOriginY} x2="504" y2={reluOriginY} stroke="#cbd5e1" strokeWidth="1.2" />
                <line x1={reluOriginX} y1="58" x2={reluOriginX} y2="142" stroke="#cbd5e1" strokeWidth="1.2" />
                {/* ReLU curve */}
                <polyline
                  points={`398,${reluOriginY} ${reluOriginX},${reluOriginY} 496,64`}
                  fill="none"
                  stroke="#0d9488"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                {/* Live moving dot */}
                <circle cx={dotX} cy={dotY} r="5.5" fill="#e11d48" stroke="#ffffff" strokeWidth="1.5" />
                <text x="449" y="172" textAnchor="middle" fontSize="10" fill="#64748b">
                  蓝线=正权重 · 红线=负权重
                </text>

                {/* Arrow ReLU -> Output */}
                <line x1="514" y1="92" x2="540" y2="92" stroke="#64748b" strokeWidth="1.6" markerEnd={`url(#${nArrId})`} />

                {/* Output Node */}
                <rect
                  x="544"
                  y="56"
                  width="98"
                  height="72"
                  rx="12"
                  fill={activated > 0.5 ? '#f0fdf4' : '#fff1f2'}
                  stroke={activated > 0.5 ? '#16a34a' : '#e11d48'}
                  strokeWidth="1.8"
                />
                <text
                  x="593"
                  y="80"
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="700"
                  fill={activated > 0.5 ? '#15803d' : '#be123c'}
                >
                  最终输出 y
                </text>
                <text x="593" y="102" textAnchor="middle" fontSize="16" fontWeight="800" fill="#18181b">
                  {activated.toFixed(2)}
                </text>
                <text x="593" y="119" textAnchor="middle" fontSize="10" fill="#52525b">
                  {activated > 0.5 ? '去野餐！' : '不推荐'}
                </text>
              </svg>
              </div>
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>拖动滑块，亲自调节这个神经元的“权重（经验）”</span>
                  <span className="shape-badge v">3 个可调参数</span>
                </div>

                {[
                  { label: '阳光很好 x₁=0.9', w: w1, setW: setW1, name: 'w₁' },
                  { label: '温度舒适 x₂=0.8', w: w2, setW: setW2, name: 'w₂' },
                  { label: '下雨概率 x₃=0.2', w: w3, setW: setW3, name: 'w₃' },
                ].map((item) => (
                  <div
                    key={item.name}
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      gap: 8,
                      marginBottom: 10,
                      fontSize: 12.5,
                    }}
                  >
                    <span style={{ flex: '0 0 auto', minWidth: 108, fontWeight: 600 }}>{item.label}</span>
                    <input
                      type="range"
                      min="-2"
                      max="2"
                      step="0.1"
                      value={item.w}
                      onChange={(e) => item.setW(Number(e.target.value))}
                      style={{ flex: '1 1 90px', minWidth: 0 }}
                    />
                    <span className="mono" style={{ width: 60, textAlign: 'right', fontWeight: 700, flexShrink: 0 }}>
                      {item.name}={item.w.toFixed(1)}
                    </span>
                  </div>
                ))}
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>神经元内部实时算式</span>
                  <span className="shape-badge kv">ReLU(z) = max(0, z)</span>
                </div>
                <div
                  className="mono"
                  style={{
                    padding: 12,
                    borderRadius: 10,
                    background: 'var(--surface-muted)',
                    fontSize: 12.5,
                    lineHeight: 1.8,
                    overflowX: 'auto',
                  }}
                >
                  <div>
                    z = ({x1}×{w1.toFixed(1)}) + ({x2}×{w2.toFixed(1)}) + ({x3}×{w3.toFixed(1)}) - 0.3
                  </div>
                  <div>
                    &nbsp;&nbsp;= {p1.toFixed(2)} + {p2.toFixed(2)} + ({p3.toFixed(2)}) - 0.30 = <strong>{z.toFixed(2)}</strong>
                  </div>
                  <div style={{ color: activated > 0.5 ? 'var(--ok-color)' : 'var(--hot-color)', fontWeight: 700 }}>
                    激活输出 ReLU({z.toFixed(2)}) = {activated.toFixed(2)} →{' '}
                    {activated > 0.5 ? '推荐出门野餐！' : '信号太弱，不推荐'}
                  </div>
                </div>
              </div>
            </div>

            <MathDeepDive title="展开加权求和算式，以及为什么必须有非线性激活开关" badge="数学原理">
              <p style={{ marginTop: 0 }}>
                1. <strong>加权求和的本质</strong>：正权重（如晴天 <code className="mono">w₁ &gt; 0</code>）代表“鼓励输出”，负权重（如下雨 <code className="mono">w₃ &lt; 0</code>）代表“一票否决/抑制”。偏置 <code className="mono">b = -0.3</code> 相当于门槛阈值——信号总和必须超过门槛才能激活。
              </p>
              <div className="formula-box">
                z = x₁·w₁ + x₂·w₂ + x₃·w₃ + b = {p1.toFixed(2)} + {p2.toFixed(2)} + ({p3.toFixed(2)}) + ({bias}) = {z.toFixed(2)}
              </div>
              <p style={{ marginBottom: 0 }}>
                2. <strong>为什么一定要过 ReLU / SiLU 这种弯折函数？</strong> 因为线性函数连乘还是线性：<code className="mono">W₂ × (W₁ × x) = (W₂W₁) × x</code>，如果没有非线性激活开关，就算堆叠 100 层大模型也和 1 层毫无区别，根本学不会复杂的语言逻辑。
              </p>
            </MathDeepDive>
          </div>
        )}

        {/* STEP 2: Real X [1, 3] × W [3, 4] = Y [1, 4] matrix multiplication */}
        {step === 2 && (
          <div className="anim-pop">
            <div className="panel-card" style={{ marginBottom: 14 }}>
              <div className="panel-title">
                <span>点击下方输出行向量 Y 的任意一格，看 1×3 行如何点乘 3×4 权重矩阵</span>
                <span className="shape-badge q">X[1,3] × W[3,4] = Y[1,4]</span>
              </div>

              {/* Top row: Horizontal X [1, 3] × W [3, 4] */}
              <div className="matrix-mul-3col" style={{ alignItems: 'center' }}>
                {/* Left Matrix: Input X [1, 3] as TRUE 1 row × 3 columns */}
                <div className="mm-block" style={{ flex: '1 1 250px' }}>
                  <div className="mm-label" style={{ color: 'var(--q-color)' }}>
                    输入行向量 X [1, 3]（1 行 × 3 列）
                  </div>
                  <div className="matrix-scroll-x">
                    <div
                      className="matrix-row q-row active"
                      style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(3, minmax(72px, 1fr))',
                        gap: 6,
                        padding: 8,
                        minWidth: 230,
                      }}
                    >
                      {X_FEATURES.map((f) => (
                        <div
                          key={f.label}
                          style={{
                            display: 'flex',
                            flexDirection: 'column',
                            alignItems: 'center',
                            gap: 4,
                            padding: '6px 4px',
                            borderRadius: 7,
                            background: '#ffffff',
                            border: '1px solid var(--q-border)',
                          }}
                        >
                          <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--ink-muted)', whiteSpace: 'nowrap' }}>
                            {f.label}
                          </span>
                          <span className="vec-cell q" style={{ width: '100%', fontWeight: 800, fontSize: 13 }}>
                            {f.val.toFixed(1)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="mm-sub">1 行 × 3 列（横向 3 个输入特征）</div>
                </div>

                <div className="mm-op">×</div>

                {/* Middle Matrix: Weight W [3, 4] with spacious columns */}
                <div className="mm-block" style={{ flex: '1.6 1 380px' }}>
                  <div className="mm-label" style={{ color: 'var(--v-color)' }}>
                    权重矩阵 W [3, 4]（3 行 × 4 列 · 每列 = 1 个神经元）
                  </div>
                  <div className="matrix-scroll-x">
                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: '74px repeat(4, minmax(66px, 1fr))',
                        gap: 6,
                        alignItems: 'center',
                        minWidth: 360,
                      }}
                    >
                      <div />
                      {NEURON_NAMES.map((name, j) => (
                        <button
                          key={name}
                          type="button"
                          onClick={() => setSelectedNeuron(j)}
                          className="mono"
                          style={{
                            padding: '5px 4px',
                            borderRadius: 6,
                            fontSize: 11,
                            fontWeight: 700,
                            cursor: 'pointer',
                            whiteSpace: 'nowrap',
                            border: selectedNeuron === j ? '1.5px solid var(--v-color)' : '1px solid var(--border)',
                            background: selectedNeuron === j ? 'var(--v-bg)' : 'var(--surface-muted)',
                            color: selectedNeuron === j ? 'var(--v-color)' : 'var(--ink-muted)',
                          }}
                        >
                          {name}
                        </button>
                      ))}

                      {W_MATRIX.map((row, k) => (
                        <div key={`wrow-${k}`} style={{ display: 'contents' }}>
                          <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--ink-muted)', whiteSpace: 'nowrap' }}>
                            {X_FEATURES[k].label}
                          </div>
                          {row.map((val, j) => {
                            const isCol = j === selectedNeuron;
                            return (
                              <button
                                key={`w-${k}-${j}`}
                                type="button"
                                onClick={() => setSelectedNeuron(j)}
                                className="mono"
                                style={{
                                  padding: '6px 4px',
                                  borderRadius: 6,
                                  cursor: 'pointer',
                                  fontSize: 12,
                                  whiteSpace: 'nowrap',
                                  fontWeight: isCol ? 800 : 500,
                                  border: isCol ? '1.5px solid var(--v-color)' : '1px solid var(--border)',
                                  background: isCol ? 'var(--v-bg)' : '#fdfcfa',
                                  color: isCol ? 'var(--v-color)' : 'var(--ink)',
                                }}
                              >
                                {val >= 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
                              </button>
                            );
                          })}
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="mm-sub">3 个特征行 × 4 个神经元列</div>
                </div>
              </div>

              {/* Equals separator */}
              <div style={{ textAlign: 'center', fontFamily: 'var(--mono)', fontSize: 18, fontWeight: 800, color: 'var(--ink-subtle)', margin: '8px 0' }}>
                ＝
              </div>

              {/* Bottom row: Output Y [1, 4] as TRUE 1 row × 4 columns aligned with W columns */}
              <div className="mm-block" style={{ borderColor: 'var(--kv-border)', background: '#f7fefe' }}>
                <div className="mm-label" style={{ color: 'var(--kv-color)' }}>
                  输出行向量 Y [1, 4]（1 行 × 4 列 · 点击切换高亮神经元列）
                </div>
                <div className="matrix-scroll-x">
                  <div
                    style={{
                      display: 'grid',
                      gridTemplateColumns: '74px repeat(4, minmax(72px, 1fr))',
                      gap: 6,
                      alignItems: 'center',
                      minWidth: 380,
                    }}
                  >
                    <span className="row-label" style={{ color: 'var(--kv-color)', whiteSpace: 'nowrap' }}>
                      输出行 Y
                    </span>
                    {yOutputs.map((val, j) => {
                      const active = j === selectedNeuron;
                      return (
                        <button
                          key={NEURON_NAMES[j]}
                          type="button"
                          onClick={() => setSelectedNeuron(j)}
                          style={{
                            display: 'flex',
                            flexDirection: 'column',
                            alignItems: 'center',
                            gap: 3,
                            padding: '7px 6px',
                            borderRadius: 8,
                            cursor: 'pointer',
                            border: active ? '2px solid var(--kv-color)' : '1px solid var(--border)',
                            background: active ? '#ffffff' : '#fdfcfa',
                            boxShadow: active ? '0 2px 8px rgba(13, 148, 136, 0.14)' : 'none',
                          }}
                        >
                          <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--ink-muted)', whiteSpace: 'nowrap' }}>
                            {NEURON_NAMES[j]}
                          </span>
                          <span className="mono" style={{ fontSize: 13.5, fontWeight: 800, color: 'var(--kv-color)', whiteSpace: 'nowrap' }}>
                            {val.toFixed(2)}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Live row × column formula bar */}
              <div
                className="mono"
                style={{
                  marginTop: 14,
                  padding: '10px 12px',
                  borderRadius: 10,
                  background: 'var(--surface-muted)',
                  border: '1px solid var(--border)',
                  fontSize: 12.5,
                  lineHeight: 1.7,
                }}
              >
                <strong style={{ color: 'var(--kv-color)' }}>
                  当前计算 {NEURON_NAMES[selectedNeuron]}（输出 Y 第 {selectedNeuron + 1} 列）：
                </strong>
                <br />
                Y[0, {selectedNeuron}] ={' '}
                {X_FEATURES.map((f, k) => {
                  const wv = W_MATRIX[k][selectedNeuron];
                  return `(${f.val.toFixed(1)} × ${wv >= 0 ? wv.toFixed(1) : `(${wv.toFixed(1)})`})`;
                }).join(' + ')}{' '}
                ={' '}
                {X_FEATURES.map((f, k) => (f.val * W_MATRIX[k][selectedNeuron]).toFixed(2)).join(' + ')}{' '}
                = <strong style={{ color: 'var(--kv-color)' }}>{yOutputs[selectedNeuron].toFixed(2)}</strong>
              </div>
            </div>

            <MathDeepDive title="展开矩阵乘法通用法则：[M, K] × [K, N] = [M, N]" badge="核心维度规律">
              <p style={{ marginTop: 0 }}>
                记住这一条铁律，后面整座 Transformer 的公式都能一眼看穿：
              </p>
              <div className="formula-box">
                左矩阵 [M, K] × 右矩阵 [K, N] ＝ 结果 [M, N] （中间相同的 K 维做乘加求和并消掉）
              </div>
              <ul style={{ margin: '8px 0 0', paddingLeft: 18 }}>
                <li>
                  <strong>左矩阵取行、右矩阵取列</strong>：算结果第 <code className="mono">i</code> 行第 <code className="mono">j</code> 列时，就是把左矩阵第 <code className="mono">i</code> 行和右矩阵第 <code className="mono">j</code> 列的 K 个数字一一对应相乘再相加。
                </li>
                <li>
                  <strong>为什么 GPU 喜欢矩阵乘法？</strong> 比起写循环一次算 1 个神经元，把 4 个（或几千个）神经元排成列拼成矩阵 <code className="mono">W</code>，GPU 成千上万个小核心就能在同一拍时钟里并行把整张表算完。
                </li>
                <li>
                  <strong>第 3 章预告</strong>：自注意力里计算 <code className="mono">Q [4, 3] × Kᵀ [3, 4] = Scores [4, 4]</code> 用的正是完全相同的法则——<code className="mono">K</code> 必须转置，正是为了把中间的特征维 <code className="mono">3</code> 对齐！
                </li>
              </ul>
            </MathDeepDive>
          </div>
        )}

        {/* STEP 3: Training vs Inference SVG Flowchart + Interactive Gradient Step */}
        {step === 3 && (
          <div className="anim-pop">
            <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>局部流程图：训练（闭环调参）vs 推理（单向冻结计算）</span>
                <span className="shape-badge kv">第 2～5 章都在拆解右半边「推理」</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 760 158" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                <defs>
                  <marker id={tArrVId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#d97706" />
                  </marker>
                  <marker id={tArrKvId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d9488" />
                  </marker>
                </defs>

                {/* Left: Training loop */}
                <rect x="8" y="8" width="362" height="142" rx="12" fill="#fffdf7" stroke="#fde68a" strokeWidth="1.5" />
                <text x="24" y="29" fontSize="12" fontWeight="700" fill="#b45309">
                  阶段 A：训练（Training）—— 不断修改权重 W
                </text>

                <rect x="24" y="46" width="84" height="42" rx="8" fill="#ffffff" stroke="#fcd34d" />
                <text x="66" y="65" textAnchor="middle" fontSize="11" fontWeight="700" fill="#18181b">真题文本</text>
                <text x="66" y="80" textAnchor="middle" fontSize="10" fill="#71717a">前向预测</text>

                <line x1="108" y1="67" x2="128" y2="67" stroke="#d97706" strokeWidth="1.5" markerEnd={`url(#${tArrVId})`} />

                <rect x="132" y="46" width="102" height="42" rx="8" fill="#fef3c7" stroke="#f59e0b" />
                <text x="183" y="65" textAnchor="middle" fontSize="11" fontWeight="700" fill="#b45309">权重矩阵 W</text>
                <text x="183" y="80" textAnchor="middle" fontSize="10" fill="#78350f">持续微调更新</text>

                <line x1="234" y1="67" x2="254" y2="67" stroke="#d97706" strokeWidth="1.5" markerEnd={`url(#${tArrVId})`} />

                <rect x="258" y="46" width="96" height="42" rx="8" fill="#fff1f2" stroke="#fda4af" />
                <text x="306" y="65" textAnchor="middle" fontSize="11" fontWeight="700" fill="#be123c">算误差 Loss</text>
                <text x="306" y="80" textAnchor="middle" fontSize="10" fill="#9f1239">对比标准答案</text>

                {/* Backprop arrow */}
                <path
                  d="M 306 88 L 306 118 L 183 118 L 183 92"
                  fill="none"
                  stroke="#d97706"
                  strokeWidth="1.6"
                  strokeDasharray="4 3"
                  markerEnd={`url(#${tArrVId})`}
                />
                <text x="244" y="136" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#b45309">
                  反向传播纠错：w_new = w - η × 梯度
                </text>

                {/* Right: Inference one-way */}
                <rect x="390" y="8" width="362" height="142" rx="12" fill="#f7fefe" stroke="#99f6e4" strokeWidth="1.5" />
                <text x="406" y="29" fontSize="12" fontWeight="700" fill="#0f766e">
                  阶段 B：推理（Inference）—— 权重完全冻结
                </text>

                <rect x="406" y="50" width="84" height="46" rx="8" fill="#eff6ff" stroke="#93c5fd" />
                <text x="448" y="70" textAnchor="middle" fontSize="11" fontWeight="700" fill="#1d4ed8">你的提问</text>
                <text x="448" y="85" textAnchor="middle" fontSize="10" fill="#475569">Prompt</text>

                <line x1="490" y1="73" x2="514" y2="73" stroke="#0d9488" strokeWidth="1.6" markerEnd={`url(#${tArrKvId})`} />

                <rect x="518" y="50" width="118" height="46" rx="8" fill="#ccfbf1" stroke="#0d9488" />
                <text x="577" y="70" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0f766e">冻结权重 W 🔒</text>
                <text x="577" y="85" textAnchor="middle" fontSize="10" fill="#115e59">只做单向前向计算</text>

                <line x1="636" y1="73" x2="658" y2="73" stroke="#0d9488" strokeWidth="1.6" markerEnd={`url(#${tArrKvId})`} />

                <rect x="662" y="50" width="74" height="46" rx="8" fill="#f0fdf4" stroke="#86efac" />
                <text x="699" y="70" textAnchor="middle" fontSize="11" fontWeight="700" fill="#15803d">吐出新字</text>
                <text x="699" y="85" textAnchor="middle" fontSize="10" fill="#166534">无反向传播</text>

                <text x="571" y="132" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#0f766e">
                  平时使用 ChatGPT / DeepSeek 聊天时，发生的全部都是阶段 B
                </text>
              </svg>
              </div>
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card" style={{ borderColor: 'var(--v-border)', background: '#fffdf7' }}>
                <div className="panel-title">
                  <span style={{ color: 'var(--v-color)' }}>阶段 A：训练（Training）</span>
                  <span className="shape-badge v">权重不断被修改</span>
                </div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13.5, color: 'var(--ink-muted)' }}>
                  <li>输入一段已知文本，盖住最后一个字让模型猜；</li>
                  <li>计算猜错的程度（<strong>损失函数 Loss</strong>）；</li>
                  <li>通过<strong>反向传播（Backpropagation）</strong>顺着网络往回微调几十亿个权重参数；</li>
                  <li>消耗成千上万张 GPU 跑几周到几个月。</li>
                </ul>
              </div>

              <div className="panel-card" style={{ borderColor: 'var(--kv-border)', background: '#f7fefe' }}>
                <div className="panel-title">
                  <span style={{ color: 'var(--kv-color)' }}>阶段 B：推理（Inference）</span>
                  <span className="shape-badge kv">权重完全冻结</span>
                </div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13.5, color: 'var(--ink-muted)' }}>
                  <li>模型已经学会了语言规律，<strong>权重只读不改</strong>；</li>
                  <li>只做<strong>前向计算（Forward Pass）</strong>，根据你的提问逐字吐出回答；</li>
                  <li>平时用聊天机器人时，发生的全都是“推理”；</li>
                  <li><strong>接下来的第 2～5 章，就是带你拆解一次推理是怎么发生的！</strong></li>
                </ul>
              </div>
            </div>

            <MathDeepDive title="动手点一点：模拟 1 次“猜错 → 算误差 → 梯度微调权重”" badge="交互小实验">
              <p style={{ marginTop: 0 }}>
                假设目标答案是 <code className="mono">y_true = 1.0</code>，输入 <code className="mono">x = 1.0</code>，模型只有一个权重 <code className="mono">w</code>（初始猜歪成 <code className="mono">0.50</code>）。点击按钮看系统如何用微积分梯度把 <code className="mono">w</code> 一步步纠回 <code className="mono">1.00</code>：
              </p>
              <div className="sub-toolbar">
                <button
                  type="button"
                  className="ctrl-btn primary"
                  onClick={() => {
                    const nextW = demoW - demoLr * demoGrad;
                    setDemoW(Number(nextW.toFixed(4)));
                    setGradStepCount((c) => c + 1);
                  }}
                >
                  点击执行第 {gradStepCount + 1} 次纠错更新
                </button>
                <button
                  type="button"
                  className="ctrl-btn"
                  onClick={() => {
                    setDemoW(0.5);
                    setGradStepCount(0);
                  }}
                >
                  重置 w = 0.50
                </button>
              </div>
              <div className="formula-box">
                当前步数: {gradStepCount} ｜ 当前权重 w = {demoW.toFixed(4)} ｜ 预测 y_pred = w·x = {demoPred.toFixed(4)}
                <br />
                均方误差 Loss = (y_pred - 1.0)² = {demoLoss.toFixed(4)} ｜ 梯度 grad = 2·(y_pred - 1.0)·x = {demoGrad.toFixed(4)}
                <br />
                下一步新权重 = {demoW.toFixed(4)} - 0.25 × ({demoGrad.toFixed(4)}) = {(demoW - demoLr * demoGrad).toFixed(4)}
              </div>
            </MathDeepDive>
          </div>
        )}
      </StepControls>
    </div>
  );
}
