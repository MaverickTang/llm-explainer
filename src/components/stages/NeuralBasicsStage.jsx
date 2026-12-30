import { useEffect, useId, useMemo, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';
import { FormulaCard } from '../MathTex.jsx';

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
    takeaway: '不管 AI 看起来多聪明，底层每次只做一件事：看着上文猜概率最高的下 1 个字，拼回末尾循环。',
    title: '1. 大语言模型的本质：超级“文字接龙”机器',
    desc: '写诗、翻译、写代码全都跑在同一个自回归接龙循环里。',
    guide: '依次点「第 1 轮 → 第 4 轮」→ 看右侧最高分字如何被拼回左侧上文末尾，滚雪球吐出完整句子。',
  },
  {
    short: '神经元与权重',
    takeaway: '“7B = 70 亿参数”不是黑魔法，就是几十亿个决定每条信号权重大小的可调旋钮 w。',
    title: '2. 神经网络的最小积木：人工神经元与“权重（Weights）”',
    desc: '输入乘权重、加总过门槛，再经过非线性开关 ReLU 输出结果。',
    guide: '先点两个情景预设或拖动 w₁～w₃ 滑块 → 盯住 SVG 线条粗细变色与 ReLU 折线上的红点是否跌到 0。',
  },
  {
    short: '为什么是矩阵',
    takeaway: '把多个神经元的权重并排排成列，就能用 1 次矩阵乘法让 GPU 并行算出整排神经元结果。',
    title: '3. 为什么总说“矩阵乘法”？把多个神经元并排打包同时算',
    desc: '左取 1 行输入 X [1, 3]，右取 1 列权重 W [3, 4]，一次点乘并行算出 4 个结果 Y [1, 4]。',
    guide: '第 1 步看上方横行 X → 第 2 步点 W 里高亮的那一列 → 第 3 步看底部 Y 对应高亮的结果格。',
  },
  {
    short: '训练 vs 推理',
    takeaway: '训练期靠海量纠错把权重调准，上线推理时权重彻底冻结只读，只做单向前向计算。',
    title: '4. 分清两个阶段：训练（学出权重）vs 推理（用权重干活）',
    desc: '聊天时你用的每一秒都是推理；第 2～5 章就是带你拆开推理的黑箱。',
    guide: '先扫下方 5 行对照表分清两阶段差异，再点底部实验按钮体验 1 次权重纠错更新。',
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
  [1.2, 0.9, -0.8, -0.5],
  [0.8, 0.6, -0.4, -0.1],
  [-1.5, -1.2, 1.4, 1.8],
];

const TRAIN_INFER_ROWS = [
  { dim: '核心目标', train: '把几十亿个权重旋钮调准', infer: '用调好的权重回答你的提问' },
  { dim: '权重状态', train: '持续被修改更新', infer: '完全冻结只读（🔒）' },
  { dim: '是否反向传播', train: '需要（算误差 Loss 并回传梯度）', infer: '不需要（只做单向前向计算）' },
  { dim: '算力与耗时', train: '成千上万张 GPU 跑数周～数月', infer: '单机/多卡毫秒～秒级吐字' },
  { dim: '日常对应', train: '闭关刷真题、不断订正错题本', infer: '进考场作答（ChatGPT / DeepSeek 聊天）' },
];

const AUTOREG_TEX = String.raw`\begin{aligned}
P(w_1,\dots,w_n) &= \prod_{t=1}^{n} P(w_t \mid w_{<t})
\end{aligned}`;
const AUTOREG_SYMBOLS = [
  { sym: String.raw`w_t`, name: '第 t 个词（Token）', desc: '句子按顺序排到第 t 个位置上的字或子词。' },
  { sym: String.raw`w_{<t}`, name: '前面所有上文', desc: '第 1 个到第 t-1 个已经出现的全部词（例如“天空是蓝色的，草地是”）。' },
  { sym: String.raw`P(\cdot \mid \cdot)`, name: '条件概率', desc: '竖线读作“在……前提下”：在看到上文后，猜下一个词是某候选字的概率。' },
  { sym: String.raw`\prod_{t=1}^{n}`, name: '连乘符号', desc: '把从 t = 1 到 n 每一轮猜词的概率依次相乘，拼出整句话的总概率。' },
];
const AUTOREG_OPS = [
  { expr: String.raw`P(w_t \mid w_{<t})`, desc: '每一步只给当前空位打分：词典里每个候选字都能拿到一个 0～100% 的概率，最高分通常是模型选出的字。' },
  { expr: String.raw`\prod_{t=1}^{n}`, desc: '把整段长文本拆成 n 个“填空小题”连乘，大模型训练时只需学会做好每一道填空题。' },
];

const NEURON_TEX = String.raw`\begin{aligned}
z &= \sum_{i=1}^{3} x_i w_i + b \\
y &= \mathrm{ReLU}(z) = \max(0, z)
\end{aligned}`;
const NEURON_SYMBOLS = [
  { sym: String.raw`x_i`, name: '输入特征', desc: '第 i 个现实信号的数字强弱（本例固定：阳光 0.9、温度 0.8、下雨 0.2）。' },
  { sym: String.raw`w_i`, name: '权重旋钮', desc: '代表该信号有多重要：正数鼓励输出，负数抑制/一票否决。' },
  { sym: String.raw`b`, name: '偏置（门槛）', desc: '本例 b = -0.3，相当于起跳门槛：总分必须越过 0.3 才容易亮灯。' },
  { sym: String.raw`z`, name: '加权净输入', desc: '把所有乘积与偏置相加后的原始分数（可正可负）。' },
  { sym: String.raw`y`, name: '神经元最终输出', desc: '过激活函数后的信号，大于 0 才往下一层传递。' },
];
const NEURON_OPS = [
  { expr: String.raw`x_i w_i`, desc: '逐项乘权：阳光越强、权重越大，加的分就越多；下雨权重为负，所以乘出来是扣分项。' },
  { expr: String.raw`\sum + b`, desc: '汇总过门槛：把所有加分和扣分合在一起，再加上偏置 b，得出本神经元的综合判断 z。' },
  { expr: String.raw`\max(0, z)`, desc: 'ReLU 弯折开关：z > 0 原样放行，z ≤ 0 直接关门归 0。没有这种弯折，堆 100 层也等价于 1 层线性乘法。' },
];

const MATMUL_TEX = String.raw`\begin{aligned}
[M, K] \times [K, N] &= [M, N] \\
Y_{0,j} &= \sum_{k=1}^{3} X_{0,k} W_{k,j}
\end{aligned}`;
const MATMUL_SYMBOLS = [
  { sym: String.raw`M, K, N`, name: '矩阵三维度', desc: 'M = 左矩阵行数（本例 1），K = 公共特征维（本例 3），N = 右矩阵列数（本例 4）。' },
  { sym: String.raw`X_{0,k}`, name: '输入第 k 维特征', desc: '输入行向量 X [1, 3] 的第 k 个数字（晴天 / 温度 / 下雨）。' },
  { sym: String.raw`W_{k,j}`, name: '权重第 k 行第 j 列', desc: '第 j 个神经元对第 k 个输入特征的专属权重。' },
  { sym: String.raw`Y_{0,j}`, name: '第 j 个神经元输出', desc: '结果行向量 Y [1, 4] 里第 j 格的净输入分数。' },
];
const MATMUL_OPS = [
  { expr: String.raw`K = K`, desc: '维度对齐铁律：左矩阵列数必须等于右矩阵行数（3 = 3），乘完后中间的 K 维被累加消掉。' },
  { expr: String.raw`\sum_{k=1}^{3} X_{0,k} W_{k,j}`, desc: '行乘列点积：左取第 0 行、右取第 j 列，对应相乘再相加，就是第 j 个神经元的净输入。' },
];

const GRAD_TEX = String.raw`\begin{aligned}
\mathcal{L} &= (\hat{y} - y_{\text{true}})^2 \\
w_{\text{new}} &= w - \eta\,\frac{\partial \mathcal{L}}{\partial w}
\end{aligned}`;
const GRAD_SYMBOLS = [
  { sym: String.raw`\hat{y}`, name: '模型预测值', desc: '当前权重算出来的答案（本例 y_hat = w · x）。' },
  { sym: String.raw`y_{\text{true}}`, name: '标准答案', desc: '教材里已知的正确目标值（本例固定为 1.0）。' },
  { sym: String.raw`\mathcal{L}`, name: '损失 Loss', desc: '衡量猜歪得有多离谱的误差分数，越小代表模型越准。' },
  { sym: String.raw`\eta`, name: '学习率（步长）', desc: '每次纠错往回挪多大一步（本例 η = 0.25），太大容易跑过头，太小学得慢。' },
  { sym: String.raw`\frac{\partial \mathcal{L}}{\partial w}`, name: '梯度（斜率）', desc: '告诉系统“把 w 调大一点，误差会变大还是变小、变化有多陡”。' },
];
const GRAD_OPS = [
  { expr: String.raw`(\hat{y}-y_{\text{true}})^2`, desc: '平方算误差：把正负偏差都变正数，猜得越偏惩罚呈平方级放大。' },
  { expr: String.raw`w - \eta \cdot \mathrm{grad}`, desc: '反梯度下山：梯度为负说明 w 偏小要往右加；减去负数刚好把 w 拉向正确答案 1.0。' },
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
            { label: `z = ${z.toFixed(2)}`, tone: 'q' },
            { label: `y = ${activated.toFixed(2)}`, tone: activated > 0.5 ? 'kv' : 'hot' },
          ]
        : step === 2
          ? [
              { label: 'X [1,3]', tone: 'q' },
              { label: 'W [3,4]', tone: 'v' },
              { label: 'Y [1,4]', tone: 'kv' },
            ]
          : [
              { label: '训练: 更新权重', tone: 'v' },
              { label: '推理: 冻结只读', tone: 'kv' },
            ];

  const currentSolitaire = SOLITAIRE_STEPS[round];
  const loc = PIPELINE_LOCATIONS[step] || PIPELINE_LOCATIONS[0];

  // SVG ReLU dot coordinates in Step 1 (box x: 384..514, y: 34..152)
  const clampedZ = Math.max(-2.5, Math.min(2.5, z));
  const reluOriginX = 449;
  const reluOriginY = 128;
  const dotX = reluOriginX + (clampedZ / 2.5) * 48;
  const dotY = reluOriginY - (Math.max(0, clampedZ) / 2.5) * 62;

  const applyPreset = (nw1, nw2, nw3) => {
    setW1(nw1);
    setW2(nw2);
    setW3(nw3);
  };

  const isSunnyPreset = w1 === 1.2 && w2 === 0.8 && w3 === -1.5;
  const isRainPreset = w1 === 0.3 && w2 === 0.2 && w3 === -2.0;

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
            <div className="svg-diagram-box" style={{ marginBottom: 12 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>局部流程图：大模型的“自回归文字接龙”闭环</span>
                <span className="shape-badge kv">第 {round + 1} 轮演示中</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 760 132" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <defs>
                    <marker id={ch1ArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                    </marker>
                    <marker id={ch1TealId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4fd1c5" />
                    </marker>
                  </defs>

                  <path
                    d="M 678 80 L 678 114 Q 678 120 670 120 L 112 120 Q 104 120 104 114 L 104 84"
                    fill="none"
                    stroke="#4fd1c5"
                    strokeWidth="1.8"
                    strokeDasharray="5 4"
                    markerEnd={`url(#${ch1TealId})`}
                  />
                  <text x="391" y="104" textAnchor="middle" fontSize="11" fontWeight="700" fill="#4fd1c5">
                    将选中的新字“{currentSolitaire.pred}”拼回上文末尾 → 开始第 {Math.min(4, round + 2)} 轮
                  </text>

                  <rect x="12" y="20" width="184" height="60" rx="10" fill="#131c2b" stroke="#355582" strokeWidth="1.4" />
                  <text x="104" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#7ab3f8">
                    ① 当前上文（输入）
                  </text>
                  <text x="104" y="63" textAnchor="middle" fontSize="11" fill="#f2efe9">
                    “{currentSolitaire.input.slice(-8)}”
                  </text>

                  <line x1="196" y1="50" x2="224" y2="50" stroke="#7a7873" strokeWidth="1.6" markerEnd={`url(#${ch1ArrId})`} />

                  <rect x="228" y="20" width="170" height="60" rx="10" fill="#211b10" stroke="#6e5222" strokeWidth="1.4" />
                  <text x="313" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#eab354">
                    ② LLM 神经网络
                  </text>
                  <text x="313" y="62" textAnchor="middle" fontSize="10.5" fill="#c9a566">
                    几十亿冻结权重协同打分
                  </text>

                  <line x1="398" y1="50" x2="426" y2="50" stroke="#7a7873" strokeWidth="1.6" markerEnd={`url(#${ch1ArrId})`} />

                  <rect x="430" y="20" width="150" height="60" rx="10" fill="#1b1629" stroke="#533e85" strokeWidth="1.4" />
                  <text x="505" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#b497f8">
                    ③ 词表概率分布
                  </text>
                  <text x="505" y="62" textAnchor="middle" fontSize="10.5" fill="#a796cf">
                    给几万个候选字算概率
                  </text>

                  <line x1="580" y1="50" x2="606" y2="50" stroke="#7a7873" strokeWidth="1.6" markerEnd={`url(#${ch1ArrId})`} />

                  <rect x="610" y="20" width="136" height="60" rx="10" fill="#102217" stroke="#28633e" strokeWidth="1.6" />
                  <text x="678" y="41" textAnchor="middle" fontSize="11" fontWeight="700" fill="#63d48c">
                    ④ 选中下 1 个字
                  </text>
                  <text x="678" y="64" textAnchor="middle" fontSize="15" fontWeight="800" fill="#89c29e">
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

                <div className="sub-toolbar" style={{ marginBottom: 10 }}>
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
                    padding: 14,
                    background: 'var(--surface-muted)',
                    border: '1px solid var(--border)',
                  }}
                >
                  <div style={{ fontSize: 12, color: 'var(--ink-subtle)', marginBottom: 4 }}>
                    送入模型的当前上文：
                  </div>
                  <div style={{ fontSize: 17, fontWeight: 700, color: 'var(--ink)' }}>
                    “{currentSolitaire.input}
                    <span
                      style={{
                        display: 'inline-block',
                        marginLeft: 4,
                        padding: '0 8px',
                        borderRadius: 4,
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
                          width: 42,
                          fontWeight: 800,
                          fontSize: 15,
                          color: idx === 0 ? 'var(--ok-color)' : 'var(--ink-muted)',
                        }}
                      >
                        “{cand.tok}”
                      </span>
                      <div style={{ flex: 1, height: 18, borderRadius: 4, background: 'var(--surface-muted)', overflow: 'hidden' }}>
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
                  下一轮会把“<strong>{currentSolitaire.pred}</strong>”拼回上文末尾，继续猜再下一个字。
                </div>
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-q">
                <h4 className="explain-card-title">为什么叫“自回归（Autoregressive）”？</h4>
                <div className="explain-card-body">
                  <p>
                    “自回归”听着高深，拆开就两个字：<strong>把自己刚吐出来的字，重新喂回给自己当输入</strong>。模型并不会在肚子里先把整篇 500 字作文想好再往外吐，而是像接龙一样严格一次只产 1 个词元（Token）。
                  </p>
                  <p>
                    正因为每多吐 1 个字就要重新跑一遍全网，所以你聊天时才会看到回答是一个字一个字蹦出来的。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">只靠“猜下一个字”，为什么能写出推理和代码？</h4>
                <div className="explain-card-body">
                  <p>
                    想把复杂句子的下一个字猜准，模型不能只背口诀——它必须隐式理解语法、事实、代码逻辑甚至人物情绪。
                  </p>
                  <p>
                    比如看到 <code>for i in range(</code> 之后必须猜对变量或数字，看到“天空是蓝色的，草地是”必须接“绿”而不是“甜”。当训练语料够海量、参数够多时，<strong>“极致预测下一词”就会涌现出强悍的通用智能</strong>。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title="自回归条件概率连乘公式逐符号拆解" badge="公式全解" defaultOpen>
              <FormulaCard
                tex={AUTOREG_TEX}
                tone="q"
                caption="把生成整句话的概率，拆成一串“看上文猜下一字”的小题概率连乘。"
                symbols={AUTOREG_SYMBOLS}
                ops={AUTOREG_OPS}
              />
            </MathDeepDive>
          </div>
        )}

        {/* STEP 1: Live SVG Artificial Neuron Topology + ReLU Curve */}
        {step === 1 && (
          <div className="anim-pop">
            <div className="svg-diagram-box" style={{ marginBottom: 12 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>实时神经网络拓扑图：观察线条粗细、颜色与 ReLU 红点联动</span>
                <span className="shape-badge kv">输出 y = {activated.toFixed(2)}</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 660 192" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <defs>
                    <marker id={nArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                    </marker>
                  </defs>

                  {[
                    { y1: 35, x: x1, w: w1, prod: p1, name: 'w₁', label: '阳光' },
                    { y1: 92, x: x2, w: w2, prod: p2, name: 'w₂', label: '温度' },
                    { y1: 149, x: x3, w: w3, prod: p3, name: 'w₃', label: '下雨' },
                  ].map((conn, idx) => {
                    const pos = conn.w >= 0;
                    const strokeColor = pos ? '#7ab3f8' : '#d4735e';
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
                          fill="#0f0f11"
                          stroke={pos ? '#355582' : '#7a3f34'}
                          strokeWidth="1.2"
                        />
                        <text x={midX} y={midY + 3} textAnchor="middle" fontSize="10.5" fontWeight="700" fill={strokeColor}>
                          {conn.name}={conn.w.toFixed(1)} → {conn.prod >= 0 ? `+${conn.prod.toFixed(2)}` : conn.prod.toFixed(2)}
                        </text>

                        <rect
                          x="16"
                          y={conn.y1 - 19}
                          width="104"
                          height="38"
                          rx="10"
                          fill="#131c2b"
                          stroke="#355582"
                          strokeWidth="1.4"
                        />
                        <text x="68" y={conn.y1 - 2} textAnchor="middle" fontSize="11" fontWeight="700" fill="#7ab3f8">
                          {conn.label} x{idx + 1}
                        </text>
                        <text x="68" y={conn.y1 + 12} textAnchor="middle" fontSize="11" fontWeight="700" fill="#f2efe9">
                          {conn.x.toFixed(1)}
                        </text>
                      </g>
                    );
                  })}

                  <circle cx="315" cy="92" r="32" fill="#211b10" stroke="#eab354" strokeWidth="2" />
                  <text x="315" y="84" textAnchor="middle" fontSize="15" fontWeight="800" fill="#eab354">
                    Σ + b
                  </text>
                  <text x="315" y="102" textAnchor="middle" fontSize="11" fontWeight="700" fill="#c9a566">
                    z={z.toFixed(2)}
                  </text>
                  <text x="315" y="142" textAnchor="middle" fontSize="10" fill="#7a7873">
                    偏置 b = -0.3
                  </text>

                  <line x1="347" y1="92" x2="380" y2="92" stroke="#7a7873" strokeWidth="1.6" markerEnd={`url(#${nArrId})`} />

                  <rect x="384" y="34" width="130" height="118" rx="10" fill="#0f0f11" stroke="#2d2d33" strokeWidth="1.3" />
                  <text x="449" y="50" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#a19f9a">
                    ReLU(z) = max(0, z)
                  </text>
                  <line x1="396" y1={reluOriginY} x2="504" y2={reluOriginY} stroke="#2d2d33" strokeWidth="1.2" />
                  <line x1={reluOriginX} y1="58" x2={reluOriginX} y2="142" stroke="#2d2d33" strokeWidth="1.2" />
                  <polyline
                    points={`398,${reluOriginY} ${reluOriginX},${reluOriginY} 496,64`}
                    fill="none"
                    stroke="#4fd1c5"
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                  <circle cx={dotX} cy={dotY} r="5.5" fill="#d4735e" stroke="#f2efe9" strokeWidth="1.5" />
                  <text x="449" y="172" textAnchor="middle" fontSize="10" fill="#7a7873">
                    蓝线=正权重 · 红线=负权重
                  </text>

                  <line x1="514" y1="92" x2="540" y2="92" stroke="#7a7873" strokeWidth="1.6" markerEnd={`url(#${nArrId})`} />

                  <rect
                    x="544"
                    y="56"
                    width="98"
                    height="72"
                    rx="12"
                    fill={activated > 0.5 ? '#102217' : '#261614'}
                    stroke={activated > 0.5 ? '#63d48c' : '#d4735e'}
                    strokeWidth="1.8"
                  />
                  <text
                    x="593"
                    y="80"
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="700"
                    fill={activated > 0.5 ? '#63d48c' : '#d4735e'}
                  >
                    最终输出 y
                  </text>
                  <text x="593" y="102" textAnchor="middle" fontSize="16" fontWeight="800" fill="#f2efe9">
                    {activated.toFixed(2)}
                  </text>
                  <text x="593" y="119" textAnchor="middle" fontSize="10" fill="#a19f9a">
                    {activated > 0.5 ? '去野餐！' : '不推荐'}
                  </text>
                </svg>
              </div>
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>情景预设 + 滑块调节“权重（经验旋钮）”</span>
                  <span className="shape-badge v">3 个可调参数</span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 10 }}>
                  <button
                    type="button"
                    className={`seg-btn ${isSunnyPreset ? 'active' : ''}`}
                    onClick={() => applyPreset(1.2, 0.8, -1.5)}
                  >
                    晴天适合野餐
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${isRainPreset ? 'active' : ''}`}
                    onClick={() => applyPreset(0.3, 0.2, -2.0)}
                  >
                    大雨触发 ReLU=0 关门
                  </button>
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
                      aria-label={`权重 ${item.name}`}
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
                <div className="formula-live-grid mono">
                  <div className="formula-live-row">
                    <span>乘积项</span>
                    <strong>{p1.toFixed(2)} + {p2.toFixed(2)} + ({p3.toFixed(2)})</strong>
                  </div>
                  <div className="formula-live-row">
                    <span>加偏置 b = -0.3</span>
                    <strong>z = {z.toFixed(2)}</strong>
                  </div>
                  <div className="formula-live-row">
                    <span>ReLU 开关输出</span>
                    <strong style={{ color: activated > 0.5 ? 'var(--ok-color)' : 'var(--hot-color)' }}>
                      y = {activated.toFixed(2)}（{activated > 0.5 ? '推荐野餐' : '关门熄灭'}）
                    </strong>
                  </div>
                </div>
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-v">
                <h4 className="explain-card-title">权重正负和偏置 b 到底在模拟什么？</h4>
                <div className="explain-card-body">
                  <p>
                    可以把神经元当成一次投票表决：<strong>正权重（蓝线）是赞成票</strong>，数值越大说话越有分量；<strong>负权重（红线）是反对票</strong>，比如“一下雨我就不想野餐”。
                  </p>
                  <p>
                    偏置 <code>b = -0.3</code> 是起跳门槛，代表“没凑够基本好条件时宁可不动”。所谓大模型参数，就是把这套打分机制放大几十亿倍。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">为什么一定要加 ReLU 这种“弯折开关”？</h4>
                <div className="explain-card-body">
                  <p>
                    如果不加非线性弯折，连续乘两个矩阵在数学上可以合并成 1 个大矩阵：<code>W₂(W₁x) = (W₂W₁)x</code>。也就是说，<strong>就算叠 100 层线性计算，能力依然等于 1 层</strong>。
                  </p>
                  <p>
                    ReLU（现代大模型常用它的平滑升级版 SiLU）在 0 点拐了一个弯，让网络能像开关电路一样学会“既……又……否则……”的复杂语言逻辑。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title="单神经元加权求和与 ReLU 公式逐符号拆解" badge="公式全解" defaultOpen>
              <FormulaCard
                tex={NEURON_TEX}
                tone="v"
                caption="输入特征先乘权重再汇总过门槛，最后经过非线性开关决定输出多少信号。"
                symbols={NEURON_SYMBOLS}
                ops={NEURON_OPS}
                liveText={`当前代入：z = ${p1.toFixed(2)} + ${p2.toFixed(2)} + (${p3.toFixed(2)}) + (${bias}) = ${z.toFixed(2)} → y = max(0, ${z.toFixed(2)}) = ${activated.toFixed(2)}`}
              />
            </MathDeepDive>
          </div>
        )}

        {/* STEP 2: Real X [1, 3] × W [3, 4] = Y [1, 4] matrix multiplication */}
        {step === 2 && (
          <div className="anim-pop">
            <div className="panel-card" style={{ marginBottom: 12 }}>
              <div className="panel-title">
                <span>X [1, 3] × W [3, 4] ＝ Y [1, 4]（点击任意列联动高亮）</span>
                <span className="shape-badge q">4 个神经元并行</span>
              </div>

              <div className="matrix-mul-3col" style={{ alignItems: 'center' }}>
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
                            borderRadius: 6,
                            background: '#0f0f11',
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

                <div className="mm-block" style={{ flex: '1.6 1 380px' }}>
                  <div className="mm-label" style={{ color: 'var(--v-color)' }}>
                    权重矩阵 W [3, 4]（每列 = 1 个神经元）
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
                                  background: isCol ? 'var(--v-bg)' : '#121214',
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

              <div style={{ textAlign: 'center', fontFamily: 'var(--mono)', fontSize: 18, fontWeight: 800, color: 'var(--ink-subtle)', margin: '8px 0' }}>
                ＝
              </div>

              <div className="mm-block" style={{ borderColor: 'var(--kv-border)', background: '#0f2222' }}>
                <div className="mm-label" style={{ color: 'var(--kv-color)' }}>
                  输出行向量 Y [1, 4]（高亮格对应上方高亮列）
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
                            borderRadius: 6,
                            cursor: 'pointer',
                            border: active ? '2px solid var(--kv-color)' : '1px solid var(--border)',
                            background: active ? 'var(--kv-bg)' : '#121214',
                            boxShadow: 'none',
                            transition: 'background 0.18s ease, border-color 0.18s ease',
                          }}
                        >
                          <span style={{ fontSize: 11, fontWeight: 700, color: active ? 'var(--ink)' : 'var(--ink-muted)', whiteSpace: 'nowrap' }}>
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

              <div className="formula-live-grid mono">
                <div className="formula-live-row">
                  <span>当前计算 {NEURON_NAMES[selectedNeuron]}（第 {selectedNeuron + 1} 列）</span>
                  <strong style={{ color: 'var(--kv-color)' }}>
                    {X_FEATURES.map((f, k) => {
                      const wv = W_MATRIX[k][selectedNeuron];
                      return `(${f.val.toFixed(1)}×${wv >= 0 ? wv.toFixed(1) : `(${wv.toFixed(1)})`})`;
                    }).join(' + ')} = {yOutputs[selectedNeuron].toFixed(2)}
                  </strong>
                </div>
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-q">
                <h4 className="explain-card-title">从“1 个神经元”到“整张矩阵”，到底变了什么？</h4>
                <div className="explain-card-body">
                  <p>
                    数学本质<strong>完全没变</strong>：刚才 1 个神经元是拿 3 个输入乘 3 个权重相加；现在我们同时想判断“野餐 / 爬山 / 宅家 / 带伞” 4 件事，就把 4 套权重竖着拼成 4 列。
                  </p>
                  <p>
                    所以矩阵乘法只是把“算 4 遍点积”写成一行紧凑公式，方便一次性算完。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-v">
                <h4 className="explain-card-title">为什么 GPU 特别擅长算矩阵乘法？</h4>
                <div className="explain-card-body">
                  <p>
                    如果用普通循环算 4,096 个神经元，要排队算 4,096 轮；打包成矩阵后，GPU 芯片里成千上万个小计算核心（Tensor Core）能在<strong>同一拍时钟里并行</strong>把整张表乘完。
                  </p>
                  <p>
                    后面第 3 章的自注意力 <code>Q[4,3] × Kᵀ[3,4] = [4,4]</code>，用的也是同一条“中间维对齐消掉”的铁律。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title="矩阵乘法通用维度法则逐符号拆解" badge="公式全解" defaultOpen>
              <FormulaCard
                tex={MATMUL_TEX}
                tone="q"
                caption="左矩阵每行与右矩阵每列做点积，中间相同的维度 K 在求和中被消掉。"
                symbols={MATMUL_SYMBOLS}
                ops={MATMUL_OPS}
              />
            </MathDeepDive>
          </div>
        )}

        {/* STEP 3: Training vs Inference SVG Flowchart + Table + Interactive Gradient Step */}
        {step === 3 && (
          <div className="anim-pop">
            <div className="svg-diagram-box" style={{ marginBottom: 12 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>局部流程图：训练（闭环调参）vs 推理（单向冻结计算）</span>
                <span className="shape-badge kv">第 2～5 章都在拆解右半边</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 760 158" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <defs>
                    <marker id={tArrVId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#eab354" />
                    </marker>
                    <marker id={tArrKvId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4fd1c5" />
                    </marker>
                  </defs>

                  <rect x="8" y="8" width="362" height="142" rx="12" fill="#211b10" stroke="#6e5222" strokeWidth="1.5" />
                  <text x="24" y="29" fontSize="12" fontWeight="700" fill="#eab354">
                    阶段 A：训练（Training）—— 不断修改权重 W
                  </text>

                  <rect x="24" y="46" width="84" height="42" rx="8" fill="#0f0f11" stroke="#6e5222" />
                  <text x="66" y="65" textAnchor="middle" fontSize="11" fontWeight="700" fill="#f2efe9">真题文本</text>
                  <text x="66" y="80" textAnchor="middle" fontSize="10" fill="#7a7873">前向预测</text>

                  <line x1="108" y1="67" x2="128" y2="67" stroke="#eab354" strokeWidth="1.5" markerEnd={`url(#${tArrVId})`} />

                  <rect x="132" y="46" width="102" height="42" rx="8" fill="#2e2413" stroke="#6e5222" />
                  <text x="183" y="65" textAnchor="middle" fontSize="11" fontWeight="700" fill="#eab354">权重矩阵 W</text>
                  <text x="183" y="80" textAnchor="middle" fontSize="10" fill="#c9a566">持续微调更新</text>

                  <line x1="234" y1="67" x2="254" y2="67" stroke="#eab354" strokeWidth="1.5" markerEnd={`url(#${tArrVId})`} />

                  <rect x="258" y="46" width="96" height="42" rx="8" fill="#261614" stroke="#7a3f34" />
                  <text x="306" y="65" textAnchor="middle" fontSize="11" fontWeight="700" fill="#d4735e">算误差 Loss</text>
                  <text x="306" y="80" textAnchor="middle" fontSize="10" fill="#c98c7e">对比标准答案</text>

                  <path
                    d="M 306 88 L 306 118 L 183 118 L 183 92"
                    fill="none"
                    stroke="#eab354"
                    strokeWidth="1.6"
                    strokeDasharray="4 3"
                    markerEnd={`url(#${tArrVId})`}
                  />
                  <text x="244" y="136" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#eab354">
                    反向传播纠错：w_new = w - η × 梯度
                  </text>

                  <rect x="390" y="8" width="362" height="142" rx="12" fill="#0f2222" stroke="#24635f" strokeWidth="1.5" />
                  <text x="406" y="29" fontSize="12" fontWeight="700" fill="#4fd1c5">
                    阶段 B：推理（Inference）—— 权重完全冻结
                  </text>

                  <rect x="406" y="50" width="84" height="46" rx="8" fill="#131c2b" stroke="#355582" />
                  <text x="448" y="70" textAnchor="middle" fontSize="11" fontWeight="700" fill="#7ab3f8">你的提问</text>
                  <text x="448" y="85" textAnchor="middle" fontSize="10" fill="#a19f9a">Prompt</text>

                  <line x1="490" y1="73" x2="514" y2="73" stroke="#4fd1c5" strokeWidth="1.6" markerEnd={`url(#${tArrKvId})`} />

                  <rect x="518" y="50" width="118" height="46" rx="8" fill="#163333" stroke="#4fd1c5" />
                  <text x="577" y="70" textAnchor="middle" fontSize="11" fontWeight="700" fill="#4fd1c5">冻结权重 W 🔒</text>
                  <text x="577" y="85" textAnchor="middle" fontSize="10" fill="#7dbdb6">只做单向前向计算</text>

                  <line x1="636" y1="73" x2="658" y2="73" stroke="#4fd1c5" strokeWidth="1.6" markerEnd={`url(#${tArrKvId})`} />

                  <rect x="662" y="50" width="74" height="46" rx="8" fill="#102217" stroke="#28633e" />
                  <text x="699" y="70" textAnchor="middle" fontSize="11" fontWeight="700" fill="#63d48c">吐出新字</text>
                  <text x="699" y="85" textAnchor="middle" fontSize="10" fill="#89c29e">无反向传播</text>

                  <text x="571" y="132" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#4fd1c5">
                    平时使用 ChatGPT / DeepSeek 聊天时，发生的全部都是阶段 B
                  </text>
                </svg>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-title">
                <span>训练 vs 推理 核心对照表</span>
                <span className="shape-badge kv">5 行一眼分清</span>
              </div>
              <div className="data-table-wrap" style={{ marginTop: 0 }}>
                <table className="data-table cols-3" aria-label="训练 vs 推理对照表">
                  <thead>
                    <tr>
                      <th style={{ width: '20%' }}>对比维度</th>
                      <th style={{ width: '40%' }}>训练（Training）</th>
                      <th style={{ width: '40%' }}>推理（Inference）</th>
                    </tr>
                  </thead>
                  <tbody>
                    {TRAIN_INFER_ROWS.map((row) => (
                      <tr key={row.dim}>
                        <td><strong>{row.dim}</strong></td>
                        <td>{row.train}</td>
                        <td>{row.infer}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-v">
                <h4 className="explain-card-title">为什么聊天时 AI 不会“越聊越聪明”改写自己？</h4>
                <div className="explain-card-body">
                  <p>
                    因为上线后所有权重都是只读冻结的——你发的每一句对话只是临时塞进“上下文窗口（KV Cache）”供当前这次推理参考，并不会被写进模型体重里。
                  </p>
                  <p>
                    如果允许单个用户的聊天直接改写共享权重，不仅算力撑不住，模型也很容易被错误对话带偏。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">训练时“反向传播”靠什么知道该调大还是调小？</h4>
                <div className="explain-card-body">
                  <p>
                    靠微积分里的<strong>梯度（Gradient）</strong>：它像站在半山腰探脚试坡度，算出“权重往哪边挪一小步，误差 Loss 下降最快”，然后全网所有权重按这个方向同步微调一点点。
                  </p>
                  <p>
                    点下面按钮亲自按 5 下，就能看到权重 <code>w</code> 怎么一步步从 <code>0.50</code> 精准逼近正确答案 <code>1.00</code>。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title="梯度下降公式全解 + 动手点 1 次权重纠错" badge="公式 + 交互" defaultOpen>
              <FormulaCard
                tex={GRAD_TEX}
                tone="v"
                caption="先用平方差衡量猜偏多少（Loss），再顺着梯度反方向挪一小步修正权重。"
                symbols={GRAD_SYMBOLS}
                ops={GRAD_OPS}
              />
              <div className="sub-toolbar" style={{ marginTop: 10 }}>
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
              <div className="formula-live-grid mono">
                <div className="formula-live-row">
                  <span>第 {gradStepCount} 步 · 当前权重 w</span>
                  <strong>{demoW.toFixed(4)}（预测 y_hat = {demoPred.toFixed(4)}）</strong>
                </div>
                <div className="formula-live-row">
                  <span>误差 Loss = (y_hat - 1.0)²</span>
                  <strong>{demoLoss.toFixed(4)}</strong>
                </div>
                <div className="formula-live-row">
                  <span>梯度 grad = 2·(y_hat - 1.0)·x</span>
                  <strong>{demoGrad.toFixed(4)}</strong>
                </div>
                <div className="formula-live-row">
                  <span>下一步新权重 w - 0.25 × grad</span>
                  <strong style={{ color: 'var(--ok-color)' }}>{(demoW - demoLr * demoGrad).toFixed(4)}</strong>
                </div>
              </div>
            </MathDeepDive>
          </div>
        )}
      </StepControls>
    </div>
  );
}
