import { useEffect, useId, useMemo, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';
import { FormulaCard } from '../MathTex.jsx';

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
    takeaway: 'Q/K/V 不是永久权重，而是每句话临时算出来的 3 个角色分工；永久存着的是 W_Q / W_K / W_V。',
    title: '1. 把输入 X [4, 3] 分别乘以权重矩阵，变成 Q、K、V 三个角色',
    desc: '就像查图书馆：Query 是搜索词，Key 是书脊标签，Value 是书里的内容。',
    guide: '先扫 3 行速查表分清临时态 vs 永久权重 → 再点左侧 X 任意词行，看下方 Q/K/V 三块同步高亮。',
  },
  {
    short: '点积 Q·Kᵀ',
    takeaway: '把 K 转置成列向量后做 Q × Kᵀ，一次矩阵乘法同时算出 4×4 = 16 对词间相似度。',
    title: '2. 算关联度：为什么是 Q × Kᵀ（转置后相乘）？',
    desc: '上半部分看矩阵维度为什么必须转置；下半部分用夹角 θ 验证点积为何等于相似度。',
    guide: '先在 Part A 点选 4×4 格子或切转置前后对比 → 再在 Part B 拖夹角滑块看点积正/零/负。',
  },
  {
    short: '缩放 ÷√d',
    takeaway: '高维点积标准差会膨胀 √d 倍；除以 √d 把波动拉回 1，避免 Softmax 极端死盯 1 个词。',
    title: '3. 为什么要除以 √d（这里 √3 ≈ 1.73）？',
    desc: '维度越大累加项越多，不缩放会让 eˣ 把最高分逼成 99.9% 并锁死梯度。',
    guide: '点击右侧 d = 3 / 16 / 64 / 128 → 对比红框（不缩放）与绿框（缩放后）的分布极化差距。',
  },
  {
    short: '因果掩码',
    takeaway: '把右上角未来词盖成 -∞，经过指数 e⁻∞ = 0 彻底清零，保证每个词只能看左边不能偷看未来。',
    title: '4. 盖上因果掩码（Causal Mask）：不准提前偷看后面的词！',
    desc: '训练时防抄答案；推理时保规则一致并让历史 KV Cache 可以永久复用。',
    guide: '切换训练 / 推理场景 → 盯住 4×4 矩阵主对角线、左下三角与右上三角（-∞）。',
  },
  {
    short: 'Softmax 归一',
    takeaway: '对每一行做 Softmax，把打分转成百分比权重——每一行横向加起来刚好等于 100%。',
    title: '5. 对每一行做 Softmax：把打分变成相加为 100% 的注意力比重',
    desc: '-∞ 自动变成 0%，剩余历史词按关联强弱分摊整整 100% 的注意力。',
    guide: '点击左侧 4×4 热力表任意格子 → 看右侧该词的权重占本行百分比与下方逐项手算。',
  },
  {
    short: '加权融合 V',
    takeaway: '每个词把看到的所有 V 按注意力百分比揉在一起，升级成理解了上下文的新向量表达。',
    title: '6. 按比重融合内容：Output [4, 3] = Weights [4, 4] × V [4, 3]',
    desc: '最后一行再往上送到残差与 FFN；章末顺便收束多头 MHA 与分组 GQA。',
    guide: '盯住高亮词那一行：它把前面所有词的 V，按左边注意力百分比加权揉成新的自己。',
  },
];

const QKV_TEX = String.raw`\begin{aligned}
Q &= X W_Q,\quad K = X W_K \\
V &= X W_V
\end{aligned}`;
const QKV_SYMBOLS = [
  { sym: String.raw`X`, name: '输入矩阵', desc: '形状 [N, d]（本例 4 词 × 3 维），每行是一个词向量。' },
  { sym: String.raw`W_Q, W_K, W_V`, name: '三套永久权重', desc: '训练期学好并存进模型文件里的矩阵，所有句子共用。' },
  { sym: String.raw`Q, K, V`, name: '临时三角色', desc: '每换一句话都会重新算一遍，不会存进模型权重里。' },
];
const QKV_OPS = [
  { expr: String.raw`X W_Q`, desc: '线性投影：把同一份输入词向量旋拧出“我去查别人时该问什么特征”的侧面。' },
  { expr: String.raw`X W_K,\; X W_V`, desc: '同理拆出“别人检索我的标签 K”与“被选中后交付的内容 V”。' },
];

const DOT_TEX = String.raw`\begin{aligned}
S &= Q K^\top \in \mathbb{R}^{N \times N} \\
q \cdot k &= \sum_{r=1}^{d} q_r k_r = \|q\|\|k\|\cos\theta
\end{aligned}`;
const DOT_SYMBOLS = [
  { sym: String.raw`K^\top`, name: '转置后的 K', desc: '把 [N, d] 翻面成 [d, N]，每个词从 1 行变成 1 列。' },
  { sym: String.raw`S`, name: '关联度总表', desc: '形状 [N, N]，第 i 行第 j 列表示词 i 对词 j 的原始好感分。' },
  { sym: String.raw`\theta`, name: '两向量夹角', desc: '0° 同向最相似，90° 垂直无关，180° 反向排斥。' },
];
const DOT_OPS = [
  { expr: String.raw`Q K^\top`, desc: '矩阵对齐：[4, 3] × [3, 4] 消掉中间维 3，一次并行算完 16 对点积。' },
  { expr: String.raw`\|q\|\|k\|\cos\theta`, desc: '几何含义：同向 cosθ = +1 得高分，垂直 cosθ = 0 得 0 分，反向得负分。' },
];

const SCALE_TEX = String.raw`\begin{aligned}
\mathrm{Var}(q \cdot k) &= d_k \\
s_{ij} &= \frac{q_i \cdot k_j}{\sqrt{d_k}}
\end{aligned}`;
const SCALE_SYMBOLS = [
  { sym: String.raw`d_k`, name: '单头特征维度', desc: '本例演示 d_k = 3，真实大模型常为 64 或 128。' },
  { sym: String.raw`\mathrm{Var}(\cdot)`, name: '方差', desc: '衡量数字上下波动的剧烈程度，标准差 = √方差。' },
  { sym: String.raw`s_{ij}`, name: '缩放后打分', desc: '送进因果掩码与 Softmax 之前的温和关联分。' },
];
const SCALE_OPS = [
  { expr: String.raw`d_k \to \sqrt{d_k}`, desc: 'd 个独立项相加，方差变 d 倍、标准差变 √d 倍，所以除以 √d 刚好把标准差拉回 1。' },
];

const MASK_TEX = String.raw`M_{ij} = \begin{cases}
0 & j \le i \\
-\infty & j > i
\end{cases}`;
const MASK_SYMBOLS = [
  { sym: String.raw`i`, name: '当前词行号', desc: '代表时间点 t = i，只允许看已经出现的词。' },
  { sym: String.raw`j`, name: '被看词列号', desc: 'j ≤ i 是自己和历史词，j > i 是还没出现的未来词。' },
  { sym: String.raw`M_{ij}`, name: '因果遮罩值', desc: '直接加到缩放分数矩阵 s_ij 上。' },
];
const MASK_OPS = [
  { expr: String.raw`s_{ij} + (-\infty)`, desc: '未来位置变成 -∞；随后经过指数函数 e⁻∞ = 0，权重严格归零（设 0 的话 e⁰=1 会漏看未来）。' },
];

const SOFTMAX_ATTN_TEX = String.raw`\begin{aligned}
\alpha_{ij} &= \frac{e^{s_{ij}}}{\sum_{t=1}^{N} e^{s_{it}}}
\end{aligned}`;
const SOFTMAX_ATTN_SYMBOLS = [
  { sym: String.raw`s_{ij}`, name: '掩码后打分', desc: '历史词是温和实数，未来词是 -∞。' },
  { sym: String.raw`e^{s_{ij}}`, name: '自然指数值', desc: '把所有得分转为非负数，且 -∞ 变为 0。' },
  { sym: String.raw`\alpha_{ij}`, name: '注意力百分比', desc: '词 i 分给词 j 的比重，每行横向加总恒等于 100%。' },
];
const SOFTMAX_ATTN_OPS = [
  { expr: String.raw`\sum_{t=1}^{N} e^{s_{it}}`, desc: '把同一行所有可见词的指数加总作分母，归一化后就能直接当百分比配方用。' },
];

const ATTN_OUT_TEX = String.raw`\begin{aligned}
\mathrm{Attn}(Q,K,V) &= \mathrm{softmax}\!\left(\frac{QK^\top + M}{\sqrt{d_k}}\right)V \\
o_i &= \sum_{j \le i} \alpha_{ij}\,v_j
\end{aligned}`;
const ATTN_OUT_SYMBOLS = [
  { sym: String.raw`\alpha_{ij}`, name: '注意力权重', desc: '上一小节算出的行内百分比（∑ α_ij = 1）。' },
  { sym: String.raw`v_j`, name: '词 j 的内容向量', desc: '来自 V 矩阵第 j 行，装着该词可被吸收的语义信息。' },
  { sym: String.raw`o_i`, name: '更新后的词 i 向量', desc: '融合上文语境后的全新表达，准备送入残差和 FFN。' },
];
const ATTN_OUT_OPS = [
  { expr: String.raw`\sum_{j \le i} \alpha_{ij} v_j`, desc: '按百分比混合：权重越高就吸收越多该词的 V，权重 0% 的未来词完全不掺入。' },
];

const QKV_ROLE_ROWS = [
  { role: 'Q（Query 查询）', temp: '临时产物（每句重算）', weight: 'W_Q（永久权重）', job: '我此刻想找什么线索？' },
  { role: 'K（Key 索引键）', temp: '临时产物（可存 KV Cache）', weight: 'W_K（永久权重）', job: '我能被别人按什么关键词查到？' },
  { role: 'V（Value 内容）', temp: '临时产物（可存 KV Cache）', weight: 'W_V（永久权重）', job: '被选中后我贡献出什么实际语义？' },
];

const MHA_GQA_ROWS = [
  { dim: 'Q 头 vs KV 头', mha: '4 Q 配 4 组独立 KV', gqa: '4 Q 共享 1 组 KV（主流 4:1～8:1）' },
  { dim: 'KV Cache 显存', mha: '占用大（基准 100%）', gqa: '直接压缩至 1/4（省 75%！）' },
  { dim: '长文本吞吐', mha: '显存易爆、并发低', gqa: '显存更宽裕、解码搬运更快' },
  { dim: '代表模型', mha: 'GPT-2 / 早期 Llama-7B', gqa: 'Llama 3 / Qwen / DeepSeek' },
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
                    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                  </marker>
                </defs>
                <rect x="14" y="34" width="150" height="56" rx="10" fill="#17171a" stroke="#2d2d33" strokeWidth="1.5" />
                <text x="89" y="57" textAnchor="middle" fontSize="12" fontWeight="700" fill="#f2efe9">
                  输入词向量矩阵 X
                </text>
                <text x="89" y="75" textAnchor="middle" fontSize="11" fill="#a19f9a">
                  4 个词 × 3 维特征 [4, 3]
                </text>

                {/* Branch arrows routed cleanly without crossing labels */}
                <path d="M 164 44 C 202 44, 202 22, 232 22 L 315 22" fill="none" stroke="#7ab3f8" strokeWidth="1.6" markerEnd={`url(#${attArrId})`} />
                <line x1="164" y1="62" x2="315" y2="62" stroke="#52d1a0" strokeWidth="1.6" markerEnd={`url(#${attArrId})`} />
                <path d="M 164 80 C 202 80, 202 102, 232 102 L 315 102" fill="none" stroke="#eab354" strokeWidth="1.6" markerEnd={`url(#${attArrId})`} />

                <rect x="224" y="11" width="78" height="20" rx="6" fill="#0f0f11" stroke="#355582" strokeWidth="1.1" />
                <text x="263" y="25" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#7ab3f8">× W_Q [3,3]</text>

                <rect x="224" y="52" width="78" height="20" rx="6" fill="#0f0f11" stroke="#245c47" strokeWidth="1.1" />
                <text x="263" y="66" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#52d1a0">× W_K [3,3]</text>

                <rect x="224" y="92" width="78" height="20" rx="6" fill="#0f0f11" stroke="#6e5222" strokeWidth="1.1" />
                <text x="263" y="106" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#eab354">× W_V [3,3]</text>

                <rect x="320" y="6" width="404" height="32" rx="8" fill="#131c2b" stroke="#355582" />
                <text x="336" y="26" fontSize="11.5" fontWeight="700" fill="#7ab3f8">
                  Q [4, 3]（Query 查询）：我想从上下文找什么信息？
                </text>

                <rect x="320" y="46" width="404" height="32" rx="8" fill="#10221c" stroke="#245c47" />
                <text x="336" y="66" fontSize="11.5" fontWeight="700" fill="#52d1a0">
                  K [4, 3]（Key 索引键）：我能被别人按什么关键词检索到？
                </text>

                <rect x="320" y="86" width="404" height="32" rx="8" fill="#211b10" stroke="#6e5222" />
                <text x="336" y="106" fontSize="11.5" fontWeight="700" fill="#eab354">
                  V [4, 3]（Value 内容值）：被选中后我贡献出什么实际语义？
                </text>
              </svg>
              </div>
            </div>

            <div className="panel-card" style={{ marginBottom: 12 }}>
              <div className="panel-title">
                <span>Q / K / V 职责速查表（先分清临时产物 vs 永久权重）</span>
                <span className="shape-badge q">零基础必分清</span>
              </div>
              <div className="data-table-wrap" style={{ marginTop: 0 }}>
                <table className="data-table cols-4" aria-label="Q K V 职责与临时态 vs 永久权重对照表">
                  <thead>
                    <tr>
                      <th style={{ width: '22%' }}>角色</th>
                      <th>核心职责</th>
                      <th style={{ width: '26%' }}>性质（临时态）</th>
                      <th style={{ width: '20%' }}>生成它的永久权重</th>
                    </tr>
                  </thead>
                  <tbody>
                    {QKV_ROLE_ROWS.map((r) => (
                      <tr key={r.role}>
                        <td><strong>{r.role}</strong></td>
                        <td>{r.job}</td>
                        <td>{r.temp}</td>
                        <td className="mono">{r.weight}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel-card" style={{ marginBottom: 12 }}>
              <div className="panel-title">
                <span>输入矩阵 X [4, 3]（点击选词，同步高亮下方 Q / K / V）</span>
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

            <div className="grid-3" style={{ alignItems: 'start' }}>
              {[
                { name: 'Query (Q)', mat: math.Q, cls: 'q' },
                { name: 'Key (K)', mat: math.K, cls: 'k' },
                { name: 'Value (V)', mat: math.V, cls: 'v' },
              ].map((block) => (
                <div key={block.name} className="panel-card" style={{ padding: 10 }}>
                  <div className="panel-title" style={{ marginBottom: 6 }}>
                    <span style={{ color: `var(--${block.cls}-color)` }}>{block.name} [4, 3]</span>
                    <span className="mono" style={{ fontSize: 10.5 }}>“{TOKENS[cell.i]}”</span>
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
                          padding: '4px 6px',
                        }}
                      >
                        <span className="row-label" style={{ minWidth: 38, fontSize: 11.5 }}>{TOKENS[i]}</span>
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

            <div className="explain-grid">
              <div className="explain-card tone-q">
                <h4 className="explain-card-title">为什么不能直接拿 X 自己跟自己比，非要投影出 Q/K/V？</h4>
                <div className="explain-card-body">
                  <p>
                    同一个词在不同场合扮演不同侧面：“苹果”主动去查别人时要盯住量词（“一台”还是“一个”）；被代词“它”检索时要暴露名词标签；被吸收时要交出“水果/手机”的语义内容。三套权重矩阵 <code>W_Q / W_K / W_V</code> 让模型学会各司其职。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">Q/K/V 存在模型文件里吗？</h4>
                <div className="explain-card-body">
                  <p>
                    <strong>不在！</strong> 换一句提问，算出来的 Q、K、V 全都会变（只是推理过程中 K、V 会临时写进第 5 章的 KV Cache）。真正永久写进硬盘并被训练修改的，是 <code>W_Q / W_K / W_V / W_O</code> 这些投影权重矩阵。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title={`Q/K/V 线性投影公式全解（当前行：“${TOKENS[cell.i]}”）`} badge="公式全解" defaultOpen>
              <FormulaCard
                tex={QKV_TEX}
                tone="q"
                caption="同一份输入矩阵 X 分别乘以三套独立权重矩阵，一次产出全部词的 Q / K / V。"
                symbols={QKV_SYMBOLS}
                ops={QKV_OPS}
              />
              <div className="formula-live-grid mono">
                {[0, 1, 2].map((col) => (
                  <div key={col} className="formula-live-row">
                    <span>Q[“{TOKENS[cell.i]}”][{col}]（{DIM_LABELS[col]}维）</span>
                    <strong>
                      {X_MAT[cell.i].map((xv, k) => `(${xv.toFixed(1)}×${WQ_MAT[k][col].toFixed(1)})`).join(' + ')} = {math.Q[cell.i][col].toFixed(2)}
                    </strong>
                  </div>
                ))}
              </div>
            </MathDeepDive>
          </div>
        )}

        {/* STEP 1: Q × Kᵀ 3-Matrix Explorer + 2D Dot Product Geometry Lab */}
        {step === 1 && (
          <div className="anim-pop">
            <div className="panel-card" style={{ marginBottom: 12 }}>
              <div className="panel-title">
                <span>Part A · 为什么必须转置 Kᵀ？：Q [4, 3] × Kᵀ [3, 4] ＝ [4, 4]</span>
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
                                  background: cell.j === j ? 'var(--k-bg)' : '#121214',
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
                                  border: selected ? '2px solid var(--accent)' : '1px solid var(--border)',
                                  background: `rgba(180, 151, 248, ${(0.08 + alpha * 0.44).toFixed(2)})`,
                                  color: 'var(--ink)',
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
                  <span>Part B · 为什么点积能衡量相似度？</span>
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

                <svg viewBox="0 0 320 185" style={{ width: '100%', height: 178, display: 'block', background: '#121214', borderRadius: 10, border: '1px solid var(--border)' }}>
                  <defs>
                    <marker id={vecQId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7ab3f8" />
                    </marker>
                    <marker id={vecKId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#52d1a0" />
                    </marker>
                  </defs>
                  {/* Axes */}
                  <line x1="36" y1="130" x2="284" y2="130" stroke="#2d2d33" strokeWidth="1.2" />
                  <line x1="160" y1="22" x2="160" y2="168" stroke="#2d2d33" strokeWidth="1.2" />
                  <circle cx="160" cy="130" r="76" fill="none" stroke="#2d2d33" strokeDasharray="4 4" />

                  {/* Fixed Vector Q = (1, 0) */}
                  <line x1="160" y1="130" x2="232" y2="130" stroke="#7ab3f8" strokeWidth="2.8" markerEnd={`url(#${vecQId})`} />
                  <text x="220" y="150" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#7ab3f8">
                    Q (1.0, 0.0)
                  </text>

                  {/* Rotating Vector K = (cos θ, sin θ) */}
                  <line
                    x1="160"
                    y1="130"
                    x2={160 + kx2d * 72}
                    y2={130 - ky2d * 72}
                    stroke="#52d1a0"
                    strokeWidth="2.8"
                    markerEnd={`url(#${vecKId})`}
                  />
                  <text
                    x={Math.max(66, Math.min(254, 160 + kx2d * 84))}
                    y={Math.max(20, 128 - ky2d * 84 - 8)}
                    textAnchor="middle"
                    fontSize="11.5"
                    fontWeight="700"
                    fill="#52d1a0"
                  >
                    K ({kx2d.toFixed(2)}, {ky2d.toFixed(2)})
                  </text>
                  <circle cx="160" cy="130" r="3.5" fill="#f2efe9" />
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
                <FormulaCard
                  tex={DOT_TEX}
                  tone="w"
                  caption="等价几何意义：两个向量夹角越小（余弦越近 +1），点积分数越高。"
                  liveText={`Q·K = (1.00×${kx2d.toFixed(2)}) + (0.00×${ky2d.toFixed(2)}) = ${dot2d.toFixed(2)}`}
                />
                <p style={{ fontSize: 13, color: 'var(--ink-muted)', marginBottom: 0 }}>
                  {angleDeg <= 35 &&
                    '两个箭头几乎同向（余弦接近 +1）：需求 Q 和索引 K 高度契合，点积给出很大正分。'}
                  {angleDeg > 35 &&
                    angleDeg < 120 &&
                    '两个箭头趋近垂直（余弦接近 0）：特征方向互不相关，几乎不分注意力。'}
                  {angleDeg >= 120 &&
                    '两个箭头方向相反（余弦为负）：经 Softmax 指数后会被压成接近 0% 的权重。'}
                </p>
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-k">
                <h4 className="explain-card-title">为什么要转置 K？直接乘不行吗？</h4>
                <div className="explain-card-body">
                  <p>
                    原本 4 个词叠成 <code>Q[4,3]</code> 和 <code>K[4,3]</code>，中间分别是 3 和 4 对不上号。把 K 转置成 <code>Kᵀ[3,4]</code> 后，每个词从“行”翻面成“列”，刚好满足 <code>[4,3] × [3,4] = [4,4]</code>，一次性算完 4×4 = 16 对点积。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-w">
                <h4 className="explain-card-title">4×4 分数矩阵里的“行”和“列”各代表谁？</h4>
                <div className="explain-card-body">
                  <p>
                    <strong>行 = 正在提问的词 Q</strong>，<strong>列 = 被检查的历史词 K</strong>。比如第 3 行（“学习”）第 2 列（“深度”）的数值很大，就说明“学习”非常想吸收“深度”的语义。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title="转置与点积相似度公式逐符号拆解" badge="公式全解" defaultOpen>
              <FormulaCard
                tex={DOT_TEX}
                tone="w"
                caption="转置对齐维度，点积衡量方向共鸣度。"
                symbols={DOT_SYMBOLS}
                ops={DOT_OPS}
              />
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
                        <div style={{ flex: 1, height: 10, borderRadius: 4, background: '#0f0f11' }}>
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
                        <div style={{ flex: 1, height: 10, borderRadius: 4, background: '#0f0f11' }}>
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

            <div className="explain-grid">
              <div className="explain-card tone-w">
                <h4 className="explain-card-title">为什么维度 d 越大，点积分数会突然“爆炸”？</h4>
                <div className="explain-card-body">
                  <p>
                    点积是把 d 个数相乘再全部加起来：如果 d=3，累加 3 项还算温和；但如果 d=128，128 个随机项加在一起，分数上下波动的标准差就会膨胀成 <strong>√128 ≈ 11.3 倍</strong>，动不动打出 15、20 的极端高分。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-hot">
                <h4 className="explain-card-title">Softmax 最怕大数字：梯度会被锁死成 0</h4>
                <div className="explain-card-body">
                  <p>
                    下一步 Softmax 要算 <code>eˣ</code>。当两个词分数只差 10 时，<code>e¹⁰ ≈ 22,000</code> 倍！最高分词会瞬间吞掉 99.9% 的注意力，其他词全变 0%，模型在训练期再也收不到梯度去调整关注点。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title="为什么除以 √d 而不是除以 d？逐符号拆解" badge="公式全解" defaultOpen>
              <FormulaCard
                tex={SCALE_TEX}
                tone="w"
                caption="除以 √d 恰好把标准差拉回 1；若误除以 d 反而把分差压得太扁。"
                symbols={SCALE_SYMBOLS}
                ops={SCALE_OPS}
              />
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
                                border: selected ? '2px solid var(--accent)' : '1px solid var(--border)',
                                background: future ? '#17171a' : `rgba(180, 151, 248, ${(0.08 + alpha * 0.44).toFixed(2)})`,
                                color: future ? '#6c6a66' : 'var(--ink)',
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
              <>
                <div className="explain-grid">
                  <div className="explain-card tone-hot">
                    <h4 className="explain-card-title">为什么掩码要设成 -∞，而不是直接设成 0？</h4>
                    <div className="explain-card-body">
                      <p>
                        因为下一步要过指数函数 <code>eˣ</code>！如果把未来词设成 <code>0</code>，算出来 <code>e⁰ = 1</code>，未来词照样会抢走一大块注意力；只有设成 <strong>-∞</strong>，<code>e⁻∞ = 0</code> 才能彻底清零。
                      </p>
                    </div>
                  </div>
                  <div className="explain-card tone-kv">
                    <h4 className="explain-card-title">训练防抄答案，推理保 KV Cache 不变</h4>
                    <div className="explain-card-body">
                      <p>
                        训练期盖遮罩是为了防止第 0 行偷看第 1 行的答案；推理期（Prefill）即使整句都发给模型了，也必须保持同样规则——这样前面词的结果永远不依赖后面新生成的词，才能安心存进 KV Cache 复用。
                      </p>
                    </div>
                  </div>
                </div>
                <MathDeepDive title="因果掩码公式逐符号拆解" badge="公式全解" defaultOpen>
                  <FormulaCard
                    tex={MASK_TEX}
                    tone="hot"
                    caption="对角线与左下角加 0 原样保留，右上角未来词加 -∞ 彻底屏蔽。"
                    symbols={MASK_SYMBOLS}
                    ops={MASK_OPS}
                  />
                </MathDeepDive>
              </>
            ) : (
              <>
                <div className="explain-grid">
                  <div className="explain-card tone-w">
                    <h4 className="explain-card-title">Softmax 在每一行里干了什么？</h4>
                    <div className="explain-card-body">
                      <p>
                        每个词各自对自己那一行做 Softmax：先通过 <code>eˣ</code> 把负分变正、把高分拉强，再除以整行总和，变成<strong>横向相加刚好等于 100%</strong> 的“注意力分配配方”。
                      </p>
                    </div>
                  </div>
                  <div className="explain-card tone-q">
                    <h4 className="explain-card-title">每一行都是独立的，第 0 行永远 100% 看自己</h4>
                    <div className="explain-card-body">
                      <p>
                        第 0 行（句首“我”）左边没有任何历史词，右边全被遮成 0%，所以它只能把 <strong>100%</strong> 的注意力都留给自己；越往后的词能看到的线索越多，100% 就会按关联度分散给前面的多个词。
                      </p>
                    </div>
                  </div>
                </div>
                <MathDeepDive title={`Softmax 逐符号拆解与第 ${cell.i} 行（“${TOKENS[cell.i]}”）手算明细`} badge="公式全解" defaultOpen>
                  <FormulaCard
                    tex={SOFTMAX_ATTN_TEX}
                    tone="w"
                    caption="指数化后按行总和归一，得到相加恒为 100% 的权重表。"
                    symbols={SOFTMAX_ATTN_SYMBOLS}
                    ops={SOFTMAX_ATTN_OPS}
                    liveText={`分母总和 Σ exp = ${rowDirectExpSum.toFixed(3)}`}
                  />
                  <div className="data-table-wrap is-compact-nohint">
                    <table className="data-table is-compact mono" aria-label="选中行 Softmax 手算明细">
                      <thead>
                        <tr>
                          <th>被看词</th>
                          <th>掩码分 s</th>
                          <th>exp(s)</th>
                          <th>占比</th>
                        </tr>
                      </thead>
                      <tbody>
                        {TOKENS.map((tok, j) => {
                          const s = rowScaledMasked[j];
                          if (!Number.isFinite(s)) {
                            return (
                              <tr key={tok}>
                                <td><strong>“{tok}”</strong></td>
                                <td>-∞</td>
                                <td>0.000</td>
                                <td>0.0%</td>
                              </tr>
                            );
                          }
                          const eVal = rowDirectExps[j];
                          return (
                            <tr key={tok} className={cell.j === j ? 'is-active' : undefined}>
                              <td><strong>“{tok}”</strong></td>
                              <td>{s.toFixed(2)}</td>
                              <td>{eVal.toFixed(3)}</td>
                              <td><strong>{((eVal / rowDirectExpSum) * 100).toFixed(1)}%</strong></td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </MathDeepDive>
              </>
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
                        background: '#1b1629',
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

            <div className="explain-grid">
              <div className="explain-card tone-v">
                <h4 className="explain-card-title">“× V” 到底在现实里完成了什么？</h4>
                <div className="explain-card-body">
                  <p>
                    前面 4 步都在算“谁该听谁多少”，这一步才真正<strong>把语境信息搬运过来融合</strong>！比如“学习”按照左侧百分比把“深度”的 V 向量按高比重揉进自己体内，输出行 <code>Out[学习]</code> 就升级成了“深度学习里的学习”。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">为什么多头注意力（MHA / GQA）还要拆成多个头？</h4>
                <div className="explain-card-body">
                  <p>
                    如果只算 1 份注意力，一个词很难同时既盯语法搭配又盯人称指代。真实模型会把特征拆成 32 个头并行算，再拼接起来乘 <code>W_O</code>。现代模型（Llama 3 / Qwen）普遍采用 <strong>GQA 分组共享 KV</strong>，省下 75%～87.5% 的显存缓存！
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title={`完整注意力方程与 Out[“${TOKENS[cell.i]}”] 逐维手算`} badge="公式全解" defaultOpen>
              <FormulaCard
                tex={ATTN_OUT_TEX}
                tone="kv"
                caption="把 QKᵀ/√d、因果掩码、Softmax 与 ×V 合起来，就是 Transformer 最著名的核心方程。"
                symbols={ATTN_OUT_SYMBOLS}
                ops={ATTN_OUT_OPS}
              />
              <div className="formula-live-grid mono">
                {[0, 1, 2].map((d) => (
                  <div key={d} className="formula-live-row">
                    <span>第 {d} 维（{DIM_LABELS[d]}）</span>
                    <strong>
                      {TOKENS.slice(0, cell.i + 1)
                        .map((_, j) => `(${math.weights[cell.i][j].toFixed(3)}×${math.V[j][d].toFixed(2)})`)
                        .join(' + ')} = {math.outputs[cell.i][d].toFixed(2)}
                    </strong>
                  </div>
                ))}
              </div>
            </MathDeepDive>
          </div>
        )}
      </StepControls>

      {step === 5 && (
        <>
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

        <div className="data-table-wrap" style={{ marginBottom: 12 }}>
          <table className="data-table cols-3" aria-label="MHA vs GQA 对照表">
            <thead>
              <tr>
                <th style={{ width: '24%' }}>对比项</th>
                <th style={{ width: '38%' }}>MHA（传统多头）</th>
                <th style={{ width: '38%' }}>GQA（现代分组共享）</th>
              </tr>
            </thead>
            <tbody>
              {MHA_GQA_ROWS.map((r) => (
                <tr key={r.dim}>
                  <td><strong>{r.dim}</strong></td>
                  <td>{r.mha}</td>
                  <td>{r.gqa}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="global-pipeline-scroll">
          <svg viewBox="0 0 720 144" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
            <defs>
              <marker id={mhaArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
              </marker>
            </defs>

            {/* Left: Input d */}
            <rect x="12" y="42" width="110" height="60" rx="10" fill="#17171a" stroke="#2d2d33" />
            <text x="67" y="67" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#f2efe9">输入向量</text>
            <text x="67" y="85" textAnchor="middle" fontSize="10.5" fill="#a19f9a">拆分 4 个专家头</text>

            {/* 4 Query Heads */}
            {[
              { y: 12, label: '头 1 · 语法搭配' },
              { y: 44, label: '头 2 · 人称指代' },
              { y: 76, label: '头 3 · 修饰关系' },
              { y: 108, label: '头 4 · 情感语气' },
            ].map((h, idx) => (
              <g key={h.label}>
                <path d={`M 122 72 C 150 72, 150 ${h.y + 13}, 178 ${h.y + 13}`} fill="none" stroke="#7ab3f8" strokeWidth="1.3" markerEnd={`url(#${mhaArrId})`} />
                <rect x="182" y={h.y} width="128" height="26" rx="7" fill="#131c2b" stroke="#355582" />
                <text x="246" y={h.y + 17} textAnchor="middle" fontSize="11" fontWeight="700" fill="#7ab3f8">
                  Q{idx + 1}: {h.label.split(' · ')[1]}
                </text>

                {attnArch === 'mha' ? (
                  <>
                    <line x1="310" y1={h.y + 13} x2="352" y2={h.y + 13} stroke="#7a7873" strokeWidth="1.3" markerEnd={`url(#${mhaArrId})`} />
                    <rect x="356" y={h.y} width="146" height="26" rx="7" fill="#0f2222" stroke="#24635f" />
                    <text x="429" y={h.y + 17} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#4fd1c5">
                      专属 K{idx + 1} / V{idx + 1}（4 份缓存）
                    </text>
                    <path d={`M 502 ${h.y + 13} C 538 ${h.y + 13}, 538 72, 574 72`} fill="none" stroke="#b497f8" strokeWidth="1.3" markerEnd={`url(#${mhaArrId})`} />
                  </>
                ) : (
                  <path d={`M 310 ${h.y + 13} C 334 ${h.y + 13}, 334 72, 360 72`} fill="none" stroke="#4fd1c5" strokeWidth="1.5" markerEnd={`url(#${mhaArrId})`} />
                )}
              </g>
            ))}

            {attnArch === 'gqa' && (
              <g>
                <rect x="364" y="38" width="144" height="68" rx="10" fill="#163333" stroke="#4fd1c5" strokeWidth="2" />
                <text x="436" y="65" textAnchor="middle" fontSize="12" fontWeight="800" fill="#4fd1c5">
                  共享同一组 K / V
                </text>
                <text x="436" y="84" textAnchor="middle" fontSize="10.5" fill="#7dbdb6">
                  KV Cache 显存降为 1/4！
                </text>
                <line x1="508" y1="72" x2="574" y2="72" stroke="#b497f8" strokeWidth="1.6" markerEnd={`url(#${mhaArrId})`} />
              </g>
            )}

            {/* Right: Concat Output */}
            <rect x="578" y="40" width="130" height="64" rx="10" fill="#1b1629" stroke="#533e85" strokeWidth="1.5" />
            <text x="643" y="66" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#b497f8">
              拼接合并 Concat
            </text>
            <text x="643" y="86" textAnchor="middle" fontSize="10.5" fill="#a796cf">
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
          background: '#131c2b',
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

        <div className="callout-strip" style={{ marginTop: 12, background: '#0f0f11' }}>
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
        </>
      )}
    </div>
  );
}
