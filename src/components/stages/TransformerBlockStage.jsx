import { useEffect, useId, useMemo, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';
import MathTex, { FormulaCard } from '../MathTex.jsx';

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
    takeaway: '不管输入放大多少倍，先按均方根拉回同一量级，防止数值在深层越算越炸。',
    title: '1. 归一化（RMSNorm）：先把向量数值拉回稳定尺度',
    desc: '进入 Attention / FFN 前先做一次“自动稳压”，保住各维度的语义比例。',
    guide: '点 1× / 5× / 10× 预设或拖放大倍数 → 对比上下两组条形：上方飙红，下方输出永远稳在 [+1.15, -0.58, +1.15]。',
  },
  {
    short: 'Attention + 残差',
    takeaway: '残差（+x）像信号直通高速公路，让每层只打微调补丁 Δ，不覆盖原始词义。',
    title: '2. Self-Attention（横向交流）+ 残差高速公路（+）',
    desc: 'Attention 算出上下文补充增量 Δ，再直接加回原始输入 x。',
    guide: '切换开启/关闭残差 → 先看 3 维向量是否保住原值 x，再看下方 30 层衰减柱的差距。',
  },
  {
    short: 'FFN + 残差',
    takeaway: 'Attention 让词互相开会，FFN 让每个词升维到 4 倍宽的知识库闭门检索，再压回原维度。',
    title: '3. 前馈网络 FFN（纵向思考）+ 残差（+）',
    desc: '升维点亮与当前语境相关的知识神经元、熄灭无关神经元，再压缩并加回残差。',
    guide: '切换两个语境按钮 → 盯住中间 6 个知识神经元哪些亮黄、哪些熄灰，观察右侧输出增量如何随语境变化。',
  },
  {
    short: '堆叠 32 层',
    takeaway: '重复堆叠 32～80 层，让句意从“浅层词组”逐层提炼为“深层下一词目标方向”。',
    title: '4. 把上述“Attention + FFN”模块重复堆叠 32 层',
    desc: '浅层抓词组与语法，中层消歧与绑指代，深层把整句意图汇入最后一行向量。',
    guide: '点击 3 个层数阶段胶囊或下方对照表任意行 → 看同一句里高亮的词如何一步步汇向末尾「好用」。',
  },
  {
    short: 'LM Head 选词',
    takeaway: 'LM Head 把最后一行向量与整本词表做点积打分，再经温度与 Top-p 挑出下一个词。',
    title: '5. 末尾投影到整本词表（Logits）并决定选哪个字',
    desc: '前 32 层已把最后一行塑形成“目标画像”，LM Head 逐词点积打分并抽样。',
    guide: '切到 Temperature 拖动温度 T 并开关 Top-p = 0.90 → 观察 5 个候选词概率条如何变尖、变平或被裁掉。',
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

// Step 3 Depth evolution tokens & 3 honest discrete stages
const DEPTH_TOKENS = ['小明', '买', '了', '一台', '苹果', '，', '它', '很', '好用'];

const DEPTH_STAGES = [
  {
    id: 'shallow',
    label: '浅层（1–8 层）',
    badge: '1–8 层 · 浅层',
    task: '识别词组与基础语法',
    detail: '认出「买 + 了」是动词搭配、「一台 + 苹果」是量词加名词；但还分不清苹果是水果还是电子产品。',
    tone: 'q',
  },
  {
    id: 'middle',
    label: '中层（9–20 层）',
    badge: '9–20 层 · 中层',
    task: '消除歧义与跨词指代',
    detail: '「苹果」结合「买 / 一台」消歧为电子产品；代词「它」顺着注意力连回「苹果」，完成指代绑定。',
    tone: 'w',
  },
  {
    id: 'deep',
    label: '深层（21–32 层）',
    badge: '21–32 层 · 深层',
    task: '汇总整句并指向下一词',
    detail: '全部语境汇入最后一行「好用」，将其塑形成下一个词的语义方向，准备送进 LM Head 预测。',
    tone: 'ok',
  },
];

const RMS_TEX = String.raw`\begin{aligned}
\mathrm{RMS}(x) &= \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2} \\
\hat{x}_i &= \frac{x_i}{\mathrm{RMS}(x)} \cdot \gamma_i
\end{aligned}`;

const RESIDUAL_TEX = String.raw`\begin{aligned}
h &= x + \mathrm{Attention}(\mathrm{RMSNorm}(x)) \\
\frac{\partial h}{\partial x} &= 1 + \frac{\partial\,\mathrm{Attention}}{\partial x}
\end{aligned}`;

const FFN_TEX = String.raw`\begin{aligned}
\mathrm{FFN}(x) &= \mathrm{ReLU}(x W_{\text{up}}) W_{\text{down}} \\
y &= x + \mathrm{FFN}(x)
\end{aligned}`;

const SOFTMAX_TEMP_TEX = String.raw`P(y_i) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}`;

const LM_HEAD_TEX = String.raw`\begin{aligned}
\mathrm{Logits} &= h_{\text{last}} W_{\text{vocab}} \\
&\in \mathbb{R}^{1 \times V}
\end{aligned}`;

const STACK_TEX = String.raw`\begin{aligned}
H^{(l)} &= \mathrm{Block}_l(H^{(l-1)}) \\
h_{\text{last}} &= H^{(L)}_{N,:}
\end{aligned}`;

const RMS_SYMBOLS = [
  { sym: String.raw`x`, name: '输入向量', desc: '当前这 1 个词的特征向量（本例 3 维，Llama-3-8B 里是 4096 维）。' },
  { sym: String.raw`x_i`, name: '第 i 维的数值', desc: '下标 i 从 1 数到 d，逐个代表向量里的某一个数字（本例对应维度 0、1、2）。' },
  { sym: String.raw`d`, name: '向量总维度数', desc: '这条向量一共装了多少个数字（本例 d = 3；真实模型常见 4096 或 5120）。' },
  { sym: String.raw`\mathrm{RMS}(x)`, name: '均方根', desc: 'Root Mean Square，用一个正数衡量整条向量当前的“平均幅度 / 音量”。' },
  { sym: String.raw`\gamma_i`, name: '可学缩放系数 γ', desc: '训练时学出来的旋钮：归一化后允许模型再微调“第 i 维应该放大还是压低”。' },
  { sym: String.raw`\hat{x}_i`, name: '归一化输出', desc: '头上戴尖帽 ^ 表示处理后的新向量，量级已经稳在安全区间。' },
];

const RMS_OPS = [
  { expr: String.raw`x_i^2`, desc: '先平方：把负数也变成正数，防止正负互相抵消（例如 [+10, -10] 直接平均会误判成 0）。' },
  { expr: String.raw`\sum_{i=1}^{d}`, desc: '再求和：把这一整条向量里全部 d 个维度的平方加在一起，汇总总能量。' },
  { expr: String.raw`\frac{1}{d}`, desc: '除以维度数 d（求平均）：把总能量摊平到每一维，否则维度越多，总和会越大、尺度就乱了。' },
  { expr: String.raw`\sqrt{\,\cdot\,}`, desc: '开根号：前面平方把量级放大了（10 变 100），开根号把单位拉回和原始数值一致；代码里还会加极小 ε（如 10⁻⁶）防除零。' },
  { expr: String.raw`\frac{x_i}{\mathrm{RMS}(x)}`, desc: '逐维除以 RMS：如果输入整体放大 k 倍，分子和分母同时放大 k 倍刚好约掉，所以输出比例永远稳住。' },
];

const RESIDUAL_SYMBOLS = [
  { sym: String.raw`x`, name: '原向量（主干输入）', desc: '进入这一层之前的原始词向量，装满前面已经累计的语义。' },
  { sym: String.raw`\mathrm{RMSNorm}(x)`, name: '稳压后的输入', desc: '先做一次归一化再送进 Attention，避免数值太大或太小。' },
  { sym: String.raw`\mathrm{Attention}(\cdot)`, name: '子层算出的补丁 Δ', desc: 'Attention 横向看过其他词之后，算出来要补充的新信息增量。' },
  { sym: String.raw`h`, name: '本层输出向量', desc: '原向量加上补丁之后的新状态，继续往下一层传递。' },
  { sym: String.raw`\frac{\partial h}{\partial x}`, name: '反向梯度导数', desc: '训练时用来衡量“改动一点输入 x，会影响输出 h 多少”，决定纠错信号能否传回浅层。' },
];

const RESIDUAL_OPS = [
  { expr: String.raw`x + \Delta`, desc: '逐维直接相加：不需要子层从零重写整个词向量，只需在原值上打一个小补丁，原始语义不会丢。' },
  { expr: String.raw`1 + \frac{\partial\,\mathrm{Attn}}{\partial x}`, desc: '求导后多出的常数 1 是“梯度免死金牌”：哪怕右边子层的导数缩到接近 0，反向纠错信号依然能顺着 1 无损传回第 1 层。' },
];

const FFN_SYMBOLS = [
  { sym: String.raw`x`, name: '输入词向量', desc: '已经通过 Attention 吸收了上文线索的单个词向量 [1, d]（本例 d = 3）。' },
  { sym: String.raw`W_{\text{up}}`, name: '升维权重矩阵', desc: '形状 [d, 4d]（本例 [3, 6]），把向量投影到更宽的“知识神经元仓库”。' },
  { sym: String.raw`\mathrm{ReLU}(\cdot)`, name: '激活开关函数', desc: '大于 0 原样放行（点亮），小于等于 0 强制归 0（熄灭），过滤掉与当前语境无关的知识。' },
  { sym: String.raw`W_{\text{down}}`, name: '降维写回矩阵', desc: '形状 [4d, d]（本例 [6, 3]），把点亮的知识神经元重新压缩回原维度。' },
  { sym: String.raw`y`, name: '加残差后的输出', desc: '原始词向量 x 叠加 FFN 检索出的知识增量后的最终输出。' },
];

const FFN_OPS = [
  { expr: String.raw`x W_{\text{up}}`, desc: '先升维展开：把 3 维线索扇形展开给 6 个知识检测器（真实模型通常是 d → 4d），让不同主题拥有独立槽位。' },
  { expr: String.raw`\max(0, u)`, desc: '过开关筛选：把负响应全部关门熄灭为 0，只有高度匹配当前语境的神经元（亮黄）才能输出正值。' },
  { expr: String.raw`\cdot W_{\text{down}}`, desc: '再降维压回：将亮起的知识槽位按权重揉成一份和输入同维度的“知识增量”。' },
  { expr: String.raw`x + \mathrm{FFN}(x)`, desc: '叠加回主干：把这份记忆补丁加到原向量上，而不是直接覆盖掉原句语义。' },
];

const STACK_SYMBOLS = [
  { sym: String.raw`H^{(0)}`, name: '第 0 层输入矩阵', desc: '刚查完词向量并加完位置信息的初始矩阵 [N, d]，N 是本句 Token 总数。' },
  { sym: String.raw`H^{(l)}`, name: '第 l 层输出矩阵', desc: '经过第 l 层（1 ≤ l ≤ L）计算后更新的矩阵，形状始终保持 [N, d] 不变。' },
  { sym: String.raw`\mathrm{Block}_l`, name: '第 l 层 Transformer 块', desc: '完整的一套「RMSNorm → Attn → + → RMSNorm → FFN → +」，每一层都拥有独立学出来的权重。' },
  { sym: String.raw`L`, name: '总堆叠层数', desc: '模型的深度（本例示意 32 层；Llama-3-8B 为 32 层，70B 为 80 层）。' },
  { sym: String.raw`h_{\text{last}}`, name: '最后一行向量', desc: '第 L 层输出矩阵里最末尾那 1 个词（索引 N）对应的行向量 [1, d]。' },
];

const STACK_OPS = [
  { expr: String.raw`\mathrm{Block}_l(H^{(l-1)})`, desc: '逐层接力精炼：上一层的输出原样喂给下一层再加工一次，从浅层词组一步步提炼到中层消歧与深层语义。' },
  { expr: String.raw`H^{(L)}_{N,:}`, desc: '只切最后一行：下标 N,: 表示取第 N 行、全部 d 列。受因果掩码约束，只有最后一行看全了前面所有词。' },
];

const LM_HEAD_SYMBOLS = [
  { sym: String.raw`h_{\text{last}}`, name: '最后一行向量', desc: '前 32 层塑形出来的“理想下一词目标画像”，形状 [1, d]。' },
  { sym: String.raw`W_{\text{vocab}}`, name: '词表打分矩阵', desc: '形状 [d, V]，每一列就是词典里某一个候选词的向量档案。' },
  { sym: String.raw`V`, name: '词表总词数', desc: '模型认识的 Token 总量（常见 32,000～150,000；本例只演示 Top-5）。' },
  { sym: String.raw`\mathrm{Logits}`, name: '原始未归一打分', desc: '一排 V 个可正可负的实数得分，越大说明该词方向越贴近目标画像。' },
];

const LM_HEAD_OPS = [
  { expr: String.raw`h_{\text{last}} W_{\text{vocab}}`, desc: '逐列做点积比对：拿着“目标画像”和词表里的每一个候选词做一次方向相似度打分，一次矩阵乘法同时算完 V 个词。' },
  { expr: String.raw`\mathbb{R}^{1 \times V}`, desc: '输出形状说明：表示结果是一行包含 V 个实数分数（Logits）的向量。' },
];

const SOFTMAX_SYMBOLS = [
  { sym: String.raw`z_i`, name: '第 i 个候选词的 Logit', desc: '上一步 LM Head 给候选词 i 打出的原始实数分（如“天气”= 8.4）。' },
  { sym: String.raw`T`, name: '温度 Temperature', desc: '人为调节的采样旋钮（T > 0）：越小越保守尖锐，越大越发散有创意。' },
  { sym: String.raw`P(y_i)`, name: '最终抽中概率', desc: '转换后的百分比概率（范围 0～1），所有候选词相加刚好等于 100%。' },
];

const SOFTMAX_OPS = [
  { expr: String.raw`z_i / T`, desc: '除以温度调节分差：T < 1（如 0.5）会把分差拉大让第 1 名一枝独秀；T > 1（如 1.5）会把分差压小让次高分词也有机会。' },
  { expr: String.raw`e^{z_i / T}`, desc: '取自然指数：把任意正负原始分都变成正数，并放大高分与低分的差距（不能出现负概率）。' },
  { expr: String.raw`\sum_j e^{z_j / T}`, desc: '分母求和归一：把全部候选词的指数值加起来做分母，保证每一项除以总和后加起来正好等于 1（100%）。' },
];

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
  // Step 3: 3 honest discrete depth stages (fake 1..32 slider removed)
  const [depthStage, setDepthStage] = useState('middle');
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

  // Step 1 math: Residual add + 30-layer attenuation (illustrative 0.8^L)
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

  const activeDepth = DEPTH_STAGES.find((s) => s.id === depthStage) || DEPTH_STAGES[1];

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
          { label: `放大 ${normScale}×`, tone: normScale >= 5 ? 'hot' : 'q' },
          { label: `RMS = ${rmsVal.toFixed(2)}`, tone: 'kv' },
        ]
      : step === 1
        ? [
            { label: 'Hidden [seq, d]', tone: 'q' },
            { label: useResidual ? '残差 +x 开启' : '残差关闭', tone: useResidual ? 'kv' : 'hot' },
          ]
        : step === 2
          ? [
              { label: 'FFN: 3 → 6 → 3', tone: 'v' },
              {
                label: `点亮 ${ffnData.hAct.filter((v) => v > 0).length}/6`,
                tone: 'kv',
              },
            ]
          : step === 3
            ? [
                { label: activeDepth.badge, tone: activeDepth.tone === 'ok' ? 'kv' : activeDepth.tone },
              ]
            : [
                { label: 'Logits [1, V]', tone: 'hot' },
                {
                  label:
                    mode === 'greedy'
                      ? 'Greedy argmax'
                      : `T=${temp.toFixed(1)}${useTopP ? ' · Top-p=0.9' : ''}`,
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

  const effT = mode === 'greedy' ? 1.0 : temp;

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
        pipelineNote={STEPS[step].title}
        onJumpChapter={onJumpChapter}
        globalExpanded={globalExpanded}
      >
        {/* Preserved signature 2-column skeleton: Left fixed Transformer Block SVG + Right micro-lab */}
        <div className="grid-2" style={{ alignItems: 'start' }}>
          <div className="panel-card">
            <div className="panel-title">
              <span>Transformer Block 内部架构（点击切换）</span>
              <span className="shape-badge q">第 {step + 1}/5 环</span>
            </div>
            <svg
              viewBox="0 0 380 422"
              style={{
                width: '100%',
                height: 'auto',
                display: 'block',
                background: '#121214',
                border: '1px solid var(--border)',
              }}
              role="img"
              aria-label="Transformer Block 内部架构图"
            >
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

              <rect x="115" y="8" width="196" height="26" rx="8" fill="#17171a" stroke="#2d2d33" />
              <text x="213" y="25" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#f2efe9">
                输入向量 X [seq, d]
              </text>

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

              <line x1="213" y1="34" x2="213" y2="75" stroke="#7a7873" strokeWidth="1.5" markerEnd={`url(#${blkArrId})`} />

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

              <circle cx="213" cy="204" r="12" fill="#131c2b" stroke="#7ab3f8" strokeWidth="1.8" />
              <text x="213" y="209" textAnchor="middle" fontSize="14" fontWeight="800" fill="#7ab3f8">+</text>
              <line x1="213" y1="216" x2="213" y2="230" stroke="#7a7873" strokeWidth="1.5" markerEnd={`url(#${blkArrId})`} />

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

              <circle cx="213" cy="312" r="12" fill="#211b10" stroke="#eab354" strokeWidth="1.8" />
              <text x="213" y="317" textAnchor="middle" fontSize="14" fontWeight="800" fill="#eab354">+</text>

              <line x1="213" y1="324" x2="213" y2="358" stroke="#7a7873" strokeWidth="1.6" markerEnd={`url(#${blkArrId})`} />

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

          <div className="panel-card anim-pop" key={`lab-${step}`}>
            {/* LAB 0: RMSNorm Auto-Leveler */}
            {step === 0 && (
              <>
                <div className="panel-title">
                  <span>第 1 环实验室：RMSNorm 自动稳压器</span>
                  <span className={`shape-badge ${normScale >= 5 ? 'hot' : 'kv'}`}>
                    当前放大 {normScale}×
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
                    aria-label="RMSNorm 输入放大倍数"
                  />
                </div>

                <div
                  style={{
                    padding: 11,
                    background: normScale >= 5 ? 'var(--hot-bg)' : 'var(--surface-muted)',
                    border: `1px solid ${normScale >= 5 ? 'var(--hot-border)' : 'var(--border)'}`,
                    marginBottom: 10,
                  }}
                >
                  <div
                    style={{
                      fontSize: 12,
                      fontWeight: 700,
                      color: normScale >= 5 ? 'var(--hot-color)' : 'var(--ink-muted)',
                      marginBottom: 7,
                    }}
                  >
                    归一化前（原始向量 x）{normScale >= 5 ? '· 数值飙升' : ''}
                  </div>
                  {rawVec.map((val, d) => (
                    <div key={d} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 5 }}>
                      <span className="mono" style={{ width: 44, fontSize: 11.5 }}>维度 {d}</span>
                      <div style={{ flex: 1, height: 14, borderRadius: 3, background: '#0f0f11', overflow: 'hidden' }}>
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

                <div
                  style={{
                    padding: 11,
                    background: 'var(--kv-bg)',
                    border: '1px solid var(--kv-border)',
                  }}
                >
                  <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--kv-color)', marginBottom: 7 }}>
                    归一化后（x ÷ RMS={rmsVal.toFixed(2)}）· 稳态输出
                  </div>
                  {normVec.map((val, d) => (
                    <div key={d} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 5 }}>
                      <span className="mono" style={{ width: 44, fontSize: 11.5 }}>维度 {d}</span>
                      <div style={{ flex: 1, height: 14, borderRadius: 3, background: '#0f0f11', overflow: 'hidden' }}>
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
                  不管输入放大 1× 还是 10×，输出始终稳在 <strong>[+1.15, -0.58, +1.15]</strong>：压住失控音量，同时完整保留各维度的正负与相对比例。
                </div>
              </>
            )}

            {/* LAB 1: Residual Connection + 30-layer Signal Decay */}
            {step === 1 && (
              <>
                <div className="panel-title">
                  <span>第 2 环实验室：残差连接（+x）</span>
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
                    开启残差（x + Δ）
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${!useResidual ? 'active' : ''}`}
                    onClick={() => setUseResidual(false)}
                  >
                    关闭残差（仅留 Δ）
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

                <div style={{ padding: 11, background: 'var(--surface-muted)', border: '1px solid var(--border)' }}>
                  <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--ink-muted)', marginBottom: 8 }}>
                    示意衰减曲线（假设每层仅保留 80% 信号，即 0.8ᴸ）
                  </div>
                  {retentionPoints.map((pt) => {
                    const pct = useResidual ? pt.keepOn : pt.keepOff;
                    return (
                      <div key={pt.layer} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                        <span className="mono" style={{ width: 52, fontSize: 11.5 }}>第 {pt.layer} 层</span>
                        <div style={{ flex: 1, height: 14, borderRadius: 3, background: '#0f0f11', overflow: 'hidden' }}>
                          <div
                            style={{
                              width: `${Math.max(2, pct)}%`,
                              height: '100%',
                              background: useResidual ? 'var(--ok-color)' : 'var(--hot-color)',
                              transition: 'width 0.3s ease',
                            }}
                          />
                        </div>
                        <span
                          className="mono"
                          style={{
                            width: 48,
                            textAlign: 'right',
                            fontSize: 11.5,
                            fontWeight: 700,
                            color: useResidual ? 'var(--ok-color)' : 'var(--hot-color)',
                          }}
                        >
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                    );
                  })}
                </div>

                <div className="callout-strip">
                  {useResidual
                    ? '开启残差后，每层只需在原始主干上打一个微调补丁 Δ，原始词义与反向梯度都能沿直通线无损传递。'
                    : '关闭残差且每层只留 80% 时，30 层后原始信号衰减到 0.8³⁰ ≈ 0.1%，深层几乎忘掉开头，训练梯度也传不回去。'}
                </div>
              </>
            )}

            {/* LAB 2: FFN 3 -> 6 -> 3 Neural Knowledge Retrieval SVG */}
            {step === 2 && (
              <>
                <div className="panel-title">
                  <span>第 3 环实验室：FFN 升维检索知识神经元</span>
                  <span className="shape-badge v">d=3 → 6 → 3</span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 8 }}>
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

                <div className="svg-legend-row" aria-label="FFN 神经元图例与特征说明">
                  <span className="svg-legend-item">
                    <span className="legend-swatch" style={{ background: '#2e2413', borderColor: '#eab354' }} />
                    <span>亮黄框 = ReLU &gt; 0 点亮</span>
                  </span>
                  <span className="svg-legend-item">
                    <span className="legend-swatch" style={{ background: '#17171a', borderColor: '#2d2d33' }} />
                    <span>灰框 = ReLU = 0 熄灭</span>
                  </span>
                  <span style={{ color: 'var(--ink-subtle)' }}>
                    x₁/x₂/x₃ 为 3 个抽象语义特征维（偏地名 / 偏科技 / 偏句法倾向）
                  </span>
                </div>

                <div className="global-pipeline-scroll">
                  <svg
                    viewBox="0 0 430 236"
                    style={{
                      width: '100%',
                      minWidth: 320,
                      height: 'auto',
                      display: 'block',
                      background: '#121214',
                      border: '1px solid var(--border)',
                    }}
                    role="img"
                    aria-label="FFN 3到6到3 知识神经元激活示意"
                  >
                    <defs>
                      <marker id={ffnArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                      </marker>
                    </defs>

                    <text x="52" y="18" textAnchor="middle" fontSize="10" fontWeight="700" fill="#7ab3f8">输入 d=3</text>
                    <text x="215" y="18" textAnchor="middle" fontSize="10" fontWeight="700" fill="#eab354">升维隐藏层（演示 2d=6，真实 4d）</text>
                    <text x="378" y="18" textAnchor="middle" fontSize="10" fontWeight="700" fill="#4fd1c5">压缩回 d=3</text>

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

                    {ffnData.x.map((xv, i) => (
                      <g key={`xi-${i}`}>
                        <rect x="20" y={46 + i * 62} width="62" height="32" rx="8" fill="#131c2b" stroke="#355582" strokeWidth="1.4" />
                        <text x="51" y={60 + i * 62} textAnchor="middle" fontSize="9.5" fill="#7ab3f8">特征 x{i + 1}</text>
                        <text x="51" y={73 + i * 62} textAnchor="middle" fontSize="11" fontWeight="700" fill="#f2efe9">{xv.toFixed(1)}</text>
                      </g>
                    ))}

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
                  <strong>当前触发：</strong>{FFN_TOPICS[ffnTopic].hint}。大模型约 <strong>2/3 参数量集中在 FFN</strong>，负责按线索检索记忆再加回主干。
                </div>
              </>
            )}

            {/* LAB 3: 3 Discrete Depth Stages + Comparison Table (fake 1..32 slider removed) */}
            {step === 3 && (
              <>
                <div className="panel-title">
                  <span>第 4 环实验室：3 阶段句意提炼演进</span>
                  <span className={`shape-badge ${activeDepth.tone === 'ok' ? 'kv' : activeDepth.tone}`}>
                    {activeDepth.badge}
                  </span>
                </div>

                <div className="sub-toolbar" style={{ marginBottom: 10 }}>
                  {DEPTH_STAGES.map((st) => (
                    <button
                      key={st.id}
                      type="button"
                      className={`seg-btn ${depthStage === st.id ? 'active' : ''}`}
                      onClick={() => setDepthStage(st.id)}
                    >
                      {st.label}
                    </button>
                  ))}
                </div>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 10 }}>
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
                          padding: '5px 9px',
                          borderRadius: 6,
                          border: `1.5px solid ${border}`,
                          background: bg,
                          color,
                          fontSize: 13,
                          fontWeight: 700,
                          transition: 'all 0.22s ease',
                        }}
                      >
                        {tok}
                      </span>
                    );
                  })}
                </div>

                <div className="data-table-wrap is-compact-nohint">
                  <table className="data-table is-compact" aria-label="3 阶段语义演进对照表">
                    <thead>
                      <tr>
                        <th style={{ width: '24%' }}>层数阶段</th>
                        <th style={{ width: '24%' }}>核心任务</th>
                        <th>例句里的变化</th>
                      </tr>
                    </thead>
                    <tbody>
                      {DEPTH_STAGES.map((st) => (
                        <tr
                          key={st.id}
                          className={`is-clickable ${depthStage === st.id ? 'is-active' : ''}`}
                          onClick={() => setDepthStage(st.id)}
                        >
                          <td><strong>{st.label}</strong></td>
                          <td>{st.task}</td>
                          <td>{st.detail}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="callout-strip">
                  <strong>为什么最后只取最后一行「好用」送给 LM Head？</strong> 因为受因果掩码约束，只有最后一行能看到前面全部 8 个词并把整句汇总成“下一词的目标方向画像”。
                </div>
              </>
            )}

            {/* LAB 4: LM Head Logits + Sampling (slimmed so probability bars hit first screen!) */}
            {step === 4 && (
              <>
                <div className="panel-title" style={{ marginBottom: 6 }}>
                  <span>第 5 环实验室：词表打分（Logits）与选词</span>
                  <span className="shape-badge hot">“今天的___”</span>
                </div>

                <FormulaCard
                  tex={SOFTMAX_TEMP_TEX}
                  tone="hot"
                  caption="先除以温度 T，再转成 100% 概率；T 越高越平。"
                />

                <div className="sub-toolbar" style={{ marginTop: 8, marginBottom: 7 }}>
                  <button
                    type="button"
                    className={`seg-btn ${mode === 'greedy' ? 'active' : ''}`}
                    onClick={() => setMode('greedy')}
                  >
                    Greedy 贪心（总选第 1）
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${mode === 'sample' ? 'active' : ''}`}
                    onClick={() => setMode('sample')}
                  >
                    Temperature 采样
                  </button>
                </div>

                {mode === 'sample' && (
                  <div style={{ marginBottom: 10 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 7, fontSize: 12.5 }}>
                      <span style={{ fontWeight: 600, whiteSpace: 'nowrap' }}>温度 T = {temp.toFixed(1)}</span>
                      <input
                        type="range"
                        min="0.2"
                        max="2.0"
                        step="0.1"
                        value={temp}
                        onChange={(e) => setTemp(Number(e.target.value))}
                        style={{ flex: 1, minWidth: 0 }}
                        aria-label="采样温度 T"
                      />
                      <span style={{ color: 'var(--ink-subtle)', fontSize: 11.5, whiteSpace: 'nowrap' }}>
                        {temp < 0.5 ? '稳妥严谨' : temp > 1.2 ? '更有创意' : '均衡'}
                      </span>
                    </div>

                    <div className="sub-toolbar" style={{ marginBottom: 0 }}>
                      <span style={{ fontSize: 12, color: 'var(--ink-muted)' }}>Top-p 核采样：</span>
                      <button
                        type="button"
                        className={`seg-btn ${!useTopP ? 'active' : ''}`}
                        onClick={() => setUseTopP(false)}
                      >
                        关闭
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

                <div style={{ display: 'flex', flexDirection: 'column', gap: 7, marginTop: 8 }}>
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
                        <span
                          style={{
                            width: 54,
                            fontSize: 13,
                            fontWeight: 700,
                            color: isWinner ? 'var(--hot-color)' : 'var(--ink)',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {c.token}{isWinner ? ' ★' : ''}
                        </span>
                        <span className="mono" style={{ width: 34, fontSize: 11.5, color: 'var(--ink-subtle)' }}>
                          {c.logit.toFixed(1)}
                        </span>
                        <div style={{ flex: 1, minWidth: 68, height: 18, borderRadius: 4, background: 'var(--surface-muted)', overflow: 'hidden' }}>
                          <div
                            style={{
                              width: `${c.filteredByTopP ? 0 : Math.max(3, c.finalProb * 100)}%`,
                              height: '100%',
                              background: isWinner ? 'var(--hot-color)' : idx === 0 ? 'var(--q-color)' : 'var(--w-color)',
                              transition: 'width 0.28s ease',
                            }}
                          />
                        </div>
                        <span className="mono" style={{ width: 48, textAlign: 'right', fontSize: 12 }}>
                          {c.filteredByTopP ? '裁掉' : `${pct}%`}
                        </span>
                      </div>
                    );
                  })}
                </div>

                <div className="data-table-wrap is-compact-nohint" style={{ marginTop: 12 }}>
                  <table className="data-table is-compact" aria-label="Greedy vs Temperature vs Top-p 速查表">
                    <thead>
                      <tr>
                        <th style={{ width: '24%' }}>策略</th>
                        <th>怎么挑词</th>
                        <th style={{ width: '26%' }}>典型场景</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr className={mode === 'greedy' ? 'is-active' : ''}>
                        <td><strong>Greedy 贪心</strong></td>
                        <td>不随机，直接 argmax 锁死第 1 名</td>
                        <td>代码、数学、确定问答</td>
                      </tr>
                      <tr className={mode === 'sample' && !useTopP ? 'is-active' : ''}>
                        <td><strong>Temperature</strong></td>
                        <td>调节 T 缩放分差，越高越发散</td>
                        <td>创意写作、头脑风暴</td>
                      </tr>
                      <tr className={mode === 'sample' && useTopP ? 'is-active' : ''}>
                        <td><strong>Top-p 核采样</strong></td>
                        <td>只留累计概率 ≥ 90% 头部，剪掉荒谬长尾</td>
                        <td>日常对话兼顾自然与稳妥</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </div>

        {/* Rich Plain-Spoken Explanations & Default-Open Symbol/Op Formula Breakdowns */}
        {step === 0 && (
          <>
            <div className="explain-grid">
              <div className="explain-card tone-q">
                <h4 className="explain-card-title">为什么要先做归一化？不做会出什么问题？</h4>
                <div className="explain-card-body">
                  <p>
                    大模型会把 Attention 和 FFN 连续堆叠 <strong>32～80 层</strong>。如果每一层只是不停做矩阵乘法和残差相加，向量里的数字很容易像滚雪球一样越算越大（变成几千甚至溢出成 <code>NaN</code>），也可能越算越小缩到接近 0。
                  </p>
                  <p>
                    <strong>RMSNorm 就像装在每层门口的“自动稳压器”</strong>：无论上层传过来的信号有多吵或多弱，进门前先统一按均方根拉回同一安全量级，保证几十层算下来依然稳定可控。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">为什么只压音量、不破坏词义？γ 又干嘛用？</h4>
                <div className="explain-card-body">
                  <p>
                    词义藏在向量各维度的<strong>相对比例和正负方向</strong>里，而不是绝对数值有多大。把每个数字同时除以同一个正数 <code>RMS</code>，就像把一张照片等比例缩放——长宽比丝毫不变。
                  </p>
                  <p>
                    真实大模型最后还会乘上一个可学习的缩放系数 <strong>γ（gamma）</strong>：它像每条通道的独立音量推子，由训练自动决定“哪几维特征更重要，可以适当放大一点”。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive
              title={`RMSNorm 公式逐符号拆解与实时手算（当前 ${normScale}×）`}
              badge="公式全解"
              defaultOpen
            >
              <FormulaCard
                tex={RMS_TEX}
                tone="q"
                caption="先给整条向量测出“平均幅度” RMS，再把每个维度除以它，最后乘可学系数 γ 微调重要度。"
                symbols={RMS_SYMBOLS}
                ops={RMS_OPS}
              />
              <div className="formula-live-grid mono">
                <div className="formula-live-row">
                  <span>1. 当前输入 x（已放大 {normScale}×）</span>
                  <strong>[{rawVec.map((v) => v.toFixed(2)).join(', ')}]</strong>
                </div>
                <div className="formula-live-row">
                  <span>2. 逐维平方求和再除以 d=3</span>
                  <strong>({rawVec.map((v) => (v * v).toFixed(2)).join(' + ')}) / 3 = {meanSq.toFixed(2)}</strong>
                </div>
                <div className="formula-live-row">
                  <span>3. 开根号得到 RMS</span>
                  <strong>√{meanSq.toFixed(2)} = {rmsVal.toFixed(3)}</strong>
                </div>
                <div className="formula-live-row">
                  <span>4. 逐维除以 RMS（假设 γ=1）</span>
                  <strong>[{normVec.map((v) => v.toFixed(2)).join(', ')}]</strong>
                </div>
              </div>
            </MathDeepDive>
          </>
        )}

        {step === 1 && (
          <>
            <div className="explain-grid">
              <div className="explain-card tone-w">
                <h4 className="explain-card-title">没有残差，深层网络为什么会“传话失真”？</h4>
                <div className="explain-card-body">
                  <p>
                    如果每一层都直接用新算出来的结果覆盖掉旧向量，就像 30 个人排成一排传话：就算每人都能保留 80% 原意，传到第 30 个人手里也只剩 <strong>0.8³⁰ ≈ 0.1%</strong>，开头说过什么早就彻底忘光了。
                  </p>
                  <p>
                    更麻烦的是训练期：反向传播需要把误差信号从最后一层一层层送回第 1 层。没有直通捷径的话，梯度越往回乘越接近 0（梯度消失），浅层权重几乎学不到任何东西。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">“+x” 为什么被称为信号与梯度高速公路？</h4>
                <div className="explain-card-body">
                  <p>
                    加上残差 <strong>h = x + Δ</strong> 后，这一层的任务从“把词向量推翻重写”变成了“在原文旁边写一条微调批注 Δ”。即使某一层学得还不成熟、输出接近 0，原词义 <code>x</code> 也能毫发无损地直通下一层。
                  </p>
                  <p>
                    在反向求导时，加号会把导数拆成 <strong>1 + 子层导数</strong>——哪怕右边趋近 0，常数 1 也能把纠错信号直接送回浅层，这就是几十层大模型能稳稳训练起来的关键。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive
              title="残差连接公式逐符号拆解：前向保真与反向保梯度"
              badge="公式全解"
              defaultOpen
            >
              <FormulaCard
                tex={RESIDUAL_TEX}
                tone="kv"
                caption="前向只打微调补丁 Δ，反向求导多出常数 1 保底把梯度送回浅层。"
                symbols={RESIDUAL_SYMBOLS}
                ops={RESIDUAL_OPS}
              />
            </MathDeepDive>
          </>
        )}

        {step === 2 && (
          <>
            <div className="explain-grid">
              <div className="explain-card tone-v">
                <h4 className="explain-card-title">Attention 已经让词开会交流了，为什么还需要 FFN？</h4>
                <div className="explain-card-body">
                  <p>
                    两者分工完全不同：<strong>Attention 是横向交流</strong>，只负责把当前句子里“已经出现的词”互相连线借线索（比如让“苹果”看到前面的“一台”和“买”）。
                  </p>
                  <p>
                    <strong>FFN 是纵向闭门思考</strong>，对每个词单独运算：它把刚刚收集到的线索拿去和自己训练期记下来的“世界知识档案库”比对，判断出“一台 + 苹果 → 这说的是电子产品，不是水果”。大模型里大约 <strong>2/3 的参数量</strong>都住在 FFN 里。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-q">
                <h4 className="explain-card-title">为什么要先升维（d → 4d）再降维（4d → d）？</h4>
                <div className="explain-card-body">
                  <p>
                    如果只在狭小的 d 维空间里挤，不同概念会混在一起打架。先用 <code>W_up</code> 把向量撑宽成 4 倍（本例 3 → 6 便于手算），相当于给水果、科技、地理、历史等不同记忆各自留出独立槽位。
                  </p>
                  <p>
                    接着过 <strong>ReLU / SwiGLU 开关</strong>，让不相关的槽位直接熄灭为 0，只保留匹配当前语境的记忆点亮；最后用 <code>W_down</code> 压回原维度 d，才能通过残差加回主干向量。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive
              title={`FFN 两次矩阵乘法公式逐符号拆解（${FFN_TOPICS[ffnTopic].label}）`}
              badge="公式全解"
              defaultOpen
            >
              <FormulaCard
                tex={FFN_TEX}
                tone="v"
                caption="真实大模型多采用 SwiGLU 门控版本，但核心流程依然是“升维检索 → 激活过滤 → 降维写回”。"
                symbols={FFN_SYMBOLS}
                ops={FFN_OPS}
              />
              <div className="formula-live-grid mono">
                <div className="formula-live-row">
                  <span>输入 x [1, 3]</span>
                  <strong>[{ffnData.x.map((v) => v.toFixed(1)).join(', ')}]</strong>
                </div>
                <div className="formula-live-row">
                  <span>升维 x · W_up [1, 6]</span>
                  <strong>[{ffnData.hRaw.map((v) => v.toFixed(2)).join(', ')}]</strong>
                </div>
                <div className="formula-live-row">
                  <span>ReLU 激活后（负值归 0）</span>
                  <strong>[{ffnData.hAct.map((v) => v.toFixed(2)).join(', ')}]</strong>
                </div>
                <div className="formula-live-row">
                  <span>降维知识增量 [1, 3]</span>
                  <strong>[{ffnData.out.map((v) => v.toFixed(2)).join(', ')}]</strong>
                </div>
                <div className="formula-live-row">
                  <span>叠加残差 x + 增量</span>
                  <strong>[{ffnData.withRes.map((v) => v.toFixed(2)).join(', ')}]</strong>
                </div>
              </div>
            </MathDeepDive>
          </>
        )}

        {step === 3 && (
          <>
            <div className="explain-grid">
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">为什么要堆叠 32～80 层，而不是只做 1 个超级宽的层？</h4>
                <div className="explain-card-body">
                  <p>
                    1 层 Attention 只能完成一次简单的“词配词”，很难同时处理“买了一台苹果”消歧和“它 → 苹果”跨句指代。堆叠多层就像人读难句时反复琢磨：<strong>浅层认词组 → 中层消歧绑指代 → 深层汇总整句意图</strong>。
                  </p>
                  <p>
                    这种层层复用的组合方式，比把所有逻辑硬塞进 1 个超宽单层要省参数得多，表达复杂推理链的能力也强出一个数量级。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-q">
                <h4 className="explain-card-title">前 32 层不只是“理解上文”，更是在塑形“下一词画像”</h4>
                <div className="explain-card-body">
                  <p>
                    受第 3 章因果掩码的限制，句子里<strong>只有最后一行（「好用」）能看见前面全部 8 个词</strong>。所以推理下一个词时，我们根本不用看前面几行，直接切出最后一行交给 LM Head 就够了。
                  </p>
                  <p>
                    在经过 32 轮 Attention + FFN 推动后，这最后一行早已不再只代表“好用”本身，而是被逐步塑形成<strong>理想中下一个词应该处在的语义方向</strong>——因为训练期每次都拿“猜中下一词”来考它！
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title="多层堆叠与取最后一行向量公式拆解" badge="公式全解" defaultOpen>
              <FormulaCard
                tex={STACK_TEX}
                tone="kv"
                caption="每层输入输出矩阵形状始终保持 [N, d]，最后一层只切第 N 行送给 LM Head。"
                symbols={STACK_SYMBOLS}
                ops={STACK_OPS}
              />
            </MathDeepDive>
          </>
        )}

        {step === 4 && (
          <>
            <div className="explain-grid">
              <div className="explain-card">
                <h4 className="explain-card-title">LM Head 怎么瞬间给整本词表打分？什么是权重共享？</h4>
                <div className="explain-card-body">
                  <p>
                    前 32 层已经把最后一行塑形成一张“目标方向画像” <code>h_last [1, d]</code>。LM Head 做的事情非常简单粗暴：拿着这张画像和词典里 <code>V</code> 个词的向量逐一做<strong>点积</strong>，方向越一致，原始分数（Logit）就越高。
                  </p>
                  <p>
                    不少大模型会让 LM Head 直接复用第 2 章的 Embedding 词表矩阵（叫<strong>权重共享 Weight Tying</strong>），既符合“输入输出语义空间对齐”的直觉，又能省下好几亿参数。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-w">
                <h4 className="explain-card-title">为什么不永远选第 1 名？温度 T 与 Top-p 怎么配合？</h4>
                <div className="explain-card-body">
                  <p>
                    永远选第 1 名（<strong>Greedy 贪心</strong>）写代码、做数学最稳，但聊天和写作会显得干巴巴且容易复读。因此常用 <strong>Temperature（温度 T）</strong> 先放缩分差，再按概率随机抽样。
                  </p>
                  <p>
                    单独调高 T 会把完全不搭边的荒谬词也拉上来一点概率；所以再叠一个 <strong>Top-p = 0.90（核采样）</strong>，只留下累计概率达 90% 的头部候选词、把长尾全部裁掉，兼顾创意和靠谱。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive
              title={`LM Head 投影与 Softmax(z/T) 逐符号拆解（当前 T = ${effT.toFixed(1)}）`}
              badge="公式全解"
              defaultOpen
            >
              <FormulaCard
                title="① 词表打分（LM Head 线性投影）"
                tex={LM_HEAD_TEX}
                tone="hot"
                caption="把最后一行向量与词表每一列做点积，一次算出整本词表的原始得分（Logits）。"
                symbols={LM_HEAD_SYMBOLS}
                ops={LM_HEAD_OPS}
              />
              <FormulaCard
                title="② 温度缩放与 Softmax 归一化"
                tex={SOFTMAX_TEMP_TEX}
                tone="w"
                caption="先把分差按温度 T 缩放，再转成全部相加等于 100% 的抽样概率。"
                symbols={SOFTMAX_SYMBOLS}
                ops={SOFTMAX_OPS}
              />
              <div className="data-table-wrap">
                <table className="data-table cols-5-tight mono" aria-label="候选词实时 Softmax 明细">
                  <thead>
                    <tr>
                      <th>候选词</th>
                      <th>Logit</th>
                      <th>z/T</th>
                      <th>原始%</th>
                      <th>最终%</th>
                    </tr>
                  </thead>
                  <tbody>
                    {samplingData.map((c) => (
                      <tr key={c.token} className={c.filteredByTopP ? '' : undefined}>
                        <td><strong>{c.token}</strong></td>
                        <td>{c.logit.toFixed(1)}</td>
                        <td>{(c.logit / effT).toFixed(2)}</td>
                        <td>{(c.rawProb * 100).toFixed(1)}%</td>
                        <td>
                          {c.filteredByTopP
                            ? '裁掉'
                            : `${(c.finalProb * 100).toFixed(1)}%`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </MathDeepDive>
          </>
        )}
      </StepControls>
    </div>
  );
}
