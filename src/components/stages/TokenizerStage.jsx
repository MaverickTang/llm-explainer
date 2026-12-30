import { useEffect, useId, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';
import { FormulaCard } from '../MathTex.jsx';

const SENTENCES = {
  zh: {
    label: '中文：“今天天气真好”',
    raw: '今天天气真好',
    tokens: [
      { text: '今天', id: 1842, emb: [0.62, -0.18, 0.41, 0.25], pos: [0.0, 0.1, 0.0, -0.05] },
      { text: '天气', id: 3920, emb: [0.35, 0.74, -0.22, 0.19], pos: [0.08, 0.05, 0.04, 0.02] },
      { text: '真', id: 611, emb: [-0.14, 0.51, 0.68, -0.33], pos: [0.15, -0.02, 0.08, 0.06] },
      { text: '好', id: 209, emb: [0.49, 0.28, 0.11, 0.77], pos: [0.21, -0.09, 0.11, 0.1] },
    ],
  },
  en: {
    label: '英文：“The cat sat on”',
    raw: 'The cat sat on',
    tokens: [
      { text: 'The', id: 464, emb: [0.18, 0.09, -0.31, 0.54], pos: [0.0, 0.1, 0.0, -0.05] },
      { text: ' cat', id: 3797, emb: [0.81, 0.34, 0.12, -0.27], pos: [0.08, 0.05, 0.04, 0.02] },
      { text: ' sat', id: 3332, emb: [-0.24, 0.65, 0.47, 0.15], pos: [0.15, -0.02, 0.08, 0.06] },
      { text: ' on', id: 319, emb: [0.09, -0.41, 0.58, 0.39], pos: [0.21, -0.09, 0.11, 0.1] },
    ],
  },
};

const BPE_EXAMPLES = [
  { word: '今天', parts: ['今天'], note: '高频词整块算 1 个 Token' },
  { word: 'apple', parts: ['apple'], note: '常见词直接命中词表' },
  { word: 'unhappiness', parts: ['un', 'happi', 'ness'], note: '生僻词拆成常见前缀/词根/后缀' },
  { word: 'transformer', parts: ['transform', 'er'], note: '长词拆分，永远不会报“未知词”' },
];

const TOKEN_STRATEGIES = [
  {
    id: 'char',
    name: '按单个字/字母切',
    vocab: '很小（几十～几千）',
    len: '很长（1 句话变几十个）',
    oov: '基本不报错，但难抓词义',
    highlight: false,
  },
  {
    id: 'word',
    name: '按整个单词切',
    vocab: '爆炸（百万级仍漏词）',
    len: '短',
    oov: '遇到新词/拼错就报“未知词”',
    highlight: false,
  },
  {
    id: 'bpe',
    name: 'BPE 子词切分（主流）',
    vocab: '适中（3 万～15 万）',
    len: '较短且均衡',
    oov: '高频整块留、生僻拆碎片永不报错',
    highlight: true,
  },
];

const STEPS = [
  {
    short: '原始文本',
    takeaway: '电脑不认识文字，先要用分词器在“词表大小”与“句子长度”之间找到平衡。',
    title: '1. 输入是一串人类可读的字符',
    desc: '现代大模型不用单字也不用整词，而是选折中的 BPE 子词切分。',
    guide: '先切换顶部中/英文样本 → 看右表 3 种切词方案为什么最终都选了 BPE 子词切分。',
  },
  {
    short: '分词与查 ID',
    takeaway: 'Tokenizer 把一句话切成常见词块（Token），每个词块在词典里有唯一整数编号 ID。',
    title: '2. Tokenizer 把文本切成 Token 并查出词典编号',
    desc: '这些 ID 只是门牌号，本身没有任何“语义远近”关系。',
    guide: '点左侧任意 Token 卡片 → 看右表同步高亮该词的位置编号与词表整数 ID。',
  },
  {
    short: '1 Token = 1 行',
    takeaway: '查 Embedding 表把每个整数 ID 换成一排数字坐标：1 个词占矩阵 1 行，意思近的词坐标更近。',
    title: '3. 查词向量表（Embedding）：1 个 Token 变成矩阵的 1 行',
    desc: '把 4 个词各自的向量上下叠起来，就得到送进 Transformer 的矩阵 X。',
    guide: '看左侧二维散点图里“猫/狗”与“苹果/香蕉”如何抱团 → 再点右侧矩阵行切换高亮。',
  },
  {
    short: '位置信息 / RoPE',
    takeaway: '“猫追狗”和“狗追猫”用同一组词向量，必须注入位置信息：早期直接相加 +pos，现代改用 RoPE 旋转 Q/K。',
    title: '4. 注入位置信息（早期加法 vs 现代 RoPE 旋转）',
    desc: '左图演示现代主流的 RoPE 旋转角度；右表演示早期 GPT-2 直观的逐维相加（X = emb + pos）。',
    guide: '点击左侧指针或右侧任意矩阵行 → 对比“转角度”和“加数值”两代位置编码方案的差异。',
  },
];

const SEMANTIC_POINTS = [
  { word: '猫', x: 52, y: 36, color: '#7ab3f8' },
  { word: '狗', x: 82, y: 50, color: '#7ab3f8' },
  { word: '苹果', x: 180, y: 34, color: '#52d1a0' },
  { word: '香蕉', x: 208, y: 54, color: '#52d1a0' },
  { word: '开心', x: 125, y: 86, color: '#eab354' },
];

const EMB_TEX = String.raw`\begin{aligned}
e_t &= \mathrm{OneHot}(\mathrm{id}_t)\,E \\
&= E[\mathrm{id}_t, :]
\end{aligned}`;
const EMB_SYMBOLS = [
  { sym: String.raw`\mathrm{id}_t`, name: '第 t 个词的编号', desc: 'Tokenizer 查出的整数 ID（如“今天”= 1842）。' },
  { sym: String.raw`\mathrm{OneHot}(\cdot)`, name: '独热编码向量', desc: '长度等于词表大小 V，只有第 id_t 位是 1，其余全为 0。' },
  { sym: String.raw`E`, name: '词向量矩阵', desc: '形状 [V, d_model]，每一行存着一个词在语义空间里的坐标（可训练参数）。' },
  { sym: String.raw`e_t`, name: '查到的词向量', desc: '形状 [1, d_model]（本例演示 4 维，真实模型常为 4096 维）。' },
];
const EMB_OPS = [
  { expr: String.raw`\mathrm{OneHot} \cdot E`, desc: '数学上等价于拿只有 1 个“1”的向量乘整个大表 E，把对应那一行原封不动抽出来。' },
  { expr: String.raw`E[\mathrm{id}_t, :]`, desc: '工程上不会傻算一堆乘以 0 的运算，而是直接按行号把第 id_t 行取出来，速度飞快。' },
];

const POS_TEX = String.raw`\begin{aligned}
X_m &= E_m + P_m && \text{（早期加法）} \\
\tilde{q}_m &= R(m\theta)\,q_m && \text{（现代 RoPE）}
\end{aligned}`;
const POS_SYMBOLS = [
  { sym: String.raw`m`, name: '词的位置索引', desc: '从句首开始数：0、1、2、3……（本例 pos = 0..3）。' },
  { sym: String.raw`E_m`, name: '原始词向量', desc: '只含词义、不含顺序的 Embedding 行向量。' },
  { sym: String.raw`P_m`, name: '位置编码向量', desc: '早期模型（如 GPT-2）准备的与词向量同长度的位置偏置，直接逐维相加。' },
  { sym: String.raw`R(m\theta)`, name: '旋转矩阵', desc: '现代模型（Llama / Qwen / DeepSeek）把向量按位置 m 旋转角度 m·θ。' },
  { sym: String.raw`\tilde{q}_m`, name: '带位置角度的 Q', desc: '旋转后再进入第 3 章做点积，同样方式也旋转 K。' },
];
const POS_OPS = [
  { expr: String.raw`E_m + P_m`, desc: '早期加法方案（右表示意）：把位置坐标直接叠加进词向量，直观但超长文本外推较弱。' },
  { expr: String.raw`R(m\theta)q_m \cdot R(n\theta)k_n`, desc: 'RoPE 神奇之处：点积结果只取决于两个指针的夹角差 (m - n)·θ，天然记住“相隔几个词”。' },
];

export default function TokenizerStage({ onStepVisited, onJumpChapter, globalExpanded }) {
  const uid = useId().replace(/:/g, '');
  const tokArrId = `tok-arr-${uid}`;
  const ropeArrId = `rope-arr-${uid}`;

  const [lang, setLang] = useState('zh');
  const [step, setStep] = useState(0);
  const [selectedIdx, setSelectedIdx] = useState(2);

  const data = SENTENCES[lang];
  const n = data.tokens.length;

  useEffect(() => {
    if (step === STEPS.length - 1 && onStepVisited) onStepVisited();
  }, [step, onStepVisited]);

  const handleStep = (nextOrFn) => {
    setStep((prev) => (typeof nextOrFn === 'function' ? nextOrFn(prev) : nextOrFn));
  };

  const shapes =
    step === 0
      ? [{ label: `字符长度 ${data.raw.length}` }]
      : step === 1
        ? [{ label: `Token IDs [${n}]`, tone: 'q' }]
        : [
            { label: `X [${n}, d]`, tone: 'q' },
            { label: `${n} 词 = ${n} 行`, tone: 'kv' },
          ];

  const pipeNodes = [
    { x: 12, w: 124, title: '① 原始文本', sub: 'String 字符流', activeAt: [0] },
    { x: 162, w: 132, title: '② BPE 切词', sub: '切出常见词块', activeAt: [1] },
    { x: 320, w: 126, title: '③ 查词表 ID', sub: '整数编号 [N]', activeAt: [1] },
    { x: 472, w: 134, title: '④ Embedding', sub: '1 词 → 1 行向量', activeAt: [2] },
    { x: 632, w: 116, title: '⑤ 位置信息', sub: '输出 X [N, d]', activeAt: [3] },
  ];

  const selectedTok = data.tokens[selectedIdx] || data.tokens[0];

  return (
    <div>
      <StepControls
        steps={STEPS}
        stepIndex={step}
        onStepChange={handleStep}
        shapes={shapes}
        pipelineNodes={['tokenize']}
        pipelineNote={`推理入口准备：${STEPS[step].title}`}
        onJumpChapter={onJumpChapter}
        globalExpanded={globalExpanded}
      >
        {/* Sample selector moved INSIDE stage canvas */}
        <div className="sub-toolbar" style={{ marginBottom: 10 }}>
          <span style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--ink-muted)' }}>当前演示样本：</span>
          {Object.entries(SENTENCES).map(([key, item]) => (
            <button
              key={key}
              type="button"
              className={`seg-btn ${lang === key ? 'active' : ''}`}
              onClick={() => setLang(key)}
            >
              {item.label}
            </button>
          ))}
        </div>

        {/* Non-competing visual progress schematic */}
        <div className="svg-diagram-box" style={{ marginBottom: 12, padding: '10px 12px' }}>
          <div className="global-pipeline-scroll">
            <svg viewBox="0 0 760 76" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }} aria-label="文本转矩阵 5 环节示意">
              <defs>
                <marker id={tokArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                </marker>
              </defs>
              {pipeNodes.map((node, i) => {
                const isActive = node.activeAt.includes(step);
                const isPassed = step > Math.max(...node.activeAt);
                return (
                  <g key={node.title}>
                    {i > 0 && (
                      <line
                        x1={pipeNodes[i - 1].x + pipeNodes[i - 1].w}
                        y1="38"
                        x2={node.x - 4}
                        y2="38"
                        stroke="#7a7873"
                        strokeWidth="1.5"
                        markerEnd={`url(#${tokArrId})`}
                      />
                    )}
                    <rect
                      x={node.x}
                      y="10"
                      width={node.w}
                      height="56"
                      rx="9"
                      fill={isActive ? '#131c2b' : isPassed ? '#0f2222' : '#17171a'}
                      stroke={isActive ? '#7ab3f8' : isPassed ? '#24635f' : '#2d2d33'}
                      strokeWidth={isActive ? '2' : '1.2'}
                    />
                    <text
                      x={node.x + node.w / 2}
                      y="33"
                      textAnchor="middle"
                      fontSize="11.5"
                      fontWeight="700"
                      fill={isActive ? '#7ab3f8' : isPassed ? '#4fd1c5' : '#a19f9a'}
                    >
                      {node.title}
                    </text>
                    <text x={node.x + node.w / 2} y="52" textAnchor="middle" fontSize="10" fill="#7a7873">
                      {node.sub}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        <div className="grid-2" style={{ alignItems: 'start' }}>
          {/* Left column */}
          <div className="panel-card">
            <div className="panel-title">
              <span>{step === 0 ? '原始输入字符串' : '切词结果与位置编号（点击高亮）'}</span>
              <span className="mono" style={{ fontSize: 11 }}>{step === 0 ? `${data.raw.length} 个字符` : `${n} 个 Token`}</span>
            </div>

            {step === 0 ? (
              <div
                className="anim-pop"
                style={{
                  padding: '28px 18px',
                  background: 'var(--surface-muted)',
                  border: '1px solid var(--border)',
                  fontSize: 22,
                  fontWeight: 700,
                  textAlign: 'center',
                  letterSpacing: 1,
                }}
              >
                “{data.raw}”
              </div>
            ) : (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }} className="anim-pop">
                {data.tokens.map((tok, i) => {
                  const active = selectedIdx === i;
                  return (
                    <button
                      key={`${tok.id}-${i}`}
                      type="button"
                      onClick={() => setSelectedIdx(i)}
                      style={{
                        flex: '1 1 100px',
                        padding: '9px 11px',
                        borderRadius: 6,
                        cursor: 'pointer',
                        border: active ? '2px solid var(--q-color)' : '1px solid var(--border)',
                        background: active ? 'var(--q-bg)' : 'var(--surface-stage)',
                        textAlign: 'left',
                        transition: 'all 0.2s ease',
                      }}
                    >
                      <div style={{ fontSize: 11, color: 'var(--ink-subtle)', fontWeight: 600 }}>
                        pos = {i}
                      </div>
                      <div style={{ fontSize: 16.5, fontWeight: 700, margin: '2px 0' }}>
                        “{tok.text}”
                      </div>
                      <div
                        className="mono"
                        style={{
                          fontSize: 11.5,
                          color: active ? 'var(--q-color)' : 'var(--ink-muted)',
                          fontWeight: 600,
                        }}
                      >
                        ID: {tok.id}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}

            {step === 1 && (
              <div
                className="anim-pop"
                style={{
                  marginTop: 12,
                  padding: 10,
                  background: 'var(--surface-muted)',
                  border: '1px solid var(--border)',
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--ink-muted)', marginBottom: 6 }}>
                  BPE 子词切分实例：高频整块留、生僻拆碎片
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                  {BPE_EXAMPLES.map((ex) => (
                    <div
                      key={ex.word}
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 6,
                        padding: '5px 8px',
                        background: 'var(--surface)',
                        border: '1px solid var(--border)',
                        fontSize: 12,
                      }}
                    >
                      <span className="mono" style={{ fontWeight: 700 }}>{ex.word}</span>
                      <div style={{ display: 'inline-flex', gap: 4, flexWrap: 'wrap' }}>
                        {ex.parts.map((part, pIdx) => (
                          <span key={pIdx} className="shape-badge q" style={{ fontSize: 11, padding: '1px 7px' }}>
                            “{part}”
                          </span>
                        ))}
                      </div>
                      <span style={{ fontSize: 11, color: 'var(--ink-subtle)' }}>{ex.note}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {step === 2 && (
              <div
                className="anim-pop"
                style={{
                  marginTop: 12,
                  padding: 10,
                  background: 'var(--surface-muted)',
                  border: '1px solid var(--border)',
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--ink-muted)', marginBottom: 4 }}>
                  二维语义坐标示意（意思相近的词抱团靠近）
                </div>
                <svg viewBox="0 0 260 120" style={{ width: '100%', height: 122, display: 'block' }} role="img" aria-label="词向量语义聚类示意图">
                  <rect x="0" y="0" width="260" height="120" rx="6" fill="#0f0f11" />
                  <circle cx="68" cy="44" r="30" fill="#131c2b" stroke="#355582" strokeDasharray="3 3" />
                  <circle cx="196" cy="44" r="32" fill="#10221c" stroke="#245c47" strokeDasharray="3 3" />
                  {SEMANTIC_POINTS.map((p) => (
                    <g key={p.word}>
                      <circle cx={p.x} cy={p.y} r="5" fill={p.color} />
                      <text x={p.x + 8} y={p.y + 4} fontSize="11.5" fontWeight="700" fill="#f2efe9">
                        {p.word}
                      </text>
                    </g>
                  ))}
                  <text x="10" y="112" fontSize="10" fill="#a19f9a">
                    动物区（猫/狗）· 水果区（苹果/香蕉）距离清晰
                  </text>
                </svg>
              </div>
            )}

            {step === 3 && (
              <div
                className="anim-pop"
                style={{
                  marginTop: 12,
                  padding: 10,
                  background: 'var(--kv-bg)',
                  border: '1px solid var(--kv-border)',
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--kv-color)', marginBottom: 4 }}>
                  现代方案：RoPE 旋转位置编码（每前进 1 词转 35°）
                </div>
                <svg viewBox="0 0 345 164" style={{ width: '100%', height: 158, display: 'block', background: '#0f0f11', border: '1px solid var(--border)' }} role="img" aria-label="RoPE 旋转位置编码角度示意">
                  <defs>
                    <marker id={ropeArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4fd1c5" />
                    </marker>
                  </defs>
                  <circle cx="92" cy="112" r="44" fill="none" stroke="#2d2d33" strokeDasharray="3 3" />
                  <line x1="36" y1="112" x2="150" y2="112" stroke="#2d2d33" />
                  <line x1="92" y1="54" x2="92" y2="154" stroke="#2d2d33" />
                  {data.tokens.map((_, i) => {
                    const deg = i * 35;
                    const rad = (deg * Math.PI) / 180;
                    const x2 = 92 + Math.cos(rad) * 40;
                    const y2 = 112 - Math.sin(rad) * 40;
                    const anchor = i === 3 ? 'end' : 'start';
                    const lx = 92 + Math.cos(rad) * 48 + (i === 3 ? -4 : 4);
                    const ly = 112 - Math.sin(rad) * 48 + (i === 0 ? 4 : -2);
                    const active = i === selectedIdx;
                    return (
                      <g key={i} style={{ cursor: 'pointer' }} onClick={() => setSelectedIdx(i)}>
                        <line
                          x1="92"
                          y1="112"
                          x2={x2}
                          y2={y2}
                          stroke={active ? '#4fd1c5' : '#7a7873'}
                          strokeWidth={active ? '2.8' : '1.4'}
                          markerEnd={active ? `url(#${ropeArrId})` : undefined}
                        />
                        <text
                          x={lx}
                          y={ly}
                          textAnchor={anchor}
                          fontSize="9.5"
                          fontWeight={active ? '800' : '600'}
                          fill={active ? '#4fd1c5' : '#7a7873'}
                        >
                          pos{i}({deg}°)
                        </text>
                      </g>
                    );
                  })}
                  <text x="196" y="64" fontSize="11" fontWeight="700" fill="#4fd1c5">
                    当前高亮：pos = {selectedIdx}
                  </text>
                  <text x="196" y="84" fontSize="10.5" fill="#f2efe9">
                    旋转角度 = {selectedIdx * 35}°
                  </text>
                  <text x="196" y="106" fontSize="10" fill="#a19f9a">
                    注意：这是在注意力层旋转
                  </text>
                  <text x="196" y="121" fontSize="10" fill="#a19f9a">
                    Q/K，并非直接给右表做加法！
                  </text>
                </svg>
              </div>
            )}
          </div>

          {/* Right column: zero blank placeholders! */}
          <div className="panel-card">
            {step === 0 && (
              <>
                <div className="panel-title">
                  <span>3 种切词方案对照表（为何选 BPE？）</span>
                  <span className="shape-badge kv">折中平衡</span>
                </div>
                <div className="data-table-wrap is-compact-nohint" style={{ marginTop: 0 }}>
                  <table className="data-table is-compact" aria-label="按字 / 按整词 / BPE 子词对照表">
                    <thead>
                      <tr>
                        <th style={{ width: '28%' }}>切分方案</th>
                        <th>词表大小</th>
                        <th>序列长度</th>
                        <th>生僻词表现</th>
                      </tr>
                    </thead>
                    <tbody>
                      {TOKEN_STRATEGIES.map((st) => (
                        <tr key={st.id} className={st.highlight ? 'is-active' : undefined}>
                          <td><strong>{st.name}</strong></td>
                          <td>{st.vocab}</td>
                          <td>{st.len}</td>
                          <td>{st.oov}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="callout-strip" style={{ marginTop: 10 }}>
                  点「下一节」亲眼看这句话 <strong>“{data.raw}”</strong> 被 BPE 切成几个 Token 和整数 ID。
                </div>
              </>
            )}

            {step === 1 && (
              <>
                <div className="panel-title">
                  <span>实时 Token ↔ ID 词表查询卡</span>
                  <span className="shape-badge q">{data.raw.length} 字符 → {n} Token</span>
                </div>
                <div className="data-table-wrap is-compact-nohint" style={{ marginTop: 0 }}>
                  <table className="data-table is-compact mono" aria-label="Token ID 查询表">
                    <thead>
                      <tr>
                        <th style={{ width: '20%' }}>位置</th>
                        <th>切出的 Token</th>
                        <th style={{ width: '28%' }}>词表 ID</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.tokens.map((tok, i) => (
                        <tr
                          key={`${tok.id}-${i}`}
                          className={`is-clickable ${selectedIdx === i ? 'is-active' : ''}`}
                          onClick={() => setSelectedIdx(i)}
                        >
                          <td>pos={i}</td>
                          <td><strong>“{tok.text}”</strong></td>
                          <td>{tok.id}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="callout-strip" style={{ marginTop: 10 }}>
                  此时电脑只拿到了 <strong>[{data.tokens.map((t) => t.id).join(', ')}]</strong> 这 {n} 个门牌号；下一节把它们换成装有语义的坐标行向量。
                </div>
              </>
            )}

            {step >= 2 && (
              <>
                <div className="panel-title">
                  <span>
                    {step === 3
                      ? '早期加法位置编码示意（X = emb + pos）'
                      : '输入矩阵 X：1 个 Token = 1 行向量'}
                  </span>
                  <span className={`shape-badge ${step === 3 ? 'kv' : 'q'}`}>
                    [{n}, 4]（真实常为 4096 维）
                  </span>
                </div>

                <div className="matrix-scroll-x">
                  <div className="matrix-grid anim-pop" style={{ minWidth: 280 }}>
                    {data.tokens.map((tok, i) => {
                      const active = selectedIdx === i;
                      const vals = tok.emb.map((v, k) =>
                        step === 3 ? Number((v + tok.pos[k]).toFixed(2)) : v,
                      );
                      return (
                        <div
                          key={`${tok.id}-row-${i}`}
                          className={`matrix-row q-row ${active ? 'active' : ''}`}
                          onClick={() => setSelectedIdx(i)}
                          style={{ cursor: 'pointer' }}
                        >
                          <span className="row-label">
                            行 {i} · {tok.text.trim()}
                          </span>
                          <div className="vec-cells">
                            {vals.map((num, cIdx) => (
                              <span key={cIdx} className={`vec-cell ${step === 3 ? 'kv' : 'q'}`}>
                                {num >= 0 ? `+${num.toFixed(2)}` : num.toFixed(2)}
                              </span>
                            ))}
                          </div>
                          {step === 3 && (
                            <span
                              className="mono"
                              style={{ fontSize: 10.5, color: 'var(--kv-color)', fontWeight: 700, whiteSpace: 'nowrap', flexShrink: 0 }}
                            >
                              +pos{i}
                            </span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="callout-strip" style={{ marginTop: 10 }}>
                  {step === 3
                    ? '提示：上表展示的是早期 GPT-2 把 +pos 直接加进词向量里的做法；现代 Llama / Qwen 改用左图的 RoPE 在注意力层旋转 Q/K。'
                    : `当前高亮第 ${selectedIdx} 行（“${selectedTok.text.trim()}”）：真实大模型每行通常有 4,096～8,192 维特征。`}
                </div>
              </>
            )}
          </div>
        </div>

        {/* Rich Plain-Spoken Explanations + FormulaCard Breakdowns */}
        {step === 0 && (
          <div className="explain-grid">
            <div className="explain-card tone-q">
              <h4 className="explain-card-title">为什么 Token 不是“1 个汉字 = 1 个 Token”？</h4>
              <div className="explain-card-body">
                <p>
                  分词器会先拿海量文本统计“哪些字经常连着出现”：像“今天”“天气”这类高频词会被合并成一个整块 Token，这样读起来更省长度、算得也更快；生僻词或新造网络热词则自动退回拆成单字或常见词根。
                </p>
              </div>
            </div>
            <div className="explain-card tone-kv">
              <h4 className="explain-card-title">为什么按 Token 计费，而且中文有时比英文费 Token？</h4>
              <div className="explain-card-body">
                <p>
                  大模型眼里根本没有“字数”概念，只数切出了多少个 Token——这直接决定输入矩阵 X 有多少行、显存 KV Cache 要开多大。不同模型的词表训练语料不同，中文占比越高的分词器切中文就越省。
                </p>
              </div>
            </div>
          </div>
        )}

        {step === 1 && (
          <div className="explain-grid">
            <div className="explain-card tone-q">
              <h4 className="explain-card-title">为什么不直接把 ID=611 和 ID=209 塞进神经网络算乘法？</h4>
              <div className="explain-card-body">
                <p>
                  整数编号只是字典里的<strong>随机门牌号</strong>，并不代表大小或语义。“真”=611、“好”=209，不代表“真”比“好”大三倍。如果直接拿整数算乘法，模型会学到一堆毫无意义的假数值关系。
                </p>
              </div>
            </div>
            <div className="explain-card tone-v">
              <h4 className="explain-card-title">词表通常有多大？会对模型有什么影响？</h4>
              <div className="explain-card-body">
                <p>
                  常见开源大模型词表约 <strong>32,000～150,000</strong>（例如 Llama-3 约 128K，Qwen 约 152K）。词表越大，常见词越容易整块命中、省序列长度，但 Embedding 矩阵和末尾 LM Head 的参数量也会跟着变大。
                </p>
              </div>
            </div>
          </div>
        )}

        {step === 2 && (
          <>
            <div className="explain-grid">
              <div className="explain-card tone-q">
                <h4 className="explain-card-title">Embedding 向量里的数字是谁填的？</h4>
                <div className="explain-card-body">
                  <p>
                    没有人工去给每个词写“动物属性 0.8、水果属性 0.1”！刚初始化时整张词向量表 <code>E</code> 全是随机数，是训练期通过几十亿次猜词纠错，自己把常在相似语境出现的词（比如“猫”和“狗”）慢慢挪到了一起。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">为什么 1 个词要叠成矩阵 X 的 1 行？</h4>
                <div className="explain-card-body">
                  <p>
                    一句话有 N 个 Token，每个 Token 对应 d 维坐标，上下叠起来正好构成一个 <strong>[N, d] 矩阵 X</strong>。这样第 3 章就能用一次矩阵乘法同时让所有词并行交换上下文，不用一个字一个字排队算。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title={`Embedding 查表公式逐符号拆解（当前：“${selectedTok.text}”）`} badge="公式全解" defaultOpen>
              <FormulaCard
                tex={EMB_TEX}
                tone="q"
                caption="给词编号做查表，数学上等价于 One-Hot 矩阵乘法，工程上直接按行号读取。"
                symbols={EMB_SYMBOLS}
                ops={EMB_OPS}
                liveText={`当前查表：E[${selectedTok.id}]（“${selectedTok.text}”）= [${selectedTok.emb.map((v) => v.toFixed(2)).join(', ')}]`}
              />
            </MathDeepDive>
          </>
        )}

        {step === 3 && (
          <>
            <div className="explain-grid">
              <div className="explain-card tone-hot">
                <h4 className="explain-card-title">先把最容易混的地方讲透：位置是“加进去”还是“转进去”？</h4>
                <div className="explain-card-body">
                  <p>
                    这是两代完全不同的方案，千万别混在一起：<strong>早期模型（GPT-2）</strong>在输入层把位置向量 <code>+pos</code> 直接加到词向量上（右表演示的就是这种加法）；<strong>现代主流大模型（Llama / Qwen / DeepSeek）</strong>则不在输入表做加法，而是改用 <strong>RoPE</strong> 在第 3 章算 Q 和 K 时旋转向量角度（左图示意）。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">为什么现代大模型更偏爱 RoPE 旋转位置编码？</h4>
                <div className="explain-card-body">
                  <p>
                    阅读一句话时，真正重要的是两个词的<strong>相对距离</strong>（“我”和“吃”紧挨着），而不是它们在文章第 38 个字还是第 1038 个字。RoPE 把位置编码成旋转角度后，两个向量做点积时只取决于角度差 <code>(m-n)·θ</code>，既保顺序又更适合扩展到 128K 长上下文。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title={`两代位置编码公式拆解（当前：pos=${selectedIdx} “${selectedTok.text}”）`} badge="公式全解" defaultOpen>
              <FormulaCard
                tex={POS_TEX}
                tone="kv"
                caption="早期加法方案直观易懂；现代 RoPE 通过旋转角度让注意力天然只关心相对距离。"
                symbols={POS_SYMBOLS}
                ops={POS_OPS}
              />
              <div className="formula-live-grid mono">
                <div className="formula-live-row">
                  <span>早期加法示意 · emb[{selectedIdx}]</span>
                  <strong>[{selectedTok.emb.map((v) => v.toFixed(2)).join(', ')}]</strong>
                </div>
                <div className="formula-live-row">
                  <span>叠加位置向量 · +pos[{selectedIdx}]</span>
                  <strong>[{selectedTok.pos.map((v) => v.toFixed(2)).join(', ')}]</strong>
                </div>
                <div className="formula-live-row">
                  <span>得到 X[{selectedIdx}]（加法版）</span>
                  <strong style={{ color: 'var(--kv-color)' }}>
                    [{selectedTok.emb.map((v, k) => (v + selectedTok.pos[k]).toFixed(2)).join(', ')}]
                  </strong>
                </div>
              </div>
            </MathDeepDive>
          </>
        )}
      </StepControls>
    </div>
  );
}
