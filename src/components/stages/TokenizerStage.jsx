import { useEffect, useId, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';

const SENTENCES = {
  zh: {
    label: '中文示例："今天天气真好"',
    raw: '今天天气真好',
    tokens: [
      { text: '今天', id: 1842, emb: [0.62, -0.18, 0.41, 0.25], pos: [0.0, 0.1, 0.0, -0.05] },
      { text: '天气', id: 3920, emb: [0.35, 0.74, -0.22, 0.19], pos: [0.08, 0.05, 0.04, 0.02] },
      { text: '真', id: 611, emb: [-0.14, 0.51, 0.68, -0.33], pos: [0.15, -0.02, 0.08, 0.06] },
      { text: '好', id: 209, emb: [0.49, 0.28, 0.11, 0.77], pos: [0.21, -0.09, 0.11, 0.1] },
    ],
  },
  en: {
    label: '英文示例："The cat sat on"',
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

const STEPS = [
  {
    short: '原始文本',
    title: '1. 输入是一串人类可读的字符',
    desc: '计算机底层只认识数字，不认识汉字或英文单词。第一步需要把连续字符串送进“分词器（Tokenizer）”。',
  },
  {
    short: '分词与查 ID',
    title: '2. Tokenizer 把文本切成 Token 并查出词典编号',
    desc: '每个碎片（Token）在词表里都有唯一的整数 ID。常见大模型的词表大约有 3 万～15 万个常见词块（BPE 子词切分）。',
  },
  {
    short: '1 Token = 1 行',
    title: '3. 查词向量表（Embedding）：1 个 Token 变成矩阵的 1 行',
    desc: '仅凭编号（比如 611 和 209）看不出词义远近。模型会查表把每个 ID 变成一排数字向量（意思相近的词坐标更接近），叠起来就是一个矩阵 X。',
  },
  {
    short: '加上位置信息',
    title: '4. 注入位置信息（Positional Encoding / RoPE）',
    desc: '同样两个词，“猫追狗”和“狗追猫”意思完全不同！所以要给第 0、1、2、3 行注入位置信号（现代大模型常用 RoPE 旋转位置编码）。',
  },
];

const SEMANTIC_POINTS = [
  { word: '猫', x: 52, y: 36, color: '#2563eb' },
  { word: '狗', x: 78, y: 48, color: '#2563eb' },
  { word: '苹果', x: 185, y: 34, color: '#059669' },
  { word: '香蕉', x: 210, y: 52, color: '#059669' },
  { word: '开心', x: 125, y: 102, color: '#d97706' },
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
      ? [{ label: `String (len=${data.raw.length})` }]
      : step === 1
        ? [{ label: `Token IDs: [${n}]`, tone: 'q' }]
        : [
            { label: `X: [${n}, d_model]`, tone: 'q' },
            { label: `${n} 个 Token = ${n} 行`, tone: 'kv' },
          ];

  const pipeNodes = [
    { x: 12, w: 124, title: '① 原始文本', sub: 'String 字符流', activeAt: [0], stepTarget: 0 },
    { x: 162, w: 132, title: '② BPE 切词', sub: '切出常见词块', activeAt: [1], stepTarget: 1 },
    { x: 320, w: 126, title: '③ 查词表 ID', sub: '整数编号 [N]', activeAt: [1], stepTarget: 1 },
    { x: 472, w: 134, title: '④ Embedding', sub: '1 词 → 1 行向量', activeAt: [2], stepTarget: 2 },
    { x: 632, w: 116, title: '⑤ +位置信号', sub: '输出 X [N, d]', activeAt: [3], stepTarget: 3 },
  ];

  const selectedTok = data.tokens[selectedIdx] || data.tokens[0];

  return (
    <div>
      <div className="sub-toolbar">
        <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink-muted)' }}>切换示例文本：</span>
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
        {/* Local 5-Stage Tokenization & Embedding Pipeline SVG */}
        <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
          <div className="panel-title" style={{ marginBottom: 6 }}>
            <span>局部流程图：文本变成模型输入矩阵 X 的 5 个接力环节</span>
            <span className="shape-badge q">点击节点可直达对应步</span>
          </div>
          <div className="global-pipeline-scroll">
            <svg viewBox="0 0 760 92" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
              <defs>
                <marker id={tokArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b" />
                </marker>
              </defs>
              {pipeNodes.map((node, i) => {
                const isActive = node.activeAt.includes(step);
                const isPassed = step > Math.max(...node.activeAt);
                return (
                  <g
                    key={node.title}
                    style={{ cursor: 'pointer' }}
                    onClick={() => handleStep(node.stepTarget)}
                  >
                    {i > 0 && (
                      <line
                        x1={pipeNodes[i - 1].x + pipeNodes[i - 1].w}
                        y1="46"
                        x2={node.x - 4}
                        y2="46"
                        stroke="#64748b"
                        strokeWidth="1.6"
                        markerEnd={`url(#${tokArrId})`}
                      />
                    )}
                    <rect
                      x={node.x}
                      y="16"
                      width={node.w}
                      height="60"
                      rx="10"
                      fill={isActive ? '#eff6ff' : isPassed ? '#f0fdfa' : '#f8fafc'}
                      stroke={isActive ? '#2563eb' : isPassed ? '#5eead4' : '#cbd5e1'}
                      strokeWidth={isActive ? '2.2' : '1.4'}
                    />
                    <text
                      x={node.x + node.w / 2}
                      y="41"
                      textAnchor="middle"
                      fontSize="11.5"
                      fontWeight="700"
                      fill={isActive ? '#1d4ed8' : isPassed ? '#0f766e' : '#334155'}
                    >
                      {node.title}
                    </text>
                    <text
                      x={node.x + node.w / 2}
                      y="60"
                      textAnchor="middle"
                      fontSize="10"
                      fill="#64748b"
                    >
                      {node.sub}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        <div className="grid-2" style={{ alignItems: 'start' }}>
          {/* Left: Text -> Tokens + BPE / Semantic / RoPE */}
          <div className="panel-card">
            <div className="panel-title">
              <span>左侧：文本切分与词表编号</span>
              <span className="mono" style={{ fontSize: 11 }}>点击任意 Token 可高亮对应行</span>
            </div>

            {step === 0 ? (
              <div
                className="anim-pop"
                style={{
                  padding: '26px 18px',
                  borderRadius: 10,
                  background: 'var(--surface-muted)',
                  fontSize: 22,
                  fontWeight: 700,
                  textAlign: 'center',
                  letterSpacing: 1,
                }}
              >
                “{data.raw}”
              </div>
            ) : (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }} className="anim-pop">
                {data.tokens.map((tok, i) => {
                  const active = selectedIdx === i;
                  return (
                    <button
                      key={`${tok.id}-${i}`}
                      type="button"
                      onClick={() => setSelectedIdx(i)}
                      style={{
                        flex: '1 1 110px',
                        padding: '10px 12px',
                        borderRadius: 10,
                        cursor: 'pointer',
                        border: active ? '2px solid var(--q-color)' : '1px solid var(--border)',
                        background: active ? 'var(--q-bg)' : 'var(--surface)',
                        textAlign: 'left',
                        transition: 'all 0.2s ease',
                      }}
                    >
                      <div style={{ fontSize: 11, color: 'var(--ink-subtle)', fontWeight: 600 }}>
                        位置 pos = {i}
                      </div>
                      <div style={{ fontSize: 17, fontWeight: 700, margin: '3px 0' }}>
                        “{tok.text}”
                      </div>
                      <div
                        className="mono"
                        style={{
                          fontSize: 12,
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
                  marginTop: 14,
                  padding: 12,
                  borderRadius: 10,
                  background: 'var(--surface-muted)',
                  border: '1px solid var(--border)',
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--ink-muted)', marginBottom: 8 }}>
                  BPE 子词切分对照：高频整块留、生僻词拆碎片
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {BPE_EXAMPLES.map((ex) => (
                    <div
                      key={ex.word}
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 6,
                        padding: '6px 8px',
                        borderRadius: 8,
                        background: 'var(--surface)',
                        border: '1px solid var(--border)',
                        fontSize: 12,
                      }}
                    >
                      <span className="mono" style={{ fontWeight: 700 }}>{ex.word}</span>
                      <div style={{ display: 'inline-flex', gap: 4, flexWrap: 'wrap' }}>
                        {ex.parts.map((part, pIdx) => (
                          <span key={pIdx} className="shape-badge q" style={{ fontSize: 11, padding: '2px 7px' }}>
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
                  marginTop: 14,
                  padding: 10,
                  borderRadius: 10,
                  background: 'var(--surface-muted)',
                  border: '1px solid var(--border)',
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--ink-muted)', marginBottom: 4 }}>
                  为什么 Embedding 有效？（二维语义坐标示意图）
                </div>
                <svg viewBox="0 0 260 120" style={{ width: '100%', height: 115, display: 'block' }}>
                  <rect x="0" y="0" width="260" height="120" rx="8" fill="#ffffff" />
                  <circle cx="66" cy="42" r="28" fill="#eff6ff" stroke="#bfdbfe" strokeDasharray="3 3" />
                  <circle cx="198" cy="43" r="30" fill="#ecfdf5" stroke="#a7f3d0" strokeDasharray="3 3" />
                  {SEMANTIC_POINTS.map((p) => (
                    <g key={p.word}>
                      <circle cx={p.x} cy={p.y} r="4.5" fill={p.color} />
                      <text x={p.x + 8} y={p.y + 4} fontSize="11" fontWeight="600" fill="#18181b">
                        {p.word}
                      </text>
                    </g>
                  ))}
                  <text x="10" y="112" fontSize="9.5" fill="#71717a">
                    意思相近的词在向量空间里抱团靠近（动物区 / 水果区）
                  </text>
                </svg>
              </div>
            )}

            {step === 3 && (
              <div
                className="anim-pop"
                style={{
                  marginTop: 14,
                  padding: 10,
                  borderRadius: 10,
                  background: 'var(--kv-bg)',
                  border: '1px solid var(--kv-border)',
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--kv-color)', marginBottom: 4 }}>
                  RoPE 旋转位置编码直觉：位置每加 1，向量指针顺势旋转 35°
                </div>
                <svg viewBox="0 0 345 164" style={{ width: '100%', height: 156, display: 'block', background: '#ffffff', borderRadius: 8 }}>
                  <defs>
                    <marker id={ropeArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d9488" />
                    </marker>
                  </defs>
                  <circle cx="92" cy="112" r="44" fill="none" stroke="#e2e8f0" strokeDasharray="3 3" />
                  <line x1="36" y1="112" x2="150" y2="112" stroke="#e2e8f0" />
                  <line x1="92" y1="54" x2="92" y2="154" stroke="#e2e8f0" />
                  {data.tokens.map((tok, i) => {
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
                          stroke={active ? '#0d9488' : '#94a3b8'}
                          strokeWidth={active ? '2.8' : '1.4'}
                          markerEnd={active ? `url(#${ropeArrId})` : undefined}
                        />
                        <text
                          x={lx}
                          y={ly}
                          textAnchor={anchor}
                          fontSize="9.5"
                          fontWeight={active ? '800' : '600'}
                          fill={active ? '#0f766e' : '#64748b'}
                        >
                          pos{i}({deg}°)
                        </text>
                      </g>
                    );
                  })}
                  <text x="202" y="64" fontSize="11" fontWeight="700" fill="#0f766e">
                    当前高亮：pos={selectedIdx}
                  </text>
                  <text x="202" y="84" fontSize="10.5" fill="#52525b">
                    旋转角度 = {selectedIdx * 35}°
                  </text>
                  <text x="202" y="106" fontSize="10" fill="#71717a">
                    词与词的相对距离只取决于
                  </text>
                  <text x="202" y="121" fontSize="10" fill="#71717a">
                    两者指针之间的夹角差！
                  </text>
                </svg>
              </div>
            )}

            {step === 0 && (
              <div className="callout-strip">
                <strong>为什么不用按字或按整词切分？</strong> 现代 LLM 常用子词切分（如 BPE）：高频词整个算一个 Token，生僻词拆成几个常见碎片，既节省词表体积，又永远不会遇到“不认识的新词”。
              </div>
            )}
          </div>

          {/* Right: Matrix X */}
          <div className="panel-card">
            <div className="panel-title">
              <span>右侧：模型真正看到的输入矩阵 X</span>
              <span className="shape-badge q">
                {step < 2 ? '等待查 Embedding 表…' : `[${n}, d_model]（演示取 4 维）`}
              </span>
            </div>

            {step < 2 ? (
              <div
                style={{
                  minHeight: 175,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: 'var(--ink-subtle)',
                  fontSize: 13.5,
                  border: '1px dashed var(--border-strong)',
                  borderRadius: 10,
                  padding: 16,
                  textAlign: 'center',
                }}
              >
                点击“下一步”查看整数 ID 如何变成矩阵的行向量 →
              </div>
            ) : (
              <div className="matrix-scroll-x">
                <div className="matrix-grid anim-pop" style={{ minWidth: 290 }}>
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
                            style={{ fontSize: 11, color: 'var(--kv-color)', fontWeight: 700, whiteSpace: 'nowrap', flexShrink: 0 }}
                          >
                            +pos{i}
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {step >= 2 && (
              <div
                style={{
                  marginTop: 10,
                  fontSize: 12,
                  color: 'var(--ink-subtle)',
                  display: 'flex',
                  justifyContent: 'space-between',
                }}
              >
                <span>真实大模型中，每行通常有数千维特征（如 4,096 维）</span>
                <span>当前高亮：第 {selectedIdx} 行</span>
              </div>
            )}
          </div>
        </div>

        {step === 2 && (
          <MathDeepDive title={`展开 Embedding 查表本质：为什么它等价于 One-Hot 矩阵乘法？`} badge="[1, V] × [V, d]">
            <p style={{ marginTop: 0 }}>
              词向量表本身就是一个巨大的训练权重矩阵 <code className="mono">E [词表大小 V, d_model]</code>（比如 <code className="mono">[100000, 4096]</code>）。给它喂一个整数 ID（例如 “{selectedTok.text}” 的 ID = <code className="mono">{selectedTok.id}</code>），等价于拿一个只有第 <code className="mono">{selectedTok.id}</code> 位是 1、其余全 0 的 One-Hot 向量去乘矩阵 <code className="mono">E</code>——工程上直接按行号 <code className="mono">E[{selectedTok.id}]</code> 取出第 {selectedTok.id} 行即可：
            </p>
            <div className="formula-box">
              E[{selectedTok.id}] (“{selectedTok.text}”) = [{selectedTok.emb.map((v) => v.toFixed(2)).join(', ')}]
            </div>
          </MathDeepDive>
        )}

        {step === 3 && (
          <MathDeepDive title={`展开位置信息相加与 RoPE 原理（当前行：pos=${selectedIdx} “${selectedTok.text}”）`} badge="逐维运算">
            <div className="formula-box" style={{ marginTop: 0 }}>
              原始词向量 emb[{selectedIdx}] = [{selectedTok.emb.map((v) => v.toFixed(2)).join(', ')}]
              <br />
              位置信号 pos[{selectedIdx}]&nbsp;&nbsp;&nbsp;= [{selectedTok.pos.map((v) => v.toFixed(2)).join(', ')}]
              <br />
              逐维相加结果 X[{selectedIdx}] = [
              {selectedTok.emb
                .map((v, k) => (v + selectedTok.pos[k]).toFixed(2))
                .join(', ')}
              ]
            </div>
            <p style={{ marginBottom: 0 }}>
              <strong>现代大模型为何偏好 RoPE（旋转位置编码）？</strong> 早期模型直接做“加法”注入位置；而 Llama / Qwen / DeepSeek 等现代模型会在第 3 章算 <code className="mono">Q</code> 和 <code className="mono">K</code> 时，把向量按位置索引旋转角度 <code className="mono">m·θ</code>。这样两个词做点积时只取决于角度差 <code className="mono">(m - n)·θ</code>，既能记住绝对顺序，又能优雅扩展到更长的上下文窗口。
            </p>
          </MathDeepDive>
        )}
      </StepControls>
    </div>
  );
}
