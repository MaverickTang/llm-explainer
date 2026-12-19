import { useEffect, useId, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';

const STAGE_COMPARE = {
  base: {
    label: '1. 预训练基座模型 (Base)',
    tag: '只会顺着文本往下接龙',
    prompt: '请给我写一个健康的早餐食谱。',
    reply: '请给我写一个健康的午餐食谱。请给我写一个健康的晚餐食谱。更多食谱请点击链接查看……',
    note: '因为只学过海量网页接龙，它以为你在列标题清单，并不会像助手一样真正回答你。',
  },
  sft: {
    label: '2. 指令微调后 (SFT)',
    tag: '听懂了“提问-回答”格式',
    prompt: '请给我写一个健康的早餐食谱。',
    reply: '好的！推荐燕麦牛奶配水煮蛋和蓝莓：1. 燕麦 40g 用热牛奶冲泡；2. 水煮蛋 1 个；3. 新鲜蓝莓一把。',
    note: '用几十万条高质量“人类示范问答”微调后，模型明白了什么是指令、什么是回答。',
  },
  rlhf: {
    label: '3. 人类偏好对齐后 (RLHF / DPO)',
    tag: '更条理、诚实、有边界',
    prompt: '请给我写一个健康的早餐食谱。',
    reply: '为你推荐一份 5 分钟快手高蛋白早餐：\n• 主食：无糖燕麦 40g（提供缓释碳水）\n• 蛋白：水煮蛋 1 个 + 无糖酸奶 150g\n• 营养：蓝莓/核桃少许（补充维生素与健康脂肪）。如有乳糖不耐受可用豆浆替代。',
    note: '通过让模型生成多个答案并由人类（或奖励模型）打分排序，模型学会了排版清晰、贴心提醒且拒绝危险回答。',
  },
};

const REASONING_MODES = {
  direct: {
    label: '普通直出（无草稿）',
    badge: '1 步硬猜易出错',
    question: '商店有 12 个苹果，上午卖掉一半，下午又进了 5 个，现在几个？',
    trace: '直接吐出答案：17 个。（未分解步骤，在算“卖掉一半”和“加 5”时注意力混在一起，容易猜错）',
  },
  cot: {
    label: '思维链 CoT（先写草稿再答）',
    badge: '把上下文当草稿纸',
    question: '商店有 12 个苹果，上午卖掉一半，下午又进了 5 个，现在几个？',
    trace: '<思考草稿>\n1. 原本 12 个，上午卖掉一半：12 ÷ 2 = 6 个。\n2. 下午又进了 5 个：6 + 5 = 11 个。\n</思考草稿>\n最终回答：现在有 11 个苹果。',
  },
  agent: {
    label: 'Agent 工具调用（联网/执行代码）',
    badge: '接入外部真实世界',
    question: '帮我查一下今天北京天气并算算适合跑几公里？',
    trace: '1. 模型输出调用指令：call_tool("weather", city="北京")\n2. 外部系统返回结果并拼回上下文：{"temp": "22°C", "weather": "晴"}\n3. 模型结合真实数据继续接龙：今天北京 22°C 晴天，非常适合户外慢跑 5 公里！',
  },
};

const STEPS = [
  {
    short: '预训练 Pre-training',
    title: '1. 第一阶段：预训练 —— 读完互联网海量文本，学会语言和常识',
    desc: '模型通过几万亿个 Token 的“文字接龙”训练出知识底座，但此时的基座模型（Base Model）还不会好好聊天，常常把你的问题当成文章开头继续续写。',
  },
  {
    short: '指令微调 SFT',
    title: '2. 第二阶段：指令微调（SFT）—— 学会“按要求回答问题”',
    desc: '给模型看几十万组“人类写的标准问答对”，教会它识别用户提问与助手回答的对话格式。',
  },
  {
    short: '偏好对齐 RLHF',
    title: '3. 第三阶段：对齐（RLHF / DPO）—— 变得有用、诚实且安全',
    desc: '对于同一道题，哪个回答更条理、更不编造、更有帮助？用人类偏好反馈再微调一轮，最终变成你日常使用的 AI 助手。',
  },
  {
    short: '窗口、幻觉与 RAG',
    title: '4. 理解日常使用中的关键现象：上下文窗口、幻觉 & RAG',
    desc: '模型一次能记住多少历史取决于 KV Cache 容量上限；幻觉是因为它始终在做概率接龙；用 RAG 先查真实资料再塞进上下文就能大幅缓解。',
  },
  {
    short: '思维链 CoT 与 Agent',
    title: '5. 现代大模型进阶：为什么会“先思考半天”还能用工具？',
    desc: '推理模型通过思维链（CoT）把中间步骤写进上下文当草稿纸；Agent 则是把搜索/代码工具的返回结果拼回上下文继续文字接龙！',
  },
];

export default function LifecycleStage({ onStepVisited, onJumpChapter, globalExpanded }) {
  const uid = useId().replace(/:/g, '');
  const funArrId = `fun-arr-${uid}`;
  const ragArrId = `rag-arr-${uid}`;
  const cotArrId = `cot-arr-${uid}`;

  const [step, setStep] = useState(0);
  const [compareKey, setCompareKey] = useState('base');
  const [msgCount, setMsgCount] = useState(5);
  const [reasonMode, setReasonMode] = useState('cot');

  useEffect(() => {
    if (step === STEPS.length - 1 && onStepVisited) onStepVisited();
  }, [step, onStepVisited]);

  const handleStep = (nextOrFn) => {
    setStep((prev) => (typeof nextOrFn === 'function' ? nextOrFn(prev) : nextOrFn));
  };

  const activeKey = step <= 2 ? ['base', 'sft', 'rlhf'][step] : compareKey;
  const activeSample = STAGE_COMPARE[activeKey];

  const maxWindow = 4;
  const messages = Array.from({ length: msgCount }, (_, i) => ({
    id: i + 1,
    text: i === 0 ? '第 1 轮：我叫小明（最初设定）' : `第 ${i + 1} 轮对话内容`,
    forgotten: i < msgCount - maxWindow,
  }));

  const shapes =
    step < 3
      ? [
          { label: activeSample.label, tone: step === 0 ? 'v' : step === 1 ? 'q' : 'kv' },
          { label: activeSample.tag, tone: 'w' },
        ]
      : step === 3
        ? [
            { label: `窗口上限: ${maxWindow} 轮`, tone: 'kv' },
            { label: `已遗忘: ${Math.max(0, msgCount - maxWindow)} 轮`, tone: 'hot' },
          ]
        : [
            { label: REASONING_MODES[reasonMode].label, tone: 'w' },
            { label: REASONING_MODES[reasonMode].badge, tone: 'kv' },
          ];

  const curReason = REASONING_MODES[reasonMode];

  return (
    <div>
      <StepControls
        steps={STEPS}
        stepIndex={step}
        onStepChange={handleStep}
        shapes={shapes}
        pipelineNodes={
          step < 3
            ? ['training']
            : step === 3
              ? ['training', 'kvcache']
              : ['training', 'decode_loop']
        }
        pipelineNote={`模型养成与前沿能力：${STEPS[step].title}`}
        onJumpChapter={onJumpChapter}
        globalExpanded={globalExpanded}
      >
        {step < 3 && (
          <div className="anim-pop">
            {/* Local Training Funnel SVG */}
            <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>局部流程图：从“读万卷书”到“好用 AI 助手”的三阶段演进漏斗</span>
                <span className="shape-badge kv">{activeSample.label}</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 760 98" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <defs>
                    <marker id={funArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                    </marker>
                  </defs>
                  {[
                    { x: 14, w: 226, idx: 0, title: '① 预训练 Pre-training', sub: '万亿 Token 网页/书籍 · 耗 99% 算力', note: '得到 Base 模型（攒足知识）' },
                    { x: 268, w: 224, idx: 1, title: '② 指令微调 SFT', sub: '几十万条高质量问答示范', note: '学会“听指令回答问题”' },
                    { x: 520, w: 226, idx: 2, title: '③ 偏好对齐 RLHF / DPO', sub: '人类偏好排序打分微调', note: '变得有条理、诚实、守边界' },
                  ].map((b, i) => {
                    const active = step === b.idx;
                    const passed = step > b.idx;
                    return (
                      <g key={b.title} style={{ cursor: 'pointer' }} onClick={() => handleStep(b.idx)}>
                        {i > 0 && (
                          <line
                            x1={i === 1 ? 240 : 492}
                            y1="49"
                            x2={b.x - 4}
                            y2="49"
                            stroke="#7a7873"
                            strokeWidth="1.6"
                            markerEnd={`url(#${funArrId})`}
                          />
                        )}
                        <rect
                          x={b.x}
                          y="12"
                          width={b.w}
                          height="74"
                          rx="11"
                          fill={active ? '#131c2b' : passed ? '#102217' : '#17171a'}
                          stroke={active ? '#7ab3f8' : passed ? '#28633e' : '#2d2d33'}
                          strokeWidth={active ? '2.2' : '1.4'}
                        />
                        <text x={b.x + b.w / 2} y="35" textAnchor="middle" fontSize="12" fontWeight="700" fill={active ? '#7ab3f8' : '#f2efe9'}>
                          {b.title}
                        </text>
                        <text x={b.x + b.w / 2} y="54" textAnchor="middle" fontSize="10.5" fill="#a19f9a">
                          {b.sub}
                        </text>
                        <text x={b.x + b.w / 2} y="73" textAnchor="middle" fontSize="10.5" fontWeight="700" fill={active ? '#7ab3f8' : '#63d48c'}>
                          {b.note}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
            </div>

            <div className="sub-toolbar">
              <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink-muted)' }}>
                对比训练三阶段的同一问法回答：
              </span>
              {Object.entries(STAGE_COMPARE).map(([key, item], idx) => (
                <button
                  key={key}
                  type="button"
                  className={`seg-btn ${activeKey === key ? 'active' : ''}`}
                  onClick={() => {
                    setCompareKey(key);
                    handleStep(idx);
                  }}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>训练三阶段演进路线</span>
                  <span className="shape-badge q">{activeSample.tag}</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {[
                    { k: 'base', title: '① Pre-training 预训练', desc: '读万亿级网页/书籍 → 掌握语法与世界知识' },
                    { k: 'sft', title: '② SFT 指令微调', desc: '学人类问答范例 → 学会“问答”对话格式' },
                    { k: 'rlhf', title: '③ RLHF / DPO 对齐', desc: '人类偏好打分 → 更条理、诚实、守边界' },
                  ].map((item, idx) => {
                    const isCur = activeKey === item.k;
                    return (
                      <button
                        key={item.k}
                        type="button"
                        onClick={() => handleStep(idx)}
                        style={{
                          padding: '10px 12px',
                          borderRadius: 10,
                          textAlign: 'left',
                          cursor: 'pointer',
                          border: isCur ? '2px solid var(--q-color)' : '1px solid var(--border)',
                          background: isCur ? 'var(--q-bg)' : 'var(--surface)',
                        }}
                      >
                        <div style={{ fontWeight: 700, fontSize: 13.5 }}>{item.title}</div>
                        <div style={{ fontSize: 12, color: 'var(--ink-muted)' }}>{item.desc}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>实际对话效果对比</span>
                  <span className="shape-badge kv">{activeSample.label}</span>
                </div>
                <div
                  style={{
                    padding: 10,
                    borderRadius: 8,
                    background: 'var(--q-bg)',
                    border: '1px solid var(--q-border)',
                    fontSize: 13,
                    marginBottom: 10,
                  }}
                >
                  <strong>用户：</strong> {activeSample.prompt}
                </div>
                <div
                  style={{
                    padding: 12,
                    borderRadius: 8,
                    background: 'var(--surface-muted)',
                    border: '1px solid var(--border)',
                    fontSize: 13,
                    whiteSpace: 'pre-line',
                  }}
                >
                  <strong>模型输出：</strong>
                  <div style={{ marginTop: 4 }}>{activeSample.reply}</div>
                </div>
                <div className="callout-strip">
                  <strong>原理解析：</strong> {activeSample.note}
                </div>
              </div>
            </div>
          </div>
        )}

        {step === 3 && (
          <div className="anim-pop">
            {/* Local RAG Flowchart SVG */}
            <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>局部流程图：RAG（检索增强生成）如何利用“上下文窗口”减少幻觉？</span>
                <span className="shape-badge ok">先查真资料，再写回答</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 740 94" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <defs>
                    <marker id={ragArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4fd1c5" />
                    </marker>
                  </defs>
                  <rect x="12" y="18" width="136" height="58" rx="10" fill="#131c2b" stroke="#355582" />
                  <text x="80" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#7ab3f8">① 用户提问</text>
                  <text x="80" y="61" textAnchor="middle" fontSize="10" fill="#a19f9a">冷门/私有知识</text>
                  <line x1="148" y1="47" x2="178" y2="47" stroke="#4fd1c5" strokeWidth="1.6" markerEnd={`url(#${ragArrId})`} />

                  <rect x="182" y="18" width="166" height="58" rx="10" fill="#0f2222" stroke="#24635f" />
                  <text x="265" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#4fd1c5">② 向量库检索</text>
                  <text x="265" y="61" textAnchor="middle" fontSize="10" fill="#7dbdb6">搜出 3 段真实参考文档</text>
                  <line x1="348" y1="47" x2="378" y2="47" stroke="#4fd1c5" strokeWidth="1.6" markerEnd={`url(#${ragArrId})`} />

                  <rect x="382" y="18" width="176" height="58" rx="10" fill="#211b10" stroke="#6e5222" />
                  <text x="470" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#eab354">③ 塞进上下文窗口</text>
                  <text x="470" y="61" textAnchor="middle" fontSize="10" fill="#c9a566">“请根据以下资料回答：…”</text>
                  <line x1="558" y1="47" x2="588" y2="47" stroke="#4fd1c5" strokeWidth="1.6" markerEnd={`url(#${ragArrId})`} />

                  <rect x="592" y="18" width="136" height="58" rx="10" fill="#102217" stroke="#28633e" />
                  <text x="660" y="42" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#63d48c">④ LLM 照抄作答</text>
                  <text x="660" y="61" textAnchor="middle" fontSize="10" fill="#89c29e">有据可依，极少编造</text>
                </svg>
              </div>
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>现象一：上下文窗口（Context Window）为什么会“健忘”？</span>
                  <span className="shape-badge kv">最多留最近 {maxWindow} 轮</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12, fontSize: 12.5 }}>
                  <span>聊了 {msgCount} 轮：</span>
                  <input
                    type="range"
                    min="2"
                    max="8"
                    value={msgCount}
                    onChange={(e) => setMsgCount(Number(e.target.value))}
                    style={{ flex: 1 }}
                  />
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {messages.map((m) => (
                    <div
                      key={m.id}
                      className="matrix-row"
                      style={{
                        background: m.forgotten ? 'var(--hot-bg)' : 'var(--kv-bg)',
                        borderColor: m.forgotten ? 'var(--hot-border)' : 'var(--kv-border)',
                        opacity: m.forgotten ? 0.55 : 1,
                      }}
                    >
                      <span className="row-label" style={{ minWidth: 72 }}>
                        {m.forgotten ? '已挤出窗口' : '在窗口内'}
                      </span>
                      <span style={{ fontSize: 12.5 }}>{m.text}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>现象二：为什么大模型会产生“幻觉（Hallucination）”？</span>
                  <span className="shape-badge hot">概率预测机制</span>
                </div>
                <p style={{ fontSize: 13.5, color: 'var(--ink-muted)', marginTop: 0 }}>
                  即使经历了完整的三阶段训练，大模型在推理时依然在做<strong>“根据概率分布猜下一个最像真的词”</strong>，而不是像数据库一样去精确检索一条条存储记录。
                </p>
                <div className="callout-strip">
                  <strong>三个核心事实帮你远离误区：</strong>
                  <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
                    <li>当问题冷门、缺少上下文时，模型仍会选出语法最流畅但事实错误的“高概率接龙词”；</li>
                    <li><strong>上下文窗口（Context Window）</strong>就是模型单次推理能塞进 KV Cache 的总 Token 上限，超出就会丢掉早期内容或需要截断；</li>
                    <li>现代系统通过 <strong>RAG（检索增强生成）</strong> 先把参考文档塞进当前上下文，让模型借助第 3 章的注意力机制“照着材料答”。</li>
                  </ul>
                </div>
              </div>
            </div>
          </div>
        )}

        {step === 4 && (
          <div className="anim-pop">
            <div className="sub-toolbar">
              <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink-muted)' }}>切换现代模型解题方式：</span>
              {Object.entries(REASONING_MODES).map(([key, item]) => (
                <button
                  key={key}
                  type="button"
                  className={`seg-btn ${reasonMode === key ? 'active' : ''}`}
                  onClick={() => setReasonMode(key)}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>局部流程图：CoT 思维链（内部草稿纸）与 Agent（外部工具闭环）</span>
                <span className="shape-badge kv">{curReason.badge}</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 740 120" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <defs>
                    <marker id={cotArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#b497f8" />
                    </marker>
                  </defs>

                  <rect x="14" y="24" width="134" height="58" rx="10" fill="#131c2b" stroke="#355582" />
                  <text x="81" y="48" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#7ab3f8">用户复杂问题</text>
                  <text x="81" y="67" textAnchor="middle" fontSize="10" fill="#a19f9a">送入上下文</text>
                  <line x1="148" y1="53" x2="180" y2="53" stroke="#b497f8" strokeWidth="1.6" markerEnd={`url(#${cotArrId})`} />

                  <rect
                    x="184"
                    y="16"
                    width="196"
                    height="74"
                    rx="10"
                    fill={reasonMode === 'cot' ? '#1b1629' : '#17171a'}
                    stroke={reasonMode === 'cot' ? '#b497f8' : '#2d2d33'}
                    strokeWidth={reasonMode === 'cot' ? '2.2' : '1.4'}
                  />
                  <text x="282" y="40" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#b497f8">
                    CoT 写出中间推理步骤
                  </text>
                  <text x="282" y="59" textAnchor="middle" fontSize="10" fill="#a796cf">
                    步骤 1 → 步骤 2 → … 拼回 KV Cache
                  </text>
                  <text x="282" y="77" textAnchor="middle" fontSize="10" fill="#b497f8">
                    多跑几轮接龙 = 多用几倍思考深度
                  </text>

                  <line x1="380" y1="53" x2="412" y2="53" stroke="#b497f8" strokeWidth="1.6" markerEnd={`url(#${cotArrId})`} />

                  <rect
                    x="416"
                    y="16"
                    width="162"
                    height="74"
                    rx="10"
                    fill={reasonMode === 'agent' ? '#0f2222' : '#17171a'}
                    stroke={reasonMode === 'agent' ? '#4fd1c5' : '#2d2d33'}
                    strokeWidth={reasonMode === 'agent' ? '2.2' : '1.4'}
                  />
                  <text x="497" y="40" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#4fd1c5">
                    Agent 调用外部工具
                  </text>
                  <text x="497" y="59" textAnchor="middle" fontSize="10" fill="#7dbdb6">
                    搜索 / 跑代码 / 查数据库
                  </text>
                  <text x="497" y="77" textAnchor="middle" fontSize="10" fill="#4fd1c5">
                    把真实返回值塞回上下文
                  </text>

                  <line x1="578" y1="53" x2="606" y2="53" stroke="#b497f8" strokeWidth="1.6" markerEnd={`url(#${cotArrId})`} />

                  <rect x="610" y="24" width="118" height="58" rx="10" fill="#102217" stroke="#28633e" />
                  <text x="669" y="48" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#63d48c">高质量答案</text>
                  <text x="669" y="67" textAnchor="middle" fontSize="10" fill="#89c29e">可验证 · 少出错</text>

                  {/* Feedback loop beneath CoT/Agent */}
                  <path
                    d="M 497 90 L 497 108 L 282 108 L 282 94"
                    fill="none"
                    stroke="#b497f8"
                    strokeWidth="1.5"
                    strokeDasharray="4 3"
                    markerEnd={`url(#${cotArrId})`}
                  />
                </svg>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-title">
                <span>效果对照：{curReason.label}</span>
                <span className="shape-badge w">{curReason.badge}</span>
              </div>
              <div
                style={{
                  padding: 10,
                  borderRadius: 8,
                  background: 'var(--q-bg)',
                  border: '1px solid var(--q-border)',
                  fontSize: 13,
                  marginBottom: 10,
                }}
              >
                <strong>提问：</strong> {curReason.question}
              </div>
              <div
                className="mono"
                style={{
                  padding: 12,
                  borderRadius: 8,
                  background: 'var(--surface-muted)',
                  border: '1px solid var(--border)',
                  fontSize: 12.5,
                  lineHeight: 1.75,
                  whiteSpace: 'pre-line',
                }}
              >
                {curReason.trace}
              </div>
            </div>

            <MathDeepDive title="用第 1～5 章学过的底层原理，一口气看穿 CoT 与 Agent 的本质" badge="全站融会贯通">
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                <li>
                  <strong>CoT 为什么有效？</strong> 第 4 章讲过，模型每吐 1 个词只能走固定的 32～80 层网络。如果让它 1 步直接写出数学题答案，计算深度不够；让它把思考草稿逐字写出来，每多吐 100 个思考 Token，就等于<strong>把整个大模型多跑了 100 遍</strong>，并且后面的词还能通过 Self-Attention 直接读取前面算出来的中间数字！
                </li>
                <li>
                  <strong>Agent 为什么能干活？</strong> 大模型本身并不会真的按回车运行代码或打开网页。它只是经过训练，学会了在需要查资料时输出固定格式（如 <code className="mono">call_tool(...)</code>）；外层软件捕获到这串文字后去执行搜索，再把搜到的结果作为普通文本拼进 Prompt，模型接着往下文字接龙即可！
                </li>
              </ul>
            </MathDeepDive>
          </div>
        )}
      </StepControls>
    </div>
  );
}
