import { useEffect, useId, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';
import { FormulaCard } from '../MathTex.jsx';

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

const TRAIN_STAGE_ROWS = [
  { key: 'base', stage: '① Base 预训练', data: '万亿 Token 网页/书籍', compute: '~99% 算力', learned: '语言规律与世界知识', style: '接着文本往下续写' },
  { key: 'sft', stage: '② SFT 指令微调', data: '几十万条高质量问答', compute: '<1% 算力', learned: '听懂“提问→回答”格式', style: '规规矩矩按指令作答' },
  { key: 'rlhf', stage: '③ RLHF / DPO 对齐', data: '人类偏好排序对比对', compute: '<1% 算力', learned: '条理、诚实、守边界', style: '好用的 AI 助手风格' },
];

const REASON_COMPARE_ROWS = [
  { key: 'direct', mode: '普通直出', mech: '1 步前向直接吐答案', tool: '不能', fit: '简单改写、常识快答' },
  { key: 'cot', mode: 'CoT 思维链', mech: '先把推理草稿写进上下文再答', tool: '不能', fit: '数学计算、多步逻辑推理' },
  { key: 'agent', mode: 'Agent 工具调用', mech: '输出调用指令 → 外部返回结果拼回上下文', tool: '能（搜索/代码/库）', fit: '查实时数据、工程自动化' },
];

const PT_LOSS_TEX = String.raw`\begin{aligned}
\mathcal{L}_{\text{PT}} &= -\sum_{t=1}^{T} \log P_\theta(w_t \mid w_{<t})
\end{aligned}`;
const PT_SYMBOLS = [
  { sym: String.raw`w_t`, name: '第 t 个目标词', desc: '互联网文本里下一个真实出现的词元。' },
  { sym: String.raw`P_\theta`, name: '模型预测概率', desc: '参数为 θ 的网络给正确下一词打出的概率。' },
  { sym: String.raw`-\log`, name: '负对数惩罚', desc: '猜对概率越近 1 惩罚越近 0，猜偏越离谱惩罚越大。' },
];
const PT_OPS = [
  { expr: String.raw`\sum_{t=1}^{T}`, desc: '把整段文本每个位置“猜下一词”的惩罚全加总，逼模型攒足知识。' },
];

const SFT_LOSS_TEX = String.raw`\begin{aligned}
\mathcal{L}_{\text{SFT}} &= -\sum_{t \in \text{ans}} \log P_\theta(w_t \mid x, w_{<t})
\end{aligned}`;
const SFT_SYMBOLS = [
  { sym: String.raw`x`, name: '用户指令/提问', desc: '作为只读上文喂给模型，不计算预测惩罚。' },
  { sym: String.raw`\text{ans}`, name: '助手回答区间', desc: '只对高质量示范回答里的 Token 计算误差。' },
];
const SFT_OPS = [
  { expr: String.raw`t \in \text{ans}`, desc: '屏蔽提问部分的 Loss，让模型集中学会“像助手一样作答”。' },
];

const DPO_TEX = String.raw`\begin{aligned}
\Delta_r &= r_\theta(y^+) - r_\theta(y^-) \\
\mathcal{L}_{\text{align}} &= -\log \sigma(\beta\,\Delta_r)
\end{aligned}`;
const DPO_SYMBOLS = [
  { sym: String.raw`y^+`, name: '人类更喜欢的回答', desc: '条理清晰、事实准确、有帮助的候选回答。' },
  { sym: String.raw`y^-`, name: '人类较不喜欢的回答', desc: '啰嗦、跑题、瞎编或不安全的候选回答。' },
  { sym: String.raw`r_\theta`, name: '偏好打分 / 隐式奖励', desc: '衡量模型对这条回答的倾向得分。' },
  { sym: String.raw`\beta`, name: '拉偏强度系数', desc: '控制对齐力度，防止为了讨好而忘掉原有能力。' },
];
const DPO_OPS = [
  { expr: String.raw`r(y^+) - r(y^-)`, desc: '只关心相对高低：把好回答概率拉高、差回答概率压低。' },
];

const STEPS = [
  {
    short: '预训练 Pre-training',
    takeaway: '预训练砸入 99% 算力读万卷书攒知识，但 Base 模型只会“续写文章”，还不会好好聊天。',
    title: '1. 第一阶段：预训练 —— 读完互联网海量文本，学会语言和常识',
    desc: '在万亿级 Token 上做无监督文字接龙，铸就知识底座。',
    guide: '看下方 3 行对照表高亮的第 1 行 → 再看右侧“同一句提问”在 Base 阶段的续写。',
  },
  {
    short: '指令微调 SFT',
    takeaway: 'SFT 用几十万条高质量问答示范，教会博学的 Base 模型听懂“问与答”的对话礼仪。',
    title: '2. 第二阶段：指令微调（SFT）—— 学会“按要求回答问题”',
    desc: '只需不到 1% 的算力，就能把续写机器变成规规矩矩的问答助手。',
    guide: '对比回复变化：同样提问下，SFT 已能直接给出结构化早餐食谱。',
  },
  {
    short: '偏好对齐 RLHF',
    takeaway: 'RLHF / DPO 用人类偏好排序再微调一轮，让回答更条理、更诚实、更有边界感。',
    title: '3. 第三阶段：对齐（RLHF / DPO）—— 变得有用、诚实且安全',
    desc: '解决“答得对但不贴心、偶尔胡说或越界”的最后一公里体验。',
    guide: '对比对齐后的最终回复：不仅列出营养搭配，还主动补充替代方案。',
  },
  {
    short: '窗口、幻觉与 RAG',
    takeaway: '按照「① 问题（窗口会忘）→ ② 原因（概率接龙易幻觉）→ ③ 解法（RAG 查真资料）」看清常见现象。',
    title: '4. 理解日常使用中的关键现象：上下文窗口、幻觉 & RAG',
    desc: '理解这三个边界，就能解释日常用 AI 绝大多数“翻车”和“好用”的原因。',
    guide: '在 ① 里点 4/6/8 轮预设或拖滑块看旧对话被挤出 → 再顺着 ②③ 看 RAG 怎么救场。',
  },
  {
    short: '思维链 CoT 与 Agent',
    takeaway: 'CoT 是把上下文当草稿纸多算几轮；Agent 是把外部搜索/代码结果拼回上下文继续接龙。',
    title: '5. 现代大模型进阶：为什么会“先思考半天”还能用工具？',
    desc: '底层依然没变——还是那个自回归循环，只是学会了写草稿和喊外援。',
    guide: '切换 3 种解题方式按钮 → 对比 3 行对照表高亮与具体执行轨迹。',
  },
];

export default function LifecycleStage({ onStepVisited, onJumpChapter, globalExpanded }) {
  const uid = useId().replace(/:/g, '');
  const funArrId = `fun-arr-${uid}`;
  const ragArrId = `rag-arr-${uid}`;
  const cotArrId = `cot-arr-${uid}`;

  const [step, setStep] = useState(0);
  const [msgCount, setMsgCount] = useState(5);
  const [reasonMode, setReasonMode] = useState('cot');

  useEffect(() => {
    if (step === STEPS.length - 1 && onStepVisited) onStepVisited();
  }, [step, onStepVisited]);

  const handleStep = (nextOrFn) => {
    setStep((prev) => (typeof nextOrFn === 'function' ? nextOrFn(prev) : nextOrFn));
  };

  const activeKey = step <= 2 ? ['base', 'sft', 'rlhf'][step] : 'rlhf';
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
            <div className="svg-diagram-box" style={{ marginBottom: 12, padding: '10px 12px' }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>训练三阶段演进漏斗</span>
                <span className="shape-badge kv">{activeSample.label}</span>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 760 88" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }} aria-label="预训练 SFT RLHF 三阶段漏斗图">
                  <defs>
                    <marker id={funArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
                    </marker>
                  </defs>
                  {[
                    { x: 14, w: 226, idx: 0, title: '① 预训练 Pre-training', sub: '万亿 Token · 耗 99% 算力', note: '得到 Base 知识底座' },
                    { x: 268, w: 224, idx: 1, title: '② 指令微调 SFT', sub: '几十万条问答示范', note: '学会“听指令回答”' },
                    { x: 520, w: 226, idx: 2, title: '③ 偏好对齐 RLHF / DPO', sub: '人类偏好排序微调', note: '条理、诚实、守边界' },
                  ].map((b, i) => {
                    const active = step === b.idx;
                    const passed = step > b.idx;
                    return (
                      <g key={b.title}>
                        {i > 0 && (
                          <line x1={i === 1 ? 240 : 492} y1="44" x2={b.x - 4} y2="44" stroke="#7a7873" strokeWidth="1.6" markerEnd={`url(#${funArrId})`} />
                        )}
                        <rect
                          x={b.x} y="10" width={b.w} height="68" rx="10"
                          fill={active ? '#131c2b' : passed ? '#102217' : '#17171a'}
                          stroke={active ? '#7ab3f8' : passed ? '#28633e' : '#2d2d33'}
                          strokeWidth={active ? '2.2' : '1.3'}
                        />
                        <text x={b.x + b.w / 2} y="32" textAnchor="middle" fontSize="12" fontWeight="700" fill={active ? '#7ab3f8' : '#f2efe9'}>{b.title}</text>
                        <text x={b.x + b.w / 2} y="50" textAnchor="middle" fontSize="10.5" fill="#a19f9a">{b.sub}</text>
                        <text x={b.x + b.w / 2} y="67" textAnchor="middle" fontSize="10.5" fontWeight="700" fill={active ? '#7ab3f8' : '#63d48c'}>{b.note}</text>
                      </g>
                    );
                  })}
                </svg>
              </div>
            </div>

            <div className="panel-card" style={{ marginBottom: 12 }}>
              <div className="panel-title">
                <span>Base vs SFT vs RLHF 核心对照表</span>
                <span className="shape-badge q">唯一切换入口在顶部步骤条</span>
              </div>
              <div className="data-table-wrap" style={{ marginTop: 0 }}>
                <table className="data-table cols-5" aria-label="Base vs SFT vs RLHF 对照表">
                  <thead>
                    <tr>
                      <th>阶段</th>
                      <th>数据规模</th>
                      <th>算力占比</th>
                      <th>学会了什么</th>
                      <th>回答风格</th>
                    </tr>
                  </thead>
                  <tbody>
                    {TRAIN_STAGE_ROWS.map((r) => (
                      <tr key={r.key} className={activeKey === r.key ? 'is-active' : undefined}>
                        <td><strong>{r.stage}</strong></td>
                        <td>{r.data}</td>
                        <td>{r.compute}</td>
                        <td>{r.learned}</td>
                        <td>{r.style}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-title">
                <span>同一提问的实际输出对比</span>
                <span className="shape-badge kv">{activeSample.label}</span>
              </div>
              <div style={{ padding: 10, background: 'var(--q-bg)', border: '1px solid var(--q-border)', fontSize: 13, marginBottom: 10 }}>
                <strong>用户：</strong> {activeSample.prompt}
              </div>
              <div style={{ padding: 12, background: 'var(--surface-muted)', border: '1px solid var(--border)', fontSize: 13, whiteSpace: 'pre-line', lineHeight: 1.68 }}>
                <strong>模型输出：</strong>
                <div style={{ marginTop: 4 }}>{activeSample.reply}</div>
              </div>
              <div className="callout-strip" style={{ marginTop: 10 }}>
                <strong>原理解析：</strong> {activeSample.note}
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-v">
                <h4 className="explain-card-title">
                  {step === 0 ? '为什么预训练砸了 99% 的算力？' : step === 1 ? 'SFT 教的是“新知识”还是“格式”？' : '有了 SFT 为什么还要 RLHF / DPO？'}
                </h4>
                <div className="explain-card-body">
                  <p>
                    {step === 0
                      ? '语言规律、常识事实和代码逻辑必须靠海量文本反复纠错才能压进几十亿个权重里，这是模型智商上限的来源。'
                      : step === 1
                        ? '主要教的是对话格式与指令遵循。模型原本就知道早餐有哪些食物，SFT 把它从“续写模式”切换成“问答助手”。'
                        : '人类示范很难穷举好坏边界。偏好对齐通过两两对比拉高好回答、压低胡说与越界，让模型更条理且诚实。'}
                  </p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">三个阶段改的是同一套权重吗？</h4>
                <div className="explain-card-body">
                  <p>
                    <strong>是的！</strong> 从 Base → SFT → RLHF，模型架构一行没改，变的只是同一批权重数字。每一步都在上一阶段结果上继续微调。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive
              title={step === 0 ? '预训练目标公式逐符号拆解' : step === 1 ? 'SFT 指令微调目标公式逐符号拆解' : 'DPO / RLHF 偏好对齐目标公式逐符号拆解'}
              badge="公式全解"
              defaultOpen
            >
              {step === 0 && <FormulaCard tex={PT_LOSS_TEX} tone="v" caption="最大化整段语料中每个真实下一词的预测概率。" symbols={PT_SYMBOLS} ops={PT_OPS} />}
              {step === 1 && <FormulaCard tex={SFT_LOSS_TEX} tone="q" caption="只对助手回答（ans）计算误差，不拿用户提问算分。" symbols={SFT_SYMBOLS} ops={SFT_OPS} />}
              {step === 2 && <FormulaCard tex={DPO_TEX} tone="kv" caption="拉大好回答 y⁺ 与差回答 y⁻ 的相对偏好分差。" symbols={DPO_SYMBOLS} ops={DPO_OPS} />}
            </MathDeepDive>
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

            <div className="grid-2" style={{ alignItems: 'start', marginBottom: 12 }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>① 问题：上下文窗口上限为什么会“健忘”？</span>
                  <span className="shape-badge kv">最多留最近 {maxWindow} 轮</span>
                </div>
                <div className="sub-toolbar" style={{ marginBottom: 8 }}>
                  {[4, 6, 8].map((cnt) => (
                    <button key={cnt} type="button" className={`seg-btn ${msgCount === cnt ? 'active' : ''}`} onClick={() => setMsgCount(cnt)}>
                      {cnt} 轮对话
                    </button>
                  ))}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10, fontSize: 12.5 }}>
                  <span style={{ whiteSpace: 'nowrap' }}>聊了 {msgCount} 轮：</span>
                  <input type="range" min="2" max="8" value={msgCount} onChange={(e) => setMsgCount(Number(e.target.value))} style={{ flex: 1, minWidth: 0 }} aria-label="对话轮数" />
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {messages.map((m) => (
                    <div key={m.id} className="matrix-row" style={{ background: m.forgotten ? 'var(--hot-bg)' : 'var(--kv-bg)', borderColor: m.forgotten ? 'var(--hot-border)' : 'var(--kv-border)', opacity: m.forgotten ? 0.58 : 1 }}>
                      <span className="row-label" style={{ minWidth: 74 }}>{m.forgotten ? '已挤出窗口' : '在窗口内'}</span>
                      <span style={{ fontSize: 12.5 }}>{m.text}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>② 原因：为什么会产生“幻觉”？</span>
                  <span className="shape-badge hot">概率预测机制</span>
                </div>
                <p style={{ fontSize: 13, color: 'var(--ink-muted)', marginTop: 0, lineHeight: 1.68 }}>
                  大模型推理时始终在<strong>“按概率猜最像真的下一个词”</strong>，不是精确查库。缺乏参考资料时，它会自信地编出语法流畅但事实错误的答案。
                </p>
                <div className="callout-strip" style={{ marginTop: 8 }}>
                  <strong>③ 解法（RAG 检索增强生成）：</strong>先从外部文档库搜出真实片段塞进当前上下文窗口，让模型靠 Self-Attention “照着材料答”。
                </div>
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">长窗口不等于“什么都记得牢”</h4>
                <div className="explain-card-body">
                  <p>窗口越长 KV Cache 越耗显存、Decode 搬运也越慢，且模型容易漏掉超长文本中段的细节。重要要求建议放开头或末尾。</p>
                </div>
              </div>
              <div className="explain-card tone-hot">
                <h4 className="explain-card-title">RAG 和微调（SFT）该怎么选？</h4>
                <div className="explain-card-body">
                  <p><strong>动态/私有知识</strong>（公司文档、今日新闻、论文库）优先用 <strong>RAG</strong>；需要固定<strong>语气或输出格式</strong>时再用 SFT 微调。</p>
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

            <div className="panel-card" style={{ marginBottom: 12 }}>
              <div className="panel-title">
                <span>直出 vs CoT 思考链 vs Agent 工具调用 对照表</span>
                <span className="shape-badge kv">{curReason.badge}</span>
              </div>
              <div className="data-table-wrap" style={{ marginTop: 0 }}>
                <table className="data-table cols-4" aria-label="直出 vs CoT vs Agent 对照表">
                  <thead>
                    <tr>
                      <th style={{ width: '22%' }}>方式</th>
                      <th>执行机制</th>
                      <th style={{ width: '20%' }}>调用外部工具</th>
                      <th style={{ width: '24%' }}>适合任务</th>
                    </tr>
                  </thead>
                  <tbody>
                    {REASON_COMPARE_ROWS.map((r) => (
                      <tr key={r.key} className={`is-clickable ${reasonMode === r.key ? 'is-active' : ''}`} onClick={() => setReasonMode(r.key)}>
                        <td><strong>{r.mode}</strong></td>
                        <td>{r.mech}</td>
                        <td>{r.tool}</td>
                        <td>{r.fit}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-title">
                <span>效果对照：{curReason.label}</span>
                <span className="shape-badge w">{curReason.badge}</span>
              </div>
              <div style={{ padding: 10, background: 'var(--q-bg)', border: '1px solid var(--q-border)', fontSize: 13, marginBottom: 10 }}>
                <strong>提问：</strong> {curReason.question}
              </div>
              <div className="mono" style={{ padding: 12, background: 'var(--surface-muted)', border: '1px solid var(--border)', fontSize: 12.5, lineHeight: 1.75, whiteSpace: 'pre-line' }}>
                {curReason.trace}
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-w">
                <h4 className="explain-card-title">CoT 为什么多写草稿就能答对数学题？</h4>
                <div className="explain-card-body">
                  <p>单次前向深度固定（32～80 层）。把中间计算写进上下文，等于<strong>多跑了很多轮前向计算</strong>，后续预测能用 Self-Attention 直接读取前面算出的数字。</p>
                </div>
              </div>
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">Agent 本质：模型管输出指令，外壳管执行</h4>
                <div className="explain-card-body">
                  <p>模型不会真的联网或跑代码，它只是输出固定调用格式（如 <code>call_tool(...)</code>）；外层软件执行完把结果拼回上下文，模型继续接龙即可。</p>
                </div>
              </div>
            </div>

            <MathDeepDive title="用第 1～5 章底层原理看穿 CoT 与 Agent" badge="全站融会贯通" defaultOpen>
              <p style={{ margin: 0 }}>
                无论是普通聊天、CoT 深度思考还是 Agent 自动执行任务，<strong>底层始终只有同一个自回归 Loop</strong>：把历史文本 + 工具返回值塞进上下文窗口，走过几十层 Attention + FFN 算出下一个概率最高的 Token，直到吐出 <code>&lt;EOS&gt;</code>。
              </p>
            </MathDeepDive>

            <div className="cross-site-bridge">
              <div className="cross-site-bridge-text">
                <div className="cross-site-bridge-kicker mono">NEXT SERIES · L2 / L3</div>
                <div className="cross-site-bridge-title">想系统掌握 Agent 工程实践与提示词技巧？</div>
                <div className="cross-site-bridge-desc">前往《AI Agent 实战手册》（10 章）：拆解上下文工程、记忆、工具调用、评测与多智能体协作。</div>
              </div>
              <a href="https://mavericreate.top/ai-agent/" className="cross-site-bridge-link">
                前往 AI Agent ↗
              </a>
            </div>
          </div>
        )}
      </StepControls>
    </div>
  );
}
