import { useEffect, useId, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';
import { FormulaCard } from '../MathTex.jsx';

const PROMPT = ['今天', '天气', '真', '好'];
const GENERATED = ['，', '适合', '去', '郊游'];

const EOS_CANDIDATES = [
  { tok: '<EOS>（序列结束符）', p: 94.2, isStop: true },
  { tok: '不过', p: 3.1, isStop: false },
  { tok: '大家', p: 1.8, isStop: false },
  { tok: '而且', p: 0.9, isStop: false },
];

const PREFILL_DECODE_ROWS = [
  { dim: '输入形状', prefill: '整段提问 [N, d]（一次并行读完）', decode: '仅刚吐出的 1 行新词 [1, d]' },
  { dim: 'KV Cache 操作', prefill: '计算并写入全部历史 K/V 槽位', decode: '读取全部历史槽位，末尾追加 1 槽' },
  { dim: '主要速度瓶颈', prefill: 'Compute-Bound（拼 GPU 算力）', decode: 'Memory-Bound（拼显存带宽搬权重）' },
  { dim: '用户体感', prefill: '提问后那“零点几秒的停顿”', decode: '回答开始后“一个字一个字往外蹦”' },
];

const STOP_CONDITION_ROWS = [
  { kind: '软收尾：命中 <EOS>', trigger: '模型主动把结束符排到第 1 名', note: '训练时每段完整回答结尾都贴了 <EOS>' },
  { kind: '硬刹车 A：max_tokens', trigger: '生成字数触达预设上限（如 4096）', note: '防止模型啰嗦或陷入复读死循环' },
  { kind: '硬刹车 B：Stop / 窗口满', trigger: '命中 Stop Sequence 或撞满 KV 上限', note: '外部程序强制终止并收尾输出' },
];

const EOS_FAMILY_ROWS = [
  { family: 'GPT 系列', token: '<|endoftext|>' },
  { family: 'Llama 3 系列', token: '<|eot_id|>' },
  { family: 'Qwen / DeepSeek 系列', token: '<|im_end|>' },
];

const DECODE_ATTN_TEX = String.raw`\begin{aligned}
o_t &= \mathrm{softmax}\!\left(\frac{q_t K_{1:t}^\top}{\sqrt{d_k}}\right) V_{1:t}
\end{aligned}`;
const DECODE_ATTN_SYMBOLS = [
  { sym: String.raw`q_t`, name: '新词的查询向量', desc: '仅针对刚刚送入的 1 行新词计算，形状 [1, d_k]。' },
  { sym: String.raw`K_{1:t}`, name: '缓存里的全部 K', desc: '历史 1..t-1 槽直接从显存读取，只把新词 t 追加到末尾。' },
  { sym: String.raw`V_{1:t}`, name: '缓存里的全部 V', desc: '同样复用历史槽位，避免推倒重算整段对话。' },
  { sym: String.raw`o_t`, name: '本步注意力输出', desc: '依然只产 1 行 [1, d_k]，交给后面的残差与 FFN。' },
];
const DECODE_ATTN_OPS = [
  { expr: String.raw`q_t K_{1:t}^\top`, desc: '只算 1 行乘 L 列（而不是 L 行乘 L 列），把每步新增计算量压到最低。' },
  { expr: String.raw`\mathrm{softmax}(\cdot)\,V_{1:t}`, desc: '新词依然能按百分比回顾全部历史词，语义效果与不缓存完全一致！' },
];

const KV_VRAM_TEX = String.raw`\begin{aligned}
\mathrm{VRAM}_{\text{KV}} &= 2 \cdot L \cdot H_{\text{kv}} \\
&\quad \cdot d_h \cdot S \cdot b
\end{aligned}`;
const KV_VRAM_SYMBOLS = [
  { sym: String.raw`2`, name: 'K 和 V 两份', desc: '每个 Token 在每一层都要同时存下 Key 与 Value 两个向量。' },
  { sym: String.raw`L`, name: '网络总层数', desc: '本估算器按 L = 32 层（类似 8B 规模模型）计算。' },
  { sym: String.raw`H_{\text{kv}}`, name: 'KV 头数', desc: '传统 MHA 为 32 头；现代 GQA 共享后仅 8 头（省 75%！）。' },
  { sym: String.raw`d_h`, name: '单头维度', desc: '每个注意力头的向量宽度，本例 d_h = 128。' },
  { sym: String.raw`S`, name: '上下文总长度', desc: '提问 + 已生成回答的总 Token 数（4K～128K）。' },
  { sym: String.raw`b`, name: '每数占用字节', desc: 'FP16 / BF16 占 2 字节；INT8 量化后可压到 1 字节。' },
];
const KV_VRAM_OPS = [
  { expr: String.raw`H_{\text{kv}}: 32 \to 8`, desc: '对比下方切换按钮：128K 长上下文时，GQA 直接把 KV 显存压成 MHA 的 1/4（省下几十 GB 显存！）。' },
];

const STEPS = [
  {
    short: 'Prefill 预填',
    takeaway: '提问后那零点几秒停顿是 Prefill：模型一次性读完提问并把 K/V 写进显存笔记本（KV Cache）。',
    title: '1. Prefill（预填）阶段：一次性读完你的提问（4 个 Token），存好 KV Cache',
    desc: '历史笔记一旦写好，后面生成几百个字都不再重算这 4 个词。',
    guide: '先看当前拼接句子预览 → 再盯住下方流程图里 4 词并行写入 0～3 槽 KV Cache。',
  },
  {
    short: 'Decode 第 1 步',
    takeaway: '开启 KV Cache 后，Decode 每轮只需送入上一步刚吐的 1 行新词，历史槽位直接复用。',
    title: '2. Decode（解码）第 1 步：把上一步吐的“，”接回输入（仅 1 行！）',
    desc: '追加槽位 4 后吐出“适合”；可在主卡右上切换关闭缓存对比灾难现场。',
    guide: '对比左下“1 行新输入”与右下“槽位 0～3 绿色复用 + 槽位 4 红色新写入”。',
  },
  {
    short: 'Decode 第 2 步',
    takeaway: '缓存槽位只增不减：每吐 1 个新字，就复用前 t-1 槽并在末尾追加 1 槽。',
    title: '3. Decode（解码）第 2 步：把“适合”接回输入，KV Cache 长到 6 槽',
    desc: '本步仅算新词 Q [1, d]，扫描全部 6 个历史槽位后吐出“去”。',
    guide: '试着点「关闭 KV Cache」→ 看输入瞬间膨胀成 6 行全部重算。',
  },
  {
    short: 'Decode 第 3 步 · 卡带宽',
    takeaway: 'Decode 慢不是算不动，而是每吐 1 个字都要把几十 GB 权重搬一遍却只算 1 行（显存带宽瓶颈）。',
    title: '4. Decode 第 3 步：理解聊天为什么“一个字一个字慢吞吞地蹦”',
    desc: 'KV Cache 省掉了重复算历史，但搬运权重仍是单步最大耗时墙（第 7 章拆透）。',
    guide: '看完主图后直接滚动到下方 KV Cache 显存估算器，试切 128K + MHA vs GQA。',
  },
  {
    short: '何时停止 <EOS>',
    takeaway: '词典里藏着隐形控制符 <EOS>：模型觉得话说完就把它排到第 1 名，外层程序立刻跳出循环。',
    title: '5. 模型怎么知道话已经说完了？—— 特殊的“隐形停止词” <EOS>',
    desc: '外层程序同时备有 max_tokens 与窗口上限两把“硬刹车”，防止无限复读。',
    guide: '看左侧 <EOS> 占比 94.2% → 再扫右侧 3 种停机条件对照表。',
  },
];

export default function KvCacheStage({ onStepVisited, onJumpChapter, globalExpanded }) {
  const uid = useId().replace(/:/g, '');
  const kvArrId = `kv-arr-${uid}`;
  const kvHotId = `kv-hot-${uid}`;

  const [step, setStep] = useState(0);
  const [useCache, setUseCache] = useState(true);
  const [ctxLen, setCtxLen] = useState(32768);
  const [kvMode, setKvMode] = useState('gqa');

  useEffect(() => {
    if (step === STEPS.length - 1 && onStepVisited) onStepVisited();
  }, [step, onStepVisited]);

  const handleStep = (nextOrFn) => {
    setStep((prev) => (typeof nextOrFn === 'function' ? nextOrFn(prev) : nextOrFn));
  };

  const isEosStep = step === 4;
  const cacheSlots =
    step <= 3
      ? [...PROMPT, ...GENERATED.slice(0, step)]
      : [...PROMPT, ...GENERATED, '。'];

  const activeInput =
    step === 0 ? PROMPT : isEosStep ? ['。'] : [GENERATED[step - 1]];
  const outputToken = step <= 3 ? GENERATED[step] : '<EOS>';

  const stats = useCache
    ? {
        computed: cacheSlots.length,
        reused:
          step === 0
            ? 0
            : Array.from({ length: Math.min(step, 3) }, (_, i) => 4 + i).reduce((a, b) => a + b, 0) +
              (isEosStep ? 8 : 0),
      }
    : {
        computed: Array.from({ length: Math.min(step, 3) + 1 }, (_, i) => 4 + i).reduce((a, b) => a + b, 0) +
          (isEosStep ? 9 : 0),
        reused: 0,
      };

  const shapes = isEosStep
    ? [
        { label: '阶段: 停机判定', tone: 'hot' },
        { label: '输入: “。” [1, d]', tone: 'q' },
        { label: '输出: <EOS> → 跳出循环', tone: 'kv' },
      ]
    : step === 0
      ? [
          { label: '阶段: Prefill', tone: 'q' },
          { label: '输入: [4, d] (整段提问)', tone: 'q' },
          { label: useCache ? 'KV Cache: 写入 4 槽' : 'KV Cache: 已关闭', tone: useCache ? 'kv' : 'hot' },
        ]
      : useCache
        ? [
            { label: '阶段: Decode (w=1)', tone: 'hot' },
            { label: '输入: [1, d] (仅 1 行)', tone: 'q' },
            { label: `KV Cache: ${cacheSlots.length} 槽`, tone: 'kv' },
          ]
        : [
            { label: '阶段: 无缓存全量重算', tone: 'hot' },
            { label: `输入: [${cacheSlots.length}, d] (全部重算!)`, tone: 'hot' },
            { label: 'KV Cache: 已关闭 (0 复用)', tone: 'hot' },
          ];

  // Interactive KV Cache VRAM Estimator (32 layers, d_head=128, FP16=2 bytes)
  const kvHeads = kvMode === 'mha' ? 32 : 8;
  const vramBytes = 2 * 32 * kvHeads * 128 * ctxLen * 2;
  const vramGB = vramBytes / (1024 * 1024 * 1024);

  const generatedSoFar = isEosStep ? [...GENERATED, '。'] : GENERATED.slice(0, step);

  const ch5FlowSequence = isEosStep
    ? [
        { id: 'decode_loop', extra: [], label: '停机判定 ①：把句末 “。” [1, d] 送回入口做最后一轮 Decode' },
        { id: 'tokenize', extra: [], label: '停机判定 ②：查 “。” 词向量 [1, d]' },
        { id: 'rmsnorm', extra: [], label: '停机判定 ③：走完 Transformer 各层 RMSNorm' },
        { id: 'attention', extra: ['kvcache'], label: '停机判定 ④：结合历史 8 槽 KV Cache，感知整句话已经说完整' },
        { id: 'residual', extra: [], label: '停机判定 ⑤：残差直通相加 (+x)' },
        { id: 'ffn', extra: [], label: '停机判定 ⑥：FFN 综合判断语义已收尾' },
        { id: 'lmhead', extra: [], label: '停机判定 ⑦：LM Head 给特殊停止词 <EOS> 打出 94.2% 排第 1！' },
        { id: 'output', extra: [], label: '停机判定 ⑧：输出 <EOS> → 外层程序立刻跳出循环，不再回环！' },
      ]
    : step === 0
      ? [
          { id: 'input', extra: [], label: 'Prefill ①：一次送入整段提问 “今天天气真好” [4, d]' },
          { id: 'tokenize', extra: [], label: 'Prefill ②：4 个词并行查词向量 + RoPE 位置编码' },
          { id: 'rmsnorm', extra: [], label: 'Prefill ③：进入 32~80 层 Transformer，先做 RMSNorm' },
          {
            id: 'attention',
            extra: ['kvcache'],
            label: useCache
              ? 'Prefill ④：自注意力并行计算，并把 4 个词的 K/V 写入 KV Cache（0~3 槽）'
              : 'Prefill ④：自注意力并行计算（已关闭缓存，算完直接丢弃 K/V）',
          },
          { id: 'residual', extra: [], label: 'Prefill ⑤：残差直通相加 (+x)' },
          { id: 'ffn', extra: [], label: 'Prefill ⑥：FFN 前馈层闭门思考 + 残差，逐层堆叠' },
          { id: 'lmhead', extra: [], label: 'Prefill ⑦：LM Head 取最后一行打分，选出第 1 个新词' },
          { id: 'output', extra: [], label: 'Prefill ⑧：吐出第 1 个新字 “，”' },
          { id: 'decode_loop', extra: [], label: 'Prefill ⑨：把 “，” 拼回末尾，正式进入 Decode 第 1 步！' },
        ]
      : [
          {
            id: 'decode_loop',
            extra: [],
            label: useCache
              ? `Decode ${step} ①：上一步吐出的 “${activeInput[0]}” 经回环送回入口（仅 1 行！）`
              : `Decode ${step} ①：无缓存！被迫把全部 ${cacheSlots.length} 个词重新送回入口！`,
          },
          {
            id: 'tokenize',
            extra: [],
            label: useCache
              ? `Decode ${step} ②：仅查 “${activeInput[0]}” 1 行词向量 [1, d]`
              : `Decode ${step} ②：重算全部 ${cacheSlots.length} 行词向量 [${cacheSlots.length}, d]`,
          },
          { id: 'rmsnorm', extra: [], label: `Decode ${step} ③：经过全部 32~80 层 Transformer · RMSNorm` },
          {
            id: 'attention',
            extra: ['kvcache'],
            label: useCache
              ? `Decode ${step} ④：仅算新词 Q [1, d]，直接复用历史 ${cacheSlots.length - 1} 槽 KV 并追加 1 槽`
              : `Decode ${step} ④：0 槽复用，全部 ${cacheSlots.length} 个词的 K/V 推倒重算！`,
          },
          { id: 'residual', extra: [], label: `Decode ${step} ⑤：残差直通相加 (+x)` },
          { id: 'ffn', extra: [], label: `Decode ${step} ⑥：搬运整套模型权重执行 FFN（内存带宽瓶颈在此！）` },
          { id: 'lmhead', extra: [], label: `Decode ${step} ⑦：LM Head 对词表打分，选出下一个词` },
          { id: 'output', extra: [], label: `Decode ${step} ⑧：吐出新词 “${outputToken}”` },
          { id: 'decode_loop', extra: [], label: `Decode ${step} ⑨：每吐 1 个字就完整走完一圈！把 “${outputToken}” 接回下一轮` },
        ];

  return (
    <div>
      <StepControls
        steps={STEPS}
        stepIndex={step}
        onStepChange={handleStep}
        shapes={shapes}
        pipelineNodes={step === 0 ? ['kvcache', 'attention'] : isEosStep ? ['lmhead', 'decode_loop'] : ['kvcache', 'decode_loop', 'attention']}
        pipelineNote={`自注意力循环与停机：${STEPS[step].title}`}
        onJumpChapter={onJumpChapter}
        globalExpanded={globalExpanded}
        animateFlow
        flowSequence={ch5FlowSequence}
        flowKey={`ch5-${step}-${useCache}`}
        flowInputText="“今天天气真好”"
        flowOutputToken={isEosStep ? '<EOS>' : `“${outputToken}”`}
      >
        {/* Slim 1-line live concatenated sentence preview (duplicate RELAY button bar removed) */}
        <div
          style={{
            padding: '8px 12px',
            marginBottom: 12,
            background: 'var(--surface)',
            border: '1px solid var(--border)',
            fontSize: 13,
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: '4px 6px',
          }}
        >
          <span style={{ color: 'var(--ink-subtle)', fontSize: 12 }}>当前拼接句子：</span>
          <span>
            <strong>{PROMPT.join('')}</strong>
            {generatedSoFar.map((g, i) => (
              <span
                key={i}
                style={{
                  display: 'inline-block',
                  marginLeft: 2,
                  padding: '0 4px',
                  borderRadius: 4,
                  background: 'var(--kv-bg)',
                  color: 'var(--kv-color)',
                  fontWeight: 700,
                }}
              >
                {g}
              </span>
            ))}
          </span>
          <span
            style={{
              display: 'inline-block',
              marginLeft: 4,
              padding: '0 7px',
              borderRadius: 4,
              fontSize: 11.5,
              fontWeight: 700,
              border: `1px dashed ${isEosStep ? 'var(--ok-color)' : 'var(--hot-color)'}`,
              background: isEosStep ? 'var(--ok-bg)' : 'var(--hot-bg)',
              color: isEosStep ? 'var(--ok-color)' : 'var(--hot-color)',
            }}
          >
            {isEosStep ? '本步吐 <EOS>（循环结束）' : `本步新吐：“${outputToken}”`}
          </span>
        </div>

        {!isEosStep ? (
          <>
            {/* Local Prefill vs Decode SVG Diagram with KV Cache toggle tucked inside header */}
            <div className="svg-diagram-box" style={{ marginBottom: 12 }}>
              <div className="panel-title" style={{ marginBottom: 8 }}>
                <span>
                  {step === 0
                    ? 'Prefill 并行预填（一次读完 4 词并写入 KV Cache）'
                    : useCache
                      ? `Decode 复用模式（仅送 1 行新词扫描 ${cacheSlots.length} 槽）`
                      : `无缓存灾难模式（每吐 1 字重算全部 ${cacheSlots.length} 行）`}
                </span>
                <div className="sub-toolbar" style={{ marginBottom: 0 }}>
                  <button
                    type="button"
                    className={`seg-btn ${useCache ? 'active' : ''}`}
                    onClick={() => setUseCache(true)}
                  >
                    开启 KV Cache
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${!useCache ? 'active' : ''}`}
                    onClick={() => setUseCache(false)}
                  >
                    关闭缓存（全重算）
                  </button>
                </div>
              </div>
              <div className="global-pipeline-scroll">
                <svg viewBox="0 0 740 124" className="local-svg-wide" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  <defs>
                    <marker id={kvArrId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4fd1c5" />
                    </marker>
                    <marker id={kvHotId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#d4735e" />
                    </marker>
                  </defs>

                  {step === 0 ? (
                    <>
                      <g>
                        <rect x="16" y="22" width="166" height="80" rx="10" fill="#131c2b" stroke="#7ab3f8" strokeWidth="1.6" />
                        <text x="99" y="50" textAnchor="middle" fontSize="12" fontWeight="700" fill="#7ab3f8">整段提问 [4, d]</text>
                        <text x="99" y="70" textAnchor="middle" fontSize="11" fill="#a19f9a">“今天 / 天气 / 真 / 好”</text>
                        <text x="99" y="88" textAnchor="middle" fontSize="10" fill="#7ab3f8">GPU 并行算完 4 行</text>
                      </g>

                      <line x1="182" y1="62" x2="238" y2="62" stroke="#4fd1c5" strokeWidth="1.8" markerEnd={`url(#${kvArrId})`} />

                      <g>
                        <rect x="242" y="22" width="236" height="80" rx="10" fill="#0f2222" stroke="#4fd1c5" strokeWidth="1.8" />
                        <text x="360" y="48" textAnchor="middle" fontSize="12" fontWeight="700" fill="#4fd1c5">写入 KV Cache（0~3 槽）</text>
                        <text x="360" y="69" textAnchor="middle" fontSize="10.5" fill="#7dbdb6">把这 4 个词的 K、V 存进显存</text>
                        <text x="360" y="87" textAnchor="middle" fontSize="10" fill="#4fd1c5">后续生成再也不用重算它们！</text>
                      </g>

                      <line x1="478" y1="62" x2="534" y2="62" stroke="#4fd1c5" strokeWidth="1.8" markerEnd={`url(#${kvArrId})`} />

                      <g>
                        <rect x="538" y="30" width="186" height="64" rx="10" fill="#102217" stroke="#63d48c" strokeWidth="1.6" />
                        <text x="631" y="55" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#63d48c">吐出第 1 个新字</text>
                        <text x="631" y="77" textAnchor="middle" fontSize="15" fontWeight="800" fill="#89c29e">“{outputToken}”</text>
                      </g>
                    </>
                  ) : useCache ? (
                    <>
                      <g>
                        <rect x="14" y="24" width="152" height="76" rx="10" fill="#131c2b" stroke="#7ab3f8" strokeWidth="1.8" />
                        <text x="90" y="50" textAnchor="middle" fontSize="12" fontWeight="700" fill="#7ab3f8">新输入仅 1 行</text>
                        <text x="90" y="70" textAnchor="middle" fontSize="12.5" fontWeight="800" fill="#f2efe9">“{activeInput[0]}”</text>
                        <text x="90" y="88" textAnchor="middle" fontSize="10" fill="#7ab3f8">Q_new: [1, d]</text>
                      </g>

                      <line x1="166" y1="62" x2="220" y2="62" stroke="#4fd1c5" strokeWidth="1.8" markerEnd={`url(#${kvArrId})`} />

                      <g>
                        <rect x="224" y="16" width="276" height="92" rx="10" fill="#0f2222" stroke="#4fd1c5" strokeWidth="1.8" />
                        <text x="362" y="41" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#4fd1c5">
                          Q_new [1, d] × K_cacheᵀ [d, {cacheSlots.length}] → [1, {cacheSlots.length}]
                        </text>
                        <text x="362" y="62" textAnchor="middle" fontSize="11" fill="#7dbdb6">
                          历史 {cacheSlots.length - 1} 槽直接复用，仅把新词 K/V 追加到末尾
                        </text>
                        <text x="362" y="84" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#4fd1c5">
                          Weights [1, {cacheSlots.length}] × V_cache [{cacheSlots.length}, d] → [1, d]
                        </text>
                      </g>

                      <line x1="500" y1="62" x2="546" y2="62" stroke="#4fd1c5" strokeWidth="1.8" markerEnd={`url(#${kvArrId})`} />

                      <g>
                        <rect x="550" y="30" width="174" height="64" rx="10" fill="#102217" stroke="#63d48c" strokeWidth="1.6" />
                        <text x="637" y="55" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#63d48c">吐出下 1 个字</text>
                        <text x="637" y="77" textAnchor="middle" fontSize="15" fontWeight="800" fill="#89c29e">“{outputToken}”</text>
                      </g>
                    </>
                  ) : (
                    <>
                      <g>
                        <rect x="14" y="20" width="206" height="84" rx="10" fill="#261614" stroke="#d4735e" strokeWidth="1.8" />
                        <text x="117" y="45" textAnchor="middle" fontSize="12" fontWeight="700" fill="#d4735e">
                          无缓存：全部 {cacheSlots.length} 行重算！
                        </text>
                        <text x="117" y="66" textAnchor="middle" fontSize="10.5" fill="#c98c7e">
                          [{cacheSlots.join(' / ')}]
                        </text>
                        <text x="117" y="88" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#d4735e">
                          输入膨胀成 [{cacheSlots.length}, d]
                        </text>
                      </g>

                      <line x1="220" y1="62" x2="274" y2="62" stroke="#d4735e" strokeWidth="1.8" markerEnd={`url(#${kvHotId})`} />

                      <g>
                        <rect x="278" y="20" width="242" height="84" rx="10" fill="#261614" stroke="#7a3f34" strokeDasharray="5 3" strokeWidth="1.6" />
                        <text x="399" y="47" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#d4735e">
                          0 个历史槽位可复用
                        </text>
                        <text x="399" y="68" textAnchor="middle" fontSize="10.5" fill="#c98c7e">
                          刚才算过的 K、V 全被丢掉，下步又要重算
                        </text>
                        <text x="399" y="88" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#d4735e">
                          对话越长，计算量呈 O(N²) 暴增！
                        </text>
                      </g>

                      <line x1="520" y1="62" x2="556" y2="62" stroke="#d4735e" strokeWidth="1.8" markerEnd={`url(#${kvHotId})`} />

                      <g>
                        <rect x="560" y="30" width="164" height="64" rx="10" fill="#102217" stroke="#63d48c" strokeWidth="1.6" />
                        <text x="642" y="55" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#63d48c">勉强吐出新字</text>
                        <text x="642" y="77" textAnchor="middle" fontSize="15" fontWeight="800" fill="#89c29e">“{outputToken}”</text>
                      </g>
                    </>
                  )}
                </svg>
              </div>
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>本步喂给模型的输入矩阵</span>
                  <span className={`shape-badge ${step === 0 ? 'q' : !useCache ? 'hot' : 'q'}`}>
                    {useCache ? `${activeInput.length} 行` : `${cacheSlots.length} 行（未开启缓存！）`}
                  </span>
                </div>

                <div className="matrix-grid">
                  {(useCache ? activeInput : cacheSlots).map((tok, idx) => (
                    <div
                      key={`${tok}-${idx}`}
                      className={`matrix-row ${!useCache && step > 0 ? 'hot-row' : 'q-row active'} anim-pop`}
                    >
                      <span className="row-label">
                        {step === 0 ? `提问 ${idx}` : useCache ? '最新词' : `重算 ${idx}`}
                      </span>
                      <div className="vec-cells">
                        <span className={`vec-cell ${!useCache && step > 0 ? 'hot' : 'q'}`} style={{ fontWeight: 700 }}>
                          “{tok}” → Q 向量
                        </span>
                      </div>
                    </div>
                  ))}
                </div>

                <div
                  style={{
                    marginTop: 14,
                    padding: '10px 12px',
                    borderRadius: 10,
                    background: 'var(--ok-bg)',
                    border: '1px solid var(--ok-border)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    transition: 'all 0.25s ease',
                  }}
                >
                  <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--ok-color)' }}>
                    本步模型吐出的下一个词：
                  </span>
                  <span style={{ fontSize: 18, fontWeight: 800, color: 'var(--ink)' }}>
                    “{outputToken}”
                  </span>
                </div>

                <div className="callout-strip">
                  <strong>累计统计（到当前步）：</strong>
                  新计算了 <strong>{stats.computed}</strong> 份 KV 向量，直接复用了{' '}
                  <strong style={{ color: useCache ? 'var(--kv-color)' : 'var(--hot-color)' }}>
                    {stats.reused}
                  </strong>{' '}
                  次历史 KV。
                  {!useCache && ' 关闭 KV Cache 时复用数为 0，聊得越长算得越慢！'}
                </div>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>显存中的 KV Cache（历史笔记本）</span>
                  <span className={`shape-badge ${useCache ? 'kv' : 'hot'}`}>
                    {useCache ? `长度 = ${cacheSlots.length} 槽` : '已关闭（0 槽复用）'}
                  </span>
                </div>

                <div className="kv-slots-grid" style={{ marginBottom: 14 }}>
                  {cacheSlots.map((tok, i) => {
                    const isNew = useCache && (step === 0 || i === cacheSlots.length - 1);
                    const noCacheMode = !useCache;
                    return (
                      <div
                        key={`slot-${i}`}
                        className="anim-pop"
                        style={{
                          padding: '8px 6px',
                          borderRadius: 9,
                          textAlign: 'center',
                          border: noCacheMode
                            ? '1.5px dashed var(--hot-color)'
                            : isNew
                              ? '2px solid var(--hot-color)'
                              : '1px solid var(--kv-border)',
                          background: noCacheMode || isNew ? 'var(--hot-bg)' : 'var(--kv-bg)',
                        }}
                      >
                        <div className="mono" style={{ fontSize: 10.5, color: 'var(--ink-subtle)' }}>
                          槽位 {i}
                        </div>
                        <div style={{ fontSize: 15, fontWeight: 700, margin: '2px 0' }}>“{tok}”</div>
                        <div
                          className="mono"
                          style={{
                            fontSize: 10.5,
                            color: noCacheMode || isNew ? 'var(--hot-color)' : 'var(--kv-color)',
                            fontWeight: 700,
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {noCacheMode ? '无缓存·重算' : isNew ? '本步新写入' : '直接复用'}
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div
                  style={{
                    padding: 12,
                    borderRadius: 10,
                    background: '#211b10',
                    border: '1px solid var(--v-border)',
                    fontSize: 13,
                    color: 'var(--ink-muted)',
                  }}
                >
                  <div style={{ fontWeight: 700, color: 'var(--v-color)', marginBottom: 4 }}>
                    为什么说 Decode 阶段被“显存带宽（Memory-Bound）”卡住了？
                  </div>
                  每生成 1 个字，GPU 都必须把 <strong>几十 GB 的模型权重</strong> 从显存搬运一遍，结果却只算{' '}
                  <strong>1 行</strong>（<code>w=1</code>）！好比为了批改 1 道填空题，每次都把整套 5 公斤的百科全书搬上桌子。
                </div>
              </div>
            </div>

            {/* Prefill vs Decode Comparison Table */}
            <div className="panel-card" style={{ marginTop: 12 }}>
              <div className="panel-title">
                <span>Prefill vs Decode 一眼对照表</span>
                <span className="shape-badge q">{step === 0 ? '当前：Prefill' : '当前：Decode'}</span>
              </div>
              <div className="data-table-wrap" style={{ marginTop: 0 }}>
                <table className="data-table cols-3" aria-label="Prefill vs Decode 对照表">
                  <thead>
                    <tr>
                      <th style={{ width: '20%' }}>对比维度</th>
                      <th style={{ width: '40%' }}>Prefill（预填期）</th>
                      <th style={{ width: '40%' }}>Decode（逐字解码期）</th>
                    </tr>
                  </thead>
                  <tbody>
                    {PREFILL_DECODE_ROWS.map((r) => (
                      <tr key={r.dim}>
                        <td><strong>{r.dim}</strong></td>
                        <td>{r.prefill}</td>
                        <td>{r.decode}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">KV Cache 为什么能直接复用，不会影响最终答案？</h4>
                <div className="explain-card-body">
                  <p>
                    回顾第 3 章的<strong>因果掩码</strong>：前面已经出现的词永远看不见后面新生成的词。所以“今天”“天气”在算完之后，它们的 K 和 V 向量无论后面再接多少个字都<strong>绝对不会改变</strong>，存进显存反复查表就能算出分毫不差的数学结果。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-hot">
                <h4 className="explain-card-title">既然省了计算，为什么对话越长还是越容易爆显存？</h4>
                <div className="explain-card-body">
                  <p>
                    天下没有免费的午餐：KV Cache 本质上是<strong>用显存空间换计算时间</strong>。对话拉长到 32K～128K 时，缓存笔记本会迅速膨胀到几 GB 甚至几十 GB——这就是下面估算器里 GQA 如此关键的原因。
                  </p>
                </div>
              </div>
            </div>

            {/* Interactive KV Cache VRAM Estimator + KaTeX Proof */}
            <MathDeepDive title="Decode 增量公式全解 + 交互式 KV Cache 显存估算器" badge="公式 + 显存" defaultOpen>
              <FormulaCard
                title="① 增量 Decode 注意力方程"
                tex={DECODE_ATTN_TEX}
                tone="kv"
                caption="只需算新词 1 行查询 q_t，去扫描显存里缓存的历史 K/V。"
                symbols={DECODE_ATTN_SYMBOLS}
                ops={DECODE_ATTN_OPS}
              />

              <div
                style={{
                  marginTop: 12,
                  padding: 12,
                  background: 'var(--kv-bg)',
                  border: '1px solid var(--kv-border)',
                }}
              >
                <div className="panel-title" style={{ marginBottom: 6 }}>
                  <span style={{ color: 'var(--kv-color)' }}>② KV Cache 显存估算器（4K–128K × MHA vs GQA）</span>
                  <span className={`shape-badge ${vramGB > 16 ? 'hot' : 'kv'}`}>
                    当前 {vramGB.toFixed(2)} GB
                  </span>
                </div>
                <p style={{ margin: '0 0 8px', fontSize: 12, color: 'var(--ink-muted)' }}>
                  读表指引：试切 <strong>128K Token</strong>，对比传统 MHA 与现代 GQA 如何把显存压成原来的 1/4。
                </p>
                <div className="sub-toolbar" style={{ marginBottom: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 600 }}>上下文长度：</span>
                  {[4096, 16384, 32768, 65536, 131072].map((len) => (
                    <button
                      key={len}
                      type="button"
                      className={`seg-btn ${ctxLen === len ? 'active' : ''}`}
                      onClick={() => setCtxLen(len)}
                    >
                      {len / 1024}K
                    </button>
                  ))}
                </div>
                <div className="sub-toolbar" style={{ marginBottom: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 600 }}>缓存架构：</span>
                  <button
                    type="button"
                    className={`seg-btn ${kvMode === 'mha' ? 'active' : ''}`}
                    onClick={() => setKvMode('mha')}
                  >
                    传统 MHA（32 头 KV）
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${kvMode === 'gqa' ? 'active' : ''}`}
                    onClick={() => setKvMode('gqa')}
                  >
                    现代 GQA（8 头 KV · 省 75%）
                  </button>
                </div>

                <FormulaCard
                  tex={KV_VRAM_TEX}
                  tone={vramGB > 16 ? 'hot' : 'kv'}
                  symbols={KV_VRAM_SYMBOLS}
                  ops={KV_VRAM_OPS}
                  liveText={`当前代入：2 × 32 × ${kvHeads} × 128 × ${ctxLen.toLocaleString()} × 2 字节 = ${vramGB.toFixed(2)} GB${vramGB > 16 ? '（单卡 16/24GB 已吃紧！）' : ''}`}
                />
              </div>
            </MathDeepDive>
          </>
        ) : (
          /* STEP 4: Dedicated EOS Stopping Condition View */
          <div className="anim-pop">
            <div className="grid-2" style={{ alignItems: 'start' }}>
              <div className="panel-card">
                <div className="panel-title">
                  <span>最后一步 LM Head 打分：模型主动吐出 &lt;EOS&gt;</span>
                  <span className="shape-badge hot">停机信号触发</span>
                </div>
                <div
                  style={{
                    padding: '7px 10px',
                    borderRadius: 8,
                    background: 'var(--q-bg)',
                    border: '1px solid var(--q-border)',
                    fontSize: 12.5,
                    marginBottom: 12,
                  }}
                >
                  <strong>当前输入（1 行）：</strong>“。”（整句 <strong>“今天天气真好，适合去郊游。”</strong> 已写完）
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
                  {EOS_CANDIDATES.map((c) => (
                    <div key={c.tok} style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span
                        className="mono"
                        style={{
                          minWidth: 118,
                          fontSize: 12,
                          fontWeight: 700,
                          color: c.isStop ? 'var(--ok-color)' : 'var(--ink-muted)',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {c.tok}
                      </span>
                      <div style={{ flex: 1, minWidth: 64, height: 18, borderRadius: 6, background: 'var(--surface-muted)', overflow: 'hidden' }}>
                        <div
                          style={{
                            width: `${Math.max(3, c.p)}%`,
                            height: '100%',
                            background: c.isStop ? 'var(--ok-color)' : 'var(--w-color)',
                          }}
                        />
                      </div>
                      <span className="mono" style={{ width: 46, textAlign: 'right', fontSize: 12, fontWeight: c.isStop ? 800 : 500 }}>
                        {c.p.toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>

                <div
                  style={{
                    marginTop: 12,
                    padding: '9px 12px',
                    borderRadius: 9,
                    background: 'var(--ok-bg)',
                    border: '1px solid var(--ok-border)',
                    color: '#89c29e',
                    fontSize: 12.5,
                    fontWeight: 700,
                  }}
                >
                  ✓ 命中特殊停止词 &lt;EOS&gt;（94.2%）！外层程序立刻跳出 Decode 循环，并把 &lt;EOS&gt; 隐藏不显示给用户。
                </div>
              </div>

              <div className="panel-card">
                <div className="panel-title">
                  <span>3 种停机条件对照表</span>
                  <span className="shape-badge kv">软收尾 + 双硬刹车</span>
                </div>
                <div className="data-table-wrap is-compact-nohint" style={{ marginTop: 0 }}>
                  <table className="data-table is-compact" aria-label="3 种停机条件对照表">
                    <thead>
                      <tr>
                        <th style={{ width: '32%' }}>停机条件</th>
                        <th>触发方式</th>
                        <th style={{ width: '30%' }}>作用</th>
                      </tr>
                    </thead>
                    <tbody>
                      {STOP_CONDITION_ROWS.map((r) => (
                        <tr key={r.kind}>
                          <td><strong>{r.kind}</strong></td>
                          <td>{r.trigger}</td>
                          <td>{r.note}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            <div className="explain-grid">
              <div className="explain-card tone-kv">
                <h4 className="explain-card-title">模型自己知道“要停了”吗？</h4>
                <div className="explain-card-body">
                  <p>
                    严格说，它没有人类意义上的“讲完感”，只是在训练阶段读过无数份结尾都贴着 <code>&lt;EOS&gt;</code> 的示范回答。于是当语境完整到适合收尾时，<code>&lt;EOS&gt;</code> 顺理成章拿到最高分。
                  </p>
                </div>
              </div>
              <div className="explain-card tone-v">
                <h4 className="explain-card-title">为什么有时候回答写到一半突然断掉了？</h4>
                <div className="explain-card-body">
                  <p>
                    通常不是模型不想写，而是撞上了右侧的<strong>硬刹车</strong>：要么达到接口设置的 <code>max_tokens</code> 输出上限，要么「提问 + 回答」总长度撞满了显存 KV Cache 的上下文窗口。
                  </p>
                </div>
              </div>
            </div>

            <MathDeepDive title="真实大模型里的 <EOS> 控制符对照表" badge="词表控制符" defaultOpen>
              <p style={{ marginTop: 0 }}>
                不同模型家族给这个“隐形句号”起了不同名字，本质都是词表里的一个普通整数 ID，不显示给用户：
              </p>
              <div className="data-table-wrap is-compact-nohint" style={{ marginTop: 6 }}>
                <table className="data-table is-compact mono" aria-label="各模型家族 EOS 词元">
                  <thead>
                    <tr>
                      <th style={{ width: '42%' }}>模型家族</th>
                      <th>常用结束词元（EOS）</th>
                    </tr>
                  </thead>
                  <tbody>
                    {EOS_FAMILY_ROWS.map((r) => (
                      <tr key={r.family}>
                        <td><strong>{r.family}</strong></td>
                        <td>{r.token}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </MathDeepDive>
          </div>
        )}
      </StepControls>
    </div>
  );
}
