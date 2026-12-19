import { useEffect, useId, useState } from 'react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';

const PROMPT = ['今天', '天气', '真', '好'];
const GENERATED = ['，', '适合', '去', '郊游'];

const RELAY_ITEMS = [
  { s: 0, tag: 'Prefill', detail: '喂 4 词 → 吐“，”' },
  { s: 1, tag: 'Decode 1', detail: '喂“，” → 吐“适合”' },
  { s: 2, tag: 'Decode 2', detail: '喂“适合” → 吐“去”' },
  { s: 3, tag: 'Decode 3', detail: '喂“去” → 吐“郊游”' },
  { s: 4, tag: '结束停机', detail: '喂“。” → 吐 <EOS>' },
];

const EOS_CANDIDATES = [
  { tok: '<EOS>（序列结束符）', p: 94.2, isStop: true },
  { tok: '不过', p: 3.1, isStop: false },
  { tok: '大家', p: 1.8, isStop: false },
  { tok: '而且', p: 0.9, isStop: false },
];

const STEPS = [
  {
    short: 'Prefill 预填',
    title: '1. Prefill（预填）阶段：一次性读完你的提问（4 个 Token），存好 KV Cache',
    desc: '这就是聊天时提问后那“零点几秒的停顿”：模型一次性处理整段提示词，把它们的 K 和 V 存进显存笔记本（KV Cache），并吐出第 1 个字“，”。',
  },
  {
    short: 'Decode 第 1 步',
    title: '2. Decode（解码）第 1 步：把上一步吐的“，”接回输入（仅 1 行！）',
    desc: '循环从这里开始！历史 4 个 Token 的 K/V 已躺在缓存里，不需要重算；本步只送入上一步刚吐出的“，”，追加槽位 4 后吐出“适合”。',
  },
  {
    short: 'Decode 第 2 步',
    title: '3. Decode（解码）第 2 步：把“适合”接回输入，KV Cache 长到 6 槽',
    desc: '重复同一个循环：本步只送入“适合”（Q: [1, d]），扫描全部 6 个历史槽位，追加槽位 5 后吐出第 3 个生成词“去”。',
  },
  {
    short: 'Decode 第 3 步 · 卡带宽',
    title: '4. Decode 第 3 步：理解聊天为什么“一个字一个字慢吞吞地蹦”',
    desc: '把“去”送进去吐出“郊游”。每吐 1 个字，GPU 都要把几十 GB 的模型权重全部从显存搬一遍却只算 1 行！点上方关闭 KV Cache 可对比没有缓存的灾难。',
  },
  {
    short: '何时停止 <EOS>',
    title: '5. 模型怎么知道话已经说完了？—— 特殊的“隐形停止词” <EOS>',
    desc: '词典里除了汉字和标点，还专门藏着一个“结束符号” <EOS>（End of Sequence）。一旦模型觉得回答已经完整，就会像接龙普通汉字一样把 <EOS> 排到第 1 名，外层程序看到它就立刻跳出 Decode 循环！',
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
      {!isEosStep && (
        <div className="sub-toolbar">
          <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink-muted)' }}>对照实验：</span>
          <button
            type="button"
            className={`seg-btn ${useCache ? 'active' : ''}`}
            onClick={() => setUseCache(true)}
          >
            开启 KV Cache（现代 LLM 标配）
          </button>
          <button
            type="button"
            className={`seg-btn ${!useCache ? 'active' : ''}`}
            onClick={() => setUseCache(false)}
          >
            关闭 KV Cache（每步全部重算）
          </button>
        </div>
      )}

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
        {/* Top Interactive Decode Relay Timeline (visible across all 5 steps) */}
        <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
          <div className="panel-title" style={{ marginBottom: 6 }}>
            <span>接力时间轴：每轮吐出的新词，就是下一轮唯一的 1 行输入</span>
            <span className="shape-badge kv">点击任意轮次跳转</span>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6, marginBottom: 8 }}>
            {RELAY_ITEMS.map((item, idx) => {
              const active = step === item.s;
              const passed = step > item.s;
              return (
                <div key={item.tag} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  {idx > 0 && <span style={{ color: 'var(--ink-subtle)', fontSize: 12 }}>→</span>}
                  <button
                    type="button"
                    onClick={() => handleStep(item.s)}
                    style={{
                      padding: '5px 9px',
                      borderRadius: 8,
                      cursor: 'pointer',
                      textAlign: 'left',
                      border: active
                        ? `2px solid ${item.s === 4 ? 'var(--hot-color)' : 'var(--q-color)'}`
                        : passed
                          ? '1px solid var(--kv-border)'
                          : '1px solid var(--border)',
                      background: active
                        ? item.s === 4 ? 'var(--hot-bg)' : 'var(--q-bg)'
                        : passed
                          ? 'var(--kv-bg)'
                          : 'var(--surface)',
                    }}
                  >
                    <div style={{ fontSize: 11, fontWeight: 800, color: active ? (item.s === 4 ? 'var(--hot-color)' : 'var(--q-color)') : passed ? 'var(--kv-color)' : 'var(--ink-muted)' }}>
                      {item.tag}
                    </div>
                    <div className="mono" style={{ fontSize: 10, color: 'var(--ink-subtle)', whiteSpace: 'nowrap' }}>
                      {item.detail}
                    </div>
                  </button>
                </div>
              );
            })}
          </div>

          <div
            style={{
              padding: '7px 10px',
              borderRadius: 8,
              background: 'var(--surface-muted)',
              border: '1px solid var(--border)',
              fontSize: 13,
            }}
          >
            <span style={{ color: 'var(--ink-subtle)', fontSize: 12 }}>当前拼接出的完整句子：</span>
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
            <span
              style={{
                display: 'inline-block',
                marginLeft: 4,
                padding: '0 6px',
                borderRadius: 5,
                fontSize: 12,
                fontWeight: 800,
                border: `1.5px dashed ${isEosStep ? 'var(--ok-color)' : 'var(--hot-color)'}`,
                background: isEosStep ? 'var(--ok-bg)' : 'var(--hot-bg)',
                color: isEosStep ? 'var(--ok-color)' : 'var(--hot-color)',
              }}
            >
              {isEosStep ? '本步吐 <EOS>（循环结束！）' : `本步新吐：“${outputToken}”`}
            </span>
          </div>
        </div>

        {!isEosStep ? (
          <>
            {/* Local Prefill vs Decode SVG Diagram */}
            <div className="svg-diagram-box" style={{ marginBottom: 14 }}>
              <div className="panel-title" style={{ marginBottom: 6 }}>
                <span>
                  局部流程图：
                  {step === 0
                    ? 'Prefill 并行预填（一次读完 4 个提问词并写入 KV Cache）'
                    : useCache
                      ? `Decode 复用模式（仅送入 1 行新词 Q[1,d] 扫描 ${cacheSlots.length} 个 KV 槽）`
                      : `无缓存灾难模式（每吐 1 个字，都要把全部 ${cacheSlots.length} 行重算一遍！）`}
                </span>
                <span className={`shape-badge ${step === 0 ? 'q' : useCache ? 'kv' : 'hot'}`}>
                  {step === 0 ? 'Prefill 并行期' : useCache ? 'Decode O(1) 增量' : '无缓存 O(N²) 爆炸'}
                </span>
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

            {/* Interactive KV Cache VRAM Estimator + Matrix Proof */}
            <MathDeepDive title="展开底层矩阵证明 + 交互式 KV Cache 显存估算器" badge="显存与 GQA 联动">
              <div className="formula-box" style={{ marginTop: 0 }}>
                为什么 Decode 只需要算新词的 1 行？因为历史 K/V 没有变，只需用新词的 Q 去扫描整本缓存：
                <br />
                Q_new [1, d] × K_cacheᵀ [d, L] = Scores [1, L] → Softmax → [1, L] × V_cache [L, d] = Output [1, d]
              </div>

              <div
                style={{
                  marginTop: 10,
                  padding: 12,
                  borderRadius: 10,
                  background: 'var(--kv-bg)',
                  border: '1px solid var(--kv-border)',
                }}
              >
                <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--kv-color)', marginBottom: 8 }}>
                  小实验：聊得越长显存越爆——看看第 3 章学的 GQA 怎么救场（以 32 层、FP16 模型为例）
                </div>
                <div className="sub-toolbar" style={{ marginBottom: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 600 }}>对话上下文长度：</span>
                  {[4096, 16384, 32768, 65536, 131072].map((len) => (
                    <button
                      key={len}
                      type="button"
                      className={`seg-btn ${ctxLen === len ? 'active' : ''}`}
                      onClick={() => setCtxLen(len)}
                    >
                      {len / 1024}K Token
                    </button>
                  ))}
                </div>
                <div className="sub-toolbar" style={{ marginBottom: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 600 }}>注意力缓存架构：</span>
                  <button
                    type="button"
                    className={`seg-btn ${kvMode === 'mha' ? 'active' : ''}`}
                    onClick={() => setKvMode('mha')}
                  >
                    传统 MHA（32 组 KV 头）
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${kvMode === 'gqa' ? 'active' : ''}`}
                    onClick={() => setKvMode('gqa')}
                  >
                    现代 GQA（8 组 KV 头 · 省 75%）
                  </button>
                </div>
                <div className="formula-box" style={{ marginBottom: 0, background: '#0f0f11' }}>
                  显存公式 = 2(K和V) × 32层 × {kvHeads}头 × 128维 × {ctxLen.toLocaleString()}长度 × 2字节(FP16) ={' '}
                  <strong style={{ color: vramGB > 16 ? 'var(--hot-color)' : 'var(--kv-color)' }}>
                    {vramGB.toFixed(2)} GB
                  </strong>
                  {vramGB > 16 && '（单张 16GB/24GB 显卡光缓存就已经吃紧！）'}
                </div>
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
                  <span>大模型停下来的 3 种机制</span>
                  <span className="shape-badge kv">软收尾 + 双硬刹车</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 9, fontSize: 13, color: 'var(--ink-muted)' }}>
                  <div style={{ padding: 10, borderRadius: 9, background: 'var(--ok-bg)', border: '1px solid var(--ok-border)' }}>
                    <strong style={{ color: 'var(--ok-color)' }}>1. 自然收尾：&lt;EOS&gt; 停止词（最常见）</strong>
                    <div style={{ marginTop: 3 }}>
                      训练时每一段完整回答的结尾都被贴上了 <code className="mono">&lt;EOS&gt;</code>，模型把“说完话就接一个 &lt;EOS&gt;”当成普通文字接龙学会了。
                    </div>
                  </div>
                  <div style={{ padding: 10, borderRadius: 9, background: 'var(--v-bg)', border: '1px solid var(--v-border)' }}>
                    <strong style={{ color: 'var(--v-color)' }}>2. 硬刹车 A：max_tokens（最大输出上限）</strong>
                    <div style={{ marginTop: 3 }}>
                      防止模型啰嗦或陷入复读死循环；生成字数一旦达到预设上限（比如 4096 字），外层程序强制喊停。
                    </div>
                  </div>
                  <div style={{ padding: 10, borderRadius: 9, background: 'var(--hot-bg)', border: '1px solid var(--hot-border)' }}>
                    <strong style={{ color: 'var(--hot-color)' }}>3. 硬刹车 B：Context Window（窗口塞满）</strong>
                    <div style={{ marginTop: 3 }}>
                      当「提问 + 回答」总长度撞上显存 KV Cache 的上限时，模型也必须强制终止。
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <MathDeepDive title="真实大模型里的 <EOS> 长什么样？" badge="词表控制符">
              <p style={{ marginTop: 0 }}>
                不同模型家族给这个“隐形句号”起了不同名字，但原理一模一样——都是词表里的一个普通整数 ID，不代表任何可见文字：
              </p>
              <div className="formula-box" style={{ marginBottom: 0 }}>
                GPT 系列：&lt;|endoftext|&gt; ｜ Llama 3：&lt;|eot_id|&gt; ｜ Qwen / DeepSeek：&lt;|im_end|&gt;
              </div>
            </MathDeepDive>
          </div>
        )}
      </StepControls>
    </div>
  );
}
