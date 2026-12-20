import { useEffect, useId, useState } from 'react';
import { Link2 } from 'lucide-react';
import StepControls from '../StepControls.jsx';
import MathDeepDive from '../MathDeepDive.jsx';
import { GlobalPipelineMap } from '../PipelineMap.jsx';

const SYS_STEPS = [
  {
    short: '1. 启动加载',
    title: '① 启动加载（只做 1 次）：模型权重从硬盘常驻到 GPU 显存',
    desc: '运行模型前，系统把量化权重（约 9 GB，以 14B Q4_K_M 为例）从 SSD 硬盘读进 CPU 内存，再经 PCIe 总线搬入 GPU 显存（HBM）。之后只要不关机，生成文字就再也不用读硬盘了。',
    llmStage: '① 底层基石 / 权重就绪',
    pipelineNodes: ['foundation'],
    flowPrimary: 'foundation',
    flowExtra: [],
    flowLabel: '① 启动加载：把 ~9 GB 冻结权重装入 GPU 显存（仅做 1 次）',
    activeNodes: ['ssd', 'ram', 'hbm_w'],
    activeEdges: ['ssd-ram', 'ram-hbm_w'],
    busTag: '启动期 PCIe 传输 ~9 GB（仅 1 次）',
    coreLine1: '核心空闲',
    coreLine2: '等待推理指令到来',
    path: 'SSD 硬盘 → CPU 内存 → PCIe → GPU 显存（冻结权重区）',
    delta: '权重文件（.gguf ≈ 9 GB）成为 GPU 显存里的只读权重矩阵 W。',
    cost: {
      spaceBig: '显存常驻 ~9 GB',
      spaceSub: '硬盘 ~9 GB → 内存 → GPU 显存，占 24 GB 显存约 38% 容量。',
      moveMs: 2000,
      moveLabel: '~2,000 ms',
      computeMs: 0,
      computeLabel: '0 ms',
      ratioText: '一次性加载',
      ratioEven: true,
      takeaway: '只在启动程序时等一次，之后吐几千个词都不再碰硬盘。',
    },
    shapes: [
      { label: '权重 W ≈ 9 GB', tone: 'tone-v' },
      { label: '仅加载 1 次', tone: 'tone-kv' },
    ],
  },
  {
    short: '2. 分词发令',
    title: '② 分词与发令：CPU 把 Token ID 经 PCIe 发往 GPU',
    desc: 'PCIe 在推理阶段只传极小的整数 ID（4 字节）。GPU 在显存里查词向量表，把它变成长度 d 的数字向量（矩阵形状 [1, d]）。',
    llmStage: '② 分词 & 词向量',
    pipelineNodes: ['tokenize'],
    flowPrimary: 'tokenize',
    flowExtra: ['input'],
    flowLabel: '② 分词 & 词向量：CPU 送入 1 个 Token ID → 矩阵 [1, d]',
    activeNodes: ['cpu', 'hbm_act'],
    activeEdges: ['cpu-hbm_act'],
    busTag: 'PCIe 仅传 4 字节 Token ID',
    coreLine1: '准备查表 Embedding',
    coreLine2: '将 ID 变为 [1, d] 向量',
    path: 'CPU 分词 → PCIe（1 个 ID）→ GPU 显存激活区',
    delta: '1 个整数 ID → 激活矩阵 [1, d]（矩阵里只占 1 行）。',
    cost: {
      spaceBig: 'PCIe 4 字节 · 激活 10 KB',
      spaceSub: '比一张微信表情包还要小很多，显存和带宽几乎感觉不到。',
      moveMs: 0.02,
      moveLabel: '~0.02 ms',
      computeMs: 0.02,
      computeLabel: '~0.02 ms',
      ratioText: '几乎零开销',
      ratioEven: true,
      takeaway: 'PCIe 总线在推理阶段完全不是瓶颈，真正慢的是后面的 GPU 显存公路。',
    },
    shapes: [
      { label: '1 Token ID', tone: 'tone-q' },
      { label: '激活 [1, d]', tone: 'tone-q' },
    ],
  },
  {
    short: '3. QKV 投影',
    title: '③ RMSNorm + QKV 投影搬权重：显存公路首次被权重“塞满”',
    desc: '每一层进入 Attention 之前，都要把 QKV 投影权重从 HBM 显存搬进芯片 SRAM 和计算核心，再乘以输入激活算出 Q、K、V。',
    llmStage: '④ RMSNorm + QKV 投影',
    pipelineNodes: ['rmsnorm'],
    flowPrimary: 'rmsnorm',
    flowExtra: [],
    flowLabel: '③ RMSNorm + QKV 投影：搬权重 ~2.1 GB 算 1 行 Q/K/V',
    activeNodes: ['hbm_w', 'hbm_act', 'sram', 'core'],
    activeEdges: ['hbm_w-sram', 'hbm_act-sram', 'sram-core'],
    busTag: 'HBM→核心 搬运 W_QKV（×40 层合计 ~2.1 GB）',
    coreLine1: '执行 QKV 矩阵-向量乘',
    coreLine2: '输出 1 行 Q / K / V 向量',
    path: 'HBM（W_QKV + [1,d]）→ 显存带宽公路 → SRAM → 计算核心',
    delta: '1 行输入激活与权重相乘，生成当前新词的 Q、K、V 向量。',
    cost: {
      spaceBig: '搬权重 ~2.1 GB · 激活 ~1.2 MB',
      spaceSub: '40 层合计要从显存公路搬约 2.1 GB 权重，中间激活只有约 1.2 MB。',
      moveMs: 2.7,
      moveLabel: '~2.70 ms',
      computeMs: 0.04,
      computeLabel: '~0.04 ms',
      ratioText: '搬运慢 ~68 倍',
      ratioEven: false,
      takeaway: '计算只要一眨眼（0.04 ms），搬权重却要 2.70 ms，核心绝大多数时间在干等！',
    },
    shapes: [
      { label: 'W_QKV ~2.1 GB', tone: 'tone-v' },
      { label: 'Q/K/V [1, d]', tone: 'tone-q' },
    ],
  },
  {
    short: '4. Attention/KV',
    title: '④ Attention 读写 KV Cache：搬全部历史记忆，写回新 K/V',
    desc: '计算核心把历史上所有 K、V 槽位从 HBM 显存读出来做注意力与 Softmax 计算，并把当前新词算出的 K/V 追加写回 HBM 的 KV Cache 末尾。',
    llmStage: '③ Self-Attention + ⑤ KV Cache',
    pipelineNodes: ['attention', 'kvcache'],
    flowPrimary: 'attention',
    flowExtra: ['kvcache'],
    flowLabel: '④ Self-Attention + KV Cache：读历史 KV ~0.8 GB，追加 1 槽',
    activeNodes: ['hbm_kv', 'sram', 'core'],
    activeEdges: ['hbm_kv-sram', 'sram-hbm_kv', 'sram-core'],
    busTag: '读历史 KV ~0.8 GB + 追加新槽',
    coreLine1: 'Self-Attention 与 Softmax',
    coreLine2: '用当前 Q 检索全部历史 K/V',
    path: 'HBM（全部历史 KV）⇄ 显存带宽公路 ⇄ SRAM ⇄ 计算核心',
    delta: '读取全部历史 K/V 计算加权语义，并在缓存末尾追加 1 槽新 K/V。',
    cost: {
      spaceBig: '读历史 KV ~0.8 GB · 新写 0.4 MB',
      spaceSub: '以 2,048 上下文、40 层合计估算；对话越长，要读的历史 KV 越大。',
      moveMs: 1.04,
      moveLabel: '~1.04 ms',
      computeMs: 0.03,
      computeLabel: '~0.03 ms',
      ratioText: '搬运慢 ~35 倍',
      ratioEven: false,
      takeaway: '读一遍历史 KV 只为了算 1 个新词，依然是典型的搬运远慢于计算。',
    },
    shapes: [
      { label: '读历史 KV ~0.8 GB', tone: 'tone-kv' },
      { label: '+1 槽新 KV', tone: 'tone-kv' },
    ],
  },
  {
    short: '5. FFN 搬权重',
    title: '⑤ FFN 搬运最大权重（核心带宽瓶颈！×40 层重复）',
    desc: 'FFN 权重占整个大模型约 2/3（14B 量化版约 6.1 GB）。这就是单步解码“搬 1 遍算 1 个词”最亏的地方——算力 90% 以上时间都在等数据过显存公路。',
    llmStage: '④ FFN 前馈层（×40 层）',
    pipelineNodes: ['ffn'],
    flowPrimary: 'ffn',
    flowExtra: [],
    flowLabel: '⑤ FFN（×40 层）：搬 ~6.1 GB 只算 1 行——最大带宽墙！',
    activeNodes: ['hbm_w', 'sram', 'core'],
    activeEdges: ['hbm_w-sram', 'sram-core', 'sram-hbm_act'],
    busTag: '★ 最大带宽墙！搬 ~6.1 GB FFN 权重',
    coreLine1: 'FFN 升维/降维矩阵乘',
    coreLine2: '同一份权重只算 1 行输入',
    path: 'HBM（FFN 权重 ~6.1 GB）→ 显存公路（768 GB/s）→ SRAM → 核心',
    delta: '搬 6.1 GB 权重只乘 1 行，核心瞬间算完就干等（Memory-Bound）。',
    cost: {
      spaceBig: '搬权重 ~6.1 GB（占全模型 2/3！）',
      spaceSub: '相当于每吐 1 个字，就要在 GPU 内部重搬一部高清电影。',
      moveMs: 7.94,
      moveLabel: '~7.94 ms',
      computeMs: 0.11,
      computeLabel: '~0.11 ms',
      ratioText: '搬运慢 ~72 倍!',
      ratioEven: false,
      takeaway: '全流程最大瓶颈：搬运花了 7.94 ms，真正做乘法只要 0.11 ms！',
    },
    shapes: [
      { label: '搬 ~6.1 GB → 算 1 行', tone: 'tone-hot' },
      { label: 'Memory-Bound', tone: 'tone-hot' },
    ],
  },
  {
    short: '6. LM Head 打分',
    title: '⑥ LM Head 词表打分：产出词表分数并回传新词 ID',
    desc: '穿过全部 Transformer 层后，把词表权重从 HBM 搬进核心做打分，得到每个候选词的 FP32 分数（Logits），选出新词 Token ID 后经 PCIe 回传给 CPU。',
    llmStage: '④ LM Head → 输出新词',
    pipelineNodes: ['lmhead'],
    flowPrimary: 'lmhead',
    flowExtra: ['output'],
    flowLabel: '⑥ LM Head → 输出新词：给整本词表打分，选出 1 个词',
    activeNodes: ['hbm_w', 'hbm_act', 'sram', 'core', 'cpu'],
    activeEdges: ['hbm_w-sram', 'sram-core', 'sram-hbm_act', 'hbm_act-cpu'],
    busTag: '搬词表权重 ~0.5 GB · 回传 4 字节 ID',
    coreLine1: '词表打分 + 选词采样',
    coreLine2: '产出 [1, V] 词表分数向量',
    path: 'HBM（词表权重）→ 核心 → 激活区（1 个 ID）→ PCIe → CPU',
    delta: '输出 1 份 100,352 维 FP32 分数，挑出 1 个最高分新词 ID 回传。',
    cost: {
      spaceBig: '词表权重 ~0.5 GB · 输出 0.4 MB',
      spaceSub: '算完选词后过 PCIe 回传给 CPU 的只是一个 4 字节整数 ID。',
      moveMs: 0.65,
      moveLabel: '~0.65 ms',
      computeMs: 0.02,
      computeLabel: '~0.02 ms',
      ratioText: '搬运慢 ~32 倍',
      ratioEven: false,
      takeaway: '最后一步依然是“搬词表权重”比“给 10 万个词打分”慢得多。',
    },
    shapes: [
      { label: '[1, 100352] FP32', tone: 'tone-w' },
      { label: '回传 1 个词', tone: 'tone-ok' },
    ],
  },
  {
    short: '7. Decode 回环',
    title: '⑦ Decode 自回归回环：检查 <EOS>，拼回新词进入下一轮',
    desc: 'CPU 收到新词 ID 后先判断是不是停止符 <EOS>；如果不是，就把这个词拼回上文末尾，通过 PCIe 通知 GPU 开始下一轮 Decode——再把第 3~6 步完整重搬一遍。',
    llmStage: '⑤ Decode 自回归循环',
    pipelineNodes: ['decode_loop', 'kvcache'],
    flowPrimary: 'decode_loop',
    flowExtra: ['kvcache'],
    flowLabel: '⑦ Decode 循环：不是 <EOS> 就拼回末尾开始下一轮',
    activeNodes: ['cpu', 'hbm_kv'],
    activeEdges: ['cpu-hbm_act'],
    busTag: 'PCIe 下发下一轮 Decode 指令',
    coreLine1: '检查停止符 <EOS>',
    coreLine2: '准备下一轮 Decode 循环',
    path: 'CPU 将新词拼回上文 → PCIe → 发起下一轮单步 Decode',
    delta: '每轮只前进 1 个词，历史 KV Cache 长度 +1，准备再次搬运权重。',
    cost: {
      spaceBig: '仅传控制指令 (~4 字节)',
      spaceSub: '调度本身几乎零开销，但每吐 1 个新词都要把前面第 3~6 步重跑一遍！',
      moveMs: 0.01,
      moveLabel: '~0.01 ms',
      computeMs: 0.01,
      computeLabel: '~0.01 ms',
      ratioText: '几乎零开销',
      ratioEven: true,
      takeaway: '回答 100 个字，就要把 ~9.5 GB 数据经显存公路来回搬运 100 遍。',
    },
    shapes: [
      { label: '每轮前进 1 词', tone: 'tone-kv' },
      { label: '遇 <EOS> 停机', tone: 'tone-ok' },
    ],
  },
];

export default function SystemHardwareStage({ onStepVisited, onJumpChapter }) {
  const uid = useId().replace(/:/g, '');
  const mDim = `sys-dim-${uid}`;
  const mBlue = `sys-blue-${uid}`;
  const mAmber = `sys-amber-${uid}`;
  const mTeal = `sys-teal-${uid}`;
  const mGreen = `sys-green-${uid}`;

  const [step, setStep] = useState(0);

  useEffect(() => {
    if (step === SYS_STEPS.length - 1 && onStepVisited) {
      onStepVisited();
    }
  }, [step, onStepVisited]);

  const curStep = SYS_STEPS[step] || SYS_STEPS[0];
  const curCost = curStep.cost;

  const isNode = (id) => curStep.activeNodes.includes(id);
  const isEdge = (id) => curStep.activeEdges.includes(id);

  const nodeBox = (id, baseFill, activeFill, baseStroke, activeStroke) => {
    const active = isNode(id);
    return {
      fill: active ? activeFill : baseFill,
      stroke: active ? activeStroke : baseStroke,
      strokeWidth: active ? 2.4 : 1.3,
      transition: 'all 0.22s ease',
    };
  };

  const edgeProps = (id, color, markerId, baseColor = '#3f3f46') => {
    const active = isEdge(id);
    return {
      stroke: active ? color : baseColor,
      strokeWidth: active ? 2.4 : 1.3,
      className: active ? 'sys-flow-line' : '',
      markerEnd: `url(#${active ? markerId : mDim})`,
      style: { transition: 'stroke 0.2s ease' },
    };
  };

  const isBusHot = step >= 2 && step <= 5;
  const activeBusColor = step === 4 ? '#d4735e' : '#eab354';

  const maxCostMs = Math.max(curCost.moveMs, curCost.computeMs, 0.01);
  const movePct = curCost.moveMs > 0 ? `${(curCost.moveMs / maxCostMs) * 100}%` : '0%';
  const computePct = curCost.computeMs > 0 ? `${(curCost.computeMs / maxCostMs) * 100}%` : '0%';

  return (
    <StepControls
      steps={SYS_STEPS}
      stepIndex={step}
      onStepChange={setStep}
      shapes={curStep.shapes}
      onJumpChapter={onJumpChapter}
    >
      <div className="sys-stage-topbar">
        <span className="sync-badge">
          <Link2 size={11} />
          <span>上下双图 1:1 同步中 · 步骤 {step + 1} / {SYS_STEPS.length}</span>
        </span>
        <span className="mono" style={{ fontSize: 11.5, color: 'var(--ink-subtle)' }}>
          示意参数：14B 量化模型（Q4_K_M）@ 24 GB GPU（768 GB/s 显存带宽）
        </span>
      </div>

      {/* Zero-gap stacked dual diagrams so BOTH animations fit in a single screen */}
      <div className="sys-dual-stack">
        <GlobalPipelineMap
          activeNodes={curStep.pipelineNodes}
          onSelectChapter={onJumpChapter}
          compact
          animateFlow
          flowSequence={[
            {
              id: curStep.flowPrimary,
              extra: curStep.flowExtra,
              label: curStep.flowLabel,
            },
          ]}
          flowKey={`ch7-${step}`}
          flowInputText="“真”"
          flowOutputToken={step === 6 ? '<EOS>?' : '“好”'}
        />

        {/* Standardized Full Computer System Architecture SVG */}
        <div className="sys-arch-scroll">
          <svg
            viewBox="0 0 1000 398"
            className="sys-arch-svg"
            role="img"
            aria-label="计算机系统全架构 LLM 7 步数据搬运动画图"
          >
            <defs>
              <marker id={mDim} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#52525b" />
              </marker>
              <marker id={mBlue} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7ab3f8" />
              </marker>
              <marker id={mAmber} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#eab354" />
              </marker>
              <marker id={mTeal} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4fd1c5" />
              </marker>
              <marker id={mGreen} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#63d48c" />
              </marker>
            </defs>

            {/* Left Region: Host */}
            <rect x="18" y="18" width="270" height="348" fill="#0f0f11" stroke="rgba(255,255,255,0.12)" strokeWidth="1.3" />
            <text x="32" y="39" fontSize="11" fontWeight="600" fill="#a19f9a" letterSpacing="1">
              HOST · 主机端（CPU + 内存 + 硬盘）
            </text>

            <rect x="34" y="54" width="238" height="76" rx="4" style={nodeBox('ssd', '#141417', '#182436', 'rgba(255,255,255,0.1)', '#7ab3f8')} />
            <text x="48" y="76" fontSize="13" fontWeight="600" fill="#f2efe9">SSD 硬盘</text>
            <text x="258" y="76" textAnchor="end" fontSize="10" fill="#6c6a66">慢 · 几 TB</text>
            <text x="48" y="96" fontSize="11" fill="#a19f9a">存放模型权重文件 (.gguf)</text>
            <text x="48" y="114" fontSize="10.5" fill="#7ab3f8">14B Q4_K_M ≈ 9 GB（仅启动读 1 次）</text>

            <line x1="153" y1="130" x2="153" y2="155" {...edgeProps('ssd-ram', '#7ab3f8', mBlue)} />
            <text x="163" y="147" fontSize="10" fill={isEdge('ssd-ram') ? '#7ab3f8' : '#6c6a66'}>启动加载</text>

            <rect x="34" y="158" width="238" height="82" rx="4" style={nodeBox('ram', '#141417', '#182436', 'rgba(255,255,255,0.1)', '#7ab3f8')} />
            <text x="48" y="180" fontSize="13" fontWeight="600" fill="#f2efe9">CPU 内存 (Host RAM)</text>
            <text x="258" y="180" textAnchor="end" fontSize="10" fill="#6c6a66">32~128 GB</text>
            <text x="48" y="201" fontSize="11" fill="#a19f9a">读取模型文件的中转站</text>
            <text x="48" y="220" fontSize="10.5" fill="#a19f9a">启动后权重拷贝进 GPU 显存</text>

            <line x1="153" y1="240" x2="153" y2="265" {...edgeProps('cpu-ram', '#7ab3f8', mBlue)} />

            <rect x="34" y="268" width="238" height="82" rx="4" style={nodeBox('cpu', '#141417', '#1b2940', 'rgba(255,255,255,0.1)', '#7ab3f8')} />
            <text x="48" y="290" fontSize="13" fontWeight="600" fill="#f2efe9">CPU 控制器</text>
            <text x="258" y="290" textAnchor="end" fontSize="10" fill="#6c6a66">调度中枢</text>
            <text x="48" y="311" fontSize="11" fill="#a19f9a">分词 · 控制循环 · 检查停止符 &lt;EOS&gt;</text>
            <text x="48" y="330" fontSize="10.5" fill={isNode('cpu') ? '#7ab3f8' : '#6c6a66'}>
              每轮只发 1 个 Token ID 给 GPU
            </text>

            {/* Middle Zone: PCIe Bus */}
            <rect x="304" y="54" width="52" height="296" fill="#121215" stroke="rgba(255,255,255,0.07)" strokeDasharray="4 4" />
            <text x="330" y="42" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#a19f9a">PCIe 总线</text>
            <text x="330" y="381" textAnchor="middle" fontSize="10" fill="#6c6a66">
              启动传大文件 · 推理仅传极小 ID 与控制指令
            </text>

            <line x1="272" y1="196" x2="399" y2="128" {...edgeProps('ram-hbm_w', '#7ab3f8', mBlue)} />
            <text x="330" y="150" textAnchor="middle" fontSize="9.5" fill={isEdge('ram-hbm_w') ? '#7ab3f8' : '#6c6a66'}>~9 GB</text>

            <line x1="272" y1="296" x2="399" y2="296" {...edgeProps('cpu-hbm_act', '#7ab3f8', mBlue)} />
            <text x="330" y="288" textAnchor="middle" fontSize="9.5" fill={isEdge('cpu-hbm_act') ? '#7ab3f8' : '#6c6a66'}>
              {step === 6 ? '下一轮' : '4 B ID'}
            </text>

            <line x1="402" y1="324" x2="275" y2="324" {...edgeProps('hbm_act-cpu', '#63d48c', mGreen)} />
            <text x="330" y="339" textAnchor="middle" fontSize="9.5" fill={isEdge('hbm_act-cpu') ? '#63d48c' : '#6c6a66'}>
              回传词 ID
            </text>

            {/* Right Region: GPU */}
            <rect x="372" y="18" width="610" height="348" fill="#0f0f11" stroke={isBusHot ? 'rgba(212,115,94,0.45)' : 'rgba(255,255,255,0.12)'} strokeWidth={isBusHot ? 1.8 : 1.3} />
            <text x="388" y="39" fontSize="11" fontWeight="600" fill={isBusHot ? '#d4735e' : '#a19f9a'} letterSpacing="1">
              GPU · 显卡端（如 24 GB RTX A5000）· 真正发生“搬运瓶颈”的地方
            </text>

            {/* GPU HBM */}
            <rect x="388" y="54" width="232" height="296" fill="#121214" stroke="rgba(255,255,255,0.12)" strokeWidth="1.2" />
            <text x="504" y="74" textAnchor="middle" fontSize="11" fontWeight="600" fill="#f2efe9">
              GPU 显存大仓库 (HBM / 24 GB)
            </text>

            <rect x="402" y="86" width="204" height="80" rx="4" style={nodeBox('hbm_w', '#17171a', '#241e12', 'rgba(255,255,255,0.1)', '#eab354')} />
            <text x="415" y="108" fontSize="12.5" fontWeight="600" fill="#eab354">冻结权重 W</text>
            <text x="593" y="108" textAnchor="end" fontSize="10" fill="#a19f9a">≈ 9 GB</text>
            <text x="415" y="128" fontSize="10.5" fill="#a19f9a">QKV 投影 · FFN (约占 2/3)</text>
            <text x="415" y="146" fontSize="10.5" fill="#a19f9a">LM Head 词表投影（只读）</text>

            <rect x="402" y="178" width="204" height="74" rx="4" style={nodeBox('hbm_kv', '#17171a', '#102424', 'rgba(255,255,255,0.1)', '#4fd1c5')} />
            <text x="415" y="200" fontSize="12.5" fontWeight="600" fill="#4fd1c5">KV Cache 历史记忆</text>
            <text x="415" y="220" fontSize="10.5" fill="#a19f9a">已算过的 K / V 显存槽位</text>
            <text x="415" y="238" fontSize="10" fill="#6c6a66">每轮读取历史 + 追加 1 槽</text>

            <rect x="402" y="264" width="204" height="72" rx="4" style={nodeBox('hbm_act', '#17171a', '#162235', 'rgba(255,255,255,0.1)', '#7ab3f8')} />
            <text x="415" y="286" fontSize="12.5" fontWeight="600" fill="#7ab3f8">中间激活 &amp; 输出区</text>
            <text x="415" y="306" fontSize="10.5" fill="#a19f9a">当前形状：[1, d]（仅 KB~MB）</text>
            <text x="415" y="324" fontSize="10" fill="#6c6a66">存放 Token ID / 分数结果</text>

            {/* Memory Bus */}
            <rect
              x="628"
              y="54"
              width="100"
              height="296"
              fill={isBusHot ? 'rgba(212,115,94,0.08)' : '#121215'}
              stroke={isBusHot ? 'rgba(212,115,94,0.45)' : 'rgba(255,255,255,0.07)'}
              strokeDasharray="4 4"
            />
            <text x="678" y="72" textAnchor="middle" fontSize="10.5" fontWeight="600" fill={isBusHot ? '#d4735e' : '#a19f9a'}>
              显存带宽公路
            </text>
            <text x="678" y="86" textAnchor="middle" fontSize="9.5" fill={isBusHot ? '#d4735e' : '#6c6a66'}>
              ~768 GB/s 带宽墙
            </text>

            <line x1="606" y1="126" x2="747" y2="126" {...edgeProps('hbm_w-sram', '#eab354', mAmber)} />
            <text x="678" y="118" textAnchor="middle" fontSize="9.5" fill={isEdge('hbm_w-sram') ? '#eab354' : '#6c6a66'}>
              {step === 4 ? '搬 ~6.1 GB!' : step === 2 ? '搬 ~2.1 GB' : step === 5 ? '搬 ~0.5 GB' : '搬权重 W'}
            </text>

            <line x1="606" y1="204" x2="747" y2="152" {...edgeProps('hbm_kv-sram', '#4fd1c5', mTeal)} />
            <text x="678" y="170" textAnchor="middle" fontSize="9.5" fill={isEdge('hbm_kv-sram') ? '#4fd1c5' : '#6c6a66'}>
              {step === 3 ? '读 ~0.8 GB' : '读历史 KV'}
            </text>

            <line x1="750" y1="164" x2="609" y2="226" {...edgeProps('sram-hbm_kv', '#4fd1c5', mTeal)} />
            <text x="678" y="213" textAnchor="middle" fontSize="9.5" fill={isEdge('sram-hbm_kv') ? '#4fd1c5' : '#6c6a66'}>写新 K/V</text>

            <line x1="606" y1="292" x2="747" y2="292" {...edgeProps('hbm_act-sram', '#7ab3f8', mBlue)} />
            <text x="678" y="284" textAnchor="middle" fontSize="9.5" fill={isEdge('hbm_act-sram') ? '#7ab3f8' : '#6c6a66'}>读激活</text>

            <line x1="750" y1="316" x2="609" y2="316" {...edgeProps('sram-hbm_act', '#63d48c', mGreen)} />
            <text x="678" y="330" textAnchor="middle" fontSize="9.5" fill={isEdge('sram-hbm_act') ? '#63d48c' : '#6c6a66'}>写输出</text>

            <text x="678" y="381" textAnchor="middle" fontSize="10.5" fontWeight="500" fill={isBusHot ? activeBusColor : '#6c6a66'}>
              {curStep.busTag}
            </text>

            {/* GPU On-Chip */}
            <rect x="736" y="54" width="230" height="296" fill="#121214" stroke="rgba(255,255,255,0.12)" strokeWidth="1.2" />
            <text x="851" y="74" textAnchor="middle" fontSize="11" fontWeight="600" fill="#f2efe9">
              GPU 芯片内部（极快 · 极小）
            </text>

            <rect x="750" y="86" width="202" height="86" rx="4" style={nodeBox('sram', '#17171a', '#241e12', 'rgba(255,255,255,0.1)', '#eab354')} />
            <text x="764" y="109" fontSize="12.5" fontWeight="600" fill="#f2efe9">L2 / 片上缓存 SRAM</text>
            <text x="764" y="130" fontSize="10.5" fill="#a19f9a">容量仅几十 MB · 寄存器</text>
            <text x="764" y="149" fontSize="10.5" fill={isNode('sram') ? '#eab354' : '#6c6a66'}>
              权重 / KV 切片高速暂存区
            </text>

            <line x1="851" y1="172" x2="851" y2="197" {...edgeProps('sram-core', '#63d48c', mGreen)} />

            <rect x="750" y="200" width="202" height="136" rx="4" style={nodeBox('core', '#17171a', '#102418', 'rgba(255,255,255,0.1)', '#63d48c')} />
            <text x="764" y="224" fontSize="12.5" fontWeight="600" fill={isNode('core') ? '#63d48c' : '#f2efe9'}>
              SM / Tensor Core
            </text>
            <text x="764" y="244" fontSize="10.5" fill="#a19f9a">矩阵乘法 &amp; Softmax</text>
            <line x1="764" y1="256" x2="938" y2="256" stroke="rgba(255,255,255,0.08)" />
            <text x="764" y="278" fontSize="11" fontWeight="600" fill={isNode('core') ? '#f2efe9' : '#6c6a66'}>
              {curStep.coreLine1}
            </text>
            <text x="764" y="298" fontSize="10.5" fill="#a19f9a">
              {curStep.coreLine2}
            </text>
            <text x="764" y="319" fontSize="10" fill="#d4735e">
              单步 Decode：每次只算 1 行
            </text>
          </svg>
        </div>
      </div>

      {/* 3-column data movement mapping */}
      <div className="sys-delta-grid">
        <div className="sys-delta-card is-accent">
          <div className="cost-label" style={{ color: 'var(--accent)' }}>对应上方总流程图环节</div>
          <div style={{ fontSize: 13.5, fontWeight: 500, color: 'var(--ink)', marginTop: 3 }}>
            {curStep.llmStage}
          </div>
        </div>
        <div className="sys-delta-card is-q">
          <div className="cost-label" style={{ color: 'var(--q-color)' }}>数据移动路径</div>
          <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', marginTop: 3 }}>
            {curStep.path}
          </div>
        </div>
        <div className="sys-delta-card is-ok">
          <div className="cost-label" style={{ color: 'var(--ok-color)' }}>数据形态变化</div>
          <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', marginTop: 3 }}>
            {curStep.delta}
          </div>
        </div>
      </div>

      {/* Per-Step Space & Time Cost Panel */}
      <div className="cost-panel">
        <div className="cost-panel-head">
          <div>
            <div className="mono" style={{ fontSize: 11, letterSpacing: '0.1em', color: 'var(--hot-color)', marginBottom: 2 }}>
              本步空间与时间代价 · 示意参考：14B 量化模型 @ RTX A5000 (768 GB/s, ~110 TFLOPS)
            </div>
            <div style={{ fontSize: 14, fontWeight: 500, color: 'var(--ink)' }}>
              为什么说“计算速度极快，但搬运速度极慢”？
            </div>
          </div>
          <span className={`cost-ratio-pill ${curCost.ratioEven ? 'is-even' : ''}`}>
            {curCost.ratioText}
          </span>
        </div>

        <div className="cost-grid">
          <div className="cost-box">
            <div className="cost-label" style={{ color: 'var(--v-color)' }}>
              空间代价（占多大 / 搬多少）
            </div>
            <div className="cost-value-lg">{curCost.spaceBig}</div>
            <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', lineHeight: 1.6 }}>
              {curCost.spaceSub}
            </div>
          </div>

          <div className="cost-box">
            <div className="cost-label" style={{ color: 'var(--hot-color)' }}>
              时间代价对比（本步内：搬运耗时 vs 计算耗时）
            </div>
            <div className="cost-bar-group">
              <div className="cost-bar-row">
                <span className="mono" style={{ color: 'var(--hot-color)' }}>搬运 · 过公路</span>
                <div className="cost-bar-track">
                  <div className="cost-bar-fill is-move" style={{ width: movePct }} />
                </div>
                <span className="mono" style={{ textAlign: 'right', color: 'var(--hot-color)' }}>
                  {curCost.moveLabel}
                </span>
              </div>
              <div className="cost-bar-row">
                <span className="mono" style={{ color: 'var(--ok-color)' }}>计算 · 做乘法</span>
                <div className="cost-bar-track">
                  <div
                    className="cost-bar-fill is-compute"
                    style={{
                      width: curCost.computeMs > 0 ? computePct : '0%',
                      minWidth: curCost.computeMs > 0 ? 4 : 0,
                    }}
                  />
                </div>
                <span className="mono" style={{ textAlign: 'right', color: 'var(--ok-color)' }}>
                  {curCost.computeLabel}
                </span>
              </div>
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', marginTop: 10, lineHeight: 1.6 }}>
              {curCost.takeaway}
            </div>
          </div>
        </div>
      </div>

      <div className="sys-summary-note">
        <strong>整轮合计（步骤 2~6，不含一次性启动）：</strong>
        每吐 1 个词要从 HBM 显存搬约 <strong>~9.5 GB</strong>（含 40 层权重 + 历史 KV），光过公路就要 <strong>~12.3 ms</strong>，真正做乘法只花约 <strong>~0.22 ms</strong>（搬运慢了五十多倍！）。
        这就是 LLM 推理典型的 <strong>Memory-Bound（显存带宽瓶颈）</strong>。
      </div>

      <MathDeepDive title="AI Infra 常见的 3 个核心优化思路" badge="原理汇总">
        <p style={{ marginTop: 0 }}>
          既然单步解码的时间满足 <code>总耗时 ≈ 搬运量 ÷ 显存带宽</code>，工程上的通用优化几乎都围绕“少搬数据、少往返 HBM、搬一次多算几份”：
        </p>
        <ul style={{ margin: '6px 0 0', paddingLeft: 20 }}>
          <li><strong>量化（INT8 / INT4 / FP8）</strong>：把权重从 16 位压到 4~8 位，直接缩小显存体积与每次搬运量。</li>
          <li><strong>FlashAttention</strong>：通过分块计算把中间结果留在芯片内部 SRAM 缓存里，大幅减少对 HBM 显存的读写往返。</li>
          <li><strong>连续批处理（Batching）</strong>：同一时刻把多个用户的请求打包一起算，权重从显存搬 1 遍就能同时服务很多人。</li>
        </ul>
      </MathDeepDive>
    </StepControls>
  );
}
