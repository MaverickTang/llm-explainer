import React, { useEffect, useId, useState } from 'react';
import { ChevronDown, ChevronRight, Map, Pause, Play } from 'lucide-react';

const HERO_FLOW_SEQUENCE = [
  { id: 'input', extra: [], label: '① 接收原始提问 “今天天气”' },
  { id: 'tokenize', extra: [], label: '② 分词与词向量查表 → 矩阵 X [N, d]' },
  { id: 'rmsnorm', extra: [], label: '③ RMSNorm 数值稳压归一化' },
  { id: 'attention', extra: ['kvcache'], label: '④ Self-Attention 算关联 + 读写 KV Cache' },
  { id: 'residual', extra: [], label: '⑤ 残差直通捷径 (+x)' },
  { id: 'ffn', extra: [], label: '⑥ FFN 升维检索知识 + 残差' },
  { id: 'lmhead', extra: [], label: '⑦ LM Head 词表点积打分 & 选词' },
  { id: 'output', extra: [], label: '⑧ 吐出新词 “真”' },
  { id: 'decode_loop', extra: [], label: '⑨ 自回归回环：拼回末尾进入下一轮 Decode' },
];

export const PIPELINE_ITEMS = [
  { id: 'foundation', label: '① 神经元/矩阵', chId: 'ch1', tone: 'v' },
  { id: 'tokenize', label: '② 分词/词向量', chId: 'ch2', tone: 'q' },
  { id: 'rmsnorm', label: '④ RMSNorm', chId: 'ch4', tone: 'q' },
  { id: 'attention', label: '③ 自注意力', chId: 'ch3', tone: 'w' },
  { id: 'kvcache', label: '⑤ KV Cache', chId: 'ch5', tone: 'kv' },
  { id: 'residual', label: '④ 残差', chId: 'ch4', tone: 'q' },
  { id: 'ffn', label: '④ FFN', chId: 'ch4', tone: 'v' },
  { id: 'lmhead', label: '④ LM Head', chId: 'ch4', tone: 'hot' },
  { id: 'decode_loop', label: '⑤ Decode循环', chId: 'ch5', tone: 'kv' },
  { id: 'training', label: '⑥ 训练对齐', chId: 'ch6', tone: 'ok' },
];

/**
 * Global interactive end-to-end LLM pipeline flowchart (SVG).
 * Supports highlighting either by chapter (`activeChapterId`) or by exact micro-nodes (`activeNodes`).
 */
export function GlobalPipelineMap({
  activeChapterId,
  activeNodes = [],
  onSelectChapter,
  compact = false,
  animateFlow = false,
  flowSequence = HERO_FLOW_SEQUENCE,
  flowKey = 'hero',
  flowInputText = '“今天天气”',
  flowOutputToken = '“真”',
}) {
  const uid = useId().replace(/:/g, '');
  const mArrow = `gpm-arr-${uid}`;
  const mTeal = `gpm-teal-${uid}`;
  const mBlue = `gpm-blue-${uid}`;
  const mAmber = `gpm-amber-${uid}`;

  const [flowPlaying, setFlowPlaying] = useState(true);
  const [flowIdx, setFlowIdx] = useState(0);

  useEffect(() => {
    setFlowIdx(0);
  }, [flowKey]);

  useEffect(() => {
    if (!animateFlow || !flowPlaying || flowSequence.length === 0) return undefined;
    const timer = setInterval(() => {
      setFlowIdx((prev) => (prev + 1) % flowSequence.length);
    }, 900);
    return () => clearInterval(timer);
  }, [animateFlow, flowPlaying, flowSequence.length]);

  const currentFlow =
    animateFlow && flowSequence.length > 0
      ? flowSequence[flowIdx % flowSequence.length]
      : null;
  const isFlowHit = (nodeId) =>
    Boolean(
      animateFlow &&
        currentFlow &&
        (currentFlow.id === nodeId || currentFlow.extra?.includes(nodeId)),
    );

  const hasNodeFilter = activeNodes && activeNodes.length > 0;
  const isNodeActive = (nodeId, chId) =>
    hasNodeFilter ? activeNodes.includes(nodeId) : activeChapterId === chId;

  const nodeGroupClass = (nodeId, chId) => {
    const activeOrFlow = isNodeActive(nodeId, chId) || isFlowHit(nodeId);
    return `pipeline-node ${isFlowHit(nodeId) ? 'is-executing' : ''} ${
      isNodeActive(nodeId, chId) ? 'is-active' : compact && !activeOrFlow ? 'is-dimmed' : ''
    }`;
  };

  const nodeStyle = (nodeId, chId, baseFill, activeFill, stroke, activeStroke) => {
    const active = isNodeActive(nodeId, chId) || isFlowHit(nodeId);
    const dimmed = compact && !isNodeActive(nodeId, chId);
    return {
      fill: active ? activeFill : dimmed ? '#f8fafc' : baseFill,
      stroke: active ? activeStroke : dimmed ? '#cbd5e1' : stroke,
      strokeWidth: isFlowHit(nodeId) ? 3 : active ? 2.6 : 1.4,
      transition: 'all 0.22s ease',
    };
  };

  const handleKey = (e, chId) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onSelectChapter?.(chId);
    }
  };

  const blockContainerActive =
    hasNodeFilter
      ? ['rmsnorm', 'attention', 'residual', 'kvcache', 'ffn'].some((id) =>
          activeNodes.includes(id),
        )
      : activeChapterId === 'ch3' || activeChapterId === 'ch4' || activeChapterId === 'ch5';

  return (
    <div className={`global-pipeline-wrap ${compact ? 'compact' : ''}`}>
      {!compact && (
        <div className="global-pipeline-header">
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
            <span className="global-pipeline-title">大语言模型（LLM）端到端全景流程图</span>
            {animateFlow && currentFlow && (
              <span className="flow-status-pill" aria-live="polite">
                <span className="flow-pulse-dot" aria-hidden="true" />
                <span>{currentFlow.label}</span>
              </span>
            )}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {animateFlow && (
              <button
                type="button"
                className="speed-btn"
                onClick={() => setFlowPlaying((p) => !p)}
              >
                {flowPlaying ? <Pause size={12} /> : <Play size={12} />}
                <span>{flowPlaying ? '暂停光流' : '播放光流'}</span>
              </button>
            )}
            <span className="global-pipeline-hint">点击任意模块可跳转章节</span>
          </div>
        </div>
      )}

      {compact && animateFlow && currentFlow && (
        <div className="global-pipeline-header" style={{ marginBottom: 8 }}>
          <span className="flow-status-pill" aria-live="polite">
            <span className="flow-pulse-dot" aria-hidden="true" />
            <span>{currentFlow.label}</span>
          </span>
          <button
            type="button"
            className="speed-btn"
            onClick={() => setFlowPlaying((p) => !p)}
          >
            {flowPlaying ? <Pause size={12} /> : <Play size={12} />}
            <span>{flowPlaying ? '暂停光流' : '播放光流'}</span>
          </button>
        </div>
      )}

      <div className="global-pipeline-scroll">
        <svg
          viewBox="0 0 1000 370"
          className={`global-pipeline-svg ${compact ? 'is-compact' : ''}`}
          role="img"
          aria-label="大语言模型端到端全景流程图"
        >
          <defs>
            <marker
              id={mArrow}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b" />
            </marker>
            <marker
              id={mTeal}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d9488" />
            </marker>
            <marker
              id={mBlue}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb" />
            </marker>
            <marker
              id={mAmber}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#d97706" />
            </marker>
          </defs>

          {/* Band 1: Top Autoregressive Loop (y: 10..64) */}
          <text x="500" y="20" textAnchor="middle" fontSize="11.5" fontWeight="600" fill="#0f766e">
            自回归循环：每生成 1 个新词，拼回输入末尾继续猜下 1 个词
          </text>

          <path
            d="M 949 136 L 949 54 Q 949 46 941 46 L 194 46 Q 186 46 186 54 L 186 102"
            fill="none"
            stroke="#0d9488"
            strokeWidth={isFlowHit('decode_loop') ? '2.6' : '1.8'}
            strokeDasharray="6 4"
            className={isFlowHit('decode_loop') ? 'flow-edge-active' : ''}
            markerEnd={`url(#${mTeal})`}
          />

          {/* Top Loop Pill: Ch5 Prefill/Decode */}
          <g
            className={nodeGroupClass('decode_loop', 'ch5')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch5')}
            onKeyDown={(e) => handleKey(e, 'ch5')}
          >
            <rect
              x="457"
              y="32"
              width="220"
              height="28"
              rx="14"
              style={nodeStyle('decode_loop', 'ch5', '#f0fdfa', '#ccfbf1', '#5eead4', '#0d9488')}
            />
            <text x="567" y="50" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#0f766e">
              ⑤ Prefill / Decode 循环
            </text>
          </g>

          {/* Band 2: Main Inference Flow (y: 76..262) */}
          {/* Input Text Node */}
          <g className={isFlowHit('input') ? 'pipeline-node is-executing' : ''}>
            <rect
              x="14"
              y="124"
              width="80"
              height="72"
              rx="10"
              fill={isFlowHit('input') ? '#e7e5e0' : '#f4f2ec'}
              stroke={isFlowHit('input') ? '#18181b' : '#d4cfc4'}
              strokeWidth={isFlowHit('input') ? '2.6' : '1.4'}
              style={{ transition: 'all 0.22s ease' }}
            />
            <text x="54" y="148" textAnchor="middle" fontSize="12" fontWeight="700" fill="#18181b">
              原始文本
            </text>
            <text
              x="54"
              y="167"
              textAnchor="middle"
              fontSize={flowInputText.length > 6 ? '9.5' : '11'}
              fill="#52525b"
            >
              {flowInputText}
            </text>
            <text x="54" y="184" textAnchor="middle" fontSize="10" fill="#71717a">
              用户提问
            </text>
          </g>

          {/* Arrow: Input -> Ch2 */}
          <line
            x1="94"
            y1="160"
            x2="112"
            y2="160"
            stroke={isFlowHit('input') || isFlowHit('tokenize') ? '#2563eb' : '#64748b'}
            strokeWidth={isFlowHit('input') || isFlowHit('tokenize') ? '2.2' : '1.6'}
            markerEnd={`url(#${mArrow})`}
          />

          {/* Ch2: Tokenizer & Embedding */}
          <g
            className={nodeGroupClass('tokenize', 'ch2')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch2')}
            onKeyDown={(e) => handleKey(e, 'ch2')}
          >
            <rect
              x="116"
              y="106"
              width="140"
              height="108"
              rx="12"
              style={nodeStyle('tokenize', 'ch2', '#eff6ff', '#dbeafe', '#93c5fd', '#2563eb')}
            />
            <text x="186" y="131" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#1d4ed8">
              ② 分词 &amp; 词向量
            </text>
            <text x="186" y="151" textAnchor="middle" fontSize="11" fill="#334155">
              Token → ID → 查表
            </text>
            <text x="186" y="169" textAnchor="middle" fontSize="11" fill="#334155">
              + 位置编码
            </text>
            <text x="186" y="194" textAnchor="middle" fontSize="11" fontWeight="700" fill="#2563eb">
              矩阵 X: [N, d]
            </text>
          </g>

          {/* Arrow: Ch2 -> RMSNorm (passes residual branch point x=294) */}
          <line
            x1="256"
            y1="166"
            x2="300"
            y2="166"
            stroke={isFlowHit('rmsnorm') ? '#2563eb' : '#64748b'}
            strokeWidth={isFlowHit('rmsnorm') ? '2.2' : '1.6'}
            markerEnd={`url(#${mArrow})`}
          />

          {/* Transformer Block Outer Container */}
          <rect
            x="282"
            y="76"
            width="490"
            height="186"
            rx="14"
            fill="#ffffff"
            fillOpacity="0.72"
            stroke={blockContainerActive ? '#7c3aed' : '#cbd5e1'}
            strokeWidth={blockContainerActive ? '1.8' : '1.4'}
            strokeDasharray="6 4"
          />
          <text x="296" y="95" fontSize="11.5" fontWeight="700" fill="#475569">
            Transformer Block × N 层堆叠（核心计算模块）
          </text>

          {/* Residual 1 skip arrow over RMSNorm + Attention */}
          <g
            className={nodeGroupClass('residual', 'ch4')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch4')}
            onKeyDown={(e) => handleKey(e, 'ch4')}
          >
            <path
              d="M 294 166 L 294 118 L 558 118 L 558 150"
              fill="none"
              stroke="#2563eb"
              strokeWidth={isNodeActive('residual', 'ch4') || isFlowHit('residual') ? '2.2' : '1.4'}
              strokeDasharray="4 3"
              className={isFlowHit('residual') ? 'flow-edge-active' : ''}
              markerEnd={`url(#${mBlue})`}
            />
            <rect
              x="392"
              y="109"
              width="68"
              height="18"
              rx="9"
              style={nodeStyle('residual', 'ch4', '#ffffff', '#eff6ff', '#bfdbfe', '#2563eb')}
            />
            <text x="426" y="121" textAnchor="middle" fontSize="10" fontWeight="700" fill="#2563eb">
              残差 (+x)
            </text>
          </g>

          {/* Sub-node: RMSNorm (Ch4) */}
          <g
            className={nodeGroupClass('rmsnorm', 'ch4')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch4')}
            onKeyDown={(e) => handleKey(e, 'ch4')}
          >
            <rect
              x="304"
              y="140"
              width="78"
              height="52"
              rx="9"
              style={nodeStyle('rmsnorm', 'ch4', '#f8fafc', '#dbeafe', '#cbd5e1', '#2563eb')}
            />
            <text x="343" y="162" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#1e293b">
              RMSNorm
            </text>
            <text x="343" y="179" textAnchor="middle" fontSize="10" fill="#64748b">
              归一化
            </text>
          </g>

          <line
            x1="382"
            y1="166"
            x2="396"
            y2="166"
            stroke={isFlowHit('attention') ? '#7c3aed' : '#64748b'}
            strokeWidth={isFlowHit('attention') ? '2.2' : '1.5'}
            markerEnd={`url(#${mArrow})`}
          />

          {/* Ch3: Self-Attention */}
          <g
            className={nodeGroupClass('attention', 'ch3')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch3')}
            onKeyDown={(e) => handleKey(e, 'ch3')}
          >
            <rect
              x="400"
              y="134"
              width="132"
              height="64"
              rx="10"
              style={nodeStyle('attention', 'ch3', '#f5f3ff', '#ede9fe', '#c4b5fd', '#7c3aed')}
            />
            <text x="466" y="155" textAnchor="middle" fontSize="12" fontWeight="700" fill="#6d28d9">
              ③ Self-Attention
            </text>
            <text x="466" y="172" textAnchor="middle" fontSize="10.5" fill="#4c1d95">
              Q·Kᵀ/√d → Mask
            </text>
            <text x="466" y="188" textAnchor="middle" fontSize="10" fill="#6d28d9">
              Softmax · V
            </text>
          </g>

          {/* Bidirectional vertical arrow: Self-Attention <-> KV Cache */}
          <line
            x1="466"
            y1="201"
            x2="466"
            y2="215"
            stroke="#0d9488"
            strokeWidth={isFlowHit('kvcache') ? '2.4' : '1.6'}
            markerStart={`url(#${mTeal})`}
            markerEnd={`url(#${mTeal})`}
          />

          {/* Ch5: KV Cache */}
          <g
            className={nodeGroupClass('kvcache', 'ch5')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch5')}
            onKeyDown={(e) => handleKey(e, 'ch5')}
          >
            <rect
              x="388"
              y="218"
              width="156"
              height="36"
              rx="9"
              style={nodeStyle('kvcache', 'ch5', '#f0fdfa', '#ccfbf1', '#5eead4', '#0d9488')}
            />
            <text x="466" y="234" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#0f766e">
              ⑤ KV Cache 历史缓存
            </text>
            <text x="466" y="248" textAnchor="middle" fontSize="10" fill="#115e59">
              读写历史 K / V 槽位
            </text>
          </g>

          {/* Arrow: Attention -> Residual 1 (+) */}
          <line
            x1="532"
            y1="166"
            x2="543"
            y2="166"
            stroke={isFlowHit('residual') ? '#2563eb' : '#64748b'}
            strokeWidth={isFlowHit('residual') ? '2.2' : '1.5'}
            markerEnd={`url(#${mArrow})`}
          />

          {/* Residual 1 (+) Badge */}
          <g
            className={nodeGroupClass('residual', 'ch4')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch4')}
            onKeyDown={(e) => handleKey(e, 'ch4')}
          >
            <circle
              cx="558"
              cy="166"
              r="12"
              style={nodeStyle('residual', 'ch4', '#eff6ff', '#dbeafe', '#60a5fa', '#2563eb')}
            />
            <text x="558" y="171" textAnchor="middle" fontSize="14" fontWeight="800" fill="#1d4ed8">
              +
            </text>
          </g>

          {/* Arrow: Residual 1 (+) -> FFN (passes branch point x=580) */}
          <line
            x1="570"
            y1="166"
            x2="586"
            y2="166"
            stroke={isFlowHit('ffn') ? '#d97706' : '#64748b'}
            strokeWidth={isFlowHit('ffn') ? '2.2' : '1.5'}
            markerEnd={`url(#${mArrow})`}
          />

          {/* Residual 2 skip arrow over FFN */}
          <g
            className={nodeGroupClass('residual', 'ch4')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch4')}
            onKeyDown={(e) => handleKey(e, 'ch4')}
          >
            <path
              d="M 580 166 L 580 118 L 742 118 L 742 150"
              fill="none"
              stroke="#d97706"
              strokeWidth={isNodeActive('residual', 'ch4') || isFlowHit('residual') ? '2.2' : '1.4'}
              strokeDasharray="4 3"
              className={isFlowHit('residual') ? 'flow-edge-active' : ''}
              markerEnd={`url(#${mAmber})`}
            />
            <rect
              x="627"
              y="109"
              width="68"
              height="18"
              rx="9"
              style={nodeStyle('residual', 'ch4', '#ffffff', '#fffbeb', '#fde68a', '#d97706')}
            />
            <text x="661" y="121" textAnchor="middle" fontSize="10" fontWeight="700" fill="#b45309">
              残差 (+x)
            </text>
          </g>

          {/* Ch4: FFN */}
          <g
            className={nodeGroupClass('ffn', 'ch4')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch4')}
            onKeyDown={(e) => handleKey(e, 'ch4')}
          >
            <rect
              x="590"
              y="134"
              width="124"
              height="64"
              rx="10"
              style={nodeStyle('ffn', 'ch4', '#fffbeb', '#fef3c7', '#fcd34d', '#d97706')}
            />
            <text x="652" y="155" textAnchor="middle" fontSize="12" fontWeight="700" fill="#b45309">
              ④ FFN 前馈层
            </text>
            <text x="652" y="172" textAnchor="middle" fontSize="10.5" fill="#78350f">
              d → 4d → d
            </text>
            <text x="652" y="188" textAnchor="middle" fontSize="10" fill="#b45309">
              闭门检索知识
            </text>
          </g>

          {/* Arrow: FFN -> Residual 2 (+) */}
          <line
            x1="714"
            y1="166"
            x2="726"
            y2="166"
            stroke={isFlowHit('residual') ? '#d97706' : '#64748b'}
            strokeWidth={isFlowHit('residual') ? '2.2' : '1.5'}
            markerEnd={`url(#${mArrow})`}
          />

          {/* Residual 2 (+) Badge */}
          <g
            className={nodeGroupClass('residual', 'ch4')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch4')}
            onKeyDown={(e) => handleKey(e, 'ch4')}
          >
            <circle
              cx="742"
              cy="166"
              r="12"
              style={nodeStyle('residual', 'ch4', '#fffbeb', '#fef3c7', '#f59e0b', '#d97706')}
            />
            <text x="742" y="171" textAnchor="middle" fontSize="14" fontWeight="800" fill="#b45309">
              +
            </text>
          </g>

          {/* Helper text below FFN */}
          <text x="656" y="234" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#64748b">
            重复堆叠 32 ~ 80 层
          </text>
          <text x="656" y="249" textAnchor="middle" fontSize="10" fill="#94a3b8">
            浅层语法 → 深层推理
          </text>

          {/* Arrow: Transformer Block -> LM Head */}
          <line
            x1="754"
            y1="166"
            x2="786"
            y2="166"
            stroke={isFlowHit('lmhead') ? '#e11d48' : '#64748b'}
            strokeWidth={isFlowHit('lmhead') ? '2.2' : '1.6'}
            markerEnd={`url(#${mArrow})`}
          />

          {/* Ch4: LM Head & Sampling */}
          <g
            className={nodeGroupClass('lmhead', 'ch4')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch4')}
            onKeyDown={(e) => handleKey(e, 'ch4')}
          >
            <rect
              x="790"
              y="120"
              width="106"
              height="92"
              rx="11"
              style={nodeStyle('lmhead', 'ch4', '#fff1f2', '#ffe4e6', '#fda4af', '#e11d48')}
            />
            <text x="843" y="144" textAnchor="middle" fontSize="12" fontWeight="700" fill="#be123c">
              ④ LM Head
            </text>
            <text x="843" y="163" textAnchor="middle" fontSize="11" fill="#881337">
              词表打分
            </text>
            <text x="843" y="181" textAnchor="middle" fontSize="10.5" fill="#9f1239">
              Logits → 概率
            </text>
            <text x="843" y="199" textAnchor="middle" fontSize="10" fontWeight="700" fill="#be123c">
              Greedy / 采样
            </text>
          </g>

          {/* Arrow: LM Head -> Output */}
          <line
            x1="896"
            y1="166"
            x2="908"
            y2="166"
            stroke={isFlowHit('output') ? '#16a34a' : '#64748b'}
            strokeWidth={isFlowHit('output') ? '2.2' : '1.6'}
            markerEnd={`url(#${mArrow})`}
          />

          {/* Output Pill */}
          <g className={isFlowHit('output') ? 'pipeline-node is-executing' : ''}>
            <rect
              x="912"
              y="136"
              width="74"
              height="60"
              rx="12"
              fill={isFlowHit('output') ? '#dcfce7' : '#f0fdf4'}
              stroke="#16a34a"
              strokeWidth={isFlowHit('output') ? '2.8' : '1.6'}
              style={{ transition: 'all 0.22s ease' }}
            />
            <text x="949" y="160" textAnchor="middle" fontSize="11" fontWeight="700" fill="#15803d">
              {flowOutputToken === '<EOS>' ? '停止信号' : '输出新词'}
            </text>
            <text
              x="949"
              y="182"
              textAnchor="middle"
              fontSize={flowOutputToken.length > 3 ? '12' : '14'}
              fontWeight="800"
              fill="#166534"
            >
              {flowOutputToken}
            </text>
          </g>

          {/* Band 3: Upward Weight Supply & Foundation/Training Strip */}
          <line
            x1="340"
            y1="294"
            x2="340"
            y2="266"
            stroke="#d97706"
            strokeWidth="1.5"
            strokeDasharray="4 3"
            markerEnd={`url(#${mAmber})`}
          />
          <line
            x1="660"
            y1="294"
            x2="660"
            y2="266"
            stroke="#16a34a"
            strokeWidth="1.5"
            strokeDasharray="4 3"
            markerEnd={`url(#${mArrow})`}
          />
          <rect x="426" y="269" width="148" height="20" rx="10" fill="#faf9f6" stroke="#e5e2da" />
          <text x="500" y="283" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#78350f">
            提供全部冻结权重 W
          </text>

          {/* Bottom Left: Ch1 Foundation */}
          <g
            className={nodeGroupClass('foundation', 'ch1')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch1')}
            onKeyDown={(e) => handleKey(e, 'ch1')}
          >
            <rect
              x="14"
              y="294"
              width="472"
              height="64"
              rx="12"
              style={nodeStyle('foundation', 'ch1', '#fffbeb', '#fef3c7', '#fcd34d', '#d97706')}
            />
            <text x="250" y="318" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#b45309">
              ① 底层计算基石：神经元加权求和 + 激活函数 + 矩阵乘法
            </text>
            <text x="250" y="341" textAnchor="middle" fontSize="11" fill="#78350f">
              上方每个模块内部，都是成排神经元与矩阵乘法（权重 W）
            </text>
          </g>

          {/* Bottom Right: Ch6 Training Lifecycle */}
          <g
            className={nodeGroupClass('training', 'ch6')}
            role="button"
            tabIndex={0}
            onClick={() => onSelectChapter?.('ch6')}
            onKeyDown={(e) => handleKey(e, 'ch6')}
          >
            <rect
              x="514"
              y="294"
              width="472"
              height="64"
              rx="12"
              style={nodeStyle('training', 'ch6', '#f0fdf4', '#dcfce7', '#86efac', '#16a34a')}
            />
            <text x="750" y="318" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#15803d">
              ⑥ 权重从哪来：预训练 → SFT 微调 → RLHF 偏好对齐
            </text>
            <text x="750" y="341" textAnchor="middle" fontSize="11" fill="#166534">
              训练期反复纠错调好权重后冻结上线；同时决定上下文窗口与幻觉
            </text>
          </g>
        </svg>
      </div>

      {!compact && (
        <div className="global-pipeline-foot">
          下方每一章内部都内嵌了这张总流程图，并随步骤播放自动高亮你正在拆解的具体模块。
        </div>
      )}
    </div>
  );
}

/**
 * Embedded per-chapter total flowchart + step locator bar (default expanded).
 */
export function ChapterPipelineLocator({
  activeNodes = [],
  note = '',
  onJumpChapter,
  globalExpanded,
  animateFlow = false,
  flowSequence,
  flowKey,
  flowInputText,
  flowOutputToken,
}) {
  const [expanded, setExpanded] = useState(
    typeof globalExpanded === 'boolean' ? globalExpanded : true,
  );

  useEffect(() => {
    if (typeof globalExpanded === 'boolean') {
      setExpanded(globalExpanded);
    }
  }, [globalExpanded]);

  return (
    <div className="pipeline-locator" aria-label="当前步骤在全局流程中的位置">
      <div className="locator-header-row">
        <div className="locator-header-left">
          <span className="locator-prefix">
            <Map size={12} /> 全景定位
          </span>
          {note && (
            <span className="locator-note">
              <strong>当前位置：</strong>
              {note}
            </span>
          )}
        </div>
        <button
          type="button"
          className="locator-toggle-btn"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
        >
          <span>{expanded ? '收起总流程图' : '展开总流程图'}</span>
          {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </button>
      </div>

      {expanded ? (
        <GlobalPipelineMap
          activeNodes={activeNodes}
          onSelectChapter={onJumpChapter}
          compact
          animateFlow={animateFlow}
          flowSequence={flowSequence}
          flowKey={flowKey}
          flowInputText={flowInputText}
          flowOutputToken={flowOutputToken}
        />
      ) : (
        <div className="locator-track">
          {PIPELINE_ITEMS.filter(
            (item) => activeNodes.includes(item.id) || ['foundation', 'tokenize', 'attention', 'kvcache', 'ffn', 'lmhead', 'training'].includes(item.id),
          ).map((item, idx) => {
            const active = activeNodes.includes(item.id);
            return (
              <React.Fragment key={item.id}>
                {idx > 0 && (
                  <span className="locator-sep" aria-hidden="true">
                    {item.id === 'kvcache' ? '⇄' : '→'}
                  </span>
                )}
                <button
                  type="button"
                  className={`locator-chip tone-${item.tone} ${active ? 'active' : ''}`}
                  onClick={() => onJumpChapter?.(item.chId)}
                  title={`跳转到${item.label}`}
                >
                  {active && <span className="locator-dot" aria-hidden="true" />}
                  <span>{item.label}</span>
                </button>
              </React.Fragment>
            );
          })}
        </div>
      )}
    </div>
  );
}
