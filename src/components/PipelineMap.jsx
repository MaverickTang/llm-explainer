import React, { createContext, useEffect, useId, useState } from 'react';
import { ChevronDown, ChevronRight, Map, Maximize2, Pause, Play } from 'lucide-react';

/**
 * Shared live location context so any active chapter step highlights both
 * the desktop sticky sidebar MiniPipelineMap and the zoomed full-size modal.
 */
export const PipelineLocationContext = createContext({
  activeNodes: [],
  note: '',
  setLocation: () => {},
  openMapModal: () => {},
});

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
      fill: active ? activeFill : dimmed ? '#111113' : baseFill,
      stroke: active ? activeStroke : dimmed ? '#26262b' : stroke,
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
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7a7873" />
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
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4fd1c5" />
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
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7ab3f8" />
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
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#eab354" />
            </marker>
          </defs>

          {/* Band 1: Top Autoregressive Loop (y: 10..64) */}
          <text x="500" y="20" textAnchor="middle" fontSize="11.5" fontWeight="600" fill="#4fd1c5">
            自回归循环：每生成 1 个新词，拼回输入末尾继续猜下 1 个词
          </text>

          <path
            d="M 949 136 L 949 54 Q 949 46 941 46 L 194 46 Q 186 46 186 54 L 186 102"
            fill="none"
            stroke="#4fd1c5"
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
              style={nodeStyle('decode_loop', 'ch5', '#0f2222', '#163333', '#24635f', '#4fd1c5')}
            />
            <text x="567" y="50" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#4fd1c5">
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
              fill={isFlowHit('input') ? '#222226' : '#17171a'}
              stroke={isFlowHit('input') ? '#f2efe9' : '#2d2d33'}
              strokeWidth={isFlowHit('input') ? '2.6' : '1.4'}
              style={{ transition: 'all 0.22s ease' }}
            />
            <text x="54" y="148" textAnchor="middle" fontSize="12" fontWeight="700" fill="#f2efe9">
              原始文本
            </text>
            <text
              x="54"
              y="167"
              textAnchor="middle"
              fontSize={flowInputText.length > 6 ? '9.5' : '11'}
              fill="#a19f9a"
            >
              {flowInputText}
            </text>
            <text x="54" y="184" textAnchor="middle" fontSize="10" fill="#7a7873">
              用户提问
            </text>
          </g>

          {/* Arrow: Input -> Ch2 */}
          <line
            x1="94"
            y1="160"
            x2="112"
            y2="160"
            stroke={isFlowHit('input') || isFlowHit('tokenize') ? '#7ab3f8' : '#7a7873'}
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
              style={nodeStyle('tokenize', 'ch2', '#131c2b', '#1b2940', '#355582', '#7ab3f8')}
            />
            <text x="186" y="131" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#7ab3f8">
              ② 分词 &amp; 词向量
            </text>
            <text x="186" y="151" textAnchor="middle" fontSize="11" fill="#a19f9a">
              Token → ID → 查表
            </text>
            <text x="186" y="169" textAnchor="middle" fontSize="11" fill="#a19f9a">
              + 位置编码
            </text>
            <text x="186" y="194" textAnchor="middle" fontSize="11" fontWeight="700" fill="#7ab3f8">
              矩阵 X: [N, d]
            </text>
          </g>

          {/* Arrow: Ch2 -> RMSNorm (passes residual branch point x=294) */}
          <line
            x1="256"
            y1="166"
            x2="300"
            y2="166"
            stroke={isFlowHit('rmsnorm') ? '#7ab3f8' : '#7a7873'}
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
            fill="#121214"
            fillOpacity="0.88"
            stroke={blockContainerActive ? '#b497f8' : '#2d2d33'}
            strokeWidth={blockContainerActive ? '1.8' : '1.4'}
            strokeDasharray="6 4"
          />
          <text x="296" y="95" fontSize="11.5" fontWeight="700" fill="#a19f9a">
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
              stroke="#7ab3f8"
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
              style={nodeStyle('residual', 'ch4', '#121214', '#131c2b', '#355582', '#7ab3f8')}
            />
            <text x="426" y="121" textAnchor="middle" fontSize="10" fontWeight="700" fill="#7ab3f8">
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
              style={nodeStyle('rmsnorm', 'ch4', '#17171a', '#1b2940', '#2d2d33', '#7ab3f8')}
            />
            <text x="343" y="162" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#f2efe9">
              RMSNorm
            </text>
            <text x="343" y="179" textAnchor="middle" fontSize="10" fill="#7a7873">
              归一化
            </text>
          </g>

          <line
            x1="382"
            y1="166"
            x2="396"
            y2="166"
            stroke={isFlowHit('attention') ? '#b497f8' : '#7a7873'}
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
              style={nodeStyle('attention', 'ch3', '#1b1629', '#271f3d', '#533e85', '#b497f8')}
            />
            <text x="466" y="155" textAnchor="middle" fontSize="12" fontWeight="700" fill="#b497f8">
              ③ Self-Attention
            </text>
            <text x="466" y="172" textAnchor="middle" fontSize="10.5" fill="#a796cf">
              Q·Kᵀ/√d → Mask
            </text>
            <text x="466" y="188" textAnchor="middle" fontSize="10" fill="#b497f8">
              Softmax · V
            </text>
          </g>

          {/* Bidirectional vertical arrow: Self-Attention <-> KV Cache */}
          <line
            x1="466"
            y1="201"
            x2="466"
            y2="215"
            stroke="#4fd1c5"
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
              style={nodeStyle('kvcache', 'ch5', '#0f2222', '#163333', '#24635f', '#4fd1c5')}
            />
            <text x="466" y="234" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#4fd1c5">
              ⑤ KV Cache 历史缓存
            </text>
            <text x="466" y="248" textAnchor="middle" fontSize="10" fill="#7dbdb6">
              读写历史 K / V 槽位
            </text>
          </g>

          {/* Arrow: Attention -> Residual 1 (+) */}
          <line
            x1="532"
            y1="166"
            x2="543"
            y2="166"
            stroke={isFlowHit('residual') ? '#7ab3f8' : '#7a7873'}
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
              style={nodeStyle('residual', 'ch4', '#131c2b', '#1b2940', '#355582', '#7ab3f8')}
            />
            <text x="558" y="171" textAnchor="middle" fontSize="14" fontWeight="800" fill="#7ab3f8">
              +
            </text>
          </g>

          {/* Arrow: Residual 1 (+) -> FFN (passes branch point x=580) */}
          <line
            x1="570"
            y1="166"
            x2="586"
            y2="166"
            stroke={isFlowHit('ffn') ? '#eab354' : '#7a7873'}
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
              stroke="#eab354"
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
              style={nodeStyle('residual', 'ch4', '#121214', '#211b10', '#6e5222', '#eab354')}
            />
            <text x="661" y="121" textAnchor="middle" fontSize="10" fontWeight="700" fill="#eab354">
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
              style={nodeStyle('ffn', 'ch4', '#211b10', '#2e2413', '#6e5222', '#eab354')}
            />
            <text x="652" y="155" textAnchor="middle" fontSize="12" fontWeight="700" fill="#eab354">
              ④ FFN 前馈层
            </text>
            <text x="652" y="172" textAnchor="middle" fontSize="10.5" fill="#c9a566">
              d → 4d → d
            </text>
            <text x="652" y="188" textAnchor="middle" fontSize="10" fill="#eab354">
              闭门检索知识
            </text>
          </g>

          {/* Arrow: FFN -> Residual 2 (+) */}
          <line
            x1="714"
            y1="166"
            x2="726"
            y2="166"
            stroke={isFlowHit('residual') ? '#eab354' : '#7a7873'}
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
              style={nodeStyle('residual', 'ch4', '#211b10', '#2e2413', '#6e5222', '#eab354')}
            />
            <text x="742" y="171" textAnchor="middle" fontSize="14" fontWeight="800" fill="#eab354">
              +
            </text>
          </g>

          {/* Helper text below FFN */}
          <text x="656" y="234" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#7a7873">
            重复堆叠 32 ~ 80 层
          </text>
          <text x="656" y="249" textAnchor="middle" fontSize="10" fill="#7a7873">
            浅层语法 → 深层推理
          </text>

          {/* Arrow: Transformer Block -> LM Head */}
          <line
            x1="754"
            y1="166"
            x2="786"
            y2="166"
            stroke={isFlowHit('lmhead') ? '#d4735e' : '#7a7873'}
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
              style={nodeStyle('lmhead', 'ch4', '#261614', '#361d19', '#7a3f34', '#d4735e')}
            />
            <text x="843" y="144" textAnchor="middle" fontSize="12" fontWeight="700" fill="#d4735e">
              ④ LM Head
            </text>
            <text x="843" y="163" textAnchor="middle" fontSize="11" fill="#c98c7e">
              词表打分
            </text>
            <text x="843" y="181" textAnchor="middle" fontSize="10.5" fill="#c98c7e">
              Logits → 概率
            </text>
            <text x="843" y="199" textAnchor="middle" fontSize="10" fontWeight="700" fill="#d4735e">
              Greedy / 采样
            </text>
          </g>

          {/* Arrow: LM Head -> Output */}
          <line
            x1="896"
            y1="166"
            x2="908"
            y2="166"
            stroke={isFlowHit('output') ? '#63d48c' : '#7a7873'}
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
              fill={isFlowHit('output') ? '#173322' : '#102217'}
              stroke="#63d48c"
              strokeWidth={isFlowHit('output') ? '2.8' : '1.6'}
              style={{ transition: 'all 0.22s ease' }}
            />
            <text x="949" y="160" textAnchor="middle" fontSize="11" fontWeight="700" fill="#63d48c">
              {flowOutputToken === '<EOS>' ? '停止信号' : '输出新词'}
            </text>
            <text
              x="949"
              y="182"
              textAnchor="middle"
              fontSize={flowOutputToken.length > 3 ? '12' : '14'}
              fontWeight="800"
              fill="#89c29e"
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
            stroke="#eab354"
            strokeWidth="1.5"
            strokeDasharray="4 3"
            markerEnd={`url(#${mAmber})`}
          />
          <line
            x1="660"
            y1="294"
            x2="660"
            y2="266"
            stroke="#63d48c"
            strokeWidth="1.5"
            strokeDasharray="4 3"
            markerEnd={`url(#${mArrow})`}
          />
          <rect x="426" y="269" width="148" height="20" rx="10" fill="#121214" stroke="#2d2d33" />
          <text x="500" y="283" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#c9a566">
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
              style={nodeStyle('foundation', 'ch1', '#211b10', '#2e2413', '#6e5222', '#eab354')}
            />
            <text x="250" y="318" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#eab354">
              ① 底层计算基石：神经元加权求和 + 激活函数 + 矩阵乘法
            </text>
            <text x="250" y="341" textAnchor="middle" fontSize="11" fill="#c9a566">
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
              style={nodeStyle('training', 'ch6', '#102217', '#173322', '#28633e', '#63d48c')}
            />
            <text x="750" y="318" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#63d48c">
              ⑥ 权重从哪来：预训练 → SFT 微调 → RLHF 偏好对齐
            </text>
            <text x="750" y="341" textAnchor="middle" fontSize="11" fill="#89c29e">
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
 * Embedded per-chapter total flowchart + step locator bar (default collapsed to 1 slim row).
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
    typeof globalExpanded === 'boolean' ? globalExpanded : false,
  );

  useEffect(() => {
    if (typeof globalExpanded === 'boolean') {
      setExpanded(globalExpanded);
    }
  }, [globalExpanded]);

  return (
    <div className={`pipeline-locator ${expanded ? 'is-expanded' : ''}`} aria-label="当前步骤在全局流程中的位置">
      <div className="locator-header-row">
        <div className="locator-header-left">
          <span className="locator-prefix">
            <Map size={12} /> 全景定位
          </span>
          {note && <span className="locator-note">{note}</span>}
        </div>
        <button
          type="button"
          className="locator-toggle-btn"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
        >
          <span>{expanded ? '收起总图' : '展开总图'}</span>
          {expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        </button>
      </div>

      {expanded && (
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
      )}
    </div>
  );
}

const MINI_NODE_LABELS = {
  foundation: '底层基石',
  tokenize: '分词/词向量',
  rmsnorm: 'RMSNorm',
  attention: '自注意力',
  kvcache: 'KV Cache',
  residual: '残差 (+x)',
  ffn: 'FFN 前馈层',
  lmhead: 'LM Head',
  decode_loop: 'Decode 循环',
  training: '训练对齐',
};

/**
 * Purpose-built schematic mini-map engineered for the ~230px sticky desktop sidebar.
 * Mirrors GlobalPipelineMap 1:1 with semantic colors and real-time micro-step highlighting.
 */
export function MiniPipelineMap({
  activeChapterId,
  activeNodes = [],
  note = '',
  onOpenModal,
}) {
  const hasNodes = activeNodes && activeNodes.length > 0;
  const isActive = (nodeId, chId) =>
    hasNodes ? activeNodes.includes(nodeId) : activeChapterId === chId;

  const boxStyle = (nodeId, chId, baseFill, activeFill, baseStroke, activeStroke) => {
    const active = isActive(nodeId, chId);
    return {
      fill: active ? activeFill : baseFill,
      stroke: active ? activeStroke : baseStroke,
      strokeWidth: active ? 2.1 : 1.0,
      transition: 'all 0.2s ease',
    };
  };

  const textFill = (nodeId, chId, activeColor) =>
    isActive(nodeId, chId) ? activeColor : '#7a7873';

  const blockActive = hasNodes
    ? ['rmsnorm', 'attention', 'residual', 'kvcache', 'ffn'].some((id) =>
        activeNodes.includes(id),
      )
    : ['ch3', 'ch4', 'ch5'].includes(activeChapterId);

  const activeNames = hasNodes
    ? activeNodes.map((id) => MINI_NODE_LABELS[id] || id).join(' · ')
    : note || '';

  return (
    <button
      type="button"
      className="mini-map-card"
      onClick={onOpenModal}
      aria-label="展开全景流程图定位"
      title="点击放大查看完整全景流程图"
    >
      <div className="mini-map-head">
        <span className="mini-map-title">
          <Map size={12} />
          <span>全景定位</span>
        </span>
        <span className="mini-map-zoom mono">
          <Maximize2 size={10} />
          <span>放大</span>
        </span>
      </div>

      <svg
        viewBox="0 0 240 132"
        className="mini-map-svg"
        aria-hidden="true"
      >
        {/* Top Autoregressive Decode Loop */}
        <path
          d="M 222 44 L 222 15 Q 222 11 217 11 L 24 11 Q 20 11 20 15 L 20 42"
          fill="none"
          stroke={isActive('decode_loop', 'ch5') ? '#4fd1c5' : '#2b4a48'}
          strokeWidth={isActive('decode_loop', 'ch5') ? 1.8 : 1.1}
          strokeDasharray="4 3"
        />
        <rect
          x="84"
          y="4"
          width="74"
          height="14"
          rx="7"
          style={boxStyle('decode_loop', 'ch5', '#101b1b', '#163838', '#24524f', '#4fd1c5')}
        />
        <text
          x="121"
          y="14"
          textAnchor="middle"
          fontSize="7.8"
          fontWeight="700"
          fill={textFill('decode_loop', 'ch5', '#4fd1c5')}
        >
          ↻ Decode 循环
        </text>

        {/* Main Row: Tokenize -> [Transformer Block] -> LM Head */}
        <rect
          x="4"
          y="44"
          width="32"
          height="32"
          rx="5"
          style={boxStyle('tokenize', 'ch2', '#13161e', '#1b2d47', '#263954', '#7ab3f8')}
        />
        <text
          x="20"
          y="63"
          textAnchor="middle"
          fontSize="8.5"
          fontWeight="700"
          fill={textFill('tokenize', 'ch2', '#7ab3f8')}
        >
          分词
        </text>

        <line x1="36" y1="60" x2="43" y2="60" stroke="#52504c" strokeWidth="1.2" />

        {/* Outer Transformer Block Box */}
        <rect
          x="43"
          y="25"
          width="156"
          height="68"
          rx="7"
          fill="#0f0f12"
          stroke={blockActive ? 'rgba(180, 151, 248, 0.72)' : '#2a2a30'}
          strokeWidth={blockActive ? 1.3 : 1.0}
          strokeDasharray="4 3"
        />
        <text
          x="50"
          y="36"
          fontSize="7"
          fontWeight="600"
          fill={blockActive ? '#a796cf' : '#5e5c58'}
        >
          Block × N 层
        </text>

        {/* Residual Skip Arc */}
        <path
          d="M 48 56 L 48 40 L 146 40 L 146 50"
          fill="none"
          stroke={isActive('residual', 'ch4') ? '#7ab3f8' : '#2d3b52'}
          strokeWidth={isActive('residual', 'ch4') ? 1.9 : 1.0}
          strokeDasharray="3 2"
        />
        {isActive('residual', 'ch4') && (
          <circle cx="146" cy="59" r="4" fill="#1b2940" stroke="#7ab3f8" strokeWidth="1.4" />
        )}

        {/* RMSNorm */}
        <rect
          x="50"
          y="45"
          width="36"
          height="28"
          rx="5"
          style={boxStyle('rmsnorm', 'ch4', '#14151a', '#1b2d47', '#2b3242', '#7ab3f8')}
        />
        <text
          x="68"
          y="62"
          textAnchor="middle"
          fontSize="8"
          fontWeight="700"
          fill={textFill('rmsnorm', 'ch4', '#7ab3f8')}
        >
          Norm
        </text>

        {/* Self-Attention */}
        <rect
          x="93"
          y="45"
          width="46"
          height="24"
          rx="5"
          style={boxStyle('attention', 'ch3', '#16141e', '#2a1f47', '#352b4f', '#b497f8')}
        />
        <text
          x="116"
          y="60"
          textAnchor="middle"
          fontSize="8.5"
          fontWeight="700"
          fill={textFill('attention', 'ch3', '#b497f8')}
        >
          Attn
        </text>

        {/* KV Cache below Attention */}
        <line
          x1="116"
          y1="69"
          x2="116"
          y2="74"
          stroke={isActive('kvcache', 'ch5') ? '#4fd1c5' : '#244745'}
          strokeWidth="1.2"
        />
        <rect
          x="96"
          y="74"
          width="40"
          height="14"
          rx="4"
          style={boxStyle('kvcache', 'ch5', '#101818', '#153b3a', '#1f4543', '#4fd1c5')}
        />
        <text
          x="116"
          y="83.5"
          textAnchor="middle"
          fontSize="7.4"
          fontWeight="700"
          fill={textFill('kvcache', 'ch5', '#4fd1c5')}
        >
          KV
        </text>

        {/* FFN */}
        <rect
          x="151"
          y="45"
          width="41"
          height="28"
          rx="5"
          style={boxStyle('ffn', 'ch4', '#181510', '#332712', '#47381f', '#eab354')}
        />
        <text
          x="171.5"
          y="62"
          textAnchor="middle"
          fontSize="8.5"
          fontWeight="700"
          fill={textFill('ffn', 'ch4', '#eab354')}
        >
          FFN
        </text>

        {/* Internal connectors */}
        <line x1="86" y1="59" x2="93" y2="59" stroke="#52504c" strokeWidth="1.1" />
        <line x1="139" y1="59" x2="151" y2="59" stroke="#52504c" strokeWidth="1.1" />
        <line x1="199" y1="60" x2="205" y2="60" stroke="#52504c" strokeWidth="1.2" />

        {/* LM Head */}
        <rect
          x="205"
          y="44"
          width="32"
          height="32"
          rx="5"
          style={boxStyle('lmhead', 'ch4', '#1b1312', '#3b1d18', '#522c26', '#d4735e')}
        />
        <text
          x="221"
          y="63"
          textAnchor="middle"
          fontSize="8.5"
          fontWeight="700"
          fill={textFill('lmhead', 'ch4', '#d4735e')}
        >
          词表
        </text>

        {/* Bottom strip: Foundation & Training */}
        <line x1="72" y1="103" x2="72" y2="94" stroke="#47381f" strokeWidth="1" strokeDasharray="2 2" />
        <line x1="168" y1="103" x2="168" y2="94" stroke="#234d34" strokeWidth="1" strokeDasharray="2 2" />

        <rect
          x="4"
          y="103"
          width="112"
          height="23"
          rx="5"
          style={boxStyle('foundation', 'ch1', '#181510', '#332712', '#47381f', '#eab354')}
        />
        <text
          x="60"
          y="117.5"
          textAnchor="middle"
          fontSize="8.3"
          fontWeight="700"
          fill={textFill('foundation', 'ch1', '#eab354')}
        >
          ① 底层基石 / 矩阵
        </text>

        <rect
          x="124"
          y="103"
          width="113"
          height="23"
          rx="5"
          style={boxStyle('training', 'ch6', '#101a14', '#173824', '#234d34', '#63d48c')}
        />
        <text
          x="180.5"
          y="117.5"
          textAnchor="middle"
          fontSize="8.3"
          fontWeight="700"
          fill={textFill('training', 'ch6', '#63d48c')}
        >
          ⑥ 训练与对齐
        </text>
      </svg>

      {activeNames && (
        <div className="mini-map-caption">
          <span className="mini-map-dot" aria-hidden="true" />
          <span className="mini-map-caption-text">{`当前：${activeNames}`}</span>
        </div>
      )}
    </button>
  );
}
