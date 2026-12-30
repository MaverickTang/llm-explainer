import { useContext, useEffect, useRef } from 'react';
import { ChevronLeft, ChevronRight, Eye, Maximize2 } from 'lucide-react';
import { PIPELINE_ITEMS, PipelineLocationContext } from './PipelineMap.jsx';

/**
 * Slim single-row step navigator with golden reading order:
 * 1) Mobile-only 1-line live pipeline locator (desktop uses sticky sidebar MiniPipelineMap)
 * 2) Unified step pills + compact Prev/Next buttons
 * 3) Top takeaway conclusion + optional shape badges
 * 4) Optional reading guide right above the interactive stage canvas
 */
export default function StepControls({
  steps,
  stepIndex,
  onStepChange,
  shapes = [],
  pipelineNodes = [],
  pipelineNote = '',
  onJumpChapter,
  hideMobilePipeline = false,
  globalExpanded: _globalExpanded,
  animateFlow: _animateFlow = false,
  flowSequence: _flowSequence,
  flowKey: _flowKey,
  flowInputText: _flowInputText,
  flowOutputToken: _flowOutputToken,
  children,
}) {
  const current = steps[stepIndex] || steps[0];
  const pillsRef = useRef(null);
  const mobilePipeRef = useRef(null);
  const { setLocation, openMapModal } = useContext(PipelineLocationContext);
  const nodesKey = pipelineNodes.join(',');

  // Sync live micro-step location into sidebar MiniPipelineMap & zoom modal
  useEffect(() => {
    setLocation({ activeNodes: pipelineNodes, note: pipelineNote });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodesKey, pipelineNote, setLocation]);

  useEffect(() => {
    return () => setLocation({ activeNodes: [], note: '' });
  }, [setLocation]);

  useEffect(() => {
    const activeEl = pillsRef.current?.querySelector('.step-pill.active');
    if (activeEl && pillsRef.current.scrollWidth > pillsRef.current.clientWidth) {
      activeEl.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
    }
  }, [stepIndex]);

  useEffect(() => {
    const activeChip = mobilePipeRef.current?.querySelector('.mp-chip.active');
    if (activeChip && mobilePipeRef.current.scrollWidth > mobilePipeRef.current.clientWidth) {
      activeChip.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
    }
  }, [nodesKey]);

  const goPrev = () => onStepChange(Math.max(0, stepIndex - 1));
  const goNext = () => onStepChange(Math.min(steps.length - 1, stepIndex + 1));

  return (
    <div className="step-shell">
      {pipelineNodes.length > 0 && !hideMobilePipeline && (
        <div className="mobile-pipeline-strip" aria-label="当前步骤在全景流程中的位置">
          <div className="mobile-pipeline-track" ref={mobilePipeRef}>
            {PIPELINE_ITEMS.map((item, idx) => {
              const active = pipelineNodes.includes(item.id);
              return (
                <span key={item.id} className="mp-item-wrap">
                  {idx > 0 && <span className="mp-sep" aria-hidden="true">→</span>}
                  <button
                    type="button"
                    className={`mp-chip tone-${item.tone} ${active ? 'active' : ''}`}
                    onClick={() => onJumpChapter?.(item.chId)}
                  >
                    {active && <span className="mp-dot" aria-hidden="true" />}
                    <span>{item.label}</span>
                  </button>
                </span>
              );
            })}
          </div>
          <button
            type="button"
            className="mobile-pipeline-zoom-btn"
            onClick={openMapModal}
            aria-label="放大查看全景流程图"
          >
            <Maximize2 size={11} />
            <span>全景</span>
          </button>
        </div>
      )}

      <div className="step-nav-bar">
        <div className="step-pills" ref={pillsRef} role="tablist" aria-label="本章小节切换">
          {steps.map((s, idx) => (
            <button
              key={s.title}
              type="button"
              role="tab"
              aria-selected={idx === stepIndex}
              className={`step-pill ${idx === stepIndex ? 'active' : idx < stepIndex ? 'visited' : ''}`}
              onClick={() => onStepChange(idx)}
            >
              <span className="mono">{idx + 1}.</span>
              <span>{s.short || s.title}</span>
            </button>
          ))}
        </div>

        <div className="step-nav-actions">
          <span className="mono step-counter">
            {stepIndex + 1} / {steps.length}
          </span>
          <button
            type="button"
            className="step-arrow-btn"
            onClick={goPrev}
            disabled={stepIndex === 0}
            aria-label="上一节"
          >
            <ChevronLeft size={14} />
            <span>上一节</span>
          </button>
          <button
            type="button"
            className="step-arrow-btn is-next"
            onClick={goNext}
            disabled={stepIndex === steps.length - 1}
            aria-label="下一节"
          >
            <span>下一节</span>
            <ChevronRight size={14} />
          </button>
        </div>
      </div>

      <div className="step-explain">
        <div className="step-explain-text">
          {current.takeaway ? (
            <>
              <div className="step-takeaway-line">
                <span className="step-takeaway-label mono">核心结论</span>
                <strong className="step-takeaway-text">{current.takeaway}</strong>
              </div>
              {current.desc && <p className="step-explain-desc">{current.desc}</p>}
            </>
          ) : (
            <>
              <h4 className="step-explain-title">{current.title}</h4>
              <p className="step-explain-desc">{current.desc}</p>
            </>
          )}
        </div>
        {shapes.length > 0 && (
          <div className="shape-ribbon" aria-label="当前张量维度">
            {shapes.map((item) => (
              <span key={item.label} className={`shape-badge ${item.tone || ''}`}>
                {item.label}
              </span>
            ))}
          </div>
        )}
      </div>

      <div className="stage-canvas">
        {current.guide && (
          <div className="read-guide-bar">
            <Eye size={13} className="read-guide-icon" aria-hidden="true" />
            <span>
              <strong>怎么看：</strong>
              {current.guide}
            </span>
          </div>
        )}
        {children}
      </div>
    </div>
  );
}
