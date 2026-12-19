import { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, Gauge, Pause, Play, RotateCcw } from 'lucide-react';
import { ChapterPipelineLocator } from './PipelineMap.jsx';

/**
 * Reusable interactive step player with Prev/Next/Auto-play/Reset controls,
 * playback speed toggle, live tensor shape / state ribbon, and global-pipeline locator bar.
 */
export default function StepControls({
  steps,
  stepIndex,
  onStepChange,
  shapes = [],
  pipelineNodes = [],
  pipelineNote = '',
  onJumpChapter,
  globalExpanded,
  animateFlow = false,
  flowSequence,
  flowKey,
  flowInputText,
  flowOutputToken,
  children,
}) {
  const [playing, setPlaying] = useState(false);
  const [slowMode, setSlowMode] = useState(false);

  useEffect(() => {
    if (!playing) return undefined;
    const timer = setInterval(() => {
      onStepChange((prev) => {
        if (prev >= steps.length - 1) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, slowMode ? 4000 : 2200);
    return () => clearInterval(timer);
  }, [playing, slowMode, steps.length, onStepChange]);

  const current = steps[stepIndex] || steps[0];

  const handleReset = () => {
    setPlaying(false);
    onStepChange(0);
  };

  return (
    <div className="step-shell">
      {pipelineNodes.length > 0 && (
        <ChapterPipelineLocator
          activeNodes={pipelineNodes}
          note={pipelineNote}
          onJumpChapter={onJumpChapter}
          globalExpanded={globalExpanded}
          animateFlow={animateFlow}
          flowSequence={flowSequence}
          flowKey={flowKey}
          flowInputText={flowInputText}
          flowOutputToken={flowOutputToken}
        />
      )}
      <div className="step-toolbar">
        <div className="btn-group">
          <button
            type="button"
            className="ctrl-btn"
            onClick={() => {
              setPlaying(false);
              onStepChange(Math.max(0, stepIndex - 1));
            }}
            disabled={stepIndex === 0}
          >
            <ChevronLeft size={15} /> 上一步
          </button>

          <button
            type="button"
            className={`ctrl-btn ${playing ? 'playing' : 'primary'}`}
            onClick={() => {
              if (!playing && stepIndex >= steps.length - 1) {
                onStepChange(0);
              }
              setPlaying((p) => !p);
            }}
          >
            {playing ? (
              <>
                <Pause size={14} /> 暂停演示
              </>
            ) : (
              <>
                <Play size={14} /> {stepIndex >= steps.length - 1 ? '重播动画' : '自动播放'}
              </>
            )}
          </button>

          <button
            type="button"
            className="ctrl-btn"
            onClick={() => {
              setPlaying(false);
              onStepChange(Math.min(steps.length - 1, stepIndex + 1));
            }}
            disabled={stepIndex === steps.length - 1}
          >
            下一步 <ChevronRight size={15} />
          </button>

          <button type="button" className="ctrl-btn" onClick={handleReset} title="回到第一步">
            <RotateCcw size={14} /> 重置
          </button>
        </div>

        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 10 }}>
          <button
            type="button"
            className={`speed-btn ${slowMode ? 'active' : ''}`}
            onClick={() => setSlowMode((s) => !s)}
            title="切换自动播放速度"
          >
            <Gauge size={13} />
            <span>{slowMode ? '0.5× 慢速' : '1× 标准'}</span>
          </button>
          <span className="mono" style={{ fontSize: 12, color: 'var(--ink-subtle)' }}>
            步骤 {stepIndex + 1} / {steps.length}
          </span>
        </div>
      </div>

      <div className="step-pills">
        {steps.map((s, idx) => (
          <button
            key={s.title}
            type="button"
            className={`step-pill ${idx === stepIndex ? 'active' : idx < stepIndex ? 'visited' : ''}`}
            onClick={() => {
              setPlaying(false);
              onStepChange(idx);
            }}
          >
            <span>{idx + 1}.</span>
            <span>{s.short || s.title}</span>
          </button>
        ))}
      </div>

      <div className="step-explain">
        <div className="step-explain-text">
          <h4 className="step-explain-title">{current.title}</h4>
          <p className="step-explain-desc">{current.desc}</p>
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

      <div className="stage-canvas">{children}</div>
    </div>
  );
}
