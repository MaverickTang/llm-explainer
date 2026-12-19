import { useState } from 'react';
import { Calculator, ChevronDown, ChevronRight } from 'lucide-react';

/**
 * Reusable collapsible panel for step-by-step matrix & formula explanations.
 */
export default function MathDeepDive({
  title = '展开逐步矩阵与公式拆解',
  badge = '底层计算透视',
  defaultOpen = false,
  children,
}) {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className={`math-deep-dive ${open ? 'is-open' : ''}`}>
      <button
        type="button"
        className="math-deep-dive-toggle"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="math-deep-dive-left">
          <Calculator size={15} />
          <span className="math-deep-dive-title">{title}</span>
          {badge && <span className="math-deep-dive-badge">{badge}</span>}
        </span>
        <span className="math-deep-dive-action">
          <span>{open ? '收起计算细节' : '展开计算细节'}</span>
          {open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
        </span>
      </button>

      {open && <div className="math-deep-dive-body anim-pop">{children}</div>}
    </div>
  );
}
