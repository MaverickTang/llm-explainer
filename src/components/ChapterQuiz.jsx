import { useState } from 'react';
import { CheckCircle2, HelpCircle, RotateCcw, XCircle } from 'lucide-react';

/**
 * Compact 1-question self-check quiz at the end of each chapter.
 */
export default function ChapterQuiz({ quiz }) {
  const [picked, setPicked] = useState(null);

  if (!quiz) return null;

  const answered = picked !== null;
  const isCorrect = picked === quiz.answerIndex;
  const letters = ['A', 'B', 'C', 'D'];

  return (
    <div className="quiz-card">
      <div className="quiz-header">
        <div className="quiz-title-group">
          <span className="quiz-badge">
            <HelpCircle size={13} /> 10 秒自测
          </span>
          <span className="quiz-question">{quiz.question}</span>
        </div>
        {answered && (
          <button
            type="button"
            className="ctrl-btn"
            style={{ padding: '4px 10px', fontSize: 12 }}
            onClick={() => setPicked(null)}
          >
            <RotateCcw size={12} /> 重新选择
          </button>
        )}
      </div>

      <div className="quiz-options">
        {quiz.options.map((opt, idx) => {
          const isThis = picked === idx;
          const isRightOpt = idx === quiz.answerIndex;
          let cls = 'quiz-opt';
          if (answered) {
            if (isRightOpt) cls += ' correct';
            else if (isThis) cls += ' wrong';
          }
          return (
            <button
              key={opt}
              type="button"
              className={cls}
              disabled={answered}
              onClick={() => setPicked(idx)}
            >
              <span className="quiz-opt-letter">{letters[idx] || idx + 1}</span>
              <span className="quiz-opt-text">{opt}</span>
            </button>
          );
        })}
      </div>

      {answered && (
        <div className={`quiz-feedback anim-pop ${isCorrect ? 'ok' : 'err'}`}>
          {isCorrect ? <CheckCircle2 size={16} /> : <XCircle size={16} />}
          <div>
            <strong>{isCorrect ? '回答正确！' : '再想想～ '}</strong>
            <span>{quiz.explanation}</span>
          </div>
        </div>
      )}
    </div>
  );
}
