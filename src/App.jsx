import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Binary,
  BookMarked,
  CheckCircle2,
  Cpu,
  Database,
  Grid3X3,
  Layers,
  Map,
  MessageSquareHeart,
  Sparkles,
  X,
} from 'lucide-react';
import NeuralBasicsStage from './components/stages/NeuralBasicsStage.jsx';
import TokenizerStage from './components/stages/TokenizerStage.jsx';
import AttentionStage from './components/stages/AttentionStage.jsx';
import TransformerBlockStage from './components/stages/TransformerBlockStage.jsx';
import KvCacheStage from './components/stages/KvCacheStage.jsx';
import LifecycleStage from './components/stages/LifecycleStage.jsx';
import SystemHardwareStage from './components/stages/SystemHardwareStage.jsx';
import {
  GlobalPipelineMap,
  MiniPipelineMap,
  PipelineLocationContext,
} from './components/PipelineMap.jsx';
import ChapterQuiz from './components/ChapterQuiz.jsx';
import GlossaryModal from './components/GlossaryModal.jsx';

const COMPLETED_STORAGE_KEY = 'llm-explainer-completed-v1';

const CHAPTERS = [
  {
    id: 'ch1',
    code: '01 / NEURAL BASICS',
    num: '第 1 章',
    title: '零基础入门：文字接龙与神经网络',
    short: '神经网络基础',
    icon: Sparkles,
    lead: '就算从未读过任何深度学习论文也没关系。先看懂大模型最本质的游戏——文字接龙，再亲手拨动滑块体验神经元、权重参数与矩阵乘法。',
    analogy: '大模型其实就是一个装了几十亿个可调“经验旋钮（权重）”的超级文字接龙机器：训练时调好旋钮，推理时照着算答案。',
    Stage: NeuralBasicsStage,
    quiz: {
      question: '神经网络里如果没有 ReLU / SiLU 这种“非线性激活函数”，只靠矩阵乘法堆叠 100 层会怎样？',
      options: [
        '效果比 1 层强 100 倍',
        '数学上等价于只有 1 层线性计算，学不会复杂语言逻辑',
        '模型会自动进入训练模式修改权重',
      ],
      answerIndex: 1,
      explanation: '多个线性矩阵连乘依然是一个线性矩阵 W₂(W₁x) = (W₂W₁)x，只有加上非线性开关才能表达复杂规则。',
    },
  },
  {
    id: 'ch2',
    code: '02 / TOKENIZER',
    num: '第 2 章',
    title: '文本如何变成数字？',
    short: '分词与词向量',
    icon: Binary,
    lead: '电脑不认识汉字和英文。这一章带你走过“分词 → 查编号 → 查词向量（Embedding）→ 叠成矩阵行 → 加上位置信息”的全过程。',
    analogy: '好比把汉字查字典换成一串固定长度的坐标：意思相近的词坐标更靠近，1 个词占矩阵的 1 行，4 个词就叠成 4 行。',
    Stage: TokenizerStage,
    quiz: {
      question: '为什么现代大模型普遍使用 BPE 子词切分，而不是按单个字母/汉字或按整个词典切分？',
      options: [
        '高频词整块算 1 个 Token 省长度，生僻词拆成常见碎片永不报错',
        '因为 GPU 只能处理英文字母，不能处理汉字',
        '为了把 Token 数量变得越多越好',
      ],
      answerIndex: 0,
      explanation: '子词切分在词表大小和序列长度之间取得最佳平衡，任何没见过的生僻词或新造词都能拆成已知子词处理。',
    },
  },
  {
    id: 'ch3',
    code: '03 / ATTENTION',
    num: '第 3 章',
    title: 'Transformer 的灵魂：自注意力',
    short: 'Q/K/V 与掩码',
    icon: Grid3X3,
    lead: '用真实可算的小矩阵把 Transformer 最核心的 Self-Attention 机制一步步跑通：Q、K、V 是什么？为什么要转置 Kᵀ 并除以 √d？因果掩码为什么挡住右上角？',
    analogy: '像去图书馆查资料：Query 是搜索关键词，Key 是书脊标签，Value 是书里的内容，因果掩码防止你提前偷看答案。',
    Stage: AttentionStage,
    quiz: {
      question: '在 Self-Attention 中，计算相似度分数 Q·Kᵀ 时为什么要“转置 K”并“除以 √d”？',
      options: [
        '转置把每个词翻成列以对齐特征维做点积；除以 √d 防止高维点积爆炸导致 Softmax 极端化',
        '转置是为了打乱词序；除以 √d 是为了把所有分数都变成 0',
        '只是编程习惯，不转置也不影响计算',
      ],
      answerIndex: 0,
      explanation: '[N, d] × [d, N] 才能消掉中间的特征维 d 得到 [N, N] 关联度表；而 d 维累加的方差为 d，除以 √d 能把标准差拉回 1。',
    },
  },
  {
    id: 'ch4',
    code: '04 / TRANSFORMER',
    num: '第 4 章',
    title: '搭成完整大模型',
    short: '残差、FFN 与选词',
    icon: Layers,
    lead: 'Attention 只是积木之一。看清 RMSNorm、残差连接与前馈网络（FFN）如何堆叠几十层，以及末尾如何给整本词表打分并决定选哪个字。',
    analogy: 'Attention 让词与词开会交流，FFN 让每个词自己闭门思考，最后由 LM Head 给整本词典的每个候选词打分。',
    Stage: TransformerBlockStage,
    quiz: {
      question: '聊天设置里的 Temperature（温度）调高时，会发生什么变化？',
      options: [
        '模型权重会被临时修改',
        '高分词与次高分词之间的概率差距缩小，回答更有创意但也更容易发散',
        '模型推理速度直接翻倍',
      ],
      answerIndex: 1,
      explanation: 'Softmax 前会把 Logits 除以温度 T：T 越大各候选词分差越小，次高分词被抽中的几率随之升高。',
    },
  },
  {
    id: 'ch5',
    code: '05 / KV CACHE',
    num: '第 5 章',
    title: '为什么是一个字一个字蹦出来？',
    short: 'Prefill 与 KV Cache',
    icon: Database,
    lead: '为什么提问后总是先停顿零点几秒，然后回答一个字一个字地出现？看懂两阶段推理与 KV Cache 如何避免重复计算，以及显存带宽瓶颈。',
    analogy: 'Prefill 是先通读整道题干并记好笔记（KV Cache）；Decode 是每次只写 1 个字，却要搬整本百科全书对照笔记。',
    Stage: KvCacheStage,
    quiz: {
      question: '开启 KV Cache 后，在 Decode 阶段每生成 1 个新字需要给模型送入几行输入矩阵？',
      options: [
        '必须把从头到尾的所有历史词全部重算一遍',
        '只需要送入刚刚生成的那 1 行新词，历史 K/V 直接从缓存槽位读取',
        '0 行，完全不需要算矩阵乘法',
      ],
      answerIndex: 1,
      explanation: '历史的 Key 和 Value 已存进 KV Cache，Decode 只需拿新词的 Q [1, d] 去点乘缓存的 K_cacheᵀ [d, L] 即可。',
    },
  },
  {
    id: 'ch6',
    code: '06 / ALIGNMENT · AI AGENT',
    num: '第 6 章',
    title: '从“会接龙”到“好用的 AI 助手”',
    subtitle: 'AI Agent',
    short: '对齐、幻觉与推理',
    icon: MessageSquareHeart,
    lead: '为什么刚预训练完的模型不会好好聊天？搞懂预训练、SFT 与 RLHF 三阶段养成，看清“上下文窗口”“幻觉”“RAG”，以及现代模型的思维链（CoT）与 Agent 工具调用。',
    analogy: '预训练像读完万卷书的博学者，SFT 教他学会“问答礼仪”，RLHF 教他说话条理诚实，而 CoT 则是让他先在草稿纸上演算再作答。',
    Stage: LifecycleStage,
    quiz: {
      question: '为什么“思维链（CoT，先写出推理步骤再给答案）”能明显提高大模型做数学或逻辑题的准确率？',
      options: [
        '因为模型在写草稿时偷偷上网查了答案',
        '把中间推理过程写进上下文，相当于多跑了很多轮前向计算，让后续预测能直接参考前面算出的中间结论',
        '因为开启 CoT 后模型会自动把权重改成高精度',
      ],
      answerIndex: 1,
      explanation: 'Transformer 单次前向深度固定；通过 CoT 吐出中间步骤，模型把难问题拆解成多步接龙，每一步都能在上下文里引用上一步的结果。',
    },
  },
  {
    id: 'ch7',
    code: '07 / SYSTEM & HARDWARE · AI INFRA',
    num: '第 7 章',
    title: '大模型在计算机硬件里是怎么跑起来的？',
    subtitle: 'AI Infra',
    short: '硬件与数据搬运',
    icon: Cpu,
    lead: '看懂 SSD 硬盘、CPU 内存、PCIe 总线、GPU 显存（HBM）和芯片内部计算核心（SRAM / Tensor Core）的完整分工，并把上方的 LLM 总流程图和下方的硬件搬运图 1:1 同步走一遍，彻底明白为什么“搬运比计算慢五十多倍”。',
    analogy: '就像把 9 GB 大书放在十楼大仓库（显存 HBM），而做乘法的书桌在顶楼极小阁楼（SRAM / 计算核心）：每次只查 1 个词也要爬一趟楼梯搬整本书，翻书查词只要 10 秒，爬楼梯却要 12 分钟。',
    Stage: SystemHardwareStage,
    quiz: {
      question: '模型已经启动加载完毕后，在 Decode 阶段每生成 1 个新词时，真正卡住速度的“搬运权重”是从哪里搬到哪里？',
      options: [
        '每次都从 SSD 硬盘重新读取并经 PCIe 传进显卡',
        '从 GPU 显存（HBM / VRAM）经显存带宽公路搬到芯片内部缓存与计算核心（SRAM / Tensor Core）',
        '只在 CPU 内部的不同寄存器之间搬运',
      ],
      answerIndex: 1,
      explanation: '启动后模型权重已常驻 GPU 显存；每一步真正的瓶颈（Memory-Bound）是把几十 GB 权重与历史 KV Cache 从 HBM 经有限的显存带宽搬进片上计算核心。',
    },
  },
];

const CHAPTER_ID_SET = new Set(CHAPTERS.map((c) => c.id));

function readJsonStorage(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : fallback;
  } catch {
    return fallback;
  }
}

function parseHashChapter(rawHash) {
  const clean = String(rawHash || '').replace(/^#/, '').trim().toLowerCase();
  return CHAPTER_ID_SET.has(clean) ? clean : null;
}

function readInitialChapter() {
  try {
    return parseHashChapter(window.location.hash) || 'ch1';
  } catch {
    return 'ch1';
  }
}

export default function App() {
  const [activeId, setActiveId] = useState(readInitialChapter);
  const [completed, setCompleted] = useState(() => readJsonStorage(COMPLETED_STORAGE_KEY, {}));
  const [mapModalOpen, setMapModalOpen] = useState(false);
  const [pipelineLoc, setPipelineLoc] = useState({ activeNodes: [], note: '' });
  const [glossaryOpen, setGlossaryOpen] = useState(false);

  useEffect(() => {
    try {
      const nextRaw = JSON.stringify(completed);
      if (window.localStorage.getItem(COMPLETED_STORAGE_KEY) !== nextRaw) {
        window.localStorage.setItem(COMPLETED_STORAGE_KEY, nextRaw);
      }
    } catch {
      // Ignore storage quota / privacy mode errors
    }
  }, [completed]);

  useEffect(() => {
    const onStorage = (e) => {
      if (e.key === COMPLETED_STORAGE_KEY || e.key === null) {
        setCompleted(readJsonStorage(COMPLETED_STORAGE_KEY, {}));
      }
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  useEffect(() => {
    const onHashChange = () => {
      const chId = parseHashChapter(window.location.hash);
      if (!chId) return;
      setActiveId(chId);
      requestAnimationFrame(() => {
        const el = document.getElementById('chapter-focus-anchor');
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  useEffect(() => {
    if (!mapModalOpen) return undefined;
    const onKeyDown = (e) => {
      if (e.key === 'Escape') setMapModalOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mapModalOpen]);

  const openMapModal = useCallback(() => setMapModalOpen(true), []);

  const pipelineCtxValue = useMemo(
    () => ({
      activeNodes: pipelineLoc.activeNodes,
      note: pipelineLoc.note,
      setLocation: setPipelineLoc,
      openMapModal,
    }),
    [pipelineLoc.activeNodes, pipelineLoc.note, openMapModal],
  );

  const selectChapter = useCallback((id) => {
    if (!CHAPTER_ID_SET.has(id)) return;
    setActiveId(id);
    setPipelineLoc({ activeNodes: [], note: '' });
    try {
      window.history.replaceState(null, '', `#${id}`);
    } catch {
      // Ignore history errors
    }
    requestAnimationFrame(() => {
      const el = document.getElementById('chapter-focus-anchor');
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }, []);

  const activeIdx = CHAPTERS.findIndex((ch) => ch.id === activeId);
  const activeCh = CHAPTERS[activeIdx] || CHAPTERS[0];
  const prevCh = activeIdx > 0 ? CHAPTERS[activeIdx - 1] : null;
  const nextCh = activeIdx < CHAPTERS.length - 1 ? CHAPTERS[activeIdx + 1] : null;
  const { Stage } = activeCh;
  const isDone = Boolean(completed[activeCh.id]);

  const doneCount = CHAPTERS.filter((ch) => Boolean(completed[ch.id])).length;
  const pct = Math.round((doneCount / CHAPTERS.length) * 100);

  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="header-inner">
          <div className="brand-group">
            <a href="https://mavericreate.top/" className="brand">
              Remus Tang
            </a>
            <span className="brand-sep" aria-hidden="true">/</span>
            <span className="brand-sub mono">LLM EXPLAINER</span>
          </div>
          <nav className="site-nav" aria-label="主站与系列导航">
            <a href="https://mavericreate.top/ai/" className="nav-atlas-link">
              AI 星图 <span className="arrow" aria-hidden="true">↗</span>
            </a>
            <a href="https://mavericreate.top/dl-foundations/" className="nav-desktop-only">
              DL 地基 <span className="arrow" aria-hidden="true">↗</span>
            </a>
            <a href="https://mavericreate.top/vlm-explainer/" className="nav-desktop-only">
              VLM 视觉 <span className="arrow" aria-hidden="true">↗</span>
            </a>
            <a href="https://mavericreate.top/ai-infra/" className="nav-desktop-only">
              AI Infra <span className="arrow" aria-hidden="true">↗</span>
            </a>
            <a href="https://mavericreate.top/ai-agent/" className="nav-desktop-only">
              AI Agent <span className="arrow" aria-hidden="true">↗</span>
            </a>
            <a href="https://mavericreate.top/" className="nav-desktop-only">
              Home <span className="arrow" aria-hidden="true">↗</span>
            </a>
            <a
              href="https://github.com/MaverickTang/llm-explainer"
              target="_blank"
              rel="noreferrer"
              className="nav-desktop-only"
            >
              GitHub <span className="arrow" aria-hidden="true">↗</span>
            </a>
            <button
              type="button"
              className="lang-toggle"
              onClick={() => setGlossaryOpen(true)}
            >
              术语速查
            </button>
          </nav>
        </div>
      </header>

      <nav className="mobile-nav" aria-label="章节导航">
        <button
          type="button"
          className="mobile-pill glossary-pill"
          onClick={() => setGlossaryOpen(true)}
        >
          <BookMarked size={13} />
          <span>术语</span>
        </button>
        {CHAPTERS.map((ch) => (
          <button
            key={ch.id}
            type="button"
            className={`mobile-pill ${activeId === ch.id ? 'active' : ''}`}
            onClick={() => selectChapter(ch.id)}
          >
            <span className="mono">{ch.id.replace('ch', '')}</span>
            <span>{ch.short}</span>
          </button>
        ))}
      </nav>

      <div className="main-layout">
        <aside className="sidebar" aria-label="学习路线">
          <div className="sidebar-title">
            <span>学习路线</span>
            <span className="mono">{doneCount}/{CHAPTERS.length}</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${pct}%` }} />
          </div>

          <div className="nav-list">
            {CHAPTERS.map((ch) => {
              const Icon = ch.icon;
              const chDone = Boolean(completed[ch.id]);
              return (
                <button
                  key={ch.id}
                  type="button"
                  className={`nav-item ${activeId === ch.id ? 'active' : ''}`}
                  onClick={() => selectChapter(ch.id)}
                >
                  <Icon size={16} className="nav-icon" />
                  <span className="nav-item-text">
                    <span className="nav-item-num">{ch.num}</span>
                    <span className="nav-item-label">{ch.title}</span>
                  </span>
                  {chDone && <CheckCircle2 size={15} className="nav-done" />}
                </button>
              );
            })}
          </div>

          <MiniPipelineMap
            activeChapterId={activeId}
            activeNodes={pipelineLoc.activeNodes}
            note={pipelineLoc.note}
            onOpenModal={() => setMapModalOpen(true)}
          />

          <div className="sidebar-tools">
            <button
              type="button"
              className="ctrl-btn"
              style={{ width: '100%', justifyContent: 'center' }}
              onClick={() => setGlossaryOpen(true)}
            >
              <BookMarked size={14} /> 术语速查词典
            </button>
          </div>

          <div className="legend-box">
            <div className="sidebar-title" style={{ marginBottom: 4 }}>
              <span>全局色彩图例</span>
            </div>
            <div className="legend-grid">
              <span className="legend-chip" style={{ color: 'var(--q-color)', background: 'var(--q-bg)', borderColor: 'var(--q-border)' }}>
                Q · 查询/输入行
              </span>
              <span className="legend-chip" style={{ color: 'var(--k-color)', background: 'var(--k-bg)', borderColor: 'var(--k-border)' }}>
                K · 索引键
              </span>
              <span className="legend-chip" style={{ color: 'var(--v-color)', background: 'var(--v-bg)', borderColor: 'var(--v-border)' }}>
                V · 语义值
              </span>
              <span className="legend-chip" style={{ color: 'var(--kv-color)', background: 'var(--kv-bg)', borderColor: 'var(--kv-border)' }}>
                KV Cache
              </span>
            </div>
          </div>
        </aside>

        <main className="content-col">
          <header className="hero-card hero-compact">
            <div className="hero-eyebrow-row">
              <div className="eyebrow">
                <span className="eyebrow-dot" aria-hidden="true" />
                <span>INTERACTIVE GUIDE · 7 CHAPTERS · 36 STEPS</span>
              </div>
            </div>
            <h1>大语言模型（LLM）是怎么工作的？</h1>
            <p className="hero-sub hero-sub-compact">
              顺着 7 章交互图解，一次聚焦 1 章：从文字接龙、分词、自注意力到 KV Cache、对齐与显卡数据搬运。
            </p>
          </header>

          <section key={activeCh.id} id="chapter-focus-anchor" className="chapter-section">
            <div className="chapter-header">
              <div>
                <div className="chapter-kicker">
                  <span className="mono">{activeCh.code}</span>
                  <span aria-hidden="true">·</span>
                  <span>{activeCh.num}</span>
                </div>
                <h2>{activeCh.title}</h2>
                {activeCh.subtitle && (
                  <div className="chapter-subtitle mono">{activeCh.subtitle}</div>
                )}
              </div>
              <button
                type="button"
                className="ctrl-btn"
                onClick={() =>
                  setCompleted((prev) => ({ ...prev, [activeCh.id]: !prev[activeCh.id] }))
                }
                style={
                  isDone
                    ? {
                        background: 'var(--ok-bg)',
                        borderColor: 'var(--ok-border)',
                        color: 'var(--ok-color)',
                      }
                    : undefined
                }
              >
                <CheckCircle2 size={14} />
                {isDone ? '已掌握本章' : '标记已掌握'}
              </button>
            </div>

            <div className="analogy-bar">
              <strong>直觉类比：</strong>
              <span>{activeCh.analogy}</span>
            </div>

            <PipelineLocationContext.Provider value={pipelineCtxValue}>
              <Stage
                key={activeCh.id}
                onJumpChapter={selectChapter}
                onStepVisited={() =>
                  setCompleted((prev) => (prev[activeCh.id] ? prev : { ...prev, [activeCh.id]: true }))
                }
              />
            </PipelineLocationContext.Provider>

            <ChapterQuiz key={activeCh.id} quiz={activeCh.quiz} />

            <nav className="chapter-pager" aria-label="上一章与下一章">
              {prevCh ? (
                <button
                  type="button"
                  className={`pager-btn ${!nextCh ? 'is-solo' : ''}`}
                  onClick={() => selectChapter(prevCh.id)}
                >
                  <ArrowLeft size={15} />
                  <span className="pager-btn-meta">
                    <span className="mono pager-dir">上一章</span>
                    <span className="pager-name">{`${prevCh.num} · ${prevCh.short}`}</span>
                  </span>
                </button>
              ) : (
                <span />
              )}

              {nextCh ? (
                <button
                  type="button"
                  className={`pager-btn is-next ${!prevCh ? 'is-solo' : ''}`}
                  onClick={() => selectChapter(nextCh.id)}
                >
                  <span className="pager-btn-meta" style={{ textAlign: 'right' }}>
                    <span className="mono pager-dir">下一章</span>
                    <span className="pager-name">{`${nextCh.num} · ${nextCh.short}`}</span>
                  </span>
                  <ArrowRight size={15} />
                </button>
              ) : (
                <span />
              )}
            </nav>
          </section>

          <footer className="site-footer">
            <div className="site-footer-inner">
              <span>Remus (Haotian) Tang · 大语言模型工作原理零基础交互指南</span>
              <div className="site-footer-links">
                <a href="https://mavericreate.top/ai/">AI 星图</a>
                <a href="https://mavericreate.top/dl-foundations/">DL 地基</a>
                <a href="https://mavericreate.top/vlm-explainer/">VLM 视觉</a>
                <a href="https://mavericreate.top/ai-infra/">AI Infra</a>
                <a href="https://mavericreate.top/ai-agent/">AI Agent</a>
                <a href="https://mavericreate.top/">Home</a>
                <a href="https://www.mavericreate.top/Blogs" target="_blank" rel="noreferrer">
                  Blog
                </a>
                <a
                  href="https://github.com/MaverickTang/llm-explainer"
                  target="_blank"
                  rel="noreferrer"
                >
                  GitHub
                </a>
              </div>
            </div>
          </footer>
        </main>
      </div>

      {mapModalOpen && (
        <div
          className="map-modal-backdrop"
          role="dialog"
          aria-modal="true"
          id="global-map-modal"
          aria-label="大语言模型 7 章全景流程图"
          onClick={(e) => {
            if (e.target === e.currentTarget) setMapModalOpen(false);
          }}
        >
          <div className="map-modal-panel anim-pop">
            <div className="map-modal-header">
              <div className="map-modal-title-group">
                <Map size={16} style={{ color: 'var(--accent)', flexShrink: 0 }} />
                <h3>大语言模型（LLM）全景流程图</h3>
                <span className="shape-badge q">{`${activeCh.num} · ${activeCh.short}`}</span>
              </div>
              <button
                type="button"
                className="ctrl-btn"
                onClick={() => setMapModalOpen(false)}
                aria-label="关闭全景总图"
              >
                <X size={15} /> 关闭
              </button>
            </div>
            <div className="map-modal-body">
              <p className="map-modal-hint">
                高亮模块即当前小节所处位置；点击任意模块可跳转对应章节（按 Esc 也可关闭）。
              </p>
              <GlobalPipelineMap
                activeChapterId={activeId}
                activeNodes={pipelineLoc.activeNodes}
                onSelectChapter={(id) => {
                  selectChapter(id);
                  setMapModalOpen(false);
                }}
                animateFlow
              />
            </div>
          </div>
        </div>
      )}

      <GlossaryModal
        open={glossaryOpen}
        onClose={() => setGlossaryOpen(false)}
        onJumpChapter={selectChapter}
      />
    </div>
  );
}
