import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, BookMarked, Search, X } from 'lucide-react';

const TERMS = [
  {
    term: 'Autoregressive（自回归）',
    zh: '自回归文字接龙',
    cat: '基础',
    chId: 'ch1',
    chLabel: '第 1 章',
    desc: '模型每次只预测 1 个下一个词，然后把它拼回上文末尾，作为下一步的输入继续猜再下一个词。',
  },
  {
    term: 'Weights / Parameters（权重参数）',
    zh: '神经网络经验旋钮',
    cat: '基础',
    chId: 'ch1',
    chLabel: '第 1 章',
    desc: '神经元连线上的数字（如 7B = 70 亿个数字）。训练时反复调节它们，上线推理时则冻结只读。',
  },
  {
    term: 'Activation（激活函数）',
    zh: '非线性开关（ReLU / SiLU）',
    cat: '基础',
    chId: 'ch1',
    chLabel: '第 1 章',
    desc: '加权求和后经过的弯折开关函数；没有它，多层矩阵乘法会退化成单层线性变换。',
  },
  {
    term: 'Token & Tokenizer（词元与分词器）',
    zh: '子词切分碎片',
    cat: '基础',
    chId: 'ch2',
    chLabel: '第 2 章',
    desc: '把人类文本切分成常见词块（BPE）并映射成唯一整数 ID，既省词表又不会遇到生僻词报错。',
  },
  {
    term: 'Embedding（词向量）',
    zh: '词义坐标查表',
    cat: '基础',
    chId: 'ch2',
    chLabel: '第 2 章',
    desc: '把每个 Token ID 查表变成一排固定长度（d_model）的数字向量，语义相近的词在空间里靠得更近。',
  },
  {
    term: 'RoPE（旋转位置编码）',
    zh: '相对位置角度编码',
    cat: '基础',
    chId: 'ch2',
    chLabel: '第 2 章',
    desc: '现代 LLM 常用的位置编码方式，通过按位置索引旋转向量角度，让注意力天然感知词与词的相对距离。',
  },
  {
    term: 'Query / Key / Value (Q, K, V)',
    zh: '查询 / 索引键 / 内容值',
    cat: 'Transformer',
    chId: 'ch3',
    chLabel: '第 3 章',
    desc: '输入向量乘以三套权重投影出来的三个角色：Q 提问、K 被检索、V 提供实际吸收的语义内容。',
  },
  {
    term: 'Causal Mask（因果掩码）',
    zh: '防偷看未来遮罩',
    cat: 'Transformer',
    chId: 'ch3',
    chLabel: '第 3 章',
    desc: '把相似度矩阵右上角（未来词）设成 -∞，经 Softmax 后自动变为 0%，保证只能看过去不能偷看未来。',
  },
  {
    term: 'Softmax & ÷√d',
    zh: '缩放归一化',
    cat: 'Transformer',
    chId: 'ch3',
    chLabel: '第 3 章',
    desc: '先除以 √d 稳住方差防止极端化，再用 eˣ 归一化成总和为 100% 的概率比重。',
  },
  {
    term: 'MHA / GQA（多头与分组查询注意力）',
    zh: '多视角并行注意力',
    cat: 'Transformer',
    chId: 'ch3',
    chLabel: '第 3 章',
    desc: 'MHA 让多个专家头各自拥有一套 K/V；GQA 让多个 Q 头共享同一组 K/V，大幅节省 KV Cache 显存。',
  },
  {
    term: 'RMSNorm（均方根归一化）',
    zh: '数值尺度稳定器',
    cat: 'Transformer',
    chId: 'ch4',
    chLabel: '第 4 章',
    desc: '在进入 Attention 和 FFN 前把向量数值拉回稳定尺度，防止堆叠几十层后数值爆炸或消失。',
  },
  {
    term: 'Residual Connection（残差连接）',
    zh: '信号直通高速公路 (+x)',
    cat: 'Transformer',
    chId: 'ch4',
    chLabel: '第 4 章',
    desc: '把模块输出直接加回原始输入 x + f(x)，确保浅层原始语义顺畅直达深层。',
  },
  {
    term: 'FFN / MLP（前馈神经网络）',
    zh: '升维闭门思考层',
    cat: 'Transformer',
    chId: 'ch4',
    chLabel: '第 4 章',
    desc: '对每个词独立做 d → 4d → d 升维再降维，消化上下文并从权重里检索事实知识。',
  },
  {
    term: 'LM Head & Logits',
    zh: '词表打分头',
    cat: 'Transformer',
    chId: 'ch4',
    chLabel: '第 4 章',
    desc: '把最后一层向量乘以词表矩阵，给词典里所有候选词打出原始分数（Logits）。',
  },
  {
    term: 'Temperature & Top-p',
    zh: '温度与核采样',
    cat: 'Transformer',
    chId: 'ch4',
    chLabel: '第 4 章',
    desc: 'Temperature 控制概率分布陡峭还是平缓；Top-p 只在累计概率达标的核心候选词中抽样，过滤荒谬长尾词。',
  },
  {
    term: 'Prefill vs Decode',
    zh: '预填与逐字解码',
    cat: '推理与缓存',
    chId: 'ch5',
    chLabel: '第 5 章',
    desc: 'Prefill 一次性并行读完用户提示词并建好缓存；Decode 每次只送入 1 个新词吐出下 1 个字。',
  },
  {
    term: 'KV Cache（键值缓存）',
    zh: '历史 K/V 显存笔记本',
    cat: '推理与缓存',
    chId: 'ch5',
    chLabel: '第 5 章',
    desc: '把算过的历史 K、V 向量缓存在显存槽位里，Decode 阶段无需重算整段历史，直接读取复用。',
  },
  {
    term: 'Memory-Bound（显存带宽瓶颈）',
    zh: '搬运权重受限',
    cat: '推理与缓存',
    chId: 'ch5',
    chLabel: '第 5 章',
    desc: 'Decode 每算 1 个词就要把几十 GB 权重从显存搬一遍，耗时卡在搬运而非计算。',
  },
  {
    term: '<EOS>（End of Sequence）',
    zh: '序列结束符 / 停止词',
    cat: '推理与缓存',
    chId: 'ch5',
    chLabel: '第 5 章',
    desc: '词典里隐藏的特殊控制词（如 <|im_end|> / <|eot_id|>）。一旦模型觉得回答说完并把 <EOS> 排到第 1 名，外层程序就会立刻跳出 Decode 循环。',
  },
  {
    term: 'Pre-training / SFT / RLHF',
    zh: '模型养成三阶段',
    cat: '训练与应用',
    chId: 'ch6',
    chLabel: '第 6 章',
    desc: '预训练读万卷书攒知识，SFT 学会问答礼仪，RLHF/DPO 用人类偏好对齐变得条理、诚实、安全。',
  },
  {
    term: 'Context Window / Hallucination / RAG',
    zh: '上下文窗口 / 幻觉 / 检索增强',
    cat: '训练与应用',
    chId: 'ch6',
    chLabel: '第 6 章',
    desc: '窗口即单次能记住的 Token 容量上限；幻觉源于概率接龙而非精确查库；RAG 先查真资料再塞进上下文。',
  },
  {
    term: 'CoT & Tool Calling（思维链与工具）',
    zh: '草稿纸推理与 Agent 调用',
    cat: '训练与应用',
    chId: 'ch6',
    chLabel: '第 6 章',
    desc: 'CoT 先生成中间推理步骤再给答案，本质是给自己留草稿纸；Agent 把搜索/代码结果接回上下文继续推理。',
  },
  {
    term: 'HBM / VRAM（GPU 显存大仓库）',
    zh: '显卡高带宽显存',
    cat: '推理与缓存',
    chId: 'ch7',
    chLabel: '第 7 章',
    desc: '存放常驻模型冻结权重、历史 KV Cache 与中间激活的显卡大仓库（如 RTX A5000 为 24 GB）。Decode 阶段真正的瓶颈就是从这里往芯片内部搬数据。',
  },
  {
    term: 'SRAM & Tensor Core（片上缓存与计算核心）',
    zh: 'GPU 芯片内部高速缓存与算力引擎',
    cat: '推理与缓存',
    chId: 'ch7',
    chLabel: '第 7 章',
    desc: '位于 GPU 芯片核心内部，容量极小（几十 MB）但读写极快；所有矩阵乘法和分块 Softmax 都在这里瞬间算完，绝大多数时间在等 HBM 把数据搬过来。',
  },
  {
    term: 'PCIe 总线',
    zh: 'CPU 与 GPU 之间的通信通道',
    cat: '推理与缓存',
    chId: 'ch7',
    chLabel: '第 7 章',
    desc: '只在启动加载模型时传输几 GB 的权重文件（仅 1 次）；进入推理循环后每次只传几个字节的 Token ID 与控制指令，不是逐词解码的瓶颈。',
  },
];

const CATEGORIES = ['全部', '基础', 'Transformer', '推理与缓存', '训练与应用'];

/**
 * Searchable glossary modal linking every key LLM term back to its animated chapter.
 */
export default function GlossaryModal({ open, onClose, onJumpChapter }) {
  const [query, setQuery] = useState('');
  const [cat, setCat] = useState('全部');

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape') onClose?.();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return TERMS.filter((t) => {
      const catOk = cat === '全部' || t.cat === cat;
      if (!catOk) return false;
      if (!q) return true;
      return (
        t.term.toLowerCase().includes(q) ||
        t.zh.toLowerCase().includes(q) ||
        t.desc.toLowerCase().includes(q)
      );
    });
  }, [query, cat]);

  if (!open) return null;

  return (
    <div
      className="glossary-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="LLM 核心术语速查表"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose?.();
      }}
    >
      <div className="glossary-modal anim-pop">
        <div className="glossary-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0, flex: 1 }}>
            <BookMarked size={18} style={{ color: 'var(--q-color)', flexShrink: 0 }} />
            <h3 style={{ margin: 0, fontSize: 15.5, lineHeight: 1.35 }}>
              LLM 核心术语速查词典 <span style={{ whiteSpace: 'nowrap' }}>（{TERMS.length} 词）</span>
            </h3>
          </div>
          <button
            type="button"
            className="ctrl-btn"
            style={{ whiteSpace: 'nowrap', flexShrink: 0 }}
            onClick={onClose}
            aria-label="关闭术语词典"
          >
            <X size={15} /> 关闭
          </button>
        </div>

        <div className="glossary-controls">
          <div className="glossary-search-wrap">
            <Search size={14} className="glossary-search-icon" />
            <input
              type="text"
              className="glossary-search-input"
              placeholder="搜索英文或中文术语，例如：KV Cache、Softmax、RoPE、幻觉..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div className="sub-toolbar" style={{ marginBottom: 0 }}>
            {CATEGORIES.map((c) => (
              <button
                key={c}
                type="button"
                className={`seg-btn ${cat === c ? 'active' : ''}`}
                onClick={() => setCat(c)}
              >
                {c}
              </button>
            ))}
          </div>
        </div>

        <div className="glossary-list">
          {filtered.length === 0 ? (
            <div style={{ padding: 24, textAlign: 'center', color: 'var(--ink-subtle)', fontSize: 13.5 }}>
              没有找到匹配的术语，请换个关键词试试。
            </div>
          ) : (
            filtered.map((item) => (
              <div key={item.term} className="glossary-item">
                <div className="glossary-item-top">
                  <div>
                    <div className="glossary-term">{item.term}</div>
                    <div className="glossary-zh">{item.zh}</div>
                  </div>
                  <button
                    type="button"
                    className="locator-chip tone-q active"
                    onClick={() => {
                      onClose?.();
                      onJumpChapter?.(item.chId);
                    }}
                  >
                    <span>去{item.chLabel}看动画</span>
                    <ArrowRight size={12} />
                  </button>
                </div>
                <p className="glossary-desc">{item.desc}</p>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
