# LLM 工作原理零基础交互指南 (`llm-explainer`) — 项目说明与 Agent 交接文档

> **给接手 Agent 的说明**：本文档用于帮助你无需历史上下文即可快速接手并继续迭代 `llm-explainer/`。当前目录是一个完全独立的前端纯静态教学网站，位于父级科研仓库中，但内容与外层研究论文**彻底解耦**。

---

## 1. 项目定位与用户核心约束（必读）

1. **受众定位（零基础、通用科普）**：
   - 目标读者是**以前完全没有读过神经网络和 Transformer** 的初学者。
   - **禁止**引入外层父仓库的具体论文内容（例如 RefBound、Phi-4 特定实验参数、MMVQ/MMQ 内核名称等），所有术语必须从生活类比与直观图形讲起。
2. **交互形式**：
   - 以**交互式分步动画**为核心（`上一步` / `自动播放` / `下一步` / `重置` + 实时状态/张量维度条 + 可调节交互控件），让用户一步步看到数字、矩阵行、注意力权重和缓存是如何变化的。
3. **部署约束（纯静态 + GitHub Pages 就绪）**：
   - 必须保持 **100% 纯静态前端架构**（无后端接口、无必须联网加载的外部字体或 CDN 资源）。
   - `vite.config.js` 已配置 `base: './'`，确保 `npm run build` 输出的 `dist/` 可以直接部署到任意 GitHub Pages 子路径下。

---

## 2. 技术栈与常用命令

- **技术栈**：`React 18.3.1` + `Vite 6` + `lucide-react` + 原生 CSS 变量设计系统（未使用 Tailwind 或重量级 UI 库，打包体积极小）。
- **节点版本参考**：本地环境 Node `v22.4.1` / npm `10.8.1`，依赖已安装在 `node_modules/`（`npm install` 共 66 个包）。

### 本地开发与静态构建命令

```bash
cd llm-explainer

# 启动本地热更新预览（默认 http://localhost:5173）
npm run dev

# 构建 100% 纯静态产物到 dist/
npm run build

# 本地预览 dist/ 静态构建结果
npm run preview
```

### GitHub Pages 部署方式

#### 方式 A：GitHub Actions 自动构建发布（推荐）
1. 在 GitHub 上新建一个空仓库（例如 `llm-explainer`）。
2. 在本地项目根目录执行：

```bash
git init -b main
git add .
git commit -m "feat: 6-chapter interactive LLM explainer"
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

3. 打开 GitHub 仓库 → **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。
4. 仓库已内置 `.github/workflows/deploy.yml`，推送到 `main` 分支后会自动执行 `npm ci && npm run build` 并发布 `dist/`。

#### 方式 B：静态产物直推
直接把 `npm run build` 生成的 `dist/` 内容推送到目标静态托管分支（因 `base: './'` 已配好，无需再改路径前缀）。

---

## 3. 目录结构与 6 章模块清单

```text
llm-explainer/
├── .github/workflows/deploy.yml        # GitHub Actions 自动构建并发布 dist/ 到 Pages
├── .gitignore                          # 忽略 node_modules/、dist/、.DS_Store 等
├── index.html                          # 中文入口页与标题
├── package.json                        # React / Vite / lucide-react 依赖与脚本
├── vite.config.js                      # React 插件与 base: './' 静态相对路径配置
├── dist/                               # npm run build 生成的纯静态部署产物
└── src/
    ├── main.jsx                        # React 挂载入口
    ├── index.css                       # 对齐 mavericreate.top 的曜石暗黑极简出版风设计系统与全局语义变量
    ├── App.jsx                         # 顶层布局、localStorage 进度保存、术语弹窗、6 章与测验注册表
    └── components/
        ├── PipelineMap.jsx             # 端到端全景总流程图（顶部与每章内嵌步进联动高亮，支持自定义光流序列）
        ├── MathDeepDive.jsx            # 可折叠逐步矩阵与公式拆解组件
        ├── ChapterQuiz.jsx             # 每章末尾 10 秒互动自测卡片
        ├── GlossaryModal.jsx           # 可搜索全站核心术语速查词典弹窗（22 词）
        ├── StepControls.jsx            # 分步动画播放器（支持 1×/0.5× 播放速度与全局定位光流转发）
        └── stages/
            ├── NeuralBasicsStage.jsx   # 第 1 章：自回归闭环 SVG、实时神经元拓扑/ReLU 图、X[1,3]×W[3,4] 矩阵乘、梯度纠错实验
            ├── TokenizerStage.jsx      # 第 2 章：5 步流图 SVG、BPE 子词拆解、Embedding 2D 语义图、RoPE 旋转编码示意图
            ├── AttentionStage.jsx      # 第 3 章：Q/K/V 投影图、Q·Kᵀ/√d 三矩阵拆解、2D 点积几何实验、Softmax 对比、MHA vs GQA 图解
            ├── TransformerBlockStage.jsx # 第 4 章：可点击 Transformer Block 架构 SVG、RMSNorm/残差/FFN 拆解、Greedy/Temp/Top-p 采样
            ├── KvCacheStage.jsx        # 第 5 章：全流程光流联动（Prefill → Decode 1~3 → <EOS> 停机）、KV Cache 开/关对照、GQA 显存估算器
            └── LifecycleStage.jsx      # 第 6 章：三阶段训练漏斗、RAG 流程图、上下文窗口滑块、CoT 思维链与 Agent 工具闭环
```

---

## 4. 视觉规范与组件扩展约定

### 4.1 视觉规范与全局语义色彩变量（对齐 `mavericreate.top`，定义于 `src/index.css` `:root`）
- **底座色板**：主背景 `--bg: #0b0b0c`、卡片 `--surface: #121214`、画布 `--surface-stage: #0f0f11`、正文 `--ink: #f2efe9`、次要文字 `--ink-muted: #a19f9a`、微标签 `--ink-subtle: #6c6a66`、细线边框 `--border: rgba(255, 255, 255, 0.09)`、签名强调色 `--accent: #d4735e`（陶土珊瑚）。
- **容器与字体**：大容器直角 `0px` + 零阴影，交互胶囊 `999px`；标题/正文使用 `Inter` + 系统中文字体回退，微标签与代码使用 `JetBrains Mono` + `ui-monospace`。

全站 6 个章节必须保持以下暗色适配语义颜色一致，避免读者混淆：

| 语义角色 | CSS 变量（主色 / 暗底 / 暗边） | 含义 |
|---|---|---|
| Query / 输入行 | `--q-color` (`#7ab3f8`) / `rgba(122,179,248,0.12)` / `rgba(122,179,248,0.34)` | 当前查询向量、输入矩阵行 |
| Key 索引键 | `--k-color` (`#52d1a0`) / `rgba(82,209,160,0.11)` / `rgba(82,209,160,0.34)` | Attention 中的 Key |
| Value / 训练参数 | `--v-color` (`#eab354`) / `rgba(234,179,84,0.11)` / `rgba(234,179,84,0.34)` | Attention 中的 Value、神经元权重/训练期 |
| 权重 / 概率分布 | `--w-color` (`#b497f8`) / `rgba(180,151,248,0.12)` / `rgba(180,151,248,0.36)` | 注意力权重热力图、概率条 |
| KV Cache / 已完成 | `--kv-color` (`#4fd1c5`) / `rgba(79,209,197,0.11)` / `rgba(79,209,197,0.34)` | 历史缓存槽位、已完成状态 |
| 高亮 / 丢弃 / 瓶颈 | `--hot-color` (`#d4735e`) / `rgba(212,115,94,0.13)` / `rgba(212,115,94,0.40)` | 新写入槽位、被否决/裁剪、瓶颈警示（与主站陶土色统一） |
| 正确 / 通过 | `--ok-color` (`#63d48c`) / `rgba(99,212,140,0.11)` / `rgba(99,212,140,0.34)` | 命中确认、掌握标记 |

### 4.2 `StepControls` 组件接口（`src/components/StepControls.jsx`）
每章 Stage 组件都通过 `<StepControls>` 渲染统一的控制条、步骤胶囊、步骤标题说明和右侧张量维度胶囊：
- `steps`: `Array<{ short?: string, title: string, desc: string }>`
- `stepIndex`: 当前步骤索引（从 `0` 开始）
- `onStepChange`: 更新步骤回调（需支持函数式更新 `prev => ...`，供 `自动播放` 定时器每 2200ms 推进）
- `shapes`: `Array<{ label: string, tone?: 'q' | 'k' | 'v' | 'w' | 'kv' | 'hot' }>`（显示在右上角的实时维度/状态条）
- `children`: 当前步骤下的主画布内容

### 4.3 如何增删或调整章节
在 `src/App.jsx` 的 `CHAPTERS` 数组中增删对象即可自动同步更新：
- 桌面端左侧粘性导航目录 + 学习进度条
- 移动端顶部横向胶囊导航
- 主内容区的章节卡片、生活类比框（`analogy`）与`标记已掌握`状态（当用户播放或点击到某章最后一步时，会自动触发 `onStepVisited` 将该章标记为已掌握）。

---

## 5. 当前状态与已完成项

### 已完成
- ✅ 6 个零基础通用章节全部升级完成（每章均含内嵌全景定位流程图、局部 SVG 流程图、互动实验、可折叠 `<MathDeepDive>` 底层公式拆解与 10 秒自测）。
- ✅ 第 5 章已将顺序执行光流直接联动到内嵌的全局总流程图，直观展示每一轮 Decode 都会完整遍历一次 LLM 主干（Prefill → Decode 1~3 → `<EOS>` 停机退出循环）。
- ✅ 全站配套 22 词可搜索术语词典弹窗、`localStorage` 学习进度持久化、1×/0.5× 播放速度切换、章内总图全局收起/展开。
- ✅ 已通过真实浏览器桌面端（`1280×800`）与移动端（`390×844`）视觉与交互走查，并通过 `npm run build` 生产构建（0 警告/0 错误）。
- ✅ 已预置 `.gitignore` 与 `.github/workflows/deploy.yml` GitHub Pages 自动构建发布工作流。
- ✅ 源码已剥离全部特定论文/进阶加速专有内容，保持通用 LLM 底座定位；后续可复用本项目的视觉设计系统（`src/index.css`）与交互组件（`StepControls`、`PipelineMap`、`MathDeepDive`、`ChapterQuiz`、`GlossaryModal`）构建系列姊妹站（如 HeteroSpec 论文解读站、多模态模型 VLM 交互指南等）。
