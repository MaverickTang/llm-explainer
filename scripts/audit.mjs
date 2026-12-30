import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import katex from 'katex';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const srcDir = path.join(rootDir, 'src');

function walk(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full, out);
    else if (/\.(js|jsx)$/.test(entry.name)) out.push(full);
  }
  return out;
}

const args = process.argv.slice(2);
let files = [];
const filesFlagIdx = args.indexOf('--files');
if (filesFlagIdx >= 0) {
  files = args
    .slice(filesFlagIdx + 1)
    .filter((f) => !f.startsWith('--'))
    .map((f) => path.resolve(rootDir, f));
} else {
  files = walk(srcDir);
}

let errors = 0;
let checkedLatex = 0;

function fail(msg) {
  console.error('✗', msg);
  errors += 1;
}

const BAD_DOUBLE_RE = /\\\\(text|frac|dfrac|mathrm|operatorname|max|min|le|ge|approx|times|cdot|left|right|begin|end|sum|sqrt|partial|mathbb|alpha|beta|gamma|sigma|Delta|;)/;

for (const file of files) {
  if (!fs.existsSync(file)) {
    fail(`File not found: ${path.relative(rootDir, file)}`);
    continue;
  }
  const rel = path.relative(rootDir, file);
  const content = fs.readFileSync(file, 'utf8');

  // 1. Forbid legacy .formula-box usage
  if (/formula-box/.test(content)) {
    fail(`${rel}: found legacy .formula-box`);
  }

  // 2. Validate every String.raw`...` KaTeX template
  const rawRe = /String\.raw`([\s\S]*?)`/g;
  let m;
  while ((m = rawRe.exec(content)) !== null) {
    const expr = m[1];
    const lineNum = content.slice(0, m.index).split('\n').length;

    const badDouble = expr.match(BAD_DOUBLE_RE);
    if (badDouble) {
      fail(`${rel}:${lineNum}: accidental double backslash command "${badDouble[0]}" in String.raw`);
    }

    const cleanLen = expr.replace(/\s+/g, '').length;
    if (cleanLen > 45 && !/\\begin\{(aligned|cases|array|bmatrix|pmatrix)\}/.test(expr)) {
      fail(`${rel}:${lineNum}: wide single-line display KaTeX (${cleanLen} chars without aligned/cases/array)`);
    }

    try {
      katex.renderToString(expr, { displayMode: true, throwOnError: true, strict: 'ignore' });
      checkedLatex += 1;
    } catch (err) {
      fail(`${rel}:${lineNum}: KaTeX parse error -> ${err.message}`);
    }
  }
}

// 3. Structural invariants (always verify)
const appPath = path.join(srcDir, 'App.jsx');
if (fs.existsSync(appPath)) {
  const appText = fs.readFileSync(appPath, 'utf8');
  if (!appText.includes('llm-explainer-completed-v1')) {
    fail('src/App.jsx: missing required progress key llm-explainer-completed-v1');
  }
  if (!appText.includes('https://mavericreate.top/ai-agent/')) {
    fail('src/App.jsx: missing cross-site link to https://mavericreate.top/ai-agent/');
  }
}

const ch4Path = path.join(srcDir, 'components/stages/TransformerBlockStage.jsx');
if (fs.existsSync(ch4Path)) {
  const ch4Text = fs.readFileSync(ch4Path, 'utf8');
  if (/layerNum/.test(ch4Text) || /min="1"\s*max="32"/.test(ch4Text)) {
    fail('src/components/stages/TransformerBlockStage.jsx: fake 1..32 layerNum slider must remain removed');
  }
}

// 4. Regression guards across all scanned files
for (const file of files) {
  const rel = path.relative(rootDir, file);
  const content = fs.readFileSync(file, 'utf8');
  if (/sub-pipeline-bar/.test(content)) fail(`${rel}: removed duplicate sub-pipeline-bar reappeared`);
  if (/RELAY_ITEMS/.test(content)) fail(`${rel}: removed duplicate RELAY_ITEMS bar reappeared`);
  if (/等待查 Embedding 表/.test(content)) fail(`${rel}: removed empty placeholder reappeared`);
  if (/active\s*\?\s*'#121214'\s*:\s*'#121214'/.test(content)) fail(`${rel}: Ch1 highlight bug reappeared`);
}

console.log(`Scanned ${files.length} source file(s), verified ${checkedLatex} KaTeX String.raw expression(s).`);
if (errors > 0) {
  console.error(`\nAudit failed with ${errors} error(s).`);
  process.exit(1);
}
console.log('✓ All static audits passed!');
