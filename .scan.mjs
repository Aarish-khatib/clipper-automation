import fs from 'node:fs';
import path from 'node:path';

const root = process.argv[2];
const patterns = process.argv.slice(3);

const hits = [];
function walk(p) {
  let st;
  try { st = fs.statSync(p); } catch { return; }
  if (st.isDirectory()) {
    if (p.includes('node_modules') || p.includes('.venv') || p.includes('__pycache__') || p.includes('.pytest_cache')) return;
    for (const e of fs.readdirSync(p)) walk(path.join(p, e));
  } else if (st.isFile()) {
    const ext = path.extname(p).toLowerCase();
    if (!['.py', '.md', '.yaml', '.yml', '.json', '.txt', '.bat', '.ps1', '.html', '.cfg', '.ini', '.csv'].includes(ext)) return;
    let text;
    try { text = fs.readFileSync(p, 'utf8'); } catch { return; }
    const lines = text.split('\n');
    lines.forEach((line, i) => {
      for (const pat of patterns) {
        const re = new RegExp(pat, 'i');
        if (re.test(line)) {
          hits.push(path.relative(root, p).replace(/\\/g, '/') + ':' + (i + 1) + ': ' + line.trim().slice(0, 200));
          break;
        }
      }
    });
  }
}
walk(root);
console.log(hits.join('\n'));
console.log('--- total: ' + hits.length + ' ---');
