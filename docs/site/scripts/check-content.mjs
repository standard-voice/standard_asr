// Fumadocs silently skips stale navigation entries. Check each folder's
// local list before compilation. A file omitted from a list still ships
// and the "..." entry adds it to the sidebar.
import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const contentDir = fileURLToPath(new URL('../../content/', import.meta.url));
const pages = new Set();
const menus = new Map();
const failures = [];

async function walk(dir) {
  for (const entry of await readdir(path.join(contentDir, dir), { withFileTypes: true })) {
    if (entry.name.startsWith('.')) continue;
    const name = path.posix.join(dir, entry.name);
    const file = path.join(contentDir, name);
    if (entry.isDirectory()) {
      await walk(name);
    } else if (entry.name === 'meta.json') {
      const { pages: entries } = JSON.parse(await readFile(file, 'utf-8'));
      menus.set(dir, entries);
    } else if (entry.name.endsWith('.md')) {
      pages.add(name.slice(0, -3));
    } else {
      // In particular, never ship MDX with executable JSX or imports
      // that the Markdown prose and HTML guards cannot check.
      failures.push(`unexpected file ${name}. Publish plain .md pages only.`);
    }
  }
}

await walk('');
if (!menus.has('')) failures.push('missing root meta.json');
for (const [dir, entries] of menus) {
  const menu = path.posix.join(dir, 'meta.json');
  if (!Array.isArray(entries) || !entries.includes('...')) {
    failures.push(`${menu} needs a pages array with a "..." entry for unlisted pages`);
    continue;
  }
  const seen = new Set();
  for (const entry of entries) {
    if (seen.has(entry)) failures.push(`${menu} repeats ${entry}`);
    seen.add(entry);
    if (entry === '...' || /^---.*---$/.test(entry) || /^\[.*\]\(.*\)$/.test(entry)) continue;
    const name = path.posix.join(dir, entry);
    if (!pages.has(name) && !menus.has(name))
      failures.push(`${menu} names a missing page or folder: ${entry}`);
  }
}
if (failures.length) throw new Error(failures.join('\n'));
console.log(`check-content: ${menus.size} menus, ${pages.size} Markdown pages`);
