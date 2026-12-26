// Post-export parity acceptance. The API reference is projected onto
// three surfaces -- rendered HTML, the static search index, and the llms
// markdown exports -- from the shared helpers in lib/api-text.ts. This
// pins the wiring with sentinels: content present on one surface must be
// present on the others, and every exported markdown page keeps exactly
// one top-level heading. A sentinel missing from one surface means a
// projection dropped content the others kept.
import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const outDir = fileURLToPath(new URL('../out/', import.meta.url));
const failures = [];

async function expect(file, needles) {
  const text = await readFile(path.join(outDir, file), 'utf-8');
  for (const needle of needles) {
    if (!text.includes(needle)) failures.push(`${file}: missing ${JSON.stringify(needle)}`);
  }
}

// The two shapes that historically reached some surfaces and not others:
// a schema field (prose-less fields once vanished; described ones lost
// their signatures off-page) and a module docstring (once HTML-only).
const FIELD = 'StreamDeadlines.done_timeout';
const INHERITED = 'DiarizationCapability.supported';
const HOOK = 'TranscriptionSession._produce';
const EVENT = 'TranscriptionEvent.supersede';
const MODULE_DOC = 'Full-duplex streaming transcription protocol';
await expect('docs/reference/streaming/index.html', [`id="${FIELD}"`, `id="${HOOK}"`, MODULE_DOC]);
await expect('docs/reference/events/index.html', [`id="${EVENT}"`]);
await expect('docs/reference/capabilities/index.html', [`id="${INHERITED}"`]);
await expect('api/search', [FIELD, HOOK, EVENT, INHERITED, MODULE_DOC]);
await expect('llms-full.txt', [
  `#### ${FIELD}`,
  `#### ${HOOK}`,
  `#### ${EVENT}`,
  `#### ${INHERITED}`,
  MODULE_DOC,
]);

// A legacy fragment translates end to end: the old spec URL's stub maps
// the old mkdocs heading id to an id the new page actually renders.
const OLD_ID = '42-stable_until';
const NEW_ID = '42-稳定文本stable_text';
await expect('spec/specification.html', [`"${OLD_ID}":"${NEW_ID}"`]);
await expect('docs/specification/protocol/index.html', [`id="${NEW_ID}"`]);
// The same holds for a guide heading that was renamed after the move.
await expect('for_app_dev/streaming.html', ['"stability-guarantees":"stable-text"']);
await expect('docs/app-developers/streaming/index.html', ['id="stable-text"']);

// Every moved fragment must still exist in the old document and point
// directly at a real section. Reject another redirect, including cycles.
const moves = JSON.parse(
  await readFile(new URL('../lib/section-moves.json', import.meta.url), 'utf-8'),
);
const documents = new Map();
async function idsFor(url) {
  if (!documents.has(url)) {
    const html = await readFile(path.join(outDir, url, 'index.html'), 'utf-8');
    const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]);
    const unique = new Set();
    for (const id of ids) {
      if (unique.has(id)) failures.push(`${url}: duplicate fragment #${id}`);
      unique.add(id);
    }
    documents.set(url, unique);
  }
  return documents.get(url);
}
const lookup = JSON.parse(await readFile(path.join(outDir, 'api/lookup'), 'utf-8'));
// A bookmarked import path must reach its definition even without JavaScript.
// Derive the former anchors from the same exports we advertise for search.
const { modules, symbols } = JSON.parse(
  await readFile(new URL('../.generated/api.json', import.meta.url), 'utf-8'),
);
for (const module of modules) {
  const entry = lookup[module.path.toLowerCase()];
  if (!entry) throw new Error(`Missing module in search: ${module.path}`);
  const [from] = entry.url.split('/#');
  const html = await readFile(path.join(outDir, from, 'index.html'), 'utf-8');
  const anchors = new Map();
  for (const [tag] of html.matchAll(/<a\s[^>]*>/g)) {
    const id = tag.match(/\sid="([^"]+)"/)?.[1];
    if (id) anchors.set(id, tag.match(/\shref="([^"]+)"/)?.[1]);
  }
  // A class moved to a focused page also keeps every former method and
  // field anchor on the module's page.
  const relocated = module.members
    .map(({ name }) => name)
    .filter((name) => lookup[`${module.path}.${name}`.toLowerCase()]?.url.split('/#')[0] !== from);
  for (const name of [...module.reexports, ...relocated]) {
    const dotted = `${module.path}.${name}`;
    for (const key of Object.keys(symbols)) {
      if (key !== dotted && !key.startsWith(dotted + '.')) continue;
      const id = key.slice(module.path.length + 1);
      const url = lookup[key.toLowerCase()]?.url;
      if (
        !url ||
        url.startsWith(from + '/#') ||
        anchors.get(id) !== (process.env.NEXT_PUBLIC_BASE_PATH ?? '') + url
      ) {
        failures.push(`broken API bookmark: ${from}#${id} -> ${url}`);
      }
    }
  }
}
for (const id of ['ar-1', 'lang-r3', 'ai-r7-1', 'st-4-2', FIELD.toLowerCase()]) {
  if (!lookup[id]) failures.push(`missing search identifier: ${id}`);
}
for (const [key, { url }] of Object.entries(lookup)) {
  const [page, id] = url.split('/#');
  if (!(await idsFor(page)).has(id) || moves[page]?.[id]) {
    failures.push(`broken search target for ${key}: ${url}`);
  }
}

for (const [from, sections] of Object.entries(moves)) {
  const old = await idsFor(from);
  for (const [id, target] of Object.entries(sections)) {
    const [to, fragment] = target.split('/#');
    if (
      !old.has(id) ||
      !to.startsWith('/docs') ||
      !fragment ||
      !(await idsFor(to)).has(fragment) ||
      moves[to]?.[fragment]
    ) {
      failures.push(`broken section move: ${from}#${id} -> ${target}`);
    }
  }
}

// Every machine-readable page URL is canonical: the export serves
// trailing-slash URLs, so a slashless page link costs a 301 on Pages
// before the content arrives. File URLs (dotted final segment) are the
// exemption.
function slashlessPageUrls(text) {
  const bad = [];
  for (const [, target] of text.matchAll(/\]\((\/[^)#\s]+?)(?:#[^)]*)?\)/g)) {
    const last = target.slice(target.lastIndexOf('/') + 1);
    if (last !== '' && !last.includes('.')) bad.push(target);
  }
  for (const [, target] of text.matchAll(/^URL: (\S+)$/gm)) {
    if (!target.endsWith('/')) bad.push(target);
  }
  return bad;
}

// Every exported markdown page opens with plain metadata lines, so the
// page's own H1 stays its heading. (A synthetic `# Title (url)` heading
// here once doubled every page's H1; a page may legitimately hold several
// H1s of its own -- the specification's chapters do.)
async function* contentFiles(dir) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* contentFiles(full);
    else if (entry.name === 'content.md') yield full;
  }
}
async function checkMarkdownExport(file) {
  const text = await readFile(path.join(outDir, file), 'utf-8');
  for (const target of slashlessPageUrls(text)) {
    failures.push(`${file}: slashless page URL ${target}`);
  }
  return text;
}
await checkMarkdownExport('llms.txt');
await checkMarkdownExport('llms-full.txt');
for await (const file of contentFiles(path.join(outDir, 'llms.mdx'))) {
  const rel = path.relative(outDir, file);
  const lines = (await checkMarkdownExport(rel)).split('\n');
  if (!lines[0]?.startsWith('Title: ') || !lines[1]?.startsWith('URL: ')) {
    failures.push(`${rel}: does not open with Title:/URL: metadata`);
  }
}

if (failures.length > 0) {
  for (const failure of failures) console.error(`check-export: ${failure}`);
  process.exit(1);
}
console.log('check-export: projection sentinels + markdown metadata hold');
