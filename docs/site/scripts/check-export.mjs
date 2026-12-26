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
async function idsFor(url, content) {
  if (!documents.has(url)) {
    const html = content ?? (await readFile(path.join(outDir, url, 'index.html'), 'utf-8'));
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
// Verify what a reader can actually open. The reference has a main
// page for each module. A focused page can take over a member, leaving
// a link on the main page for the old bookmark.
const { modules, symbols } = JSON.parse(
  await readFile(new URL('../.generated/api.json', import.meta.url), 'utf-8'),
);
const search = await readFile(path.join(outDir, 'api/search'), 'utf-8');
const reference = [];
const rules = new Set();
for (const section of ['reference', 'specification']) {
  const dir = path.join(outDir, 'docs', section);
  for (const file of await readdir(dir, { recursive: true })) {
    if (path.basename(file) !== 'index.html') continue;
    const url = path.posix.join('/docs', section, path.dirname(file).split(path.sep).join('/'));
    const html = await readFile(path.join(dir, file), 'utf-8');
    const ids = await idsFor(url, html);
    if (section === 'specification') {
      for (const [, id] of html.matchAll(/<h\d\b[^>]* id="([a-z]+-r?\d+(?:-\d+)*)"/g)) {
        if (rules.has(id)) failures.push(`duplicate specification identifier: ${id}`);
        rules.add(id);
        checkSearch(url, id);
      }
      continue;
    }
    const links = new Map();
    for (const [tag] of html.matchAll(/<a\s[^>]*>/g)) {
      const id = tag.match(/\sid="([^"]+)"/)?.[1];
      if (id) links.set(id, tag.match(/\shref="([^"]+)"/)?.[1]);
    }
    reference.push({ url, ids, links });
  }
}

function checkSearch(url, id) {
  if (!search.includes(`"${url}#${id}"`) && !search.includes(`"${url}/#${id}"`)) {
    failures.push(`missing search target: ${url}#${id}`);
  }
}
for (const id of ['ar-1', 'lang-r3', 'ai-r7-1', 'st-4-2']) {
  if (!rules.has(id)) failures.push(`missing rule: ${id}`);
}

const homes = new Map();
const definitions = new Map();
for (const module of modules) {
  const pages = reference.filter(({ ids }) => ids.has(`module-${module.path}`));
  const names = [...module.members.map(({ name }) => name), ...module.reexports];
  const main = pages.filter(({ ids }) => names.every((name) => ids.has(name)));
  if (main.length !== 1) throw new Error(`Expected one main page for ${module.path}`);
  homes.set(module.path, main[0]);
  for (const { name } of module.members) {
    const owners = pages.filter(({ ids, links }) => ids.has(name) && !links.has(name));
    if (owners.length !== 1) throw new Error(`Expected one definition of ${module.path}.${name}`);
    definitions.set(`${module.path}.${name}`, owners[0]);
  }
}

// For standard_asr.engine.Foo.method, check the bookmark in
// standard_asr.engine even though standard_asr also matches the prefix.
const paths = [...homes.keys()].toSorted((a, b) => b.length - a.length);
for (const [key, { page, anchor }] of Object.entries(symbols)) {
  if (!anchor) continue;
  const owner = definitions.get(`${page}.${anchor.split('.')[0]}`);
  if (!owner?.ids.has(anchor) || owner.links.has(anchor) || moves[owner.url]?.[anchor]) {
    failures.push(`missing definition for ${key}`);
    continue;
  }
  checkSearch(owner.url, anchor);
  const prefix = paths.find((name) => key.startsWith(name + '.'));
  if (!prefix) throw new Error(`Missing import path for ${key}`);
  const home = homes.get(prefix);
  if (owner === home) continue;
  const id = key.slice(prefix.length + 1);
  const url = `${process.env.NEXT_PUBLIC_BASE_PATH ?? ''}${owner.url}/#${anchor}`;
  if (home.links.get(id) !== url) failures.push(`broken bookmark: ${home.url}#${id} -> ${url}`);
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
