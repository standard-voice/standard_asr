import apiData from '@/.generated/api.json';
import { type Page, source } from './source';

// Types for the neutral API data emitted by scripts/dump_api.py. The dump
// is renderer-agnostic; everything presentation-related lives on this side.

export interface AnnotationToken {
  text: string;
  target?: string;
}

export type Annotation = AnnotationToken[] | null;

export interface NamedItem {
  name?: string | null;
  annotation: Annotation;
  description: string;
  default?: string;
  status?: 'Required' | 'Property';
  resolved_default?: string;
  constraints?: string[];
}

export type DocSection =
  | { kind: 'text'; value: string }
  | { kind: 'parameters' | 'attributes'; items: NamedItem[] }
  | { kind: 'returns' | 'yields' | 'receives'; items: NamedItem[] }
  | { kind: 'raises' | 'warns'; items: NamedItem[] }
  | { kind: 'examples'; value: string }
  | { kind: 'admonition'; type: string; value: string }
  | { kind: 'deprecated'; value: string };

export interface SourceLocation {
  file: string;
  line: number;
}

export interface ApiParameter {
  name: string;
  kind: string;
  annotation: Annotation;
  default?: string;
  resolved_default?: string;
}

export interface ApiFunction {
  kind: 'function';
  name: string;
  async: boolean;
  /** griffe labels: "classmethod", "staticmethod", "async", ... */
  labels: string[];
  parameters: ApiParameter[];
  returns: Annotation;
  docstring: DocSection[];
  source: SourceLocation | null;
}

export interface ApiAttribute {
  kind: 'attribute';
  name: string;
  constant: boolean;
  /** Class attributes only: whether the field renders (set by dump_api). */
  published?: boolean;
  annotation: Annotation;
  /** The shown default: a pydantic Field() call arrives pre-unpacked. */
  default: string | null;
  resolved_default?: string;
  /** Leftover Field() keywords (gt, ge, ...), verbatim `name=value`. */
  constraints: string[];
  /** Field(description=...), the fallback when no docstring prose exists. */
  field_description: string | null;
  labels: string[];
  docstring: DocSection[];
  source: SourceLocation | null;
}

export interface ApiClass {
  kind: 'class';
  name: string;
  bases: Annotation[];
  labels: string[];
  parameters: ApiParameter[];
  docstring: DocSection[];
  attributes: ApiAttribute[];
  methods: ApiFunction[];
  source: SourceLocation | null;
}

export type ApiMember = ApiClass | ApiFunction | ApiAttribute;

export function isConstant(member: ApiMember): member is ApiAttribute & { constant: true } {
  return member.kind === 'attribute' && member.constant;
}

export interface ApiModuleData {
  path: string;
  docstring: DocSection[];
  members: ApiMember[];
  reexports: string[];
}

interface ApiData {
  package: string;
  version: string;
  modules: ApiModuleData[];
  symbols: Record<string, { page: string; anchor: string | null }>;
}

const data = apiData as unknown as ApiData;

// Each module has one main page. A focused page can claim whole members,
// including all their fields and methods. Unknown and duplicate claims
// fail the build. New members always appear on the main page.
const pages = new Map<string, Page>();
const memberPages = new Map<string, Map<string, Page>>();
for (const page of source.getPages()) {
  const { api_module: paths, api_members: selection } = page.data;
  if (selection && typeof paths !== 'string') {
    throw new Error(`${page.path}: api_members requires a single api_module`);
  }
  if (!paths) continue;
  for (const path of Array.isArray(paths) ? paths : [paths]) {
    const module = getApiModule(path);
    if (selection) {
      const owners = memberPages.get(path) ?? new Map<string, Page>();
      for (const name of selection) {
        if (!module.members.some((member) => member.name === name)) {
          throw new Error(`${page.path}: ${path} does not define ${name}`);
        }
        if (owners.has(name)) throw new Error(`Duplicate API member: ${path}.${name}`);
        owners.set(name, page);
      }
      memberPages.set(path, owners);
      continue;
    }
    if (pages.has(module.path)) {
      throw new Error(`api_module ${module.path} is declared more than once`);
    }
    pages.set(module.path, page);
  }
}
for (const module of data.modules) {
  if (!pages.has(module.path)) {
    throw new Error(
      `dump_api documents ${module.path} but no page under docs/content declares ` +
        `api_module: ${module.path}`,
    );
  }
}

export function apiModulesFor(page: Page): ApiModuleData[] {
  const { api_module: paths, api_members: selection } = page.data;
  if (!paths) return [];
  return (Array.isArray(paths) ? paths : [paths]).map((path) => {
    const module = getApiModule(path);
    const owners = memberPages.get(path);
    if (!owners) return module;
    if (selection) {
      const members = selection.map((name) => module.members.find((m) => m.name === name)!);
      return { path, members, docstring: [], reexports: [] };
    }
    // Keep the import names on the main page as links. This also preserves
    // bookmarks made before the member had a page of its own.
    return {
      ...module,
      members: module.members.filter((member) => !owners.has(member.name)),
      reexports: [...module.reexports, ...owners.keys()],
    };
  });
}

function pageFor(entry: ApiData['symbols'][string]) {
  const name = entry.anchor?.split('.')[0];
  return (name && memberPages.get(entry.page)?.get(name)) || pages.get(entry.page);
}

function getApiModule(path: string): ApiModuleData {
  const module = data.modules.find((candidate) => candidate.path === path);
  if (!module) {
    throw new Error(
      `api_module names ${path}, which dump_api does not document; ` +
        'add it to MODULE_PAGES (docs/site/scripts/dump_api.py) or fix the frontmatter',
    );
  }
  return module;
}

export function packageVersion(): string {
  return data.version;
}

/** Resolve a dotted symbol path to its documentation URL, when documented. */
export function resolveSymbol(dotted: string): string | undefined {
  const entry = data.symbols[dotted];
  if (!entry) return undefined;
  const page = pageFor(entry)?.url;
  if (!page) return undefined;
  // Trailing slash first: the site exports with `trailingSlash`, and the
  // slashless form costs a redirect on GitHub Pages before the fragment
  // can resolve.
  return `${page}/#${entry.anchor ?? `module-${entry.page}`}`;
}

export interface ExportGroup {
  id: string;
  title: string;
  links: { name: string; url: string; constant: boolean }[];
}

/** Group each import by the page that explains it. Keep every spelling in __all__. */
export function exportGroups(module: ApiModuleData): ExportGroup[] {
  const groups = new Map<string, ExportGroup>();
  for (const name of module.reexports) {
    const symbol = `${module.path}.${name}`;
    const entry = data.symbols[symbol];
    const to = pageFor(entry);
    const url = resolveSymbol(symbol);
    const member = getApiModule(entry.page).members.find((item) => item.name === entry.anchor);
    if (!to || !url || !member) throw new Error(`Missing documentation for ${symbol}`);
    const group: ExportGroup = groups.get(to.url) ?? {
      id: `imports-${module.path}-${to.slugs.at(-1)}`,
      title: to.data.title,
      links: [],
    };
    group.links.push({ name, url, constant: isConstant(member) });
    groups.set(to.url, group);
  }
  for (const group of groups.values()) {
    group.links.sort(
      (a, b) => Number(a.constant) - Number(b.constant) || a.name.localeCompare(b.name, 'en'),
    );
  }
  return [...groups.values()].toSorted((a, b) => a.title.localeCompare(b.title, 'en'));
}

/** Resolve old member links, including methods and fields under their import names. */
export function apiMoves(module: ApiModuleData): Record<string, string> {
  const moves: Record<string, string> = {};
  if (!module.reexports.length) return moves;
  const prefix = module.path + '.';
  for (const dotted of Object.keys(data.symbols)) {
    if (!dotted.startsWith(prefix)) continue;
    const id = dotted.slice(prefix.length);
    if (!module.reexports.includes(id.split('.')[0])) continue;
    const url = resolveSymbol(dotted);
    if (!url) throw new Error(`Missing target for ${dotted}`);
    moves[id] = url;
  }
  return moves;
}

/** Search accepts any public import path and unambiguous short names. */
export function apiLookups() {
  type Hit = { title: string; content: string; url: string };
  const entries = new Map<string, Hit>();
  const short = new Map<string, Hit | null>();
  for (const [key, entry] of Object.entries(data.symbols)) {
    const url = resolveSymbol(key);
    const page = pageFor(entry);
    if (!url || !page) throw new Error(`Missing search target for ${key}`);
    const hit = { title: page.data.title, content: entry.anchor ?? entry.page, url };
    entries.set(key.toLowerCase(), hit);
    if (!entry.anchor) continue;
    const name = entry.anchor.toLowerCase();
    const existing = short.get(name);
    if (existing === undefined) short.set(name, hit);
    else if (existing?.url !== hit.url) short.set(name, null);
  }
  for (const [name, hit] of short) {
    if (hit && !entries.has(name)) entries.set(name, hit);
  }
  return entries;
}

export interface ApiTocEntry {
  title: string;
  url: string;
  depth: number;
}

/** Table-of-contents entries for a module's members, mirroring mkdocstrings. */
export function apiToc(module: ApiModuleData): ApiTocEntry[] {
  const entries: ApiTocEntry[] = [];
  for (const member of module.members) {
    if (isConstant(member)) continue;
    entries.push({ title: member.name, url: `#${member.name}`, depth: 2 });
    if (member.kind === 'class') {
      for (const method of member.methods) {
        entries.push({
          title: method.name,
          url: `#${member.name}.${method.name}`,
          depth: 3,
        });
      }
    }
  }
  if (module.members.some(isConstant)) {
    entries.push({ title: 'Constants', url: `#constants-${module.path}`, depth: 2 });
  }
  for (const group of exportGroups(module)) {
    entries.push({ title: group.title, url: `#${group.id}`, depth: 2 });
  }
  return entries;
}
