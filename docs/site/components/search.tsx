'use client';
import {
  SearchDialog,
  SearchDialogClose,
  SearchDialogContent,
  SearchDialogHeader,
  SearchDialogIcon,
  SearchDialogInput,
  SearchDialogList,
  SearchDialogOverlay,
  type SharedProps,
} from 'fumadocs-ui/components/dialog/search';
import { useDocsSearch } from 'fumadocs-core/search/client';
import { staticClient } from 'fumadocs-core/search/client/orama-static';
import { basePath } from '@/lib/shared';

// The static search client does not read Next's basePath, so the index URL
// must carry it explicitly (it 404s on GitHub Pages otherwise).
const fullText = staticClient({ from: `${basePath}/api/search` });
type Hit = { title: string; content: string; url: string };
let lookup: Promise<Record<string, Hit>> | undefined;

async function exactMatch(query: string) {
  // Accept the printed reference (ST §4.2) and its URL fragment (#st-4-2).
  const key = query.trim().toLowerCase().replace(/^#/, '').replace(/\(\)$/, '');
  const rule = key.match(/^([a-z]+)[ .§-]+(r?\d+(?:[.-]\d+)*)$/);
  if (!rule && !/^[a-z_][\w.]*$/.test(key)) return;
  const id = rule ? `${rule[1]}-${rule[2].replaceAll('.', '-')}` : key;
  lookup ??= fetch(`${basePath}/api/lookup`).then((response) => {
    if (!response.ok) throw new Error(`Search lookup failed (${response.status})`);
    return response.json();
  });
  const entries = await lookup;
  return Object.hasOwn(entries, id) ? entries[id] : undefined;
}

const client = {
  async search(query: string) {
    const hit = await exactMatch(query);
    if (!hit) return fullText.search(query);
    const { title, content, url } = hit;
    const first = { id: url, url, content, type: 'page' as const, breadcrumbs: [title] };
    // Full-text matches for a clause such as ST §4.2 include every word
    // starting with "st". For a Python name, keep related examples.
    if (url.startsWith('/docs/specification/')) return [first];
    const results = await fullText.search(query);
    return [
      first,
      ...results.filter((item) => item.url.replace('/#', '#') !== url.replace('/#', '#')),
    ];
  },
};

export default function DefaultSearchDialog(props: SharedProps) {
  const { search, setSearch, query } = useDocsSearch({ client });

  return (
    <SearchDialog search={search} onSearchChange={setSearch} isLoading={query.isLoading} {...props}>
      <SearchDialogOverlay />
      <SearchDialogContent>
        <SearchDialogHeader>
          <SearchDialogIcon />
          <SearchDialogInput
            aria-label="Search documentation"
            placeholder="Search docs, rules, and Python names"
          />
          <SearchDialogClose />
        </SearchDialogHeader>
        {query.error ? (
          <p role="alert" className="p-4">
            Search could not load. Check your connection and reload the page.
          </p>
        ) : (
          <SearchDialogList items={query.data !== 'empty' ? query.data : null} />
        )}
      </SearchDialogContent>
    </SearchDialog>
  );
}
