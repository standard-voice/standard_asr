import { getApiModule } from '@/lib/api';
import { apiModuleStructuredData } from '@/lib/api-text';
import { source } from '@/lib/source';

export const dynamic = 'force-static';

// Full-text search tokenizes punctuation and groups hits by page. Keep
// identifiers intact so Enter on "AI R7.1" selects that rule directly.
export function GET() {
  const entries = new Map<string, { title: string; content: string; url: string }>();
  for (const page of source.getPages()) {
    const title = page.data.title;
    const moduleName = page.data.api_module;
    if (moduleName) {
      for (const { id } of apiModuleStructuredData(getApiModule(moduleName)).headings) {
        const hit = { title, content: id, url: `${page.url}/#${id}` };
        entries.set(`${moduleName}.${id}`.toLowerCase(), hit);
        // A reexport and its definition may both document the same symbol.
        const key = id.toLowerCase();
        if (!entries.has(key) || moduleName === 'standard_asr') entries.set(key, hit);
      }
    } else if (page.slugs[0] === 'specification') {
      for (const { id, content } of page.data.structuredData.headings) {
        if (!/^[a-z]+-r?\d+(-\d+)*$/.test(id)) continue;
        if (entries.has(id)) throw new Error(`Duplicate specification identifier: ${id}`);
        entries.set(id, { title, content, url: `${page.url}/#${id}` });
      }
    }
  }
  return Response.json(Object.fromEntries(entries));
}
