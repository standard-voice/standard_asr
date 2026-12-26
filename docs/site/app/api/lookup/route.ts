import { apiLookups } from '@/lib/api';
import { source } from '@/lib/source';

export const dynamic = 'force-static';

// Full-text search tokenizes punctuation and groups hits by page. Keep
// identifiers intact so Enter on "AI R7.1" selects that rule directly.
export async function GET() {
  const entries = apiLookups();
  for (const page of source.getPages()) {
    const title = page.data.title;
    if (page.slugs[0] === 'specification') {
      const { headings } = await page.data.structuredData();
      for (const { id, content } of headings) {
        if (!/^[a-z]+-r?\d+(-\d+)*$/.test(id)) continue;
        if (entries.has(id)) throw new Error(`Duplicate specification identifier: ${id}`);
        entries.set(id, { title, content, url: `${page.url}/#${id}` });
      }
    }
  }
  return Response.json(Object.fromEntries(entries));
}
