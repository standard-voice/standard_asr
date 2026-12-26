import { getPageMarkdownUrl, source } from '@/lib/source';
import {
  DocsBody,
  DocsPage,
  MarkdownCopyButton,
  ViewOptionsPopover,
} from 'fumadocs-ui/layouts/docs/page';
import { notFound } from 'next/navigation';
import { MovedSections } from '@/components/moved-sections';
import moves from '@/lib/section-moves.json';
import { getMDXComponents } from '@/components/mdx';
import type { Metadata } from 'next';
import { createRelativeLink } from 'fumadocs-ui/mdx';
import { ApiModuleDoc } from '@/components/api';
import { ApiTarget } from '@/components/api-target';
import { apiToc, apiMoves, apiModulesFor } from '@/lib/api';
import { gitConfig, siteUrl } from '@/lib/shared';

export default async function Page(props: PageProps<'/docs/[[...slug]]'>) {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const sections: Record<string, Record<string, string>> = moves;
  const modules = apiModulesFor(page);
  const targets = Object.assign({}, ...modules.map(apiMoves), sections[page.url]);
  const MDX = page.data.body;
  const markdownUrl = getPageMarkdownUrl(page).url;
  const toc = [...page.data.toc, ...modules.flatMap(apiToc)];

  return (
    <DocsPage
      toc={toc}
      full={page.data.full}
      tableOfContentPopover={
        modules.length
          ? {
              trigger: {
                className: 'api-contents',
                'aria-label': `Contents of ${page.data.title}`,
              },
            }
          : undefined
      }
    >
      <div className="flex flex-row gap-2 items-center border-b pb-4">
        <MarkdownCopyButton markdownUrl={markdownUrl} />
        <ViewOptionsPopover
          markdownUrl={markdownUrl}
          githubUrl={`https://github.com/${gitConfig.user}/${gitConfig.repo}/blob/${gitConfig.branch}/docs/content/${page.path}`}
        />
      </div>
      {Object.keys(targets).length > 0 && <MovedSections targets={targets} />}
      <DocsBody lang={page.data.lang}>
        {modules.length > 0 && <ApiTarget />}
        <MDX
          components={getMDXComponents({
            // Resolves `./sibling.md` and `../other/page.md` to page URLs.
            a: createRelativeLink(source, page),
          })}
        />
        {modules.map((module) => (
          <ApiModuleDoc key={module.path} module={module} />
        ))}
      </DocsBody>
    </DocsPage>
  );
}

export async function generateStaticParams() {
  return source.generateParams();
}

export async function generateMetadata(props: PageProps<'/docs/[[...slug]]'>): Promise<Metadata> {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  return {
    title: page.data.title,
    description: page.data.description,
    // Absolute, not metadataBase-relative: relative resolution drops the
    // GitHub Pages base path. The trailing slash matches the export shape.
    alternates: { canonical: `${siteUrl}${page.url}/` },
    openGraph: {
      url: `${siteUrl}${page.url}/`,
      images: '/' + ['og/docs', ...page.slugs, 'image.png'].join('/'),
    },
  };
}
