import { source } from '@/lib/source';
import { notFound } from 'next/navigation';
import { ImageResponse } from 'next/og';
import { generate as DefaultImage } from 'fumadocs-ui/og';
import { appName } from '@/lib/shared';

export const dynamic = 'force-static';
export const revalidate = false;

export async function GET(_req: Request, { params }: RouteContext<'/og/docs/[...slug]'>) {
  const { slug } = await params;
  const page = source.getPage(slug.slice(0, -1));
  if (!page) notFound();

  // next/og otherwise downloads a font at build time for every CJK
  // character. Use the chapter path on the card. The page and its
  // Open Graph metadata retain the Chinese title and description.
  const card =
    page.data.lang === 'zh-Hans'
      ? { title: 'Standard ASR protocol', description: page.slugs.join(' / ') }
      : { title: page.data.title, description: page.data.description };

  return new ImageResponse(
    <DefaultImage {...card} site={appName} primaryColor="#3261ca" primaryTextColor="#aac6ff" />,
    {
      width: 1200,
      height: 630,
    },
  );
}

export function generateStaticParams() {
  return source.getPages().map((page) => ({
    slug: [...page.slugs, 'image.png'],
  }));
}
