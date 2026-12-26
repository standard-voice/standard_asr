import type { BaseLayoutProps } from 'fumadocs-ui/layouts/shared';
import { appName, githubUrl } from './shared';

export function baseOptions(): BaseLayoutProps {
  return {
    nav: {
      title: (
        <span className="inline-flex items-center gap-2 font-mono text-[15px] font-bold tracking-tight">
          {appName}
          <span aria-hidden className="size-2 bg-fd-primary" />
        </span>
      ),
    },
    githubUrl,
  };
}
