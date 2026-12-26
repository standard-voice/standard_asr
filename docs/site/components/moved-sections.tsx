'use client';

import { useEffect } from 'react';
import { basePath } from '@/lib/shared';

// A static host never receives the hash. Keep real fragment targets in
// the export so the old bookmark also works with scripting disabled.
export function MovedSections({ targets }: { targets: Record<string, string> }) {
  useEffect(() => {
    function followBookmark() {
      let id;
      try {
        id = decodeURIComponent(location.hash.slice(1));
      } catch {
        return;
      }
      if (!Object.hasOwn(targets, id)) return;
      const url = new URL(basePath + targets[id], location.origin);
      url.search = location.search;
      location.replace(url);
    }

    followBookmark();
    window.addEventListener('hashchange', followBookmark);
    return () => window.removeEventListener('hashchange', followBookmark);
  }, [targets]);

  return Object.entries(targets).map(([id, target]) => (
    <a
      className="hidden scroll-mt-24 text-fd-primary underline target:block"
      key={id}
      id={id}
      href={basePath + target}
    >
      This section moved. Open its new location.
    </a>
  ));
}
