'use client';

import { useEffect } from 'react';

// Next scrolls to a fragment after a client-side navigation, but pushState
// leaves the browser's :target unchanged. Mark the current member for the
// same styles that a direct link uses, including its class name.
export function ApiTarget() {
  useEffect(() => {
    let member: HTMLElement | null = null;
    function update() {
      member?.removeAttribute('data-api-target');
      member = document.getElementById(location.hash.slice(1));
      if (member?.matches('.api-member')) member.setAttribute('data-api-target', '');
    }

    update();
    window.navigation?.addEventListener('currententrychange', update);
    window.addEventListener('hashchange', update);
    window.addEventListener('popstate', update);
    return () => {
      member?.removeAttribute('data-api-target');
      window.navigation?.removeEventListener('currententrychange', update);
      window.removeEventListener('hashchange', update);
      window.removeEventListener('popstate', update);
    };
  }, []);
  return null;
}
