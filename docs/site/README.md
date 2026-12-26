# Documentation site

Edit public pages in [docs/content](../content/), Python API descriptions in the [source docstrings](../../src/standard_asr/), and the [home page](app/%28home%29/page.tsx) here. Put research and work in progress in [docs/internal](../internal/). Omitting a Markdown file from the sidebar still publishes it.

Next.js builds the site with `fumadocs-ui` and `fumadocs-mdx`. Python generates the API reference. GitHub Pages serves the exported files, so readers need only a browser.

## Develop

Start at the repository root. Install [uv](../../CONTRIBUTING.md#setup), Node.js 24, and the pnpm version named in [package.json](package.json). Use the locked dependencies so the API generator sees the same Python environment as CI.

```bash
uv sync --locked --all-extras --all-groups
cd docs/site
pnpm install --frozen-lockfile
pnpm dev
```

Open [localhost:3000](http://localhost:3000/) for the home page or [the overview](http://localhost:3000/docs/) for the documentation. The development server uses no project prefix. Stop it with Ctrl+C. Run the rest of the commands from `docs/site/`.

On a fresh checkout, Next.js can create `AGENTS.md` and `CLAUDE.md` inside `docs/site/` when you start the development server. Check `git status` before staging a page edit and leave those generated files out of the change.

Both `pnpm dev` and `pnpm build` begin with `pnpm generate:api`. This checks the menus, then [dump_api.py](scripts/dump_api.py) reads the Python source with Griffe and writes `.generated/api.json`. After editing Python, restart the development server to regenerate the reference. If the generator cannot import Griffe, repeat the root sync. It runs with `--no-sync`.

## Content rules

Give each `.md` file a frontmatter `title` and a heading. Use the description to tell a reader what the page helps them decide or do. Use plain Markdown. JSX and raw HTML cannot appear in the page body. Put literal tags in code spans. [The compiler configuration](source.config.ts) allows comments and converts `<br>` into a line break.

- Order pages in the folder's `meta.json`. List the filename without `.md` or name a folder with its own menu. Keep `...` for unlisted pages. [The menu check](scripts/check-content.mjs) catches missing names, duplicates, and unexpected files.
- Use explicit relative links such as `[Install](./installation.md)` and `[Audio](../specification/audio-input.md#ai-1)`. A bare `installation.md` can produce a broken link.
- For a section readers cite, keep the explicit ID when changing its heading. For example, `## Choose a model {#choose}` keeps `#choose`.

[The plugin tutorial tests](../../tests/test_docs_samples.py) use section IDs to find individual Python examples. Keep one Python block under each of those headings. If you move a sample, update its test and [keep the old bookmark working](#keep-bookmarks-working).

Read [STYLE.md](../../STYLE.md#scope) for prose and [TERMINOLOGY.md](../../TERMINOLOGY.md) for project terms. Review any English rendered from TypeScript by hand. For a new Chinese specification page, update the individual exemptions in [the Vale wrapper](../../scripts/vale.sh) and run its self-check at the root.

### Add a Python reference page

Start with the signature and docstring. Generated members appear after the page's introduction. To document a new module, add it to `MODULE_PAGES` in [dump_api.py](scripts/dump_api.py) and declare its dotted name in the page's `api_module`. See [artifact reports](../content/reference/artifacts.md).

Each module needs one main page. A page can cover several modules by listing them in `api_module` in reading order. To give selected classes or functions their own page, set that page's `api_module` to the single module and list whole member names in `api_members`. See [streaming events](../content/reference/events.md). The build rejects missing or duplicate ownership. Old member bookmarks on the main page lead to the new definitions.

A change to unresolved docstring links fails generation. Check spelling and the documented exports before changing [xref_baseline.txt](scripts/xref_baseline.txt). That list is for targets that intentionally have no page here.

### Keep bookmarks working

When a section moves, keep its old page as an entry point. Link to the new page in the prose. Map the old fragment directly to its new destination in [section-moves.json](lib/section-moves.json). Use site paths without the Pages prefix. For example, the old `/docs/specification/protocol/#audio-input` now leads to `/docs/specification/audio-input/#audio-input`.

Bookmarks from the earlier MkDocs site also use `.html` paths. [postbuild.mjs](scripts/postbuild.mjs) creates those pages, translates old Python module prefixes, and uses [legacy_fragments.json](scripts/legacy_fragments.json) for renamed headings. Test the original URL with its fragment in a browser. An offline link checker cannot verify the final scroll position.

## Checks

Run these in `docs/site/` before building. [CI](../../.github/workflows/ci.yml) also tests the JavaScript examples directly from the guide.

```bash
pnpm lint
pnpm format:check
node --test scripts/client.test.mjs
pnpm generate:api
pnpm types:check
```

The linter is oxlint. Use `pnpm format` to apply oxfmt changes and review the diff. Generating the API first gives the type checker its input even on a clean checkout.

## Build

Use the same project path as GitHub Pages.

```bash
NEXT_PUBLIC_BASE_PATH=/standard_asr pnpm build
```

For a root domain, leave `NEXT_PUBLIC_BASE_PATH` unset. The build writes `out/`, creates `.nojekyll` and the old URL redirects, then runs [check-export.mjs](scripts/check-export.mjs). It checks moved fragments and selected content in HTML, the search index, and the Markdown exports. For an API change, look up the name in the browser, in `out/api/search`, and in `out/llms-full.txt`. For a single page, open `out/llms.mdx/docs/<page>/content.md`.

### Check links and preview the export

The project path has to exist under the web root. In a POSIX shell, create a temporary directory with a link to the export. Install [lychee](https://github.com/lycheeverse/lychee) for the offline link check.

```bash
preview=$(mktemp -d)
ln -s "$PWD/out" "$preview/standard_asr"
lychee --offline --include-fragments --index-files index.html \
  --root-dir "$preview" 'out/**/*.html'
python3 -m http.server --bind 127.0.0.1 --directory "$preview" 8000
```

Open [the exported site](http://127.0.0.1:8000/standard_asr/). Follow a link from the home page, search for a rule, and open a deep link on a narrow screen. If the text loads but assets or search fail, check the URL prefix first. Lychee checks internal links and fragments offline. Check changed external links separately.

Press Ctrl+C to stop the server. [The deployment workflow](../../.github/workflows/docs.yml) builds its own export using the path configured for Pages.
