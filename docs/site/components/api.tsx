import { Callout } from 'fumadocs-ui/components/callout';
import Link from 'next/link';
import { Fragment, type ReactNode } from 'react';
import {
  type Annotation,
  type ApiAttribute,
  type ApiClass,
  type ApiFunction,
  type ApiMember,
  type ApiModuleData,
  type DocSection,
  type ExportGroup,
  type NamedItem,
  exportGroups,
  isConstant,
  resolveSymbol,
} from '@/lib/api';
import {
  classSignatureOf,
  memberSignature,
  mergedAttributeRows,
  signatureOf,
} from '@/lib/api-text';
import { markdownToHtml } from '@/lib/markdown';
import { codeToHtml } from 'shiki';
import { gitConfig } from '@/lib/shared';

// Server-rendered API reference: pure presentation over the neutral data in
// .generated/api.json. Docstring prose stays authored in the Python source;
// nothing here invents wording.

function AnnotationCode({ annotation }: { annotation: Annotation }) {
  if (!annotation) return null;
  return (
    <code className="text-[13px]">
      {annotation.map((token, i) => {
        const href = token.target ? resolveSymbol(token.target) : undefined;
        return href ? (
          <Link key={i} href={href} className="text-fd-primary hover:underline">
            {token.text}
          </Link>
        ) : (
          <span key={i}>{token.text}</span>
        );
      })}
    </code>
  );
}

async function Signature({ code }: { code: string }) {
  const html = await codeToHtml(code, {
    lang: 'python',
    themes: { light: 'github-light', dark: 'github-dark' },
    defaultColor: false,
  });
  return (
    <div
      className="api-signature not-prose overflow-x-auto rounded-lg border bg-fd-card px-3 py-3 text-[13px] min-[360px]:px-4"
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

async function Prose({ markdown }: { markdown: string }) {
  const html = await markdownToHtml(markdown);
  // prose-shiki scopes the code-block styling for shiki output embedded in
  // the typography context (see global.css).
  return <div className="prose-shiki" dangerouslySetInnerHTML={{ __html: html }} />;
}

async function NamedItems({
  items,
  rowId,
}: {
  items: NamedItem[];
  rowId?: (item: NamedItem) => string | undefined;
}) {
  return (
    <dl className="not-prose divide-y rounded-lg border text-sm leading-relaxed [overflow-wrap:anywhere]">
      {await Promise.all(
        items.map(async (item, i) => {
          const id = rowId?.(item);
          return (
            <div key={i} id={id} className="scroll-mt-28 px-4 py-3 target:bg-fd-accent">
              <dt className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
                {item.name ? (
                  <code className="font-semibold">
                    {id ? (
                      <a href={`#${id}`} className="hover:text-fd-primary hover:underline">
                        <span className="font-normal text-fd-muted-foreground">
                          {id.slice(0, id.lastIndexOf('.') + 1)}
                          <wbr />
                        </span>
                        {item.name}
                      </a>
                    ) : (
                      item.name
                    )}
                  </code>
                ) : null}
                <AnnotationCode annotation={item.annotation} />
                {item.status ? (
                  <span className="text-xs font-medium text-fd-muted-foreground">
                    {item.status}
                  </span>
                ) : null}
              </dt>
              <dd>
                {item.default !== undefined || item.constraints?.length ? (
                  <div className="flex flex-wrap gap-x-4 text-[13px] text-fd-muted-foreground">
                    {item.default !== undefined ? (
                      <span>
                        Default <code>{item.resolved_default ?? item.default}</code>
                        {item.resolved_default ? (
                          <>
                            {' '}
                            (<code>{item.default}</code>)
                          </>
                        ) : null}
                      </span>
                    ) : null}
                    {item.constraints?.length ? <code>{item.constraints.join(', ')}</code> : null}
                  </div>
                ) : null}
                {item.description ? (
                  <div
                    className="mt-1 [&_p+p]:mt-1 [&_code]:text-[13px] [&_a]:text-fd-primary [&_a]:underline"
                    dangerouslySetInnerHTML={{ __html: await markdownToHtml(item.description) }}
                  />
                ) : null}
              </dd>
            </div>
          );
        }),
      )}
    </dl>
  );
}

const SECTION_TITLES: Record<string, string> = {
  parameters: 'Parameters',
  attributes: 'Attributes',
  returns: 'Returns',
  yields: 'Yields',
  receives: 'Receives',
  raises: 'Raises',
  warns: 'Warns',
  examples: 'Examples',
};

function SectionLabel({ children }: { children: ReactNode }) {
  return (
    <div className="not-prose mt-4 mb-2 text-xs font-semibold uppercase tracking-wider text-fd-muted-foreground">
      {children}
    </div>
  );
}

async function Sections({ sections }: { sections: DocSection[] }) {
  return (
    <>
      {await Promise.all(
        sections.map(async (section, i) => {
          switch (section.kind) {
            case 'text':
              return <Prose key={i} markdown={section.value} />;
            case 'parameters':
            case 'attributes':
              return (
                <div key={i}>
                  <SectionLabel>{SECTION_TITLES[section.kind]}</SectionLabel>
                  <NamedItems items={section.items} />
                </div>
              );
            case 'returns':
            case 'yields':
            case 'receives':
            case 'raises':
            case 'warns':
              return (
                <div key={i}>
                  <SectionLabel>{SECTION_TITLES[section.kind]}</SectionLabel>
                  <ul className="not-prose flex flex-col gap-1.5 text-sm">
                    {await Promise.all(
                      section.items.map(async (item, j) => (
                        <li key={j} className="flex flex-col gap-0.5">
                          <AnnotationCode annotation={item.annotation} />
                          <div
                            className="text-fd-muted-foreground [&_p]:my-0.5"
                            dangerouslySetInnerHTML={{
                              __html: await markdownToHtml(item.description),
                            }}
                          />
                        </li>
                      )),
                    )}
                  </ul>
                </div>
              );
            case 'examples':
              return (
                <div key={i}>
                  <SectionLabel>Examples</SectionLabel>
                  <Prose markdown={section.value} />
                </div>
              );
            case 'admonition': {
              // An "Example:" admonition is code content: render it like the
              // Examples section, not as a callout box.
              if (section.type.toLowerCase().startsWith('example')) {
                return (
                  <div key={i}>
                    <SectionLabel>{section.type}</SectionLabel>
                    <Prose markdown={section.value} />
                  </div>
                );
              }
              return (
                <Callout
                  key={i}
                  title={section.type}
                  type={section.type.toLowerCase() === 'warning' ? 'warn' : 'info'}
                >
                  <div
                    className="prose-shiki [&_p]:my-1"
                    dangerouslySetInnerHTML={{ __html: await markdownToHtml(section.value) }}
                  />
                </Callout>
              );
            }
            case 'deprecated':
              return (
                <Callout key={i} title="Deprecated" type="warn">
                  <div
                    className="prose-shiki"
                    dangerouslySetInnerHTML={{ __html: await markdownToHtml(section.value) }}
                  />
                </Callout>
              );
            default:
              return null;
          }
        }),
      )}
    </>
  );
}

function KindBadge({ kind }: { kind: string }) {
  return (
    <span className="rounded-md border px-1.5 py-0.5 font-mono text-[11px] font-medium text-fd-muted-foreground">
      {kind}
    </span>
  );
}

function SourceLink({ source }: { source: { file: string; line: number } | null }) {
  if (!source) return null;
  const href = `https://github.com/${gitConfig.user}/${gitConfig.repo}/blob/${gitConfig.branch}/${source.file}#L${source.line}`;
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer noopener"
      className="ms-auto text-xs text-fd-muted-foreground hover:text-fd-foreground"
    >
      Source
    </a>
  );
}

function MemberHeader({
  id,
  name,
  kind,
  source,
  level,
}: {
  id: string;
  name: string;
  kind: string;
  source: { file: string; line: number } | null;
  level: 2 | 3;
}) {
  const HeadingTag = level === 2 ? 'h2' : 'h3';
  return (
    <HeadingTag
      id={id}
      className="not-prose flex flex-wrap scroll-mt-28 items-center gap-2.5 border-b pb-2"
    >
      <a href={`#${id}`} className="group flex min-w-0 items-center gap-2.5">
        <code
          className={`[overflow-wrap:anywhere] font-mono font-semibold ${level === 2 ? 'text-lg' : 'text-base'}`}
        >
          {level === 3 ? (
            <span className="font-normal text-fd-muted-foreground">
              {id.slice(0, -name.length)}
              <wbr />
            </span>
          ) : null}
          {name}
        </code>
        <span className="opacity-0 transition-opacity group-hover:opacity-60">#</span>
      </a>
      <KindBadge kind={kind} />
      <SourceLink source={source} />
    </HeadingTag>
  );
}

async function FunctionDoc({ fn, owner }: { fn: ApiFunction; owner?: string }) {
  const id = owner ? `${owner}.${fn.name}` : fn.name;
  const noun = fn.labels.includes('plugin-hook')
    ? 'plugin hook'
    : owner
      ? fn.labels.includes('classmethod')
        ? 'class method'
        : fn.labels.includes('staticmethod')
          ? 'static method'
          : 'method'
      : 'function';
  return (
    <section className="flex flex-col gap-3">
      <MemberHeader
        id={id}
        name={fn.name}
        kind={fn.async ? `async ${noun}` : noun}
        source={fn.source}
        level={owner ? 3 : 2}
      />
      <Signature code={signatureOf(fn)} />
      <Sections sections={fn.docstring} />
    </section>
  );
}

async function ClassDoc({ cls }: { cls: ApiClass }) {
  const attributeRows = mergedAttributeRows(cls);
  const prose = cls.docstring.filter((section) => section.kind !== 'attributes');
  return (
    <section className="flex flex-col gap-3">
      <MemberHeader id={cls.name} name={cls.name} kind="class" source={cls.source} level={2} />
      <Signature code={classSignatureOf(cls)} />
      <Sections sections={prose} />
      {attributeRows.length > 0 ? (
        <div>
          <SectionLabel>Attributes</SectionLabel>
          <NamedItems
            items={attributeRows}
            rowId={(item) => (item.name ? `${cls.name}.${item.name}` : undefined)}
          />
        </div>
      ) : null}
      {cls.methods.length > 0 ? (
        <div className="mt-2 flex flex-col gap-8 border-s ps-3 sm:ps-5">
          {cls.methods.map((method) => (
            <FunctionDoc key={method.name} fn={method} owner={cls.name} />
          ))}
        </div>
      ) : null}
    </section>
  );
}

async function AttributeDoc({ attr }: { attr: ApiAttribute }) {
  return (
    <section className="flex flex-col gap-3">
      <MemberHeader
        id={attr.name}
        name={attr.name}
        kind="attribute"
        source={attr.source}
        level={2}
      />
      <Signature code={memberSignature(attr)} />
      <Sections sections={attr.docstring} />
    </section>
  );
}

function MemberDoc({ member }: { member: ApiMember }) {
  if (member.kind === 'class') return <ClassDoc cls={member} />;
  if (member.kind === 'attribute') return <AttributeDoc attr={member} />;
  return <FunctionDoc fn={member} />;
}

// Give the browser a break between words without changing the copied name.
function BreakableName({ text }: { text: string }) {
  return text.split(/(?<=_)|(?<=[a-z])(?=[A-Z])/).map((word, index) => (
    <Fragment key={index}>
      {index > 0 && <wbr />}
      {word}
    </Fragment>
  ));
}

function ImportLinks({ links }: { links: ExportGroup['links'] }) {
  if (!links.length) return null;
  return (
    <ul className="not-prose flex flex-wrap gap-x-4 gap-y-2 text-sm">
      {links.map(({ name, url }) => (
        <li key={name} className="min-w-0">
          <Link href={url} className="text-fd-primary underline-offset-4 hover:underline">
            <code>
              <BreakableName text={name} />
            </code>
          </Link>
        </li>
      ))}
    </ul>
  );
}

function ImportGroup({ group }: { group: ExportGroup }) {
  const constants = group.links.filter((link) => link.constant);
  return (
    <section>
      <h2 id={group.id} className="mt-0 scroll-mt-28">
        <a href={`#${group.id}`}>{group.title}</a>
      </h2>
      {constants.length < 2 ? (
        <ImportLinks links={group.links} />
      ) : (
        <>
          <ImportLinks links={group.links.filter((link) => !link.constant)} />
          <details className="not-prose mt-3 text-sm">
            <summary className="cursor-pointer py-2 font-medium">
              {constants.length} constants
            </summary>
            <ImportLinks links={constants} />
          </details>
        </>
      )}
    </section>
  );
}

export async function ApiModuleDoc({ module }: { module: ApiModuleData }) {
  const constants = module.members.filter(isConstant);
  return (
    <div className="flex min-w-0 flex-col gap-10 [overflow-wrap:anywhere]">
      <div className="scroll-mt-28" id={`module-${module.path}`}>
        <code>{module.path}</code>
        <Sections sections={module.docstring} />
      </div>
      {module.members
        .filter((member) => !isConstant(member))
        .map((member) => (
          <MemberDoc key={member.name} member={member} />
        ))}
      {constants.length > 0 ? (
        <section>
          <h2 id={`constants-${module.path}`} className="mt-0 scroll-mt-28">
            Constants
          </h2>
          <dl className="divide-y border-y">
            {constants.map((attr) => (
              <div key={attr.name} id={attr.name} className="scroll-mt-28 py-3 target:bg-fd-accent">
                <dt className="not-prose flex flex-wrap items-baseline gap-1">
                  <a href={`#${attr.name}`} className="text-sm font-medium hover:underline">
                    <code>
                      <BreakableName text={memberSignature(attr)} />
                    </code>
                  </a>
                  <SourceLink source={attr.source} />
                </dt>
                <dd className="m-0 text-sm [&_p]:my-1">
                  <Sections sections={attr.docstring} />
                </dd>
              </div>
            ))}
          </dl>
        </section>
      ) : null}
      {exportGroups(module).map((group) => (
        <ImportGroup key={group.id} group={group} />
      ))}
    </div>
  );
}
