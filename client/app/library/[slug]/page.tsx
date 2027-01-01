import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { ArrowUpRight, Check } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { GUIDES, GUIDE_BY_SLUG, type LibraryGuide } from '@/lib/library';
import { SITE_URL, breadcrumbJsonLd, faqJsonLd, pageMetadata } from '@/lib/seo';

export function generateStaticParams() {
  return GUIDES.map((guide) => ({ slug: guide.slug }));
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const guide = GUIDE_BY_SLUG[slug];
  if (!guide) {
    return pageMetadata({
      title: 'Guide not found',
      description: 'The requested library guide was not found.',
      path: `/library/${slug}`,
      noindex: true,
    });
  }
  return pageMetadata({
    title: guide.title,
    description: guide.description,
    path: `/library/${guide.slug}`,
    ogTitle: guide.title,
    ogDescription: guide.answer.slice(0, 180),
    ogKicker: `Library · ${guide.category}`,
    ogVariant: 'library',
    type: 'article',
    publishedTime: guide.datePublished,
    modifiedTime: guide.dateModified,
  });
}

function guideJsonLd(guide: LibraryGuide) {
  const url = `${SITE_URL}/library/${guide.slug}`;
  const article = {
    '@context': 'https://schema.org',
    '@type': 'TechArticle',
    '@id': `${url}#article`,
    headline: guide.title,
    description: guide.description,
    abstract: guide.answer,
    datePublished: guide.datePublished,
    dateModified: guide.dateModified,
    inLanguage: 'en',
    author: { '@type': 'Organization', name: 'GeoContextualize', url: SITE_URL },
    publisher: { '@id': `${SITE_URL}/#organization` },
    mainEntityOfPage: { '@type': 'WebPage', '@id': url },
    about: guide.category,
  };
  const items: unknown[] = [
    article,
    breadcrumbJsonLd([
      { name: 'Home', path: '/' },
      { name: 'Library', path: '/library' },
      { name: guide.title, path: `/library/${guide.slug}` },
    ]),
  ];
  if (guide.faqs?.length) items.push(faqJsonLd(guide.faqs));
  if (guide.howToSteps?.length) {
    items.push({
      '@context': 'https://schema.org',
      '@type': 'HowTo',
      name: guide.title,
      description: guide.description,
      step: guide.howToSteps.map((text, index) => ({
        '@type': 'HowToStep',
        position: index + 1,
        text,
      })),
    });
  }
  return items;
}

export default async function LibraryGuidePage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const guide = GUIDE_BY_SLUG[slug];
  if (!guide) notFound();
  const related = guide.related.map((item) => GUIDE_BY_SLUG[item]).filter(Boolean);

  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd data={guideJsonLd(guide)} id="guide-jsonld" />
      <SiteHeader />
      <main className="relative z-10">
        <article>
          <header className="border-b border-rule">
            <div className="mx-auto max-w-[920px] px-5 pb-10 pt-12 sm:px-8 sm:pb-12 sm:pt-16">
              <nav aria-label="Breadcrumb" className="font-mono text-[0.6875rem] uppercase tracking-[0.08em] text-ink-3">
                <Link href="/" className="hover:text-ink">Home</Link>
                <span aria-hidden className="mx-2">/</span>
                <Link href="/library" className="hover:text-ink">Library</Link>
                <span aria-hidden className="mx-2">/</span>
                <span>{guide.category}</span>
              </nav>
              <h1 className="display display-lg mt-6 max-w-[16ch] text-ink">{guide.title}</h1>
              <p className="mt-6 max-w-[56ch] font-display text-[1.4rem] leading-[1.45] tracking-[-0.01em] text-ink-2">{guide.answer}</p>
              <p className="mt-5 font-mono text-[0.6875rem] uppercase tracking-[0.08em] text-ink-3">
                By GeoContextualize · {guide.readingTime} · Published <time dateTime={guide.datePublished}>{guide.datePublished}</time> · Updated <time dateTime={guide.dateModified}>{guide.dateModified}</time>
              </p>
              {guide.pdf && (
                <div className="mt-6">
                  <a href={guide.pdf} download className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
                    Download the checklist (PDF, no email required)
                  </a>
                </div>
              )}
            </div>
          </header>

          <div className="mx-auto max-w-[920px] px-5 py-10 sm:px-8 sm:py-14">
            {guide.sections.map((section, index) => (
              <section key={section.heading} className="mb-10 border-b border-rule pb-8 last:border-b-0">
                <p className="fig mb-2 text-[0.6875rem] uppercase tracking-[0.12em] text-signal">
                  Plate {String(index + 1).padStart(2, '0')}
                </p>
                <h2 className="serif text-[2.05rem] leading-[1.05] tracking-[-0.015em] text-ink">{section.heading}</h2>
                {section.paragraphs?.map((paragraph) => (
                  <p key={paragraph} className="mt-4 text-[1.0625rem] leading-[1.7] text-ink-2">{paragraph}</p>
                ))}
                {section.bullets && (
                  <ul className="mt-4 space-y-2.5">
                    {section.bullets.map((item) => (
                      <li key={item} className="flex items-start gap-3 text-[0.9375rem] leading-relaxed text-ink-2">
                        <Check className="mt-1 h-4 w-4 shrink-0 text-signal" aria-hidden />
                        {item}
                      </li>
                    ))}
                  </ul>
                )}
                {section.steps && (
                  <ol className="mt-4 border-t border-rule">
                    {section.steps.map((step, index) => (
                      <li key={step} className="grid grid-cols-[2.25rem_1fr] gap-3 border-b border-rule py-3.5">
                        <span className="fig text-[0.7rem] text-signal">{String(index + 1).padStart(2, '0')}</span>
                        <span className="text-[0.9375rem] leading-relaxed text-ink-2">{step}</span>
                      </li>
                    ))}
                  </ol>
                )}
                {section.table && (
                  <div className="mt-5 overflow-x-auto rounded-xl border border-rule">
                    <table className="w-full min-w-[620px] border-collapse text-left">
                      <thead>
                        <tr>
                          {section.table.headers.map((header) => (
                            <th key={header} scope="col" className="label border-b border-rule bg-surface px-4 py-3">{header}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {section.table.rows.map((row) => (
                          <tr key={row.join('|')} className="border-b border-rule/70 last:border-b-0">
                            {row.map((cell, index) => (
                              <td key={index} className="px-4 py-3 align-top text-[0.8125rem] leading-relaxed text-ink-2">{cell}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {section.note && <p className="mt-4 text-[0.8125rem] text-ink-3">{section.note}</p>}
              </section>
            ))}

            <aside className="rounded-2xl border border-signal/30 bg-signal/[0.06] p-5 sm:p-6">
              <p className="label text-signal">What this means for your reviewer</p>
              <p className="mt-3 text-[1rem] leading-relaxed text-ink">{guide.reviewerTakeaway}</p>
            </aside>

            {guide.faqs?.length ? (
              <section className="mt-10" aria-labelledby="guide-faq-heading">
                <h2 id="guide-faq-heading" className="serif text-[1.9rem] leading-[1.05] tracking-[-0.015em] text-ink">Questions readers ask</h2>
                <div className="mt-4 border-t-2 border-line-2">
                  {guide.faqs.map((item) => (
                    <details key={item.q} className="group border-b border-rule py-4">
                      <summary className="flex cursor-pointer list-none items-baseline justify-between gap-4 text-[0.9375rem] font-medium text-ink">
                        {item.q}
                        <span aria-hidden className="font-mono text-lg leading-none text-ink-3 transition group-open:rotate-45">+</span>
                      </summary>
                      <p className="mt-2.5 text-[0.875rem] leading-relaxed text-ink-2">{item.a}</p>
                    </details>
                  ))}
                </div>
              </section>
            ) : null}

            {guide.sources?.length ? (
              <section className="mt-10" aria-labelledby="guide-sources-heading">
                <h2 id="guide-sources-heading" className="serif text-[1.9rem] leading-[1.05] tracking-[-0.015em] text-ink">Primary sources</h2>
                <ul className="mt-4 space-y-2 border-t-2 border-line-2 pt-4">
                  {guide.sources.map((source) => (
                    <li key={source.url} className="text-[0.875rem] leading-relaxed text-ink-2">
                      <a href={source.url} target="_blank" rel="noreferrer" className="underline decoration-line-2 underline-offset-2 hover:text-ink">
                        {source.label}
                      </a>
                    </li>
                  ))}
                </ul>
              </section>
            ) : null}

            <section className="mt-12 border-t border-rule pt-6">
              <p className="label">Where to go next</p>
              <div className="mt-4 flex flex-wrap gap-3">
                <Link href={guide.cta.href} className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
                  {guide.cta.label}
                  <ArrowUpRight className="h-4 w-4" />
                </Link>
                <Link href="/sample" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">Sample packs</Link>
                <Link href="/pricing" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">Pricing</Link>
                <Link href="/pitch" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">Pitch it without us</Link>
                <Link href="/app" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">Read a boundary</Link>
              </div>
            </section>

            {related.length > 0 && (
              <section className="mt-12" aria-labelledby="related-heading">
                <h2 id="related-heading" className="serif text-[1.9rem] leading-[1.05] tracking-[-0.015em] text-ink">Related guides</h2>
                <div className="mt-4 grid gap-4 sm:grid-cols-2">
                  {related.map((item) => (
                    <Link key={item.slug} href={`/library/${item.slug}`} className="rounded-2xl border border-rule bg-surface p-4 transition hover:border-line-2">
                      <p className="label text-ink-3">{item.category}</p>
                      <p className="serif mt-1 text-[1.35rem] leading-tight text-ink">{item.title}</p>
                      <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">{item.description}</p>
                    </Link>
                  ))}
                </div>
              </section>
            )}
          </div>
        </article>
      </main>
      <SiteFooter />
    </div>
  );
}
