import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { GUIDES, LIBRARY_DATE_MODIFIED } from '@/lib/library';
import { SITE_URL, breadcrumbJsonLd, pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Library — field guides for reviewers and project teams',
  description:
    'Free, ungated guides on reviewing baseline evidence, reading land-cover change, field data, CHIRPS v3 vs ERA5 rainfall, vendor questions and keeping evidence answerable after acceptance.',
  path: '/library',
  ogTitle: 'The GeoContextualize Library',
  ogDescription: 'Free field guides for reviewers, lenders and conservation project teams. No email gate, no pitch.',
  ogKicker: 'Library',
  ogVariant: 'library',
});

export default function LibraryPage() {
  const structuredData = [
    breadcrumbJsonLd([
      { name: 'Home', path: '/' },
      { name: 'Library', path: '/library' },
    ]),
    {
      '@context': 'https://schema.org',
      '@type': 'CollectionPage',
      name: 'GeoContextualize Library',
      url: `${SITE_URL}/library`,
      description:
        'Free, ungated guides for reviewing baseline evidence, reading land-cover change, field data, rainfall products and post-acceptance evidence.',
      hasPart: GUIDES.map((guide) => ({
        '@type': 'TechArticle',
        headline: guide.title,
        url: `${SITE_URL}/library/${guide.slug}`,
        description: guide.description,
        datePublished: guide.datePublished,
        dateModified: guide.dateModified,
      })),
      dateModified: LIBRARY_DATE_MODIFIED,
      publisher: { '@id': `${SITE_URL}/#organization` },
    },
  ];

  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd data={structuredData} id="library-jsonld" />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 pb-12 pt-12 sm:px-8 sm:pb-16 sm:pt-16">
            <p className="label text-signal">Library · Free and ungated</p>
            <div className="mt-6 grid gap-8 lg:grid-cols-[1.05fr_0.95fr] lg:items-end">
              <h1 className="display display-lg max-w-[13ch] text-ink">
                Learn the reviewer&apos;s problem <span className="mark">first.</span>
              </h1>
              <div className="lg:pb-2">
                <p className="lede">
                  These guides teach the work — how a baseline is reviewed, how to read a change table,
                  what rainfall products can and cannot show, and what to keep after acceptance. No
                  email gate, no slides, no pitch in the middle.
                </p>
                <div className="mt-5 flex flex-wrap gap-3 text-[0.8125rem]">
                  <a href="/lead-magnet/reviewer-baseline-checklist.pdf" download className="btn btn-primary h-10 px-4 font-semibold">
                    Download the Reviewer&apos;s Checklist (PDF)
                  </a>
                  <Link href="/glossary" className="btn btn-ghost h-10 px-4 font-semibold">Glossary</Link>
                  <Link href="/faq" className="btn btn-ghost h-10 px-4 font-semibold">FAQ</Link>
                  <Link href="/sources" className="btn btn-ghost h-10 px-4 font-semibold">Sources &amp; licences</Link>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-12 sm:px-8 sm:py-16">
            <p className="label">All guides</p>
            <div className="mt-6 grid gap-5 md:grid-cols-2 xl:grid-cols-3">
              {GUIDES.map((guide) => (
                <article key={guide.slug} className="flex flex-col rounded-2xl border border-rule bg-void p-5">
                  <p className="label text-ink-3">{guide.category} · {guide.readingTime}</p>
                  <h2 className="serif mt-2 text-[1.6rem] leading-[1.05] tracking-[-0.015em] text-ink">
                    <Link href={`/library/${guide.slug}`} className="hover:underline hover:decoration-line-2 hover:underline-offset-4">
                      {guide.title}
                    </Link>
                  </h2>
                  <p className="mt-3 flex-1 text-[0.875rem] leading-relaxed text-ink-2">{guide.description}</p>
                  <p className="mt-4 text-[0.75rem] text-ink-3">
                    Updated <time dateTime={guide.dateModified}>{guide.dateModified}</time>
                  </p>
                  <Link href={`/library/${guide.slug}`} className="mt-4 inline-flex items-center gap-1.5 text-[0.8125rem] font-semibold text-ink">
                    Read the guide <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
                  </Link>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section className="border-b border-rule">
          <div className="mx-auto grid max-w-[1360px] gap-8 px-5 py-12 sm:px-8 sm:py-16 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
            <div>
              <h2 className="display display-md max-w-[14ch] text-ink">
                Take a real reading <span className="mark">apart.</span>
              </h2>
              <p className="mt-4 text-[0.9375rem] leading-relaxed text-ink-2">
                The guides are easier to read beside the actual artefacts: three real boundary readings
                with PDF, CSV, JSON, manifest and reviewer links, plus the checklist and the Studio.
              </p>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              {[
                { href: '/sample', title: 'Sample packs', body: 'Three real readings: Greater Mara, O.R. Tambo and Brasil Novo.' },
                { href: '/sources', title: 'Sources & licences', body: 'Datasets, versions, DOIs, CC-BY-4.0 attribution and limits.' },
                { href: '/pricing', title: 'Pricing', body: 'Baseline Pack $2,500/site and Evidence Room plans, plainly stated.' },
                { href: '/app', title: 'Studio', body: 'Read one boundary free; the self-serve output is marked DRAFT.' },
              ].map((item) => (
                <Link key={item.href} href={item.href} className="rounded-2xl border border-rule bg-surface p-4 transition hover:border-line-2">
                  <p className="text-[0.9375rem] font-semibold text-ink">{item.title}</p>
                  <p className="mt-1.5 text-[0.8125rem] leading-relaxed text-ink-2">{item.body}</p>
                </Link>
              ))}
            </div>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
