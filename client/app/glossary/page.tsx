import Link from 'next/link';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { GLOSSARY } from '@/lib/library';
import { SITE_URL, breadcrumbJsonLd, pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Glossary — baseline evidence terms defined',
  description:
    'Definitions of reviewer-ready baseline pack, Evidence Room, evidence manifest, confidence grade, baseline window, land-cover change, reference period, final vs preliminary, field observation and what GeoContextualize is not.',
  path: '/glossary',
  ogTitle: 'GeoContextualize glossary',
  ogDescription: 'Stable definitions for baseline evidence, confidence grades, reference periods and the Evidence Room.',
  ogKicker: 'Glossary',
});

export default function GlossaryPage() {
  const data = [
    breadcrumbJsonLd([
      { name: 'Home', path: '/' },
      { name: 'Glossary', path: '/glossary' },
    ]),
    {
      '@context': 'https://schema.org',
      '@type': 'DefinedTermSet',
      name: 'GeoContextualize glossary',
      url: `${SITE_URL}/glossary`,
      hasDefinedTerm: GLOSSARY.map((item) => ({
        '@type': 'DefinedTerm',
        name: item.term,
        description: item.definition,
      })),
    },
  ];
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd data={data} id="glossary-jsonld" />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1000px] px-5 pb-10 pt-12 sm:px-8 sm:pb-12 sm:pt-16">
            <p className="label text-signal">Glossary</p>
            <h1 className="display display-lg mt-5 max-w-[13ch] text-ink">
              The words we use, <span className="mark">defined plainly.</span>
            </h1>
            <p className="lede mt-5 max-w-[60ch]">
              The same terms appear in headings, manifests, PDFs and guides so a reader can tell a
              baseline from a certification and a confidence grade from a probability.
            </p>
          </div>
        </section>
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1000px] px-5 py-10 sm:px-8 sm:py-14">
            <dl className="border-t-2 border-line-2">
              {GLOSSARY.map((item) => (
                <div key={item.term} id={item.term.toLowerCase().replace(/[^a-z0-9]+/g, '-')} className="grid gap-2 border-b border-rule py-6 md:grid-cols-[0.85fr_1.15fr] md:gap-8">
                  <dt className="serif text-[1.55rem] leading-tight text-ink">{item.term}</dt>
                  <dd className="text-[0.9375rem] leading-relaxed text-ink-2">
                    {item.definition}
                    {item.guide && (
                      <>
                        {' '}
                        <Link href={`/library/${item.guide}`} className="link">Read the guide</Link>.
                      </>
                    )}
                  </dd>
                </div>
              ))}
            </dl>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
