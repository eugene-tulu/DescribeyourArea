import Link from 'next/link';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { FAQS, FAQ_GROUPS } from '@/lib/library';
import { breadcrumbJsonLd, faqJsonLd, pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'FAQ — reviewer-ready baseline evidence, data, limits and pricing',
  description:
    'Answers to what a reviewer-ready baseline pack is, whether GeoContextualize is a certification, how it differs from a GIS consultant, which data sources it uses, what it costs and what it does not measure.',
  path: '/faq',
  ogTitle: 'GeoContextualize FAQ',
  ogDescription: 'What the product is, what it costs, what It does not measure and what happens after acceptance.',
  ogKicker: 'FAQ',
});

export default function FaqPage() {
  const faqs = FAQS.map((item) => ({ q: item.q, a: item.a }));
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd data={[faqJsonLd(faqs), breadcrumbJsonLd([{ name: 'Home', path: '/' }, { name: 'FAQ', path: '/faq' }])]} id="faq-jsonld" />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1000px] px-5 pb-10 pt-12 sm:px-8 sm:pb-12 sm:pt-16">
            <p className="label text-signal">FAQ</p>
            <h1 className="display display-lg mt-5 max-w-[14ch] text-ink">
              Straight answers, <span className="mark">including the limits.</span>
            </h1>
            <p className="lede mt-5 max-w-[62ch]">
              What the product is, which sources it reads, what it costs and what it refuses to claim.
              For the longer version, see the <Link href="/library" className="link">Library</Link>.
            </p>
          </div>
        </section>
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1000px] px-5 py-10 sm:px-8 sm:py-14">
            {FAQ_GROUPS.map((group) => (
              <div key={group} className="mb-10 last:mb-0">
                <h2 className="label">{group}</h2>
                <div className="mt-3 border-t-2 border-line-2">
                  {FAQS.filter((item) => item.group === group).map((item) => (
                    <details key={item.q} className="group border-b border-rule py-5">
                      <summary className="flex cursor-pointer list-none items-baseline justify-between gap-4 text-[1rem] font-medium text-ink">
                        {item.q}
                        <span aria-hidden className="font-mono text-lg leading-none text-ink-3 transition group-open:rotate-45">+</span>
                      </summary>
                      <p className="mt-3 max-w-[68ch] text-[0.875rem] leading-relaxed text-ink-2">{item.a}</p>
                    </details>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
