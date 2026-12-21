import Link from 'next/link';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { NotForBlock } from '@/components/NotForBlock';
import { UncomfortableQuestions } from '@/components/UncomfortableQuestions';
import { SITE_URL, breadcrumbJsonLd, pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'About GeoContextualize',
  description:
    'What GeoContextualize is, who it serves, what it refuses to do, and how to reach us. Reviewer-ready baseline evidence for conservation and nature finance.',
  path: '/about',
  ogTitle: 'About GeoContextualize',
  ogDescription: 'Reviewer-ready baseline evidence for conservation and nature finance. What we are, who we serve, and what we are not.',
  ogKicker: 'About',
});

export default function AboutPage() {
  const data = [
    breadcrumbJsonLd([
      { name: 'Home', path: '/' },
      { name: 'About', path: '/about' },
    ]),
    {
      '@context': 'https://schema.org',
      '@type': 'AboutPage',
      name: 'About GeoContextualize',
      url: `${SITE_URL}/about`,
      description:
        'What GeoContextualize is, who it serves, what it is not, and how to contact it.',
      mainEntity: { '@id': `${SITE_URL}/#organization` },
    },
  ];
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd data={data} id="about-jsonld" />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1100px] px-5 pb-12 pt-12 sm:px-8 sm:pb-16 sm:pt-16">
            <p className="label text-signal">About</p>
            <h1 className="display display-lg mt-6 max-w-[13ch] text-ink">
              Evidence a reviewer can <span className="mark">follow.</span>
            </h1>
            <p className="lede mt-6 max-w-[62ch]">
              GeoContextualize is a web product that turns one boundary and one time window into
              source-traced baseline and change evidence: what is here, what changed, how confident the
              evidence is and what is missing. Field observations join the same record, and an Evidence
              Room keeps versions, notes and reviewer links for the questions that come after acceptance.
            </p>
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto grid max-w-[1100px] gap-10 px-5 py-14 sm:px-8 sm:py-20 md:grid-cols-2">
            <div>
              <h2 className="serif text-[2rem] leading-[1.05] tracking-[-0.015em] text-ink">Who it serves</h2>
              <ul className="mt-5 space-y-3 text-[0.9375rem] leading-relaxed text-ink-2">
                <li>Project developers and conservation organisations facing a capital raise, loan, credit or issuance, verification or disclosure.</li>
                <li>MRV and ESG consultancies assembling a baseline chapter or monitoring report for a client.</li>
                <li>Nature-finance platforms and lenders comparing projects on one source-traced standard.</li>
                <li>Reviewers — VVBs, funds and lenders — who read the output, not just the buyer.</li>
              </ul>
            </div>
            <div>
              <h2 className="serif text-[2rem] leading-[1.05] tracking-[-0.015em] text-ink">What we publish about ourselves</h2>
              <ul className="mt-5 space-y-3 text-[0.9375rem] leading-relaxed text-ink-2">
                <li>The <Link href="/methodology" className="link">methodology</Link> and every dataset, version, resolution and licence on the <Link href="/sources" className="link">sources and licences</Link> page.</li>
                <li>Real sample readings of three boundaries with their PDF, CSV, JSON and manifests on the <Link href="/sample" className="link">sample page</Link>.</li>
                <li>Free, ungated <Link href="/library" className="link">guides</Link> and the <Link href="/lead-magnet/reviewer-baseline-checklist.pdf" className="link">Reviewer&apos;s Baseline Checklist</Link>.</li>
                <li>Plain <Link href="/pricing" className="link">pricing</Link>: Baseline Pack $2,500 per site; Evidence Room from $500 per month; Enterprise custom.</li>
                <li>Contact through the <Link href="/contact" className="link">contact form</Link>. We do not publish a postal address or invented team biography; the contact route is how to reach the operator for product, privacy or security questions.</li>
              </ul>
            </div>
          </div>
        </section>

        <UncomfortableQuestions />
        <NotForBlock />

        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1100px] px-5 py-14 sm:px-8 sm:py-20">
            <h2 className="display display-md max-w-[14ch] text-ink">One name, one product.</h2>
            <p className="mt-5 max-w-[68ch] text-[0.9375rem] leading-relaxed text-ink-2">
              GeoContextualize is the public name of this product and site. An older repository name,
              DescribeyourArea, refers to the same codebase and is not a separate brand or product.
              Where the repository is referenced publicly, it is identified as the GeoContextualize
              codebase.
            </p>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
