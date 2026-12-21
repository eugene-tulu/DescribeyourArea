import Link from 'next/link';
import { ArrowUpRight, Check } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { SampleSlideshow } from '@/components/SampleSlideshow';
import { JsonLd } from '@/components/JsonLd';
import { SAMPLES } from '@/lib/samples';
import { SITE_URL, breadcrumbJsonLd, pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Sample packs — three real boundary readings',
  description:
    'Real baseline readings for Greater Mara (Kenya), O.R. Tambo (Eastern Cape, South Africa) and Brasil Novo (Pará, Brazil): findings, evidence register, limits, CHIRPS v3.0 rainfall provenance and downloadable PDF/CSV/JSON/manifest.',
  path: '/sample',
  ogTitle: 'Take a real reading apart',
  ogDescription: 'Greater Mara, O.R. Tambo and Brasil Novo: findings, limits, sources and downloads.',
  ogKicker: 'Sample packs',
});

const CHIRPS_ATTRIBUTION =
  'UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org from the Climate Hazards Center data archive. Funk, C., Peterson, P., Harrison, L. et al. The Climate Hazards Center Infrared Precipitation with Stations, Version 3. Sci Data 13, 718 (2026), data https://doi.org/10.15780/G2JQ0P.';

export default function SamplePage() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd
        data={[
          breadcrumbJsonLd([
            { name: 'Home', path: '/' },
            { name: 'Sample packs', path: '/sample' },
          ]),
          {
            '@context': 'https://schema.org',
            '@type': 'CollectionPage',
            name: 'GeoContextualize sample packs',
            url: `${SITE_URL}/sample`,
            description:
              'Three real boundary readings: Greater Mara (Kenya), O.R. Tambo (Eastern Cape, South Africa) and Brasil Novo (Pará, Brazil).',
            hasPart: SAMPLES.map((sample) => ({
              '@type': 'Dataset',
              name: `${sample.displayTitle} — real boundary reading`,
              description: sample.tagline,
              url: `${SITE_URL}/sample?site=${sample.id}`,
              keywords: ['baseline evidence', 'land cover', 'CHIRPS v3.0', sample.location],
            })),
          },
        ]}
        id="sample-jsonld"
      />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 pb-12 pt-12 sm:px-8 sm:pb-16 sm:pt-16">
            <div className="grid gap-8 lg:grid-cols-[1.05fr_0.95fr] lg:items-end">
              <div>
                <p className="label text-signal">Sample packs</p>
                <h1 className="display display-lg mt-4 max-w-[14ch] text-ink">
                  Three real baseline packs. <span className="mark">Take them apart.</span>
                </h1>
              </div>
              <p className="lede lg:pb-2">
                Greater Mara, O.R. Tambo and Brasil Novo — savanna rangeland, Eastern Cape
                rangelands and the Xingu basin frontier. Each slide is a real boundary reading captured
                from the live reviewer dashboard; open the same PDF, CSV, JSON, manifest and live
                reviewer link a customer receives.
              </p>
            </div>
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-10 sm:px-8 sm:py-14">
            <SampleSlideshow />
          </div>
        </section>

        <section className="border-b border-rule" aria-labelledby="sample-readings-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <p className="label">The three readings at a glance</p>
            <h2 id="sample-readings-heading" className="display display-md mt-3 max-w-[16ch] text-ink">
              Real numbers, <span className="mark">visible limits.</span>
            </h2>
            <p className="mt-4 max-w-[70ch] text-[0.9375rem] leading-relaxed text-ink-2">
              Each sample is a saved final reading of a real boundary for 2025, built with the same
              pipeline and downloads a customer receives. Area is true polygon geodesic area.
            </p>
            <div className="mt-8 grid gap-5 lg:grid-cols-3">
              {SAMPLES.map((sample) => (
                <article key={sample.id} className="flex flex-col rounded-2xl border border-rule bg-surface p-5">
                  <p className="label text-ink-3">{sample.kicker}</p>
                  <h3 className="serif mt-2 text-[1.85rem] leading-none tracking-[-0.015em] text-ink">{sample.displayTitle}</h3>
                  <p className="mt-3 text-[0.875rem] leading-relaxed text-ink-2">{sample.tagline}</p>
                  <dl className="mt-4 border-t border-rule">
                    {sample.figures.map((figure) => (
                      <div key={figure.label} className="grid grid-cols-[7.5rem_1fr] gap-3 border-b border-rule/70 py-2.5">
                        <dt className="text-[0.75rem] font-medium text-ink">{figure.label}</dt>
                        <dd className="text-[0.75rem] leading-relaxed text-ink-2">
                          <span className="fig text-ink">{figure.value}</span>
                          <span className="block text-ink-3">{figure.note}</span>
                        </dd>
                      </div>
                    ))}
                  </dl>
                  <p className="mt-3 text-[0.75rem] leading-relaxed text-ink-3">
                    <strong className="text-ink">Not included:</strong> {sample.whatsMissing[0]} {sample.whatsMissing[sample.whatsMissing.length - 1]}
                  </p>
                  <div className="mt-4 mt-auto flex flex-wrap gap-2 pt-3">
                    <a href={sample.downloads.pdf} className="btn btn-primary h-9 px-3 text-[0.75rem] font-semibold" download>PDF</a>
                    <a href={sample.downloads.csv} className="btn btn-ghost h-9 px-3 text-[0.75rem] font-semibold" download>CSV</a>
                    <a href={sample.downloads.json} className="btn btn-ghost h-9 px-3 text-[0.75rem] font-semibold" download>JSON</a>
                    <a href={sample.downloads.manifest} className="btn btn-ghost h-9 px-3 text-[0.75rem] font-semibold" download>Manifest</a>
                    <a href={sample.reviewerUrl} className="btn btn-ghost h-9 px-3 text-[0.75rem] font-semibold" target="_blank" rel="noreferrer">Reviewer view</a>
                  </div>
                </article>
              ))}
            </div>
            <div className="mt-8 rounded-2xl border border-rule bg-void p-5 text-[0.8125rem] leading-relaxed text-ink-2">
              <h3 className="text-[0.9375rem] font-semibold text-ink">Rainfall provenance in these readings</h3>
              <p className="mt-2">
                All three sites are within CHIRPS v3.0&apos;s 60°N–60°S land domain, so each reading uses
                CHIRPS v3.0 (0.05° daily, ~5.6 km) aggregated to monthly totals against a 1991–2020
                normal computed from final data. No preliminary month was used in these 2025 readings.
                Licence: CC-BY-4.0 · DOI 10.15780/G2JQ0P.
              </p>
              <p className="mt-2">{CHIRPS_ATTRIBUTION}</p>
              <p className="mt-2 text-ink-3">
                Read <Link href="/library/why-rainfall-numbers-changed" className="link">why rainfall numbers changed</Link>,{' '}
                <Link href="/library/how-to-review-a-baseline-pack" className="link">how to review a baseline pack</Link>, or the full{' '}
                <Link href="/sources" className="link">Sources &amp; licences</Link>. Not a certification, compliance verdict or field verification.
              </p>
            </div>
          </div>
        </section>

        <section className="border-b border-rule">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[1fr_0.9fr] lg:gap-16">
            <div>
              <p className="label">What it is not</p>
              <h2 className="display display-md mt-3 max-w-[13ch] text-ink">
                Evidence, not a <span className="mark">verdict.</span>
              </h2>
              <p className="lede mt-5">
                These real readings are not certifications, compliance verdicts, legal advice or field
                verifications. They are the source-traced baseline and change evidence a reviewer can
                follow — including where it stops.
              </p>
            </div>
            <ul className="space-y-0 border-t-2 border-line-2 lg:mt-7">
              {[
                'Not a certification or a substitute for a VVB.',
                'Not a replacement for field verification or local knowledge.',
                'Not legal, investment or compliance advice.',
                'No black-box score; limits are stated with the figures.',
                'No soil carbon, species/biodiversity value or additionality claim — those need dedicated assessment.',
              ].map((line) => (
                <li key={line} className="flex items-start gap-3 border-b border-rule py-4 text-[0.9375rem] text-ink-2">
                  <Check className="mt-1 h-4 w-4 shrink-0 text-signal" aria-hidden />
                  {line}
                </li>
              ))}
            </ul>
          </div>
        </section>

        <section className="band-moss">
          <div className="mx-auto flex max-w-[1360px] flex-col items-start justify-between gap-6 px-5 py-14 sm:flex-row sm:items-end sm:px-8 sm:py-16">
            <div>
              <p className="label">Your turn</p>
              <h2 className="display display-md mt-3 max-w-[16ch] text-[#F4F0E6]">
                Read a boundary you are actually <span className="mark">accountable for.</span>
              </h2>
            </div>
            <div className="flex flex-wrap gap-3">
              <Link href="/app" className="btn btn-paper h-11 px-5 text-sm font-semibold">
                Read your boundary
                <ArrowUpRight className="h-4 w-4" />
              </Link>
              <Link href="/pitch" className="btn btn-paper-ghost h-11 px-5 text-sm font-semibold">
                Pitch it without us
              </Link>
            </div>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
