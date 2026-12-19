import Link from 'next/link';
import { ArrowUpRight, Check } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { SampleSlideshow } from '@/components/SampleSlideshow';

export const metadata = {
  title: 'Sample packs',
  description: 'Real baseline readings from the live dashboard for Greater Mara (Kenya), O.R. Tambo (Eastern Cape, South Africa) and Brasil Novo (Pará, Brazil): findings, evidence register, limits and downloadable PDF/CSV/JSON/manifest.',
};

export default function SamplePage() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 pb-12 pt-12 sm:px-8 sm:pb-16 sm:pt-16">
            <div className="grid gap-8 lg:grid-cols-[1.05fr_0.95fr] lg:items-end">
              <div>
                <p className="label text-signal">Sample packs</p>
                <h1 className="display display-lg mt-4 max-w-[14ch] text-ink">
                  Three landscapes. <span className="mark">One evidence format.</span>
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
