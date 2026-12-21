import Image from 'next/image';
import Link from 'next/link';
import { ArrowUpRight, Check, FileText, ShieldCheck } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import LeadMagnetCard from '@/components/LeadMagnetCard';
import { NotForBlock } from '@/components/NotForBlock';
import { UncomfortableQuestions } from '@/components/UncomfortableQuestions';
import { SparkBars, SparkLine, StackedBar } from '@/components/MiniCharts';
import { GUIDES } from '@/lib/library';
import { pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'GeoContextualize — environmental baselines, ready for review',
  description:
    'GeoContextualize turns one project boundary and time window into a reviewer-ready environmental Baseline Pack from public satellite data — sources, limits and a versioned Evidence Room for lenders, funders and verifiers.',
  path: '/',
  ogTitle: 'Environmental baselines, ready for review.',
  ogDescription: 'Reviewer-ready environmental evidence for conservation and nature projects. Sources and limits beside every number.',
  ogKicker: 'GeoContextualize',
  ogVariant: 'home',
});

const SOURCES = ['Copernicus DEM GLO-30', 'Esri 10 m Land Cover', 'MODIS / Landsat / Sentinel-2', 'CHIRPS v3.0 / ERA5'];

const STEPS = [
  {
    title: 'Define the site',
    body: 'Draw or upload one project boundary and choose the time window you need reviewed.',
  },
  {
    title: 'Get the reading',
    body: 'A Baseline Pack with elevation, land cover, vegetation and rainfall — plus PDF, CSV, JSON and an evidence manifest.',
  },
  {
    title: 'Share and keep it',
    body: 'Send a read-only reviewer link. Versions, notes and change digests stay in the Evidence Room.',
  },
];

const PACK_QUESTIONS = [
  {
    title: 'What is here',
    body:
      'Elevation and terrain, land cover, vegetation and rainfall — in plain language first, with the figures and their sources beside it.',
  },
  {
    title: 'What changed',
    body:
      'Year-to-year land-cover transitions, changed area, and rainfall and vegetation compared against a stated normal for the same window.',
  },
  {
    title: 'How confident we are',
    body:
      'Every figure carries its source, date, resolution and method. Confidence sits in rows with reasons and caveats — never one magic score.',
  },
  {
    title: 'What is missing',
    body:
      'The gap is named, not hidden. Field observations, when attached, join the same baseline and carry flags where they disagree with it.',
  },
];

const TRAITS = [
  {
    title: 'Ask-ready',
    body: 'Send a reviewer link. The finding, source, caveat and manifest sit in one place; they can read it without a call.',
  },
  {
    title: 'Versioned by default',
    body: 'A re-read becomes a new version with a what-changed digest. No orphaned PDFs, no rewritten history.',
  },
  {
    title: 'One place for the next question',
    body: 'Reviewer notes, a review queue and field observations live beside the same baseline.',
  },
];

const AUDIENCES = [
  {
    title: 'Project developers & conservation teams',
    trigger: 'Capital raise · loan · credit issuance · verification · disclosure',
    body:
      'You need the file a funder, lender or VVB can read — without standing up a GIS team or paying for a rebuild.',
  },
  {
    title: 'MRV & ESG consultancies',
    trigger: 'New client mandate · baseline chapter · monitoring report',
    body:
      'Deliver a reviewer-ready baseline in days, with a manifest and a room behind it. Your judgement stays on top; the assembly stops eating the week.',
  },
  {
    title: 'Nature-finance platforms & lenders',
    trigger: 'Due diligence · investment committee · portfolio review',
    body:
      'Compare projects on one source-traced standard. Send a reviewer link instead of another bespoke questionnaire.',
  },
];

const SAMPLE_TRIO = [
  { id: 'greater-mara', label: 'Kenya · Greater Mara Ecosystem', title: 'Greater Mara', map: '/samples/greater-mara-dashboard.webp', stat: '8,076 km² · 80.3% rangeland · 10.1% change · 1,003 mm CHIRPS v3.0' },
  { id: 'eastern-cape', label: 'South Africa · Eastern Cape', title: 'O.R. Tambo', map: '/samples/eastern-cape-dashboard.webp', stat: '12,151 km² · 52.6% rangeland · 17.7% change · 905 mm CHIRPS v3.0' },
  { id: 'xingu', label: 'Brazil · Xingu basin', title: 'Brasil Novo', map: '/samples/xingu-dashboard.webp', stat: '6,390 km² · 67.8% trees · 7.6% change · 2,208 mm CHIRPS v3.0' },
];

// Real O.R. Tambo (Eastern Cape) 2025 values from the saved sample reading.
const PROOF_RAIN = [83.8, 39.4, 166.4, 117.6, 15.2, 75.8, 19.3, 40.2, 63.1, 48.5, 94.8, 140.6];
const PROOF_NDVI = [0.7037, 0.7237, 0.7272, 0.6924, 0.6358, 0.5631, 0.6079, 0.6564];

function HeroPreview() {
  return (
    <div className="min-w-0">
      <div className="overflow-hidden rounded-2xl border border-rule bg-surface shadow-[0_30px_70px_-52px_rgba(26,33,29,0.55)]">
        <div className="relative aspect-[16/10] overflow-hidden border-b border-rule bg-void">
          <Image
            src="/samples/eastern-cape-dashboard.webp"
            alt="GeoContextualize reviewer dashboard for O.R. Tambo in the Eastern Cape, showing the 2023 land-cover map over satellite imagery, 12,151 square kilometres, 52.6 percent rangeland and 905 millimetres of CHIRPS v3.0 rainfall"
            fill
            priority
            sizes="(max-width: 1024px) 100vw, 600px"
            className="object-cover object-top"
          />
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3">
          <p className="text-[0.75rem] text-ink-2">
            Actual reading · O.R. Tambo, Eastern Cape, South Africa · 12,151 km² · 2025 window
          </p>
          <Link href="/sample" className="inline-flex items-center gap-1 text-[0.75rem] font-semibold text-signal hover:underline">
            Open the sample <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
          </Link>
        </div>
      </div>
      <p className="mt-2.5 text-[0.75rem] leading-relaxed text-ink-3">
        A real final reading, not a mockup. Every figure carries its source, date, resolution and limit.
      </p>
    </div>
  );
}

function VisualProofSection() {
  return (
    <section className="border-b border-rule bg-void">
      <div className="mx-auto max-w-[1360px] px-5 py-16 sm:px-8 sm:py-24">
        <div className="grid gap-6 lg:grid-cols-[1fr_0.85fr] lg:items-end">
          <div>
            <p className="label">Inside a reading</p>
            <h2 className="display display-lg mt-3 max-w-[15ch] text-ink">
              What the pack <span className="mark">looks like.</span>
            </h2>
          </div>
          <p className="lede lg:pb-1">
            Real numbers from the O.R. Tambo reading: maps, charts, source rows and field observations
            a reviewer can read without a tour.
          </p>
        </div>

        <div className="mt-10 grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <article className="flex h-full flex-col overflow-hidden rounded-2xl border border-rule bg-surface p-3">
            <div className="relative aspect-[4/3] overflow-hidden rounded-xl bg-void">
              <Image src="/samples/eastern-cape-dashboard.webp" alt="Reviewer dashboard land-cover map of O.R. Tambo, Eastern Cape: rangeland, trees, built area and crops clipped to the boundary" fill sizes="(max-width: 768px) 100vw, 320px" className="object-cover" />
            </div>
            <div className="px-2 pb-1 pt-4">
              <p className="label text-ink-3">Land cover · 2023</p>
              <p className="mt-1 text-[1.05rem] font-semibold tracking-[-0.015em] text-ink">52.6% rangeland, 23.8% trees</p>
              <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                An actual dashboard reading of O.R. Tambo, not a mockup.
              </p>
              <StackedBar
                segments={[
                  { label: 'Rangeland', value: 52.6, color: '#B9B07C' },
                  { label: 'Trees', value: 23.8, color: '#2F5D3A' },
                  { label: 'Built', value: 11.3, color: '#9B7A63' },
                  { label: 'Crops', value: 11.2, color: '#C89A4E' },
                  { label: 'Water', value: 1.1, color: '#5C7F8C' },
                ]}
                height={6}
                className="mt-4"
              />
            </div>
          </article>

          <article className="flex h-full flex-col overflow-hidden rounded-2xl border border-rule bg-surface p-3">
            <div className="rounded-xl border border-rule/80 bg-void/60 p-4">
              <div className="flex items-baseline justify-between gap-2">
                <p className="label text-ink-3">Rainfall · 2025</p>
                <p className="fig text-[0.6875rem] text-caution">-9.8% vs normal</p>
              </div>
              <div className="mt-3 h-[74px]"><SparkBars values={PROOF_RAIN} height={74} width={240} /></div>
              <div className="mt-4 border-t border-rule/70 pt-3">
                <div className="flex items-baseline justify-between gap-2">
                  <p className="label text-ink-3">NDVI · 2025 window</p>
                  <p className="fig text-[0.6875rem] text-ink-3">0.64 mean</p>
                </div>
                <div className="mt-2 h-[56px]"><SparkLine values={PROOF_NDVI} height={56} width={240} /></div>
              </div>
            </div>
            <div className="px-2 pb-1 pt-4">
              <p className="label text-ink-3">Rainfall &amp; vegetation</p>
              <p className="mt-1 text-[1.05rem] font-semibold tracking-[-0.015em] text-ink">905 mm with CHIRPS v3.0</p>
              <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                5.6 km rainfall grid and 250 m MODIS NDVI. Same window, stated normal, source note.
              </p>
            </div>
          </article>

          <article className="flex h-full flex-col overflow-hidden rounded-2xl border border-rule bg-surface p-3">
            <div className="flex-1 rounded-xl border border-rule/80 bg-void/60 p-4">
              <p className="label text-ink-3">Evidence register</p>
              <div className="mt-3 space-y-0">
                {[
                  ['Elevation', 'High', 'Copernicus DEM'],
                  ['Land cover', 'Medium', 'Esri 10 m, 2023'],
                  ['History', 'Medium', 'Esri annual, 10 m'],
                  ['Vegetation', 'High', 'MODIS 250 m'],
                  ['Rainfall', 'High', 'CHIRPS v3.0, 5.6 km'],
                ].map(([name, grade, source]) => (
                  <div key={name} className="grid grid-cols-[4.8rem_1fr_auto] items-baseline gap-2 border-t border-rule/70 py-2 first:border-t-0">
                    <span className="text-[0.75rem] font-medium text-ink">{name}</span>
                    <span className="truncate text-[0.6875rem] text-ink-3">{source}</span>
                    <span className={`text-[0.625rem] font-semibold ${grade === 'High' ? 'text-signal' : 'text-caution'}`}>{grade}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="px-2 pb-1 pt-4">
              <p className="label text-ink-3">Confidence with reasons</p>
              <p className="mt-1 text-[1.05rem] font-semibold tracking-[-0.015em] text-ink">No single magic score</p>
              <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                Each row names the source, resolution, date and limit behind the grade.
              </p>
            </div>
          </article>

          <article className="flex h-full flex-col overflow-hidden rounded-2xl border border-rule bg-surface p-3">
            <div className="flex flex-1 flex-col rounded-xl border border-rule/80 bg-void/60 p-4">
              <div className="flex items-center justify-between">
                <p className="label text-ink-3">Field observations</p>
                <span className="fig text-[0.625rem] text-ink-3">0 in sample</span>
              </div>
              <p className="mt-3 text-[0.8125rem] leading-relaxed text-ink-2">
                None attached in the sample, so ground agreement is untested. When CSVs or GeoJSON
                points are attached they join the same record and carry flags where they disagree
                with the mapped class.
              </p>
              <div className="mt-4 rounded-lg border border-rule bg-surface/70 p-2.5 font-mono text-[0.625rem] leading-relaxed text-ink-3">
                lon, lat, timestamp, class, observer, note
              </div>
              <p className="mt-auto flex items-center gap-1.5 pt-4 text-[0.6875rem] text-ink-3">
                <ShieldCheck className="h-3.5 w-3.5 text-signal" aria-hidden /> Missing evidence is named, not hidden.
              </p>
            </div>
            <div className="px-2 pb-1 pt-4">
              <p className="label text-ink-3">Field data</p>
              <p className="mt-1 text-[1.05rem] font-semibold tracking-[-0.015em] text-ink">The ground and the map, together</p>
              <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                CSV, GeoJSON, Kobo/ODK and EarthRanger observations join the same baseline.
              </p>
            </div>
          </article>
        </div>
      </div>
    </section>
  );
}

function SampleTrioSection() {
  return (
    <section className="border-b border-rule bg-surface">
      <div className="mx-auto max-w-[1360px] px-5 py-16 sm:px-8 sm:py-24">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="label text-signal">Sample packs</p>
            <h2 className="display display-md mt-3 max-w-[15ch] text-ink">
              Take a real reading <span className="mark">apart.</span>
            </h2>
          </div>
          <Link href="/sample" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">
            Open the sample packs <ArrowUpRight className="h-4 w-4" />
          </Link>
        </div>
        <div className="mt-8 grid gap-4 md:grid-cols-3">
          {SAMPLE_TRIO.map((sample) => (
            <Link key={sample.id} href={`/sample?site=${sample.id}`} className="group block overflow-hidden rounded-2xl border border-rule bg-void transition duration-200 hover:border-line-2">
              <div className="relative aspect-[16/10] overflow-hidden border-b border-rule">
                <Image src={sample.map} alt={`Reviewer dashboard map of ${sample.title} with land-cover layer and reading figures: ${sample.stat}`} fill sizes="(max-width: 768px) 100vw, 420px" className="object-cover object-top" />
              </div>
              <div className="flex items-end justify-between gap-3 p-4">
                <div>
                  <p className="label text-ink-3">{sample.label}</p>
                  <p className="serif mt-1 text-[1.6rem] leading-none tracking-[-0.015em] text-ink">{sample.title}</p>
                  <p className="mt-2 text-[0.75rem] leading-relaxed text-ink-2">{sample.stat}</p>
                </div>
                <span className="mb-1 inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-rule bg-surface text-ink-2 transition group-hover:border-signal group-hover:bg-signal group-hover:text-[#FFFFFF]">
                  <ArrowUpRight className="h-4 w-4" aria-hidden />
                </span>
              </div>
            </Link>
          ))}
        </div>
      </div>
    </section>
  );
}

export default function HomePage() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader />

      <main className="relative z-10">
        {/* Hero: say what the product is in the first screen. */}
        <section className="border-b border-rule">
          <div className="mx-auto grid max-w-[1360px] gap-12 px-5 pb-14 pt-12 sm:px-8 lg:grid-cols-[1.05fr_0.95fr] lg:items-center lg:gap-16 lg:pb-20 lg:pt-16">
            <div className="min-w-0">
              <p className="text-[0.8125rem] font-medium text-ink-3">Environmental evidence for nature projects</p>
              <h1 className="display display-lg mt-4 max-w-[14ch] text-ink">
                Environmental baselines, <span className="mark">ready for review.</span>
              </h1>
              <p className="lede mt-6 max-w-[58ch]">
                GeoContextualize turns one project boundary and time window into a reviewer-ready
                <strong className="font-semibold text-ink"> Baseline Pack</strong> — built from public
                satellite data, with sources and limits beside every number — and keeps it versioned in an
                <strong className="font-semibold text-ink"> Evidence Room</strong> for the questions after acceptance.
              </p>
              <div className="mt-7 flex flex-wrap items-center gap-3">
                <Link href="/app" className="btn btn-primary h-12 px-6 text-sm font-semibold">
                  Read your boundary
                  <ArrowUpRight className="h-4 w-4" aria-hidden />
                </Link>
                <Link href="/sample" className="btn btn-ghost h-12 px-6 text-sm font-semibold">
                  See a sample pack
                </Link>
              </div>
              <p className="mt-3 text-[0.8125rem] text-ink-3">
                Free to read one area. Baseline Pack $2,500 per site. Evidence Room from $500/month.
              </p>

              <ol className="mt-8 grid gap-4 border-t border-rule pt-6 sm:grid-cols-3">
                {STEPS.map((step, index) => (
                  <li key={step.title} className="min-w-0">
                    <p className="flex items-center gap-2 text-[0.8125rem] font-semibold text-ink">
                      <span className="fig text-[0.6875rem] text-signal">{index + 1}</span>
                      {step.title}
                    </p>
                    <p className="mt-1 text-[0.75rem] leading-relaxed text-ink-2">{step.body}</p>
                  </li>
                ))}
              </ol>
            </div>

            <HeroPreview />
          </div>
          <div className="border-t border-rule bg-surface">
            <div className="mx-auto flex max-w-[1360px] flex-wrap items-center gap-x-6 gap-y-2 px-5 py-3.5 text-[0.75rem] text-ink-3 sm:px-8">
              <span className="inline-flex items-center gap-1.5 font-medium text-ink-2">
                <FileText className="h-3.5 w-3.5 text-signal" aria-hidden /> PDF · CSV · JSON · evidence manifest
              </span>
              {SOURCES.map((source) => (
                <span key={source} className="inline-flex items-center gap-1.5">
                  <span aria-hidden className="h-1 w-1 rounded-full bg-signal/60" />
                  {source}
                </span>
              ))}
            </div>
          </div>
        </section>

        {/* The problem: a review problem, not a data problem. */}
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-16 sm:px-8 sm:py-24">
            <div className="grid gap-10 lg:grid-cols-[0.9fr_1.1fr] lg:gap-20">
              <div>
                <p className="label">Why this exists</p>
                <h2 className="display display-lg mt-3 text-ink">
                  You don&apos;t have a data problem. You have a <span className="mark">review problem.</span>
                </h2>
              </div>
              <div>
                <p className="lede">
                  The baseline gets assembled in QGIS, spreadsheets, PDFs and inboxes. Then the lender,
                  verifier or board asks one question — and it has to be rebuilt.
                </p>
                <div className="mt-8 grid gap-px overflow-hidden rounded-xl border border-rule bg-rule sm:grid-cols-3">
                  <div className="bg-void px-4 py-4">
                    <p className="fig text-2xl tracking-[-0.03em] text-ink">up to 60%</p>
                    <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                      of a project developer&apos;s time goes to managing duplicative data requests.
                    </p>
                  </div>
                  <div className="bg-void px-4 py-4">
                    <p className="fig text-2xl tracking-[-0.03em] text-ink">18 months</p>
                    <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                      a buyer can spend on due diligence for just one project.
                    </p>
                  </div>
                  <div className="bg-void px-4 py-4">
                    <p className="fig text-2xl tracking-[-0.03em] text-ink">$100k+</p>
                    <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                      data-related transaction costs per project, before any credit is issued.
                    </p>
                  </div>
                </div>
                <p className="mt-3 flex flex-wrap items-center gap-x-2 gap-y-1 text-[0.75rem] text-ink-3">
                  <span>Source: RMI, Carbon Crediting Data Framework.</span>
                  <a href="https://rmi.org/resources/carbon-crediting-data-framework/" target="_blank" rel="noreferrer" className="link">
                    Read the evidence
                  </a>
                </p>
              </div>
            </div>
          </div>
        </section>

        <VisualProofSection />

        {/* What the Baseline Pack answers. */}
        <section id="pack" className="scroll-mt-20 border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 py-16 sm:px-8 sm:py-24">
            <div className="grid gap-6 lg:grid-cols-[1fr_0.8fr] lg:items-end">
              <div>
                <p className="label">The Baseline Pack</p>
                <h2 className="display display-lg mt-3 max-w-[16ch] text-ink">
                  Four questions. One file. <span className="mark">No invented answers.</span>
                </h2>
              </div>
              <p className="lede lg:pb-1">
                A baseline is not a map. It is the file that lets someone else check your work — and
                see plainly where it stops.
              </p>
            </div>

            <div className="mt-10 grid gap-x-12 border-t-2 border-line-2 sm:grid-cols-2">
              {PACK_QUESTIONS.map((item) => (
                <article key={item.title} className="border-b border-rule py-6">
                  <h3 className="text-[1.05rem] font-semibold tracking-[-0.015em] text-ink">{item.title}</h3>
                  <p className="mt-2 max-w-[46ch] text-[0.9375rem] leading-relaxed text-ink-2">{item.body}</p>
                </article>
              ))}
            </div>

            <div className="mt-8 flex flex-wrap items-center gap-3">
              <Link href="/app" className="btn btn-primary h-11 px-5 text-sm font-semibold">
                Read your boundary
                <ArrowUpRight className="h-4 w-4" aria-hidden />
              </Link>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[0.75rem] text-ink-3">
                <span className="inline-flex items-center gap-1.5"><Check className="h-3.5 w-3.5 text-signal" aria-hidden />PDF dossier</span>
                <span className="inline-flex items-center gap-1.5"><Check className="h-3.5 w-3.5 text-signal" aria-hidden />CSV + JSON</span>
                <span className="inline-flex items-center gap-1.5"><Check className="h-3.5 w-3.5 text-signal" aria-hidden />Evidence manifest</span>
                <span className="inline-flex items-center gap-1.5"><Check className="h-3.5 w-3.5 text-signal" aria-hidden />Reviewer link</span>
              </div>
            </div>
          </div>
        </section>

        {/* The room after acceptance. */}
        <section id="room" className="band-moss scroll-mt-20">
          <div className="mx-auto max-w-[1360px] px-5 py-16 sm:px-8 sm:py-24">
            <div className="grid gap-8 lg:grid-cols-[1fr_0.9fr] lg:items-end">
              <div>
                <p className="label">After the baseline is accepted</p>
                <h2 className="display display-lg mt-3 max-w-[15ch] text-[#F4F0E6]">
                  Acceptance is not the finish line. It is the first <span className="mark">follow-up.</span>
                </h2>
              </div>
              <p className="lede lg:pb-1">
                Once a reviewer accepts the baseline, the questions start: Which assumption? Which
                version? What about the next period? Can your field team confirm? A static PDF cannot
                answer any of them.
              </p>
            </div>

            <div className="mt-10 grid gap-px overflow-hidden rounded-xl border border-[#3C6650] bg-[#3C6650] md:grid-cols-3">
              {TRAITS.map((trait) => (
                <div key={trait.title} className="bg-[#173B26] px-5 py-6">
                  <p className="text-[0.9375rem] font-semibold text-[#F4F0E6]">{trait.title}</p>
                  <p className="mt-2 text-[0.875rem] leading-relaxed text-[#D5E0D8]">{trait.body}</p>
                </div>
              ))}
            </div>

            <div className="mt-10 flex flex-col items-start justify-between gap-6 border-t border-[#3C6650] pt-7 sm:flex-row sm:items-end">
              <div>
                <p className="text-[0.8125rem] font-medium text-[#B8C9BD]">What your reviewer will ask next.</p>
                <p className="serif mt-1 max-w-[24ch] text-[1.9rem] leading-[1.08] tracking-[-0.02em] text-[#F4F0E6] sm:text-[2.3rem]">
                  The Evidence Room keeps the answer.
                </p>
              </div>
              <div className="flex flex-wrap gap-3">
                <Link href="/workspace" className="btn btn-paper h-11 px-5 text-sm font-semibold">
                  Open the Evidence Room
                  <ArrowUpRight className="h-4 w-4" aria-hidden />
                </Link>
                <Link href="/library/what-your-lender-or-verifier-will-ask-next" className="btn btn-paper-ghost h-11 px-5 text-sm font-semibold">
                  See the follow-up questions
                </Link>
              </div>
            </div>
          </div>
        </section>

        {/* Who it is for. */}
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 py-16 sm:px-8 sm:py-24">
            <div className="grid gap-6 lg:grid-cols-[0.9fr_1.1fr] lg:items-end">
              <div>
                <p className="label">Who it is for</p>
                <h2 className="display display-lg mt-3 max-w-[13ch] text-ink">
                  Built for the week <span className="mark">before the meeting.</span>
                </h2>
              </div>
              <p className="lede lg:pb-1">
                A baseline matters most when a decision depends on it. If there is no deadline, wait.
                If there is, start with the boundary.
              </p>
            </div>
            <div className="mt-10 grid gap-4 md:grid-cols-3">
              {AUDIENCES.map((audience) => (
                <article key={audience.title} className="rounded-2xl border border-rule bg-surface p-5">
                  <h3 className="text-[1.05rem] font-semibold tracking-[-0.015em] text-ink">{audience.title}</h3>
                  <p className="mt-1.5 text-[0.75rem] text-ink-3">{audience.trigger}</p>
                  <p className="mt-3 text-[0.875rem] leading-relaxed text-ink-2">{audience.body}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        <SampleTrioSection />

        {/* Library: free and ungated. */}
        <section className="border-b border-rule bg-void" aria-labelledby="library-home-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-16 sm:px-8 sm:py-24">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <p className="label text-signal">Free library · no email gate</p>
                <h2 id="library-home-heading" className="display display-md mt-3 max-w-[16ch] text-ink">
                  Learn the reviewer&apos;s problem <span className="mark">first.</span>
                </h2>
              </div>
              <Link href="/library" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">
                All guides <ArrowUpRight className="h-4 w-4" aria-hidden />
              </Link>
            </div>
            <div className="mt-8 grid gap-4 md:grid-cols-2 xl:grid-cols-4">
              {GUIDES.slice(0, 4).map((guide) => (
                <Link key={guide.slug} href={`/library/${guide.slug}`} className="rounded-2xl border border-rule bg-surface p-5 transition hover:border-line-2">
                  <p className="label text-ink-3">{guide.category}</p>
                  <p className="serif mt-2 text-[1.4rem] leading-tight text-ink">{guide.title}</p>
                  <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">{guide.description}</p>
                </Link>
              ))}
            </div>
            <p className="mt-5 text-[0.8125rem] text-ink-3">
              Also free and ungated: the <a href="/lead-magnet/reviewer-baseline-checklist.pdf" download className="underline decoration-line-2 underline-offset-2 hover:text-ink">Reviewer&apos;s Baseline Checklist (PDF)</a>,{' '}
              <Link href="/glossary" className="underline decoration-line-2 underline-offset-2 hover:text-ink">glossary</Link>,{' '}
              <Link href="/sources" className="underline decoration-line-2 underline-offset-2 hover:text-ink">sources &amp; licences</Link> and{' '}
              <Link href="/methodology" className="underline decoration-line-2 underline-offset-2 hover:text-ink">methodology</Link>.
            </p>
          </div>
        </section>

        <UncomfortableQuestions />
        <NotForBlock />

        {/* Offer + free checklist. */}
        <section className="border-b border-rule">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-16 sm:px-8 sm:py-24 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
            <div>
              <p className="label">The offer</p>
              <h2 className="display display-md mt-3 max-w-[15ch] text-ink">
                The pack is the first question. <span className="mark">The room is the next one.</span>
              </h2>
              <div className="mt-6 rounded-2xl border border-rule bg-surface p-6">
                <div className="flex flex-wrap items-baseline justify-between gap-3">
                  <div>
                    <p className="label">Baseline Pack</p>
                    <p className="serif mt-2 text-[2.1rem] leading-none text-ink">$2,500 <span className="font-sans text-sm text-ink-3">/ site</span></p>
                  </div>
                  <span className="text-[0.75rem] text-ink-3">One-time · human-checked</span>
                </div>
                <p className="mt-4 text-[0.875rem] leading-relaxed text-ink-2">
                  One boundary, one window, all five sources, field-data enrichment, final PDF/JSON/CSV/manifest,
                  reviewer link and one revision round. No subscription required. Free Studio readings are
                  clearly marked DRAFT.
                </p>
                <div className="mt-5 flex flex-wrap items-center gap-3 border-t border-rule pt-4">
                  <Link href="/pricing" className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
                    See pricing
                    <ArrowUpRight className="h-4 w-4" aria-hidden />
                  </Link>
                  <span className="text-[0.8125rem] text-ink-3">Evidence Room from $500 / month</span>
                </div>
              </div>
            </div>
            <LeadMagnetCard source="home_hero" />
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-7 sm:px-8">
            <p className="text-[0.75rem] leading-relaxed text-ink-3">
              Rainfall is CHIRPS v3.0 (UCSB Climate Hazards Center, 0.05° daily, via dynamical.org,
              CC-BY-4.0, doi:10.15780/G2JQ0P), aggregated to monthly totals against a 1991–2020 normal,
              with preliminary months flagged and ERA5 (0.25° ~27.8 km, CC-BY-4.0) as the explicit
              fallback. Full terms and attribution: <Link href="/sources" className="underline decoration-line-2 underline-offset-2 hover:text-ink">Sources &amp; licences</Link>.
            </p>
          </div>
        </section>
      </main>

      <SiteFooter />
    </div>
  );
}
