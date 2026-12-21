import Image from 'next/image';
import Link from 'next/link';
import { ArrowUpRight, Check, FileText, ScanLine, ShieldCheck } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import LeadMagnetCard from '@/components/LeadMagnetCard';
import { NotForBlock } from '@/components/NotForBlock';
import { UncomfortableQuestions } from '@/components/UncomfortableQuestions';
import { CountUp, Reveal, SpotlightCard } from '@/components/Motion';
import { SparkBars, SparkLine, StackedBar } from '@/components/MiniCharts';
import { GUIDES } from '@/lib/library';
import { pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'GeoContextualize — reviewer-ready baseline evidence',
  description:
    'One boundary and one window become a source-traced baseline pack a reviewer can follow: what is here, what changed, how confident, what is missing — with CHIRPS v3.0 rainfall, field observations and an Evidence Room for the next question.',
  path: '/',
  ogTitle: 'The baseline pack your reviewer can follow.',
  ogDescription: 'Source-traced baseline evidence for conservation and nature finance. Limits stated beside every figure.',
  ogKicker: 'GeoContextualize',
  ogVariant: 'home',
});

const SOURCES = ['Copernicus DEM GLO-30', 'Esri 10 m Land Cover', 'MODIS / Landsat / Sentinel-2', 'CHIRPS v3.0 / ERA5'];

const PACK_QUESTIONS = [
  {
    n: '01',
    title: 'What is here',
    body:
      'Elevation and terrain, land cover, vegetation and rainfall — in plain language first, with the figures and their sources beside it.',
  },
  {
    n: '02',
    title: 'What changed',
    body:
      'Year-to-year land-cover transitions, changed area, and rainfall and vegetation compared against a stated normal for the same window.',
  },
  {
    n: '03',
    title: 'How confident we are',
    body:
      'Every figure carries its source, date, resolution and method. Confidence sits in rows with reasons and caveats — never one magic score.',
  },
  {
    n: '04',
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
    title: 'Project developers',
    trigger: 'Capital raise · loan · credit issuance · verification · disclosure',
    body:
      'You need the file a funder, lender or VVB can read — without standing up a GIS team or paying for a rebuild.',
  },
  {
    title: 'MRV & ESG consultancies',
    trigger: 'New client mandate · baseline chapter · monitoring report',
    body:
      'Deliver a reviewer-ready baseline in days, with a manifest and a room behind it. Your judgment stays on top; the assembly stops eating the week.',
  },
  {
    title: 'Nature-finance platforms & lenders',
    trigger: 'Due diligence · investment committee · portfolio review',
    body:
      'Compare projects on one source-traced standard. Send a reviewer link instead of another bespoke questionnaire.',
  },
];

function HeroMapStage() {
  return (
    <Reveal className="relative" delay={140}>
      <div aria-hidden className="absolute -left-4 -top-4 hidden h-full w-full rounded-[28px] border border-rule bg-surface/70 sm:block" />
      <div className="relative rounded-[26px] border border-rule bg-surface p-2 shadow-[0_44px_90px_-64px_rgba(26,33,29,0.65)]">
        <div className="flex items-center justify-between gap-3 px-3 py-2.5">
          <div className="flex min-w-0 items-center gap-2">
            <span aria-hidden className="flex gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#D9A05B]" />
              <span className="h-2 w-2 rounded-full bg-[#B9C4A8]" />
              <span className="h-2 w-2 rounded-full bg-signal/70" />
            </span>
            <span className="truncate font-mono text-[0.6875rem] uppercase tracking-[0.1em] text-ink-3">Studio · KwaNojoli, Eastern Cape</span>
          </div>
          <span className="hidden shrink-0 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3 sm:inline">66.5 km² · map layer: change</span>
        </div>
        <div className="relative aspect-[4/3] overflow-hidden rounded-[18px] bg-[#E6E1D4]">
          <Image
            src="/images/hero-map-change.webp"
            alt="GeoContextualize studio map of KwaNojoli in the Eastern Cape showing the 2021 to 2023 land-cover change layer over satellite imagery"
            fill
            priority
            sizes="(max-width: 1024px) 100vw, 640px"
            className="object-cover"
          />
          <div className="pointer-events-none absolute inset-x-0 top-0 h-16 bg-gradient-to-b from-[#0f1c14]/35 to-transparent" />
        </div>
        <div className="grid gap-4 px-3 pb-2 pt-4 sm:grid-cols-[1.1fr_0.9fr] sm:items-end">
          <div>
            <p className="label text-signal">What changed · 2021–2023</p>
            <p className="serif mt-1.5 text-[1.55rem] leading-[1.03] tracking-[-0.015em] text-ink">
              14.6% of cells changed class. Rangeland → trees is 62% of the change.
            </p>
            <p className="mt-2 flex items-center gap-1.5 text-[0.75rem] text-ink-3">
              <ShieldCheck className="h-3.5 w-3.5 text-signal" /> Source: Esri 10 m annual series · limits stated in the pack
            </p>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {[
              ['948 m', 'Elevation'],
              ['523 mm', 'Rainfall'],
              ['0.53', 'NDVI'],
            ].map(([value, label]) => (
              <div key={label} className="min-w-0 rounded-xl border border-rule bg-void/50 px-2.5 py-2.5">
                <p className="fig whitespace-nowrap text-[0.875rem] leading-none text-ink">{value}</p>
                <p className="mt-1.5 whitespace-nowrap font-mono text-[0.5625rem] uppercase tracking-[0.08em] text-ink-3">{label}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="absolute -bottom-4 left-6 hidden items-center gap-2 rounded-full border border-rule bg-void px-3 py-1.5 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-2 shadow-[0_18px_30px_-22px_rgba(26,33,29,0.6)] sm:flex">
        <FileText className="h-3.5 w-3.5 text-signal" />
        PDF · CSV · JSON · manifest · reviewer link
      </div>
    </Reveal>
  );
}

// Real O.R. Tambo (Eastern Cape) 2025 values from the saved sample reading.
const PROOF_RAIN = [83.8, 39.4, 166.4, 117.6, 15.2, 75.8, 19.3, 40.2, 63.1, 48.5, 94.8, 140.6];
const PROOF_NDVI = [0.7037, 0.7237, 0.7272, 0.6924, 0.6358, 0.5631, 0.6079, 0.6564];

function VisualProofSection() {
  return (
    <section className="border-b border-rule bg-void">
      <div className="mx-auto max-w-[1360px] px-5 py-20 sm:px-8 sm:py-24">
        <div className="grid gap-8 lg:grid-cols-[1fr_0.85fr] lg:items-end">
          <div>
            <p className="label text-signal">The evidence, on screen</p>
            <h2 className="display display-lg mt-4 max-w-[14ch] text-ink">
              Proof, not a <span className="mark">promise.</span>
            </h2>
          </div>
          <p className="lede lg:pb-2">
            Real numbers from the O.R. Tambo reading: maps, charts, source rows and field observations
            a reviewer can read without a tour.
          </p>
        </div>

        <div className="mt-12 grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <Reveal delay={0}>
            <SpotlightCard className="flex h-full flex-col overflow-hidden rounded-[22px] border border-rule bg-surface p-3">
              <div className="relative aspect-[4/3] overflow-hidden rounded-[16px] bg-void">
                <Image src="/samples/eastern-cape-dashboard.webp" alt="Actual reviewer dashboard capture of O.R. Tambo, Eastern Cape" fill sizes="(max-width: 768px) 100vw, 320px" className="object-cover transition duration-700 hover:scale-[1.03]" />
              </div>
              <div className="px-2 pb-1 pt-4">
                <p className="label text-ink-3">Land cover · 01</p>
                <p className="serif mt-1 text-[1.35rem] leading-none text-ink">The mosaic before the argument.</p>
                <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                  52.6% rangeland, 23.8% trees, 11.3% built — an actual dashboard reading, not a mockup.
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
            </SpotlightCard>
          </Reveal>

          <Reveal delay={90}>
            <SpotlightCard className="flex h-full flex-col overflow-hidden rounded-[22px] border border-rule bg-surface p-3">
              <div className="rounded-[16px] border border-rule/80 bg-void/60 p-4">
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
                <p className="label text-ink-3">Change over time · 02</p>
                <p className="serif mt-1 text-[1.35rem] leading-none text-ink">Numbers with a shape.</p>
                <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                  905 mm with CHIRPS v3.0 (5.6 km); NDVI 0.64 on MODIS 250 m. Same window, stated normal.
                </p>
              </div>
            </SpotlightCard>
          </Reveal>

          <Reveal delay={180}>
            <SpotlightCard className="flex h-full flex-col overflow-hidden rounded-[22px] border border-rule bg-surface p-3">
              <div className="rounded-[16px] border border-rule/80 bg-void/60 p-4">
                <div className="flex items-center justify-between">
                  <p className="label text-ink-3">Evidence register</p>
                  <span className="rounded-full border border-signal/30 bg-signal/10 px-2 py-0.5 font-mono text-[0.5875rem] uppercase tracking-[0.08em] text-signal">5 / 5 read</span>
                </div>
                <ul className="mt-3 space-y-0 border-t border-rule/70">
                  {[
                    ['Elevation', 'High', 'Copernicus DEM'],
                    ['Land cover', 'Medium', 'Esri 10 m, 2023'],
                    ['History', 'Medium', 'Esri annual, 10 m'],
                    ['Vegetation', 'High', 'MODIS 250 m'],
                    ['Rainfall', 'High', 'CHIRPS v3.0, 5.6 km'],
                  ].map(([label, grade, source]) => (
                    <li key={label} className="flex items-center justify-between gap-2 border-b border-rule/60 py-2 last:border-b-0">
                      <div className="min-w-0">
                        <p className="text-[0.75rem] font-medium text-ink">{label}</p>
                        <p className="truncate text-[0.625rem] text-ink-3">{source}</p>
                      </div>
                      <span className="rounded-full border border-caution/35 bg-[var(--stressed-wash)] px-2 py-0.5 font-mono text-[0.5625rem] uppercase tracking-[0.07em] text-caution">{grade}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <div className="px-2 pb-1 pt-4">
                <p className="label text-ink-3">Provenance · 03</p>
                <p className="serif mt-1 text-[1.35rem] leading-none text-ink">A register, not a footnote.</p>
                <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                  Each source carries its grade and its limit — visible before anyone asks.
                </p>
              </div>
            </SpotlightCard>
          </Reveal>

          <Reveal delay={270}>
            <SpotlightCard className="flex h-full flex-col overflow-hidden rounded-[22px] border border-rule bg-surface p-3">
              <div className="rounded-[16px] border border-rule/80 bg-void/60 p-4">
                <div className="flex items-center justify-between">
                  <p className="label text-ink-3">Field observations</p>
                  <span className="fig text-[0.625rem] text-ink-3">0 in sample</span>
                </div>
                <p className="mt-3 text-[0.75rem] leading-relaxed text-ink-2">
                  None attached in the sample, so ground agreement is untested. When CSVs or GeoJSON
                  points are attached they join the same record and carry flags where they disagree
                  with the mapped class.
                </p>
                <p className="mt-3 flex items-center gap-1.5 text-[0.6875rem] text-ink-3">
                  <ScanLine className="h-3.5 w-3.5 text-signal" /> Missing evidence is named, not hidden.
                </p>
              </div>
              <div className="px-2 pb-1 pt-4">
                <p className="label text-ink-3">Ground truth · 04</p>
                <p className="serif mt-1 text-[1.35rem] leading-none text-ink">The field joins the file.</p>
                <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                  Upload CSV/GeoJSON or connect Kobo, ArcGIS and EarthRanger — points carry flags.
                </p>
              </div>
            </SpotlightCard>
          </Reveal>
        </div>
      </div>
    </section>
  );
}

const SAMPLE_TRIO = [
  { id: 'greater-mara', label: 'Kenya · Greater Mara Ecosystem', title: 'Greater Mara', map: '/samples/greater-mara-dashboard.webp', stat: '8,076 km² · 80.3% rangeland · 10.1% change · 1,003 mm CHIRPS v3.0' },
  { id: 'eastern-cape', label: 'South Africa · Eastern Cape', title: 'O.R. Tambo', map: '/samples/eastern-cape-dashboard.webp', stat: '12,151 km² · 52.6% rangeland · 17.7% change · 905 mm CHIRPS v3.0' },
  { id: 'xingu', label: 'Brazil · Xingu basin', title: 'Brasil Novo', map: '/samples/xingu-dashboard.webp', stat: '6,390 km² · 67.8% trees · 7.6% change · 2,208 mm CHIRPS v3.0' },
];

function SampleTrioSection() {
  return (
    <section className="border-b border-rule bg-surface">
      <div className="mx-auto max-w-[1360px] px-5 py-20 sm:px-8 sm:py-24">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="label text-signal">Sample packs</p>
            <h2 className="display display-md mt-3 max-w-[15ch] text-ink">
              Take a real reading <span className="mark">apart.</span>
            </h2>
          </div>
          <Link href="/sample" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">
            Open the slideshow <ArrowUpRight className="h-4 w-4" />
          </Link>
        </div>
        <div className="mt-9 grid gap-4 md:grid-cols-3">
          {SAMPLE_TRIO.map((sample, index) => (
            <Reveal key={sample.id} delay={index * 90}>
              <Link href={`/sample?site=${sample.id}`} className="group block overflow-hidden rounded-[22px] border border-rule bg-void transition duration-300 hover:-translate-y-1 hover:border-line-2 hover:shadow-[0_30px_60px_-42px_rgba(26,33,29,0.5)]">
                <div className="relative aspect-[16/10] overflow-hidden">
                  <Image src={sample.map} alt={`Representative land-cover map for ${sample.title}`} fill sizes="(max-width: 768px) 100vw, 420px" className="object-cover transition duration-700 group-hover:scale-[1.03]" />
                </div>
                <div className="flex items-end justify-between gap-3 p-4">
                  <div>
                    <p className="label text-ink-3">{sample.label}</p>
                    <p className="serif mt-1 text-[1.7rem] leading-none tracking-[-0.015em] text-ink">{sample.title}</p>
                    <p className="mt-2 text-[0.75rem] text-ink-2">{sample.stat}</p>
                  </div>
                  <span className="mb-1 inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-rule bg-surface text-ink-2 transition group-hover:border-signal group-hover:bg-signal group-hover:text-[#FFFFFF]">
                    <ArrowUpRight className="h-4 w-4" />
                  </span>
                </div>
              </Link>
            </Reveal>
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
        {/* ------------------------------------------------------------- hero */}
        <section className="relative overflow-hidden border-b border-rule">
          <div className="pointer-events-none absolute inset-x-0 top-0 h-[420px] grid-paper opacity-40" aria-hidden />
          <div className="relative mx-auto grid max-w-[1360px] gap-14 px-5 pb-16 pt-14 sm:px-8 lg:grid-cols-[1.12fr_0.88fr] lg:items-center lg:pb-24 lg:pt-24">
            <div>
              <p className="label">Baseline evidence for conservation &amp; nature finance</p>
              <h1 className="display display-xl mt-7 max-w-[11ch] text-ink" aria-label="The baseline pack your reviewer can follow.">
                {'The baseline pack your reviewer can '.split(' ').filter(Boolean).map((word, index) => (
                  <span key={`${word}-${index}`} aria-hidden className="inline">
                    <span className="word-rise inline-block" style={{ animationDelay: `${index * 60}ms` }}>{word}</span>{' '}
                  </span>
                ))}
                <span aria-hidden className="word-rise mark inline-block" style={{ animationDelay: '480ms' }}>follow.</span>
              </h1>
              <p className="lede mt-8 max-w-[56ch]">
                One boundary. One window. What&apos;s there, what changed, how confident we are,
                and what&apos;s missing — every figure traced to a public source, in a pack you can
                send before the meeting.
              </p>
              <div className="mt-9 flex flex-wrap items-center gap-3">
                <Link href="/app" className="btn btn-primary h-12 px-6 text-sm font-semibold">
                  Read your boundary
                  <ArrowUpRight className="h-4 w-4" />
                </Link>
                <Link href="/sample" className="btn btn-ghost h-12 px-6 text-sm font-semibold">
                  See sample packs
                </Link>
              </div>
              <p className="mt-4 text-[0.8125rem] text-ink-3">
                Free to read one area. The Baseline Pack is $2,500 per site when you order it.
              </p>

              <div className="mt-12 flex flex-wrap gap-x-6 gap-y-2 border-t border-rule pt-4">
                {SOURCES.map((source) => (
                  <span key={source} className="inline-flex items-center gap-2 font-mono text-[0.6875rem] uppercase tracking-[0.09em] text-ink-3">
                    <span aria-hidden className="h-1 w-1 rounded-full bg-signal/70" />
                    {source}
                  </span>
                ))}
              </div>
            </div>
            <HeroMapStage />
          </div>
        </section>

        {/* ---------------------------------------------------------- problem */}
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-20 sm:px-8 sm:py-28">
            <div className="grid gap-12 lg:grid-cols-[0.9fr_1.1fr] lg:gap-20">
              <div>
                <p className="label">The review, not the map</p>
                <h2 className="display display-lg mt-5 text-ink">
                  You don&apos;t have a data problem. You have a <span className="mark">review problem.</span>
                </h2>
              </div>
              <div>
                <p className="lede">
                  The baseline gets assembled in QGIS, spreadsheets, PDFs and inboxes. Then the lender,
                  verifier or board asks one question — and it has to be rebuilt.
                </p>
                <div className="mt-10 grid gap-px overflow-hidden rounded-2xl border border-rule bg-rule sm:grid-cols-3">
                  <div className="bg-void px-5 py-5">
                    <p className="fig text-3xl tracking-[-0.04em] text-ink"><CountUp value={60} prefix="up to " suffix="%" /></p>
                    <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                      of a project developer&apos;s time goes to managing duplicative data requests.
                    </p>
                  </div>
                  <div className="bg-void px-5 py-5">
                    <p className="fig text-3xl tracking-[-0.04em] text-ink"><CountUp value={18} suffix=" months" /></p>
                    <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                      a buyer can spend on due diligence for just one project.
                    </p>
                  </div>
                  <div className="bg-void px-5 py-5">
                    <p className="fig text-3xl tracking-[-0.04em] text-ink"><CountUp value={100} prefix="$" suffix="k+" /></p>
                    <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                      data-related transaction costs per project, before any credit is issued.
                    </p>
                  </div>
                </div>
                <p className="mt-4 flex flex-wrap items-center gap-x-2 gap-y-1 text-[0.75rem] text-ink-3">
                  <span>Source: RMI, Carbon Crediting Data Framework.</span>
                  <a
                    href="https://rmi.org/resources/carbon-crediting-data-framework/"
                    target="_blank"
                    rel="noreferrer"
                    className="link"
                  >
                    Read the evidence
                  </a>
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* -------------------------------------------------------- proof */}
        <VisualProofSection />

        {/* ------------------------------------------------------------- pack */}
        <section id="pack" className="scroll-mt-20 border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 py-20 sm:px-8 sm:py-28">
            <div className="grid gap-8 lg:grid-cols-[1fr_0.8fr] lg:items-end">
              <div>
                <p className="label">The baseline pack</p>
                <h2 className="display display-lg mt-5 max-w-[16ch] text-ink">
                  Four questions. One file. <span className="mark">No invented answers.</span>
                </h2>
              </div>
              <p className="lede lg:pb-2">
                A baseline is not a map. It is the file that lets someone else check your work —
                and see plainly where it stops.
              </p>
            </div>

            <div className="mt-14 grid gap-x-12 gap-y-0 border-t-2 border-line-2 sm:grid-cols-2">
              {PACK_QUESTIONS.map((item) => (
                <article key={item.n} className="grid grid-cols-[3rem_1fr] gap-5 border-b border-rule py-8">
                  <span className="fig pt-1 text-[0.8rem] text-signal">{item.n}</span>
                  <div>
                    <h3 className="serif text-[1.75rem] leading-none tracking-[-0.015em] text-ink">{item.title}</h3>
                    <p className="mt-3 max-w-[44ch] text-[0.9375rem] leading-relaxed text-ink-2">{item.body}</p>
                  </div>
                </article>
              ))}
            </div>

            <div className="mt-10 flex flex-wrap items-center gap-3">
              <Link href="/app" className="btn btn-primary h-11 px-5 text-sm font-semibold">
                Read your boundary
                <ArrowUpRight className="h-4 w-4" />
              </Link>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[0.6875rem] uppercase tracking-[0.09em] text-ink-3">
                <span className="inline-flex items-center gap-1.5"><Check className="h-3.5 w-3.5 text-signal" />PDF dossier</span>
                <span className="inline-flex items-center gap-1.5"><Check className="h-3.5 w-3.5 text-signal" />CSV + JSON</span>
                <span className="inline-flex items-center gap-1.5"><Check className="h-3.5 w-3.5 text-signal" />Evidence manifest</span>
                <span className="inline-flex items-center gap-1.5"><Check className="h-3.5 w-3.5 text-signal" />Reviewer link</span>
              </div>
            </div>
          </div>
        </section>

        {/* ------------------------------------------------------- field data */}
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto grid max-w-[1360px] gap-12 px-5 py-20 sm:px-8 sm:py-28 lg:grid-cols-[0.9fr_1.1fr] lg:items-center lg:gap-20">
            <div className="min-w-0">
              <p className="label">Field data, not a side table</p>
              <h2 className="display display-lg mt-5 text-ink">
                The observation and the baseline live in <span className="mark">one record.</span>
              </h2>
              <p className="lede mt-6">
                Upload a CSV or GeoJSON, or connect ArcGIS, Kobo/ODK and EarthRanger. Every point is
                enriched with elevation, land cover, NDVI and rainfall — and flagged when it does not fit.
              </p>
              <ul className="mt-7 space-y-2.5 text-[0.875rem] text-ink-2">
                {[
                  'CSV · GeoJSON · Kobo · Survey123 · ODK',
                  'ArcGIS Feature Service · EarthRanger',
                  'Point-level enrichment, flags and GeoJSON/CSV export',
                ].map((line) => (
                  <li key={line} className="flex items-start gap-2.5">
                    <Check className="mt-0.5 h-4 w-4 shrink-0 text-signal" />
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="min-w-0 rounded-2xl border border-rule bg-void p-4 shadow-[0_30px_60px_-50px_rgba(26,33,29,0.5)] sm:p-5">
              <div className="flex items-center justify-between border-b border-rule pb-3">
                <p className="label">Ground observations · enriched</p>
                <span className="fig text-[0.625rem] text-ink-3">3 of 124 rows</span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full min-w-[560px] border-collapse text-left">
                  <thead>
                    <tr className="font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">
                      <th className="py-2 pr-4 font-medium">Obs</th>
                      <th className="py-2 pr-4 font-medium">Elevation</th>
                      <th className="py-2 pr-4 font-medium">Land cover</th>
                      <th className="py-2 pr-4 font-medium">NDVI</th>
                      <th className="py-2 pr-4 font-medium">Rain</th>
                      <th className="py-2 font-medium">Flag</th>
                    </tr>
                  </thead>
                  <tbody className="fig text-[0.75rem] text-ink-2">
                    <tr className="border-t border-rule/70">
                      <td className="py-2.5 pr-4 text-ink">obs_014</td>
                      <td className="py-2.5 pr-4">1,482 m</td>
                      <td className="py-2.5 pr-4">Rangeland</td>
                      <td className="py-2.5 pr-4">0.34</td>
                      <td className="py-2.5 pr-4">52 mm</td>
                      <td className="py-2.5 text-ink-3">ok</td>
                    </tr>
                    <tr className="border-t border-rule/70">
                      <td className="py-2.5 pr-4 text-ink">obs_015</td>
                      <td className="py-2.5 pr-4">1,530 m</td>
                      <td className="py-2.5 pr-4">Trees</td>
                      <td className="py-2.5 pr-4">0.51</td>
                      <td className="py-2.5 pr-4">52 mm</td>
                      <td className="py-2.5 text-caution">differs from AOI</td>
                    </tr>
                    <tr className="border-t border-rule/70">
                      <td className="py-2.5 pr-4 text-ink">obs_018</td>
                      <td className="py-2.5 pr-4">1,455 m</td>
                      <td className="py-2.5 pr-4">Rangeland</td>
                      <td className="py-2.5 pr-4">0.29</td>
                      <td className="py-2.5 pr-4">52 mm</td>
                      <td className="py-2.5 text-caution">below envelope</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p className="mt-3 border-t border-rule pt-3 text-[0.75rem] leading-relaxed text-ink-3">
                The same record exports as CSV or GeoJSON and travels with the pack. A reviewer can see
                what the satellite says and what the field says — without reconciling two files.
              </p>
            </div>
          </div>
        </section>

        {/* ------------------------------------------------ next problem / room */}
        <section id="room" className="band-moss scroll-mt-20">
          <div className="mx-auto max-w-[1360px] px-5 py-20 sm:px-8 sm:py-28">
            <div className="grid gap-10 lg:grid-cols-[1fr_0.9fr] lg:items-end">
              <div>
                <p className="label">The problem after the baseline</p>
                <h2 className="display display-lg mt-5 max-w-[15ch] text-[#F4F0E6]">
                  Acceptance is not the finish line. It is the first <span className="mark">follow-up.</span>
                </h2>
              </div>
              <p className="lede lg:pb-2">
                Once a reviewer accepts the baseline, the questions start: Which assumption? Which
                version? What about the next period? Can your field team confirm? A static PDF cannot
                answer any of them.
              </p>
            </div>

            <div className="mt-14 grid gap-px overflow-hidden rounded-2xl border border-[#3C6650] bg-[#3C6650] md:grid-cols-3">
              {TRAITS.map((trait) => (
                <div key={trait.title} className="bg-[#173B26] px-6 py-7">
                  <p className="label">{trait.title}</p>
                  <p className="mt-4 text-[0.9375rem] leading-relaxed text-[#D5E0D8]">{trait.body}</p>
                </div>
              ))}
            </div>

            <div className="mt-12 flex flex-col items-start justify-between gap-6 border-t border-[#3C6650] pt-8 sm:flex-row sm:items-end">
              <p className="serif max-w-[24ch] text-[2rem] leading-[1.05] tracking-[-0.02em] text-[#F4F0E6] sm:text-[2.5rem]">
                What your reviewer will ask <span className="mark">next.</span>
              </p>
              <div className="flex flex-wrap gap-3">
                <Link href="/workspace" className="btn btn-paper h-11 px-5 text-sm font-semibold">
                  Open the Evidence Room
                  <ArrowUpRight className="h-4 w-4" />
                </Link>
                <Link href="/pitch" className="btn btn-paper-ghost h-11 px-5 text-sm font-semibold">
                  Pitch it without us
                </Link>
              </div>
            </div>
          </div>
        </section>

        {/* ------------------------------------------------------------- who */}
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 py-20 sm:px-8 sm:py-28">
            <div className="grid gap-8 lg:grid-cols-[0.9fr_1.1fr] lg:items-end">
              <div>
                <p className="label">Who it is for</p>
                <h2 className="display display-lg mt-5 max-w-[12ch] text-ink">
                  Built for the week <span className="mark">before the meeting.</span>
                </h2>
              </div>
              <p className="lede lg:pb-2">
                A baseline matters most when a decision depends on it. If there is no deadline, wait.
                If there is, start with the boundary.
              </p>
            </div>

            <div className="mt-14 grid gap-10 border-t-2 border-line-2 md:grid-cols-3">
              {AUDIENCES.map((audience) => (
                <article key={audience.title} className="pt-6">
                  <h3 className="serif text-[1.9rem] leading-none tracking-[-0.015em] text-ink">{audience.title}</h3>
                  <p className="label mt-4 normal-case tracking-[0.06em]">{audience.trigger}</p>
                  <p className="mt-4 text-[0.9375rem] leading-relaxed text-ink-2">{audience.body}</p>
                </article>
              ))}
            </div>

            <div className="mt-12 flex flex-wrap gap-2">
              {['Capital raise', 'Loan or credit', 'Verification or issuance', 'Disclosure', 'Due diligence', 'Re-baselining'].map((trigger) => (
                <span key={trigger} className="rounded-full border border-rule bg-surface px-3.5 py-1.5 font-mono text-[0.6875rem] uppercase tracking-[0.08em] text-ink-2">
                  {trigger}
                </span>
              ))}
            </div>
          </div>
        </section>

        {/* -------------------------------------------------------- what it is not */}
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto grid max-w-[1360px] gap-12 px-5 py-20 sm:px-8 sm:py-24 lg:grid-cols-[0.95fr_1.05fr] lg:gap-20">
            <div>
              <p className="label">What it is not</p>
              <h2 className="display display-lg mt-5 max-w-[11ch] text-ink">
                It shows what it <span className="mark">cannot prove.</span>
              </h2>
              <p className="lede mt-6">
                We would rather tell you where the evidence stops than let a reviewer find it first.
              </p>
            </div>
            <div className="lg:pt-7">
              <ul className="space-y-0 border-t-2 border-line-2">
                {[
                  'Not a certification, a compliance verdict or legal advice.',
                  'Not a replacement for field verification, a VVB or your consultant.',
                  'Not a black-box confidence score. Every limitation has a source and a reason.',
                  'Not a claim of independence we do not have.',
                ].map((line, index) => (
                  <li key={line} className="grid grid-cols-[2.5rem_1fr] gap-4 border-b border-rule py-5">
                    <span className="fig text-[0.75rem] text-signal">{String(index + 1).padStart(2, '0')}</span>
                    <span className="text-[1rem] leading-relaxed text-ink-2">{line}</span>
                  </li>
                ))}
              </ul>
              <p className="mt-6 text-[0.875rem] leading-relaxed text-ink-2">
                This is not a weakness in the pack. It is why the pack can be trusted.{' '}
                <Link href="/pitch" className="link">Read the full argument</Link>.
              </p>
              <div className="mt-5 rounded-2xl border border-rule bg-void px-5 py-4">
                <p className="label">What it does not measure</p>
                <p className="mt-2 text-[0.875rem] leading-relaxed text-ink-2">
                  Soil carbon, species richness or biodiversity value, additionality or counterfactual,
                  legal title and certification. It is the source-traced baseline and change layer
                  those assessments and your field teams can stand on — and the pack says where it stops.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* --------------------------------------------------------- sample trio */}
        <SampleTrioSection />

        <section className="border-b border-rule bg-void" aria-labelledby="library-home-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-20 sm:px-8 sm:py-24">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <p className="label text-signal">Free library · no email gate</p>
                <h2 id="library-home-heading" className="display display-md mt-3 max-w-[16ch] text-ink">
                  Learn the reviewer&apos;s problem <span className="mark">first.</span>
                </h2>
              </div>
              <Link href="/library" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">
                All guides <ArrowUpRight className="h-4 w-4" />
              </Link>
            </div>
            <div className="mt-9 grid gap-4 md:grid-cols-2 xl:grid-cols-4">
              {GUIDES.slice(0, 4).map((guide) => (
                <Link key={guide.slug} href={`/library/${guide.slug}`} className="rounded-2xl border border-rule bg-surface p-5 transition hover:border-line-2">
                  <p className="label text-ink-3">{guide.category}</p>
                  <p className="serif mt-2 text-[1.45rem] leading-tight text-ink">{guide.title}</p>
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

        {/* ----------------------------------------------------------- offer + guide */}
        <section className="border-b border-rule">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-20 sm:px-8 sm:py-24 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
            <div>
              <p className="label">The offer</p>
              <h2 className="display display-md mt-4 max-w-[13ch] text-ink">
                The pack is the first question. <span className="mark">The room is the next one.</span>
              </h2>
              <div className="mt-7 rounded-2xl border border-rule bg-surface p-6">
                <div className="flex flex-wrap items-baseline justify-between gap-3">
                  <div>
                    <p className="label">Baseline Pack</p>
                    <p className="serif mt-2 text-[2.2rem] leading-none text-ink">$2,500 <span className="font-sans text-sm text-ink-3">/ site</span></p>
                  </div>
                  <span className="font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">One-time · paid pilot</span>
                </div>
                <p className="mt-4 text-[0.875rem] leading-relaxed text-ink-2">
                  One boundary, one window, all five sources, field-data enrichment, PDF/JSON/CSV/manifest,
                  reviewer link and one revision round. No subscription required.
                </p>
                <div className="mt-6 flex flex-wrap items-center gap-3 border-t border-rule pt-4">
                  <Link href="/pricing" className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
                    See pricing
                    <ArrowUpRight className="h-4 w-4" />
                  </Link>
                  <span className="text-[0.8125rem] text-ink-3">Evidence Room from $500 / month · portfolio terms for 10+ sites</span>
                </div>
              </div>
            </div>
            <LeadMagnetCard source="home_hero" />
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-8 sm:px-8">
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
