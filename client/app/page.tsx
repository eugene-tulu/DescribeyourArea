import Link from 'next/link';
import { ArrowUpRight, Check } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import LeadMagnetCard from '@/components/LeadMagnetCard';

const SOURCES = ['Copernicus DEM', 'Esri 10 m Land Cover', 'MODIS / Landsat / Sentinel-2', 'CHIRPS / ERA5'];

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

function SampleDossierPreview() {
  return (
    <div className="relative">
      <div aria-hidden className="absolute -left-4 -top-4 hidden h-full w-full rounded-[22px] border border-rule bg-surface/60 sm:block" />
      <article className="relative rounded-[22px] border border-rule bg-surface p-6 shadow-[0_40px_80px_-60px_rgba(26,33,29,0.55)] sm:p-7">
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="label text-signal">Evidence pack · Preview</p>
            <h3 className="serif mt-3 text-[2rem] leading-[1.05] tracking-[-0.02em] text-ink">
              Greater Mara, Kenya
            </h3>
            <p className="fig mt-2 text-[0.75rem] text-ink-3">
              2024-01-01 → 2024-12-31 · 16,700 km²
            </p>
          </div>
          <span className="shrink-0 border border-line-2 px-2 py-1 font-mono text-[0.5625rem] uppercase tracking-[0.14em] text-ink-3">
            Representative
          </span>
        </div>

        <dl className="mt-6 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-rule bg-rule sm:grid-cols-4">
          <div className="bg-surface px-3 py-3">
            <dt className="label">Rangeland</dt>
            <dd className="fig mt-1 text-lg text-ink">80.3%</dd>
          </div>
          <div className="bg-surface px-3 py-3">
            <dt className="label">Class changed</dt>
            <dd className="fig mt-1 text-lg text-ink">6.1%</dd>
          </div>
          <div className="bg-surface px-3 py-3">
            <dt className="label">Mean NDVI</dt>
            <dd className="fig mt-1 text-lg text-ink">0.37</dd>
          </div>
          <div className="bg-surface px-3 py-3">
            <dt className="label">Rainfall</dt>
            <dd className="fig mt-1 text-lg text-ink">691 mm</dd>
          </div>
        </dl>

        <div className="mt-5 space-y-3">
          {[
            ['What is here', 'Mostly rangeland. Tree cover follows the riverine margins.'],
            ['What changed', '6.1% of cells changed class, 2017–2023. The largest transition is rangeland to trees.'],
            ['How confident', 'High for elevation; medium for land cover and rainfall. The limits are stated.'],
            ['What is missing', 'No field observations attached in this sample; the rainfall grid is coarser than the boundary.'],
          ].map(([term, line]) => (
            <div key={term} className="grid gap-1 border-t border-rule pt-3 sm:grid-cols-[7.5rem_1fr] sm:gap-4">
              <dt className="label pt-[3px]">{term}</dt>
              <dd className="text-[0.8125rem] leading-relaxed text-ink-2">{line}</dd>
            </div>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-rule pt-4 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">
          <span>PDF · JSON · CSV · Manifest</span>
          <span className="text-signal">Reviewer link included</span>
        </div>
      </article>
    </div>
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
              <h1 className="display display-xl mt-7 max-w-[11ch] text-ink">
                The baseline pack your reviewer can <span className="mark">follow.</span>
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
            <SampleDossierPreview />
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
                    <p className="fig text-3xl tracking-[-0.04em] text-ink">up to 60%</p>
                    <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                      of a project developer&apos;s time goes to managing duplicative data requests.
                    </p>
                  </div>
                  <div className="bg-void px-5 py-5">
                    <p className="fig text-3xl tracking-[-0.04em] text-ink">18 months</p>
                    <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                      a buyer can spend on due diligence for just one project.
                    </p>
                  </div>
                  <div className="bg-void px-5 py-5">
                    <p className="fig text-3xl tracking-[-0.04em] text-ink">$100k+</p>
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
                The pack is the promise. The room is the <span className="mark">proof.</span>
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

        {/* ----------------------------------------------------------- offer + guide */}
        <section className="border-b border-rule">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-20 sm:px-8 sm:py-24 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
            <div>
              <p className="label">The offer</p>
              <h2 className="display display-md mt-4 max-w-[13ch] text-ink">
                Start with one pack. <span className="mark">Keep the room.</span>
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
      </main>

      <SiteFooter />
    </div>
  );
}
