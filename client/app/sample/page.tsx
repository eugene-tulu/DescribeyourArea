import Link from 'next/link';
import { ArrowUpRight, Check, FileJson, FileSpreadsheet, FileText, Link2 } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';

const FIGURES = [
  {
    label: 'Area',
    value: '16,700 km²',
    note: 'Boundary · equal-area calculation',
  },
  {
    label: 'Elevation',
    value: '1,495 m',
    note: 'Mean · range 1,210–1,980 m · Copernicus DEM GLO-30',
  },
  {
    label: 'Land cover',
    value: '80.3% rangeland',
    note: '12.1% trees · 7.6% other · Esri 10 m, 2023',
  },
  {
    label: 'Land-cover change',
    value: '6.1%',
    note: 'Cells that changed class, 2017–2023 · ≈1,020 km²',
  },
  {
    label: 'Vegetation',
    value: 'NDVI 0.37',
    note: '2024 mean · −3.2% vs 2015–2024 normal · MODIS 250 m',
  },
  {
    label: 'Rainfall',
    value: '691 mm',
    note: '2024 total · −14.6% vs 1991–2020 normal · CHIRPS 5.6 km',
  },
];

const FINDINGS = [
  {
    n: '01',
    title: 'What is here',
    body:
      'A rangeland landscape with tree cover concentrated along riverine margins. Mean elevation is 1,495 m over gently undulating terrain (mean slope 3.1°). Rainfall in the window was 691 mm, about 14.6% below the 1991–2020 normal.',
  },
  {
    n: '02',
    title: 'What changed',
    body:
      '6.1% of analysis cells changed land-cover class between 2017 and 2023 — roughly 1,020 km². The largest transition is rangeland to trees (48% of changed cells); the second is rangeland to built or bare ground (19%). Change is not uniform across the boundary.',
  },
  {
    n: '03',
    title: 'How confident we are',
    body:
      'High for elevation and boundary area. Medium for land cover and land-cover history: the product is a 10 m annual classification, not a field survey. Medium for rainfall: the 5.6 km grid is coarser than the boundary. Vegetation is medium-high; three months in 2024 are flagged for cloud or composite gaps.',
  },
  {
    n: '04',
    title: 'What is missing',
    body:
      'No field observations are attached in this sample, so land-cover agreement with the ground is untested. The boundary includes land outside the project’s management area. Soil, species and carbon-stock measurements are not in this pack — and the pack does not pretend they are.',
  },
];

const EVIDENCE = [
  {
    dataset: 'Boundary',
    answers: 'What area is being judged?',
    source: 'Customer outline',
    when: 'Pinned at generation',
    confidence: 'High',
    limit: 'Depends on the outline supplied. No cadastral or legal verification.',
  },
  {
    dataset: 'Elevation & terrain',
    answers: 'What is the physical setting?',
    source: 'Copernicus DEM GLO-30 · 30 m',
    when: '2021 release',
    confidence: 'High',
    limit: '30 m terrain smoothing; no ground survey.',
  },
  {
    dataset: 'Land cover',
    answers: 'What is here now?',
    source: 'Esri 10 m Land Cover · 10 m',
    when: '2023',
    confidence: 'Medium',
    limit: 'Annual classification; rangeland and shrub can be confused in dry seasons.',
  },
  {
    dataset: 'Land-cover history',
    answers: 'What changed?',
    source: 'Esri 10 m annual series · 10 m',
    when: '2017–2023',
    confidence: 'Medium',
    limit: 'Class changes can reflect classifier drift; inspect the transition table.',
  },
  {
    dataset: 'Vegetation',
    answers: 'How is the cover performing?',
    source: 'MODIS/Terra MOD13Q1 · 250 m, 16-day',
    when: '2024 window',
    confidence: 'Medium-high',
    limit: '3 months flagged for cloud/composite gaps; coarse for small parcels.',
  },
  {
    dataset: 'Rainfall',
    answers: 'Was the window normal?',
    source: 'CHIRPS v2.0 · 5.6 km',
    when: '2024 window',
    confidence: 'Medium',
    limit: 'Grid is coarser than the boundary; anomaly is a landscape signal, not a site measurement.',
  },
  {
    dataset: 'Field observations',
    answers: 'Does the ground agree?',
    source: 'None attached in this sample',
    when: '—',
    confidence: 'Unconfirmed',
    limit: 'Upload CSV/GeoJSON/Kobo/ODK or connect ArcGIS/EarthRanger to close this gap.',
  },
];

const MANIFEST = `{
  "schema": "geocontext.evidence-manifest.v1",
  "application_version": "2.4.0",
  "window": { "start": "2024-01-01", "end": "2024-12-31" },
  "datasets": ["dem", "landcover", "landcover_history", "ndvi", "rainfall"],
  "area": { "label": "Kenya · Narok · Greater Mara", "bbox_area_km2": 16700 },
  "sources": { "dem": { "status": "ok" }, "landcover": { "status": "ok" } },
  "boundary_sha256": "9f2a7c1e…",
  "summary_sha256": "4b8d0e6a…",
  "confidence": { "verdict": "defensible_with_caveats" },
  "generated_at": "2026-12-19T09:10:00Z"
}`;

export default function SamplePage() {
  return (
    <div className="min-h-screen bg-void text-ink">
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 pb-14 pt-12 sm:px-8 sm:pb-20 sm:pt-16">
            <div className="flex flex-wrap items-center gap-3">
              <p className="label text-signal">Sample pack</p>
              <span className="h-px w-6 bg-line-2" aria-hidden />
              <p className="label">Representative sample · Greater Mara, Kenya</p>
            </div>
            <div className="mt-6 grid gap-8 lg:grid-cols-[1fr_0.8fr] lg:items-end">
              <div>
                <h1 className="display display-lg max-w-[13ch] text-ink">
                  Greater Mara <span className="mark">baseline pack.</span>
                </h1>
                <p className="lede mt-6">
                  What is here, what changed, how confident we are and what is missing — in one
                  source-traced file. These numbers illustrate the deliverable; they are not a live
                  reading of a client site.
                </p>
              </div>
              <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-rule bg-rule sm:grid-cols-3 lg:mb-2">
                {[
                  ['Window', '2024 · full year'],
                  ['Area', '16,700 km²'],
                  ['Prepared', '2026-12-19'],
                ].map(([label, value]) => (
                  <div key={label} className="bg-surface px-4 py-3">
                    <dt className="label">{label}</dt>
                    <dd className="fig mt-1 text-[0.75rem] text-ink">{value}</dd>
                  </div>
                ))}
              </dl>
            </div>
            <div className="mt-8 flex flex-wrap items-center gap-3">
              <Link href="/app" className="btn btn-primary h-11 px-5 text-sm font-semibold">
                Read your own boundary
                <ArrowUpRight className="h-4 w-4" />
              </Link>
              <Link href="/pitch" className="btn btn-ghost h-11 px-5 text-sm font-semibold">
                Pitch this pack
              </Link>
              <Link href="/pricing" className="px-2 py-2 text-sm text-ink-2 underline decoration-line-2 underline-offset-4 hover:text-ink">
                What it costs
              </Link>
            </div>
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <p className="label">The 60-second read</p>
                <h2 className="display display-md mt-3 text-ink">The finding first. The evidence follows.</h2>
              </div>
              <span className="rounded-full border border-caution/40 bg-[var(--stressed-wash)] px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-caution">
                Representative sample
              </span>
            </div>

            <dl className="mt-10 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-rule bg-rule md:grid-cols-3 xl:grid-cols-6">
              {FIGURES.map((figure) => (
                <div key={figure.label} className="bg-surface px-4 py-5">
                  <dt className="label">{figure.label}</dt>
                  <dd className="fig mt-2 text-[1.2rem] leading-tight text-ink">{figure.value}</dd>
                  <dd className="mt-2 text-[0.6875rem] leading-relaxed text-ink-3">{figure.note}</dd>
                </div>
              ))}
            </dl>

            <div className="mt-12 grid gap-x-12 border-t-2 border-line-2 md:grid-cols-2">
              {FINDINGS.map((finding) => (
                <article key={finding.n} className="grid grid-cols-[2.5rem_1fr] gap-4 border-b border-rule py-7">
                  <span className="fig pt-0.5 text-[0.8rem] text-signal">{finding.n}</span>
                  <div>
                    <h3 className="serif text-[1.75rem] leading-none tracking-[-0.015em] text-ink">{finding.title}</h3>
                    <p className="mt-3 text-[0.9375rem] leading-relaxed text-ink-2">{finding.body}</p>
                  </div>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="grid gap-6 lg:grid-cols-[1fr_0.8fr] lg:items-end">
              <div>
                <p className="label">Evidence register</p>
                <h2 className="display display-md mt-3 max-w-[15ch] text-ink">
                  Every figure carries its <span className="mark">limits.</span>
                </h2>
              </div>
              <p className="text-[0.9375rem] leading-relaxed text-ink-2 lg:pb-1">
                Source, date, resolution, confidence and the reason a reviewer should be careful. No
                score that cannot be traced back to a method.
              </p>
            </div>

            <div className="mt-10 overflow-x-auto rounded-2xl border border-rule">
              <table className="w-full min-w-[920px] border-collapse text-left">
                <thead className="bg-surface">
                  <tr>
                    {['Dataset', 'Answers', 'Source & resolution', 'Date', 'Confidence', 'Limit'].map((heading) => (
                      <th key={heading} scope="col" className="border-b border-rule px-4 py-3 label">{heading}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {EVIDENCE.map((row) => (
                    <tr key={row.dataset} className="border-b border-rule/70 last:border-b-0">
                      <th scope="row" className="px-4 py-4 text-left text-[0.8125rem] font-semibold text-ink">{row.dataset}</th>
                      <td className="px-4 py-4 text-[0.8125rem] text-ink-2">{row.answers}</td>
                      <td className="px-4 py-4 text-[0.8125rem] text-ink-2">{row.source}</td>
                      <td className="fig px-4 py-4 text-[0.75rem] text-ink-3">{row.when}</td>
                      <td className="px-4 py-4">
                        <span className={`status ${row.confidence === 'High' ? 'status-observed' : row.confidence === 'Unconfirmed' ? 'status-unconfirmed' : 'status-modelled'}`}>
                          {row.confidence}
                        </span>
                      </td>
                      <td className="px-4 py-4 text-[0.8125rem] leading-relaxed text-ink-2">{row.limit}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 text-[0.75rem] text-ink-3">
              Public data sources are cited inside the pack. The sample values are illustrative; the
              live product reads the actual datasets for your boundary and window.
            </p>
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
            <div>
              <p className="label">In the file</p>
              <h2 className="display display-md mt-3 max-w-[13ch] text-ink">
                Three exports. <span className="mark">One truth.</span>
              </h2>
              <p className="lede mt-5">
                A PDF for the room, CSV and JSON for the analyst, and a manifest that pins the reading
                so it can be checked later. A reviewer link opens the same evidence without a call.
              </p>
              <ul className="mt-7 space-y-3">
                {[
                  { icon: FileText, title: 'PDF dossier', body: 'Findings, figures, confidence, caveats and the evidence register — printable.' },
                  { icon: FileSpreadsheet, title: 'CSV', body: 'Monthly rainfall and vegetation series joined on month, with source and units on every row.' },
                  { icon: FileJson, title: 'JSON', body: 'The full structured summary for your analyst or downstream system.' },
                  { icon: Link2, title: 'Manifest + reviewer link', body: 'Boundary hash, summary hash, sources, app version and date. The room holds versions and notes.' },
                ].map((item) => (
                  <li key={item.title} className="flex items-start gap-3.5 border-t border-rule pt-3.5">
                    <item.icon className="mt-0.5 h-4 w-4 shrink-0 text-signal" aria-hidden />
                    <div>
                      <p className="text-[0.875rem] font-semibold text-ink">{item.title}</p>
                      <p className="mt-0.5 text-[0.8125rem] leading-relaxed text-ink-2">{item.body}</p>
                    </div>
                  </li>
                ))}
              </ul>
            </div>

            <div>
              <div className="rounded-2xl border border-rule bg-void p-5">
                <div className="flex items-center justify-between gap-3 border-b border-rule pb-3">
                  <p className="label">Evidence manifest · excerpt</p>
                  <span className="font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">JSON</span>
                </div>
                <pre className="mt-4 overflow-x-auto font-mono text-[0.75rem] leading-[1.7] text-ink-2">{MANIFEST}</pre>
              </div>

              <div className="mt-5 rounded-2xl border border-rule bg-void p-5">
                <p className="label">The question after the baseline</p>
                <h3 className="serif mt-2 text-[1.6rem] leading-[1.1] text-ink">
                  This pack lives in a room, not in an inbox.
                </h3>
                <p className="mt-2 text-[0.875rem] leading-relaxed text-ink-2">
                  A re-read makes version 2 with a what-changed digest. Reviewer notes, versions and
                  field observations sit beside the same baseline. Send one link.
                </p>
                <Link href="/workspace" className="btn btn-ghost mt-4 h-9 px-4 text-[0.8125rem] font-semibold">
                  Open the Evidence Room
                </Link>
              </div>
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
                This sample is not a certification, a compliance verdict, legal advice or a field
                verification. It is the source-traced baseline and change evidence a reviewer can
                follow — including where it stops.
              </p>
            </div>
            <ul className="space-y-0 border-t-2 border-line-2 lg:mt-7">
              {[
                'Not a certification or a substitute for a VVB.',
                'Not a replacement for field verification or local knowledge.',
                'Not legal, investment or compliance advice.',
                'No black-box score; limits are stated with the figures.',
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
