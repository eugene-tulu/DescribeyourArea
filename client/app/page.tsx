import Link from 'next/link';
import LeadMagnetCard from '@/components/LeadMagnetCard';

const buyers = [
  {
    title: 'Conservation developers',
    copy: 'Test whether a landscape is worth pursuing before you spend the capital and months a full feasibility study demands.',
  },
  {
    title: 'Nature-finance platforms',
    copy: 'Give every project in your portfolio the same baseline, evidence pack and API contract.',
  },
  {
    title: 'MRV and EIA teams',
    copy: 'Start with a consistent desk-study baseline for screening, scoping and investor diligence.',
  },
];

const pack = [
  ['Land-cover baseline', 'Current classes, historical change, transition matrix and a change map.'],
  ['Terrain context', 'Elevation, slope and low-lying areas for the site and its analysis buffer.'],
  ['Climate seasonality', 'Monthly rainfall against the 1991–2020 normal and wet/dry-season context.'],
  ['Vegetation condition', 'NDVI series, anomalies and a comparison with the area’s own history.'],
  ['Evidence trail', 'Source, resolution, window, confidence, caveats, version and manifest.'],
];

const steps = [
  ['01', 'Define the site', 'Draw, search or upload a boundary. Add a portfolio of sites if you need one.'],
  ['02', 'Generate the baseline', 'Get a review-ready evidence pack: condition, change, climate, terrain and confidence.'],
  ['03', 'Use it', 'Share a controlled link, download the PDF, inspect the manifest or pull the evidence through the API.'],
];

export default function HomePage() {
  return (
    <div className="min-h-screen bg-void text-ink">
      <header className="sticky top-0 z-50 border-b border-rule/60 bg-void/90 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1280px] items-center gap-4 px-5 py-3.5 sm:px-8">
          <Link href="/" className="text-sm font-semibold tracking-tight">GeoContextualize</Link>
          <nav className="ml-auto hidden items-center gap-1 md:flex">
            <Link href="/app" className="btn btn-ghost h-8 px-3 text-[0.8125rem]">Product</Link>
            <Link href="/d/90cc189147f16d63" className="btn btn-ghost h-8 px-3 text-[0.8125rem]">Sample</Link>
            <Link href="/pricing" className="btn btn-ghost h-8 px-3 text-[0.8125rem]">Pricing</Link>
            <Link href="/workspace" className="btn btn-ghost h-8 px-3 text-[0.8125rem]">Sign in</Link>
          </nav>
          <Link href="/app" className="btn btn-primary ml-auto h-8 px-3 text-[0.8125rem] md:ml-0">
            Generate a baseline
          </Link>
        </div>
      </header>

      <main>
        <section className="mx-auto grid max-w-[1280px] gap-12 px-5 pb-16 pt-16 sm:px-8 sm:pt-24 lg:grid-cols-[1.1fr_0.9fr] lg:items-center lg:gap-16">
          <div>
            <p className="label text-signal">Environmental evidence for capital</p>
            <h1 className="display display-xl mt-5 max-w-[14ch]">
              Know the ground before you raise capital.
            </h1>
            <p className="mt-6 max-w-[54ch] text-[1.0625rem] leading-relaxed text-ink-2">
              Turn a conservation site into a defensible environmental baseline:
              land-cover change, rainfall seasonality, terrain context, confidence
              and provenance. Built for project developers and nature-finance teams.
            </p>
            <div className="mt-8 flex flex-wrap items-center gap-3">
              <Link href="/app" className="btn btn-primary h-10 px-5 text-sm font-semibold">
                Generate a baseline
              </Link>
              <Link href="/d/90cc189147f16d63" className="btn btn-ghost h-10 px-4 text-sm">
                See the Mara sample
              </Link>
            </div>
            <p className="mt-4 text-[0.75rem] text-ink-3">
              No account needed for one area. Workspace and API for portfolios.
            </p>
          </div>

          <div className="rounded-2xl border border-rule bg-surface p-4 shadow-2xl shadow-black/20">
            <div className="flex items-center justify-between border-b border-rule px-1 pb-3">
              <div>
                <p className="label text-signal">Sample baseline</p>
                <p className="mt-1 text-sm font-semibold">Greater Mara · 16,706 km²</p>
              </div>
              <span className="rounded-full border border-signal/40 bg-signal/10 px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] text-signal">
                Defensible with caveats
              </span>
            </div>
            <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-rule bg-rule mt-4">
              {[
                ['Land cover', 'Rangeland', '80.3% of area'],
                ['Vegetation', '0.37', 'mean NDVI'],
                ['Rainfall', '691 mm', '−1.7% vs normal'],
                ['Evidence', '5 sources', 'method + manifest'],
              ].map(([label, value, caption]) => (
                <div key={label} className="bg-void/60 p-3.5">
                  <p className="text-[0.625rem] uppercase tracking-[0.12em] text-ink-3">{label}</p>
                  <p className="mt-1 text-lg font-medium text-ink">{value}</p>
                  <p className="mt-0.5 text-[0.6875rem] text-ink-3">{caption}</p>
                </div>
              ))}
            </div>
            <div className="mt-4 rounded-xl border border-rule bg-raised/40 p-3.5">
              <div className="flex items-center justify-between">
                <p className="text-[0.75rem] font-medium text-ink-2">Land-cover change · 2017–2023</p>
                <span className="text-[0.6875rem] text-ink-3">cell-by-cell</span>
              </div>
              <div className="mt-3 flex h-2 gap-1">
                <span className="h-2 flex-1 rounded-full bg-[#b4dc78]" />
                <span className="h-2 w-16 rounded-full bg-[#005000]" />
                <span className="h-2 w-8 rounded-full bg-[#966400]" />
                <span className="h-2 w-4 rounded-full bg-[#c80032]" />
              </div>
              <p className="mt-2 text-[0.6875rem] leading-relaxed text-ink-3">
                Every class, transition and caveat stays traceable to its source and version.
              </p>
            </div>
            <Link href="/d/90cc189147f16d63" className="mt-4 inline-flex text-[0.75rem] text-ink-3 underline">
              Open the full sample →
            </Link>
          </div>
        </section>

        <section className="border-y border-rule bg-surface/30">
          <div className="mx-auto max-w-[1280px] px-5 py-16 sm:px-8">
            <p className="label text-ink-3">Built for</p>
            <div className="mt-5 grid gap-4 md:grid-cols-3">
              {buyers.map((buyer) => (
                <article key={buyer.title} className="rounded-xl border border-rule bg-void/50 p-5">
                  <h2 className="text-lg font-semibold tracking-tight">{buyer.title}</h2>
                  <p className="mt-2 text-sm leading-relaxed text-ink-2">{buyer.copy}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section className="mx-auto max-w-[1280px] px-5 py-16 sm:px-8">
          <div className="grid gap-10 lg:grid-cols-[0.8fr_1.2fr]">
            <div>
              <p className="label text-signal">The deliverable</p>
              <h2 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">
                Not another map. A baseline pack.
              </h2>
              <p className="mt-4 max-w-[48ch] text-sm leading-relaxed text-ink-2">
                One review-ready pack for a site or a portfolio, with the findings,
                the numbers, the evidence and the method in one place.
              </p>
              <Link href="/app" className="btn btn-ghost mt-6 h-9 px-4 text-[0.8125rem]">
                See it on your own area
              </Link>
            </div>
            <div className="divide-y divide-rule rounded-xl border border-rule bg-surface">
              {pack.map(([title, copy]) => (
                <div key={title} className="grid gap-1 px-5 py-4 sm:grid-cols-[180px_1fr] sm:gap-4">
                  <h3 className="text-sm font-semibold text-ink">{title}</h3>
                  <p className="text-sm leading-relaxed text-ink-2">{copy}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <section className="border-y border-rule bg-surface/30">
          <div className="mx-auto max-w-[1280px] px-5 py-16 sm:px-8">
            <p className="label text-ink-3">How it works</p>
            <div className="mt-5 grid gap-4 md:grid-cols-3">
              {steps.map(([number, title, copy]) => (
                <article key={number} className="border-l border-signal/70 pl-4">
                  <p className="fig text-[0.75rem] text-signal">{number}</p>
                  <h2 className="mt-2 text-lg font-semibold">{title}</h2>
                  <p className="mt-2 text-sm leading-relaxed text-ink-2">{copy}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section className="mx-auto grid max-w-[1280px] gap-8 px-5 py-16 sm:px-8 lg:grid-cols-[1fr_0.9fr] lg:items-start">
          <div>
            <p className="label text-signal">For platforms</p>
            <h2 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">
              Embed the evidence layer.
            </h2>
            <p className="mt-4 max-w-[54ch] text-sm leading-relaxed text-ink-2">
              Nature-finance platforms can request a baseline, poll for the result
              and pull the summary, manifest and report through an API. Your
              platform owns the relationship; the evidence layer stays standardised
              and traceable.
            </p>
            <div className="mt-6 flex flex-wrap gap-3">
              <Link href="/api/docs" className="btn btn-ghost h-9 px-4 text-[0.8125rem]">API documentation</Link>
              <Link href="/workspace" className="btn btn-ghost h-9 px-4 text-[0.8125rem]">Create API key</Link>
            </div>
          </div>
          <div className="rounded-xl border border-rule bg-void/60 p-4">
            <p className="label text-ink-3">Example request</p>
            <pre className="mt-3 overflow-x-auto text-[0.75rem] leading-relaxed text-ink-2">
{`POST /v1/partner/evidence
Authorization: Bearer geocon_...

{
  "geojson": { "type": "Polygon", ... },
  "window_start": "2025-01-01",
  "window_end": "2026-01-01"
}

→ 202 { "id": "ev_...", "state": "queued" }`}
            </pre>
          </div>
        </section>

        <section className="border-y border-rule bg-surface/30">
          <div className="mx-auto max-w-[900px] px-5 py-16 sm:px-8">
            <LeadMagnetCard />
          </div>
        </section>

        <section className="mx-auto flex max-w-[1280px] flex-wrap items-center justify-between gap-4 px-5 py-12 sm:px-8">
          <div>
            <p className="label text-ink-3">Pricing</p>
            <h2 className="mt-1 text-xl font-semibold">Start with a paid pilot.</h2>
            <p className="mt-1 text-sm text-ink-2">A baseline pack, a portfolio, or an API integration.</p>
          </div>
          <Link href="/pricing" className="btn btn-primary h-9 px-4 text-[0.8125rem]">See pricing</Link>
        </section>
      </main>

      <footer className="border-t border-rule px-5 py-8 sm:px-8">
        <div className="mx-auto flex max-w-[1280px] flex-wrap items-center gap-4 text-[0.75rem] text-ink-3">
          <span className="font-medium text-ink-2">GeoContextualize</span>
          <Link href="/app" className="hover:text-ink-2">Product</Link>
          <Link href="/pricing" className="hover:text-ink-2">Pricing</Link>
          <Link href="/workspace" className="hover:text-ink-2">Workspace</Link>
          <Link href="/api/docs" className="hover:text-ink-2">API</Link>
          <span className="ml-auto">Evidence, not a compliance verdict.</span>
        </div>
      </footer>
    </div>
  );
}
