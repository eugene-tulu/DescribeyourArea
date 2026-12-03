import Link from 'next/link';
import { ArrowRight, Download, FileCheck2, Layers, MapPin, ShieldCheck } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { Button } from '@/components/ui/button';

const buyers = [
  {
    title: 'EIA practitioners',
    copy: 'Ground the assessment in sourced land-cover change, terrain and rainfall before the report is signed, and attach a manifest a regulator can follow back.',
  },
  {
    title: 'Nature-finance and diligence teams',
    copy: 'Give every project in a portfolio the same baseline, in the same units, with the confidence and caveats stated rather than implied.',
  },
  {
    title: 'Conservancy and project operators',
    copy: 'See what changed on the ground between site visits — and have the evidence ready before a funder or verifier asks.',
  },
];

const pack = [
  ['Land-cover baseline', 'Current classes, annual change and a transition matrix, at 10 m.'],
  ['Terrain context', 'Elevation, slope, aspect and ruggedness for the site and its buffer.'],
  ['Climate seasonality', 'Monthly rainfall against the 1991–2020 normal, with dry months named.'],
  ['Vegetation condition', 'NDVI series and anomalies against the area’s own history.'],
  ['Evidence trail', 'Source, resolution, window, method, confidence, caveats and version.'],
];

const answers = [
  'What is actually on the ground inside this boundary?',
  'How has land cover changed, and by how much?',
  'Was the season dry against its own normal?',
  'Is the vegetation signal real or an artefact of the window?',
  'Can a reviewer trace every number back to its source?',
];

const steps = [
  ['01', 'Define the site', 'Draw, search or upload a boundary. One area is free; a portfolio is a workspace.'],
  ['02', 'Read the sources', 'Land cover, terrain, rainfall and vegetation are read at their native resolution.'],
  ['03', 'Take it with you', 'Download the PDF, the JSON and the evidence manifest, or pull it through the API.'],
];

export default function HomePage() {
  return (
    <div className="min-h-screen bg-void text-ink">
      <SiteHeader />

      <main>
        <section className="mx-auto grid max-w-[1280px] gap-12 px-5 pb-16 pt-14 sm:px-8 sm:pt-20 lg:grid-cols-[1.05fr_0.95fr] lg:items-center lg:gap-16">
          <div>
            <p className="label text-signal">Environmental evidence for EIA and diligence</p>
            <h1 className="display display-xl mt-5 max-w-[16ch]">
              A defensible land baseline before the EIA is signed.
            </h1>
            <p className="mt-6 max-w-[54ch] text-[1.0625rem] leading-relaxed text-ink-2">
              Turn a boundary into a sourced, repeatable reading: land-cover change,
              rainfall seasonality, terrain context, vegetation condition, confidence
              and provenance. Printable, exportable, and traceable to the public
              datasets behind every figure.
            </p>
            <div className="mt-8 flex flex-wrap items-center gap-3">
              <Button asChild size="lg" className="font-semibold">
                <Link href="/app">
                  Read your area <ArrowRight className="h-4 w-4" />
                </Link>
              </Button>
              <Button asChild variant="outline" size="lg">
                <Link href="/sample">See the Mara sample</Link>
              </Button>
            </div>
            <p className="mt-4 text-[0.75rem] text-ink-3">
              No account needed for one area. Workspace, portfolio and API for recurring work.
            </p>
          </div>

          <div className="rounded-2xl border border-rule bg-surface p-4 shadow-2xl shadow-black/20">
            <div className="flex items-center justify-between border-b border-rule px-1 pb-3">
              <div>
                <p className="label text-signal">Sample baseline</p>
                <p className="mt-1 text-sm font-semibold">Greater Mara · 16,706 km²</p>
              </div>
              <span className="status status-modelled">Defensible with caveats</span>
            </div>
            <div className="mt-4 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-rule bg-rule">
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
                <span className="h-2 flex-1 rounded-full bg-[var(--vigour)]" />
                <span className="h-2 w-16 rounded-full bg-[var(--deep)]" />
                <span className="h-2 w-8 rounded-full bg-[var(--stressed)]" />
                <span className="h-2 w-4 rounded-full bg-[var(--bare)]" />
              </div>
              <p className="mt-2 text-[0.6875rem] leading-relaxed text-ink-3">
                Every class, transition and caveat stays traceable to its source and version.
              </p>
            </div>
            <Link href="/sample" className="mt-4 inline-flex items-center gap-1.5 text-[0.75rem] text-ink-3 underline">
              Open the full sample <ArrowRight className="h-3 w-3" />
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
              <ul className="mt-6 space-y-2 text-sm leading-relaxed text-ink-2">
                {answers.map((answer) => (
                  <li key={answer} className="flex gap-2.5">
                    <FileCheck2 aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-signal" />
                    {answer}
                  </li>
                ))}
              </ul>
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

        <section className="mx-auto max-w-[1280px] px-5 py-16 sm:px-8">
          <div className="grid gap-6 lg:grid-cols-3">
            <article className="rounded-xl border border-rule bg-surface p-5">
              <Layers aria-hidden className="h-5 w-5 text-signal" />
              <h2 className="mt-3 text-lg font-semibold">Free for one area</h2>
              <p className="mt-1.5 text-sm leading-relaxed text-ink-2">
                Draw a boundary and read it live. No account, no card, no sales call.
              </p>
              <Button asChild variant="outline" size="sm" className="mt-4">
                <Link href="/app">Open the map</Link>
              </Button>
            </article>
            <article className="rounded-xl border border-signal/40 bg-signal/[0.06] p-5">
              <ShieldCheck aria-hidden className="h-5 w-5 text-signal" />
              <h2 className="mt-3 text-lg font-semibold">Pilot, from $500 / month</h2>
              <p className="mt-1.5 text-sm leading-relaxed text-ink-2">
                A readable evidence pack for the site in front of you, delivered inside
                one working day. Cancel if the pack is not usable.
              </p>
              <Button asChild size="sm" className="mt-4">
                <Link href="/pricing">See the pilot</Link>
              </Button>
            </article>
            <article className="rounded-xl border border-rule bg-surface p-5">
              <Download aria-hidden className="h-5 w-5 text-signal" />
              <h2 className="mt-3 text-lg font-semibold">Portfolio and API</h2>
              <p className="mt-1.5 text-sm leading-relaxed text-ink-2">
                Named sites, versions, watches and a partner API so recurring readings
                arrive without a person re-running them.
              </p>
              <div className="mt-4 flex gap-2">
                <Button asChild variant="outline" size="sm">
                  <Link href="/workspace">Workspace</Link>
                </Button>
                <Button asChild variant="ghost" size="sm">
                  <a href="/api/docs" target="_blank" rel="noreferrer">API docs</a>
                </Button>
              </div>
            </article>
          </div>
        </section>

        <section className="mx-auto flex max-w-[1280px] flex-wrap items-center justify-between gap-4 border-t border-rule px-5 py-10 sm:px-8">
          <div className="flex items-start gap-3">
            <MapPin aria-hidden className="mt-0.5 h-5 w-5 shrink-0 text-signal" />
            <div>
              <h2 className="text-lg font-semibold">Start with the site in front of you.</h2>
              <p className="mt-1 text-sm text-ink-2">
                Free for one area. A pilot when the pack has to stand up to a reviewer.
              </p>
            </div>
          </div>
          <Button asChild size="lg" className="font-semibold">
            <Link href="/app">
              Read a boundary <ArrowRight className="h-4 w-4" />
            </Link>
          </Button>
        </section>
      </main>

      <footer className="border-t border-rule px-5 py-8 sm:px-8">
        <div className="mx-auto flex max-w-[1280px] flex-wrap items-center gap-4 text-[0.75rem] text-ink-3">
          <span className="font-medium text-ink-2">GeoContextualize</span>
          <Link href="/app" className="hover:text-ink-2">Product</Link>
          <Link href="/sample" className="hover:text-ink-2">Sample</Link>
          <Link href="/pricing" className="hover:text-ink-2">Pricing</Link>
          <Link href="/workspace" className="hover:text-ink-2">Workspace</Link>
          <Link href="/api/docs" className="hover:text-ink-2">API</Link>
          <span className="ml-auto">Evidence, not a compliance verdict.</span>
        </div>
      </footer>
    </div>
  );
}
