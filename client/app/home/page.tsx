import Link from 'next/link';
import { ArrowRight, Download, FileCheck2, Layers, MapPin, ShieldCheck } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import LeadMagnetCard from '@/components/LeadMagnetCard';
import { Button } from '@/components/ui/button';

const buyers = [
  {
    title: 'Before the diligence call',
    copy: 'Forty sites, forty different stories. Give them all the same baseline, in the same units, with confidence and caveats stated rather than implied.',
  },
  {
    title: 'Before your first site visit',
    copy: 'You inherited a boundary and someone else’s claim about it. Find out what is actually there — and what changed since the last visit — before your funder does.',
  },
  {
    title: 'Before you sign',
    copy: 'Ground the assessment in sourced land-cover change, terrain and rainfall, and attach a manifest a regulator can follow back to the public datasets.',
  },
];

const pack = [
  ['Land-cover baseline', 'What is actually there — and what used to be there. Current classes and a transition matrix at 10 m.'],
  ['Terrain context', 'Why the water goes where it goes: elevation, slope, aspect and ruggedness.'],
  ['Climate seasonality', 'Was the season dry — or just a normal dry season? Monthly rainfall against the 1991–2020 normal.'],
  ['Vegetation condition', 'Is the green real, or is it cloud? NDVI series against the area’s own history.'],
  ['Evidence trail', 'Where every number came from, dated: source, resolution, window, method, confidence and caveats.'],
];

const answers = [
  '“Where did that number come from?”',
  '“How old is that data — and what changed since?”',
  '“Was the season dry, or is that just the normal dry season?”',
  '“Is that the land changing — or just the rain?”',
  '“Can you show me, figure by figure?”',
];

const steps = [
  ['01', 'Define the site', 'Draw, search or upload a boundary. One area is free; a portfolio is a workspace.'],
  ['02', 'Read the sources', 'Land cover, terrain, rainfall and vegetation are read at their native resolution.'],
  ['03', 'Take it with you', 'Download the PDF, the JSON and the evidence manifest, or pull it through the API.'],
];

export default function HomePage() {
  return (
    <div className="theme-dossier min-h-screen bg-void text-ink">
      <SiteHeader />

      <main>
        <section className="mx-auto grid max-w-[1280px] gap-12 px-5 pb-16 pt-14 sm:px-8 sm:pt-20 lg:grid-cols-[1.05fr_0.95fr] lg:items-center lg:gap-16">
          <div>
            <p className="label text-signal">Land-baseline evidence for people who have to answer for a place</p>
            <h1 className="display display-xl mt-5 max-w-[16ch]">
              Easy to draw. Harder to defend.
            </h1>
            <p className="mt-6 max-w-[54ch] text-[1.0625rem] leading-relaxed text-ink-2">
              GeoContextualize turns a boundary into a land baseline with the source,
              date and caveats attached to every figure — land-cover change, rainfall
              seasonality, terrain and vegetation. So when someone asks where it came
              from, you point instead of improvise.
            </p>
            <div className="mt-8 flex flex-wrap items-center gap-3">
              <Button asChild size="lg" className="font-semibold">
                <Link href="/app">
                  Draw the boundary you’ll have to defend <ArrowRight className="h-4 w-4" />
                </Link>
              </Button>
              <Button asChild variant="outline" size="lg">
                <Link href="/sample">See a pack, caveats showing</Link>
              </Button>
            </div>
            <p className="mt-4 text-[0.75rem] text-ink-3">
              No account needed for one area. Workspace, portfolio and API for recurring work.
            </p>
          </div>

          <div className="rounded-2xl border border-rule bg-surface p-4 shadow-2xl shadow-black/20">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src="/images/mara-satellite.jpg" alt="Satellite view of the Greater Mara from the GeoContextualize map" className="mb-4 h-40 w-full rounded-xl border border-rule object-cover" />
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
          <p className="mt-4 px-1 text-[0.6875rem] uppercase tracking-[0.12em] text-ink-3">
            Works with Survey123 · KoboToolbox · ODK exports · EarthRanger · ArcGIS · QGIS
          </p>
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
              <p className="label mt-8 text-ink-3">The questions that arrive later</p>
              <ul className="mt-4 space-y-2 text-sm leading-relaxed text-ink-2">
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
            <p className="mt-3 max-w-[62ch] text-sm leading-relaxed text-ink-2">
              Draw a line. We interrogate the public record inside it. You leave with a
              pack you can hand to a sceptic.
            </p>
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

        <section className="mx-auto max-w-[1280px] px-5 pb-4 sm:px-8">
          <div className="rounded-2xl border border-signal/30 bg-signal/[0.06] p-5 sm:p-6">
            <div className="grid gap-6 lg:grid-cols-[1.1fr_0.9fr] lg:items-start">
              <div>
                <p className="label text-signal">Field data is part of the baseline</p>
                <h2 className="mt-2 text-2xl font-semibold tracking-tight sm:text-3xl">
                  Bring your observations. Leave with evidence.
                </h2>
                <p className="mt-3 max-w-[62ch] text-sm leading-relaxed text-ink-2">
                  Upload Survey123, Kobo, ODK, CSV/GeoJSON/XLSX — or connect ArcGIS/EarthRanger.
                  Each point is joined to this area&apos;s elevation, land cover, NDVI and rainfall,
                  with flags for gaps. It is not a separate table: it is the same evidence a reviewer
                  follows in the pack.
                </p>
                <div className="mt-4 flex flex-wrap gap-2">
                  <span className="rounded-full border border-rule bg-void/50 px-2.5 py-1 text-[0.6875rem] text-ink-2">Survey123 / ArcGIS</span>
                  <span className="rounded-full border border-rule bg-void/50 px-2.5 py-1 text-[0.6875rem] text-ink-2">KoboToolbox</span>
                  <span className="rounded-full border border-rule bg-void/50 px-2.5 py-1 text-[0.6875rem] text-ink-2">EarthRanger</span>
                  <span className="rounded-full border border-rule bg-void/50 px-2.5 py-1 text-[0.6875rem] text-ink-2">CSV / GeoJSON / XLSX</span>
                </div>
              </div>
              <div className="grid gap-2 sm:grid-cols-3">
                <div className="rounded-xl border border-rule bg-void/50 p-3">
                  <p className="text-[0.625rem] uppercase tracking-[0.12em] text-ink-3">In</p>
                  <p className="mt-1 text-[0.8125rem] font-medium text-ink">Observations</p>
                  <p className="mt-1 text-[0.6875rem] leading-relaxed text-ink-3">Points, GPS, date, type, notes, observer.</p>
                </div>
                <div className="rounded-xl border border-rule bg-void/50 p-3">
                  <p className="text-[0.625rem] uppercase tracking-[0.12em] text-ink-3">Enriched</p>
                  <p className="mt-1 text-[0.8125rem] font-medium text-ink">Evidence</p>
                  <p className="mt-1 text-[0.6875rem] leading-relaxed text-ink-3">Elevation, land cover, NDVI, rainfall, flags.</p>
                </div>
                <div className="rounded-xl border border-rule bg-void/50 p-3">
                  <p className="text-[0.625rem] uppercase tracking-[0.12em] text-ink-3">Out</p>
                  <p className="mt-1 text-[0.8125rem] font-medium text-ink">Pack</p>
                  <p className="mt-1 text-[0.6875rem] leading-relaxed text-ink-3">Map, table, CSV/GeoJSON, manifest.</p>
                </div>
              </div>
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
                  A readable evidence pack for the site in front of you, in one working
                day. Fixed scope; if it isn&apos;t usable for your reviewer, we remedy it or
                refund per agreement.
              </p>
              <Button asChild size="sm" className="mt-4">
                <Link href="/pricing">See the paid pilot</Link>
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

        <section className="mx-auto max-w-[1280px] px-5 pb-4 sm:px-8">
          <LeadMagnetCard source="home" />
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
