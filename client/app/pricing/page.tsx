import Link from 'next/link';
import { Check, Clock, FileText, ShieldCheck } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { Button } from '@/components/ui/button';

const plans = [
  {
    name: 'Starter',
    price: '$500 / month',
    note: 'One site that has to hold up in the room',
    features: ['Up to 10 sites, watched monthly', 'Change digests by email — including the all-clear', 'Evidence PDF, JSON, CSV and manifest', 'Field data enriched (Survey123, Kobo, ODK exports)', '1 workspace seat'],
  },
  {
    name: 'Professional',
    price: '$1,500 / month',
    note: 'Portfolios that get compared, site by site',
    features: ['Up to 100 sites, watched monthly', 'Portfolios, comments and versions', 'Benchmarks and confidence grades', 'API access and partner evidence jobs', '5 seats'],
    featured: true,
  },
  {
    name: 'Enterprise',
    price: 'Custom',
    note: 'Regulated or multi-entity organisations',
    features: ['Unlimited sites and seats', 'Role-based access (owner, admin, analyst, viewer)', 'Audit trail and evidence retention', 'Approved data integrations', 'Onboarding and priority support'],
  },
];

const included = [
  ['Field data, enriched', 'Upload Survey123, Kobo, ODK or CSV points and attach elevation, land cover, NDVI and rainfall to each.'],
  ['A version you can point at', 'Every project carries a version, an owner, a window and a manifest, so a reviewer can follow the number back.'],
  ['Watches that do the re-reading', 'A site you are watching is re-read on schedule and the change digest arrives without anyone logging in.'],
  ['Exports that survive the meeting', 'PDF for the file, JSON and CSV for the model, manifest for the audit trail.'],
];

export default function PricingPage() {
  return (
    <div className="theme-dossier min-h-screen bg-void text-ink">
      <SiteHeader />

      <main className="mx-auto max-w-[1250px] px-5 py-12 sm:px-8">
        <p className="label text-signal">Pricing</p>
        <h1 className="display display-lg mt-2 max-w-[18ch]">Evidence, not a map subscription.</h1>
        <p className="mt-4 max-w-[65ch] text-[1.0625rem] leading-relaxed text-ink-2">
          You are not paying for seats, storage or satellite pixels. You are paying for the
          meeting not to go wrong: a baseline a reviewer can trace to its source, re-read
          every month without anyone remembering, and delivered in a working day.
          Reading one area stays free — that is the demonstration, not the product.
        </p>

        <div className="mt-8 grid gap-3 rounded-xl border border-signal/30 bg-signal/[0.06] p-4 sm:grid-cols-3 sm:p-5">
          <p className="flex items-start gap-2.5 text-sm leading-relaxed text-ink-2">
            <Clock aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-signal" />
            <span><span className="font-semibold text-ink">Start with the pack, not the subscription.</span> One site, in one working day. Fixed scope; if it isn’t usable for your reviewer, we remedy it or refund per agreement.</span>
          </p>
          <p className="flex items-start gap-2.5 text-sm leading-relaxed text-ink-2">
            <FileText aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-signal" />
            <span><span className="font-semibold text-ink">The pack is the deliverable.</span> PDF, JSON, CSV and a manifest — not a login to another dashboard.</span>
          </p>
          <p className="flex items-start gap-2.5 text-sm leading-relaxed text-ink-2">
            <ShieldCheck aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-signal" />
            <span><span className="font-semibold text-ink">A failed read is not a charge.</span> If a source cannot be read for your boundary, you get the reason and the remedy.</span>
          </p>
        </div>

        <div className="mt-10 grid gap-4 lg:grid-cols-3">
          {plans.map((plan) => (
            <section key={plan.name} className={`rounded-2xl border p-6 ${plan.featured ? 'border-signal bg-signal/[0.06]' : 'border-rule bg-surface'}`}>
              <div className="flex items-baseline justify-between gap-2">
                <h2 className="text-lg font-semibold">{plan.name}</h2>
                {plan.featured && <span className="rounded-full bg-signal/15 px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] text-signal">Most common</span>}
              </div>
              <p className="fig mt-3 text-2xl text-ink">{plan.price}</p>
              <p className="mt-1 text-[0.8125rem] text-ink-3">{plan.note}</p>
              <ul className="mt-5 space-y-2 text-[0.875rem] text-ink-2">
                {plan.features.map((feature) => (
                  <li key={feature} className="flex gap-2">
                    <Check aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0 text-signal" />
                    {feature}
                  </li>
                ))}
              </ul>
              <Button asChild variant={plan.featured ? 'default' : 'outline'} className="mt-6 w-full">
                <Link href={plan.name === 'Enterprise' ? '/workspace' : `/workspace?plan=${plan.name.toLowerCase()}`}>
                  {plan.name === 'Enterprise' ? 'Create a workspace' : 'Start a paid pilot'}
                </Link>
              </Button>
            </section>
          ))}
        </div>

        <section className="mt-12 rounded-2xl border border-signal/30 bg-signal/[0.06] p-5 sm:p-6">
          <div className="grid gap-6 lg:grid-cols-[1.1fr_0.9fr] lg:items-start">
            <div>
              <p className="label text-signal">Field data is part of the baseline</p>
              <h2 className="mt-2 text-2xl font-semibold tracking-tight sm:text-3xl">
                Bring observations. Leave with evidence.
              </h2>
              <p className="mt-3 max-w-[62ch] text-sm leading-relaxed text-ink-2">
                Upload Survey123, Kobo, ODK, CSV/GeoJSON/XLSX — or connect ArcGIS/EarthRanger.
                Each point is joined to this area&apos;s elevation, land cover, NDVI and rainfall,
                with flags for gaps. This is the same evidence used in the pack, not a separate table.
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
        </section>

        <section className="mt-12 grid gap-4 border-t border-rule pt-8 sm:grid-cols-2 lg:grid-cols-4">
          {included.map(([title, copy]) => (
            <div key={title}>
              <p className="label text-ink-3">{title}</p>
              <p className="mt-2 text-sm leading-relaxed text-ink-2">{copy}</p>
            </div>
          ))}
        </section>

        <section className="mt-12 grid gap-6 border-t border-rule pt-8 md:grid-cols-3">
          <div>
            <p className="label text-ink-3">What is included</p>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">
              Portfolio setup, boundary checks, evidence reads, change analysis, benchmarks,
              confidence grades, field-data enrichment and connector ingest, branded reports
              and an audit manifest.
            </p>
          </div>
          <div>
            <p className="label text-ink-3">What is not included</p>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">
              Certification, legal advice, field verification and carbon credit issuance.
              The reading is evidence for your process, not a compliance verdict.
            </p>
          </div>
          <div>
            <p className="label text-ink-3">Security and data</p>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">
              Boundaries are used only to produce the reading. We support per-organisation
              isolation, export and deletion, and can discuss self-hosted or private-cloud
              deployment for enterprise teams.
            </p>
          </div>
        </section>

        <section className="mt-12 border-t border-rule pt-8">
          <p className="label text-ink-3">Compare plans</p>
          <h2 className="mt-2 text-2xl font-semibold tracking-tight">What each plan actually includes</h2>
          <p className="mt-2 max-w-[70ch] text-sm leading-relaxed text-ink-2">
            Only features that are live today. Annual billing saves 17% — $5,000/yr on Starter,
            $15,000/yr on Professional.
          </p>
          <div className="mt-6 overflow-x-auto rounded-xl border border-rule">
            <table className="w-full min-w-[640px] text-left text-sm">
              <thead>
                <tr className="border-b border-rule bg-surface">
                  <th className="px-4 py-3 font-medium text-ink-3">Capability</th>
                  <th className="px-4 py-3 font-medium">Starter</th>
                  <th className="px-4 py-3 font-medium">Professional</th>
                  <th className="px-4 py-3 font-medium">Enterprise</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule/70">
                {[
                  ['Sites', '10', '100', 'Unlimited'],
                  ['Seats', '1', '5', 'Unlimited'],
                  ['Monthly readings, change digest and email alerts', 'Yes', 'Yes', 'Yes'],
                  ['Evidence PDF, JSON, CSV and manifest', 'Yes', 'Yes', 'Yes'],
                  ['Benchmarks and confidence grades', '—', 'Yes', 'Yes'],
                  ['Partner evidence API (async jobs + manifest)', '—', 'Yes', 'Yes'],
                  ['Role-based access', '—', 'Yes', 'Yes'],
                  ['Audit trail (versions, owners, manifests)', '—', 'Yes', 'Yes'],
                  ['Field-data enrichment (Survey123, Kobo, ODK, CSV, ArcGIS/EarthRanger)', 'Yes', 'Yes', 'Yes'],
                ].map(([label, starter, pro, ent]) => (
                  <tr key={label}>
                    <td className="px-4 py-3 text-ink-2">{label}</td>
                    <td className="px-4 py-3">{starter}</td>
                    <td className="px-4 py-3">{pro}</td>
                    <td className="px-4 py-3">{ent}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-[0.75rem] text-ink-3">
            Single-factor authentication today; SSO/SAML is on the enterprise roadmap, not in any plan yet.
          </p>
        </section>

        <section className="mt-12 grid gap-6 border-t border-rule pt-8 md:grid-cols-3">
          <div>
            <h3 className="font-semibold">How does the pilot work?</h3>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">
              Send a boundary and the first pack arrives within one working day. Fixed scope;
              if it is not usable for your reviewer, we remedy it or refund per agreement.
            </p>
          </div>
          <div>
            <h3 className="font-semibold">What if a source cannot be read?</h3>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">
              You get the reason and the remedy in the pack itself — a missing rainfall series
              is queued and completes offline rather than failing silently.
            </p>
          </div>
          <div>
            <h3 className="font-semibold">Is this a compliance verdict?</h3>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">
              No. The reading is evidence for your process — EIA, diligence or MRV — with
              sources, dates and caveats attached. Certification stays with your own experts.
            </p>
          </div>
        </section>
      </main>
      <footer className="border-t border-rule px-5 py-8 sm:px-8">
        <div className="mx-auto flex max-w-[1250px] flex-wrap items-center gap-4 text-[0.75rem] text-ink-3">
          <span className="font-medium text-ink-2">GeoContextualize</span>
          <Link href="/app" className="hover:text-ink-2">Product</Link>
          <Link href="/sample" className="hover:text-ink-2">Sample</Link>
          <Link href="/workspace" className="hover:text-ink-2">Workspace</Link>
          <span className="ml-auto">Evidence, not a compliance verdict.</span>
        </div>
      </footer>
    </div>
  );
}
