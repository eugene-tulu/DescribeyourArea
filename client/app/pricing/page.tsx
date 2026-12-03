import Link from 'next/link';
import { Check, Clock, FileText, ShieldCheck } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { Button } from '@/components/ui/button';

const plans = [
  {
    name: 'Starter',
    price: '$500 / month',
    note: 'One analyst or a small portfolio',
    features: ['Up to 10 sites', 'Monthly readings and change', 'Branded evidence PDFs', 'Email alerts', '1 workspace seat'],
  },
  {
    name: 'Professional',
    price: '$1,500 / month',
    note: 'Consultancies and multi-site teams',
    features: ['Up to 100 sites', 'Portfolios, comments and versions', 'Benchmarks and confidence grades', 'White-label reports', '5 seats and API access'],
    featured: true,
  },
  {
    name: 'Enterprise',
    price: 'Custom',
    note: 'Regulated or multi-entity organisations',
    features: ['Unlimited sites and seats', 'SSO and role-based access', 'Audit trail and evidence retention', 'Approved data integrations', 'SLA and onboarding'],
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
    <div className="min-h-screen bg-void text-ink">
      <SiteHeader />

      <main className="mx-auto max-w-[1250px] px-5 py-12 sm:px-8">
        <p className="label text-signal">Pricing</p>
        <h1 className="display display-lg mt-2 max-w-[18ch]">Evidence, not a map subscription.</h1>
        <p className="mt-4 max-w-[65ch] text-[1.0625rem] leading-relaxed text-ink-2">
          Every plan produces the same thing: a sourced, repeatable reading of a site or a
          portfolio, with the method and confidence attached. Reading one area stays free.
        </p>

        <div className="mt-8 grid gap-3 rounded-xl border border-signal/30 bg-signal/[0.06] p-4 sm:grid-cols-3 sm:p-5">
          <p className="flex items-start gap-2.5 text-sm leading-relaxed text-ink-2">
            <Clock aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-signal" />
            <span><span className="font-semibold text-ink">One working day.</span> The first pilot pack arrives inside one working day, or the pilot is free.</span>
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
                <Link href={plan.name === 'Enterprise' ? '/workspace' : '/app'}>
                  {plan.name === 'Enterprise' ? 'Create a workspace' : 'Start a pilot'}
                </Link>
              </Button>
            </section>
          ))}
        </div>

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
              confidence grades, branded reports and an audit manifest.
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
      </main>
    </div>
  );
}
