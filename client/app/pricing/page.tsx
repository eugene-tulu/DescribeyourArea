import Link from 'next/link';
import LeadMagnetCard from '@/components/LeadMagnetCard';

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

export default function PricingPage() {
  return (
    <div className="min-h-screen bg-void text-ink">
      <header className="sticky top-0 z-50 border-b border-rule/60 bg-void/90 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1250px] items-center gap-4 px-5 py-3 sm:px-8">
          <Link href="/" className="text-sm font-semibold tracking-tight">GeoContextualize</Link>
          <a href="/api/docs" target="_blank" rel="noreferrer" className="btn btn-ghost ml-auto h-8 px-3 text-[0.8125rem]">API</a>
          <Link href="/workspace" className="btn btn-ghost h-8 px-3 text-[0.8125rem]">Workspace</Link>
          <Link href="/portfolio" className="btn btn-ghost h-8 px-3 text-[0.8125rem]">Portfolio</Link>
          <Link href="/app" className="btn btn-primary h-8 px-3 text-[0.8125rem]">Open the map</Link>
        </div>
      </header>
      <main className="mx-auto max-w-[1250px] px-5 py-12 sm:px-8">
        <p className="label text-signal">Pricing</p>
        <h1 className="display display-lg mt-2 max-w-[18ch]">Evidence, not a map subscription.</h1>
        <p className="mt-4 max-w-[65ch] text-[1.0625rem] leading-relaxed text-ink-2">
          Every plan produces the same thing: a sourced, repeatable reading of a portfolio,
          with the method and confidence attached. Start with a six-week pilot if you need to prove it.
        </p>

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
                {plan.features.map((feature) => <li key={feature} className="flex gap-2"><span className="text-signal">·</span>{feature}</li>)}
              </ul>
              <a href="#pilot" className={`btn mt-6 h-9 w-full ${plan.featured ? 'btn-primary' : 'btn-ghost'}`}>
                {plan.name === 'Enterprise' ? 'Talk to us' : 'Start a pilot'}
              </a>
            </section>
          ))}
        </div>

        <section id="pilot" className="mt-12 max-w-[900px]">
          <LeadMagnetCard source="pilot" />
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
