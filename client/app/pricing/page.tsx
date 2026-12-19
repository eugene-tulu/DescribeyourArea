'use client';

import { useState } from 'react';
import Link from 'next/link';
import { ArrowUpRight, Check, Minus } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';

const PACK_INCLUDES = [
  'One boundary and one time window, confirmed before work starts',
  'Elevation & terrain, land cover, land-cover history, vegetation and rainfall',
  'Field-data enrichment: CSV, GeoJSON, Kobo/ODK/Survey123 exports, ArcGIS/EarthRanger',
  'Reviewer-ready PDF dossier, CSV, JSON and evidence manifest',
  'Shareable reviewer link through the Evidence Room',
  'One revision round after the first read',
];

const ROOM_PLANS = [
  {
    id: 'starter' as const,
    name: 'Starter',
    monthly: 500,
    annual: 5000,
    line: 'For the site you have to keep answering for.',
    limits: '10 active sites · 1 seat',
    features: [
      'Everything in the Baseline Pack workflow',
      'Monthly re-reads with a what-changed digest',
      'Reviewer links, versions and notes',
      'Review queue and change checks',
      'Field-data enrichment and exports',
      '14-day trial · card billing',
    ],
    cta: 'Request Starter',
    href: '/contact?plan=starter',
  },
  {
    id: 'professional' as const,
    name: 'Professional',
    monthly: 1500,
    annual: 15000,
    line: 'For the pipeline, not the one site.',
    limits: '100 active sites · 5 seats',
    features: [
      'Everything in Starter',
      'Portfolio grouping across sites and clients',
      'API access and partner evidence jobs',
      'Team roles: admin, analyst and viewer',
      'Priority onboarding for your first portfolio',
      '14-day trial · card billing',
    ],
    cta: 'Request Professional',
    href: '/contact?plan=professional',
  },
];

const COMPARE = [
  ['Active sites', '10', '100', 'Unlimited'],
  ['Seats', '1', '5', 'Unlimited'],
  ['Re-reads and change digest', 'Monthly', 'Monthly', 'Custom cadence'],
  ['Reviewer links', 'Included', 'Included', 'Included'],
  ['Versions, notes and review queue', 'Included', 'Included', 'Included'],
  ['Field-data enrichment and exports', 'Included', 'Included', 'Included'],
  ['Portfolio grouping', 'Included', 'Included', 'Included'],
  ['API access and partner evidence jobs', '—', 'Included', 'Included'],
  ['Team roles', 'Owner only', 'Admin · Analyst · Viewer', 'Admin · Analyst · Viewer'],
  ['Trial', '14 days', '14 days', 'Scoped'],
  ['Billing', 'Monthly or annual', 'Monthly or annual', 'Annual invoicing, custom terms'],
];

const FAQS = [
  {
    q: 'Can I read an area before I pay?',
    a: 'Yes. Reading one area is free. You order the Baseline Pack only when the boundary and window are right. The pack is fixed-scope and paid before delivery.',
  },
  {
    q: 'Is the Baseline Pack a subscription?',
    a: 'No. It is a one-time $2,500 per site. The Evidence Room is optional, for when you need to keep the pack answerable after acceptance.',
  },
  {
    q: 'What counts as a site?',
    a: 'One boundary and one time window. A multipolygon upload can be treated as one project or split into separate sites. The site limit applies to active sites in the Evidence Room.',
  },
  {
    q: 'What is the paid pilot?',
    a: 'The Baseline Pack. One boundary, one window, all five sources, field data, PDF/JSON/CSV/manifest, reviewer link and one revision round — no annual commitment.',
  },
  {
    q: 'What happens after the baseline pack is accepted?',
    a: 'The reviewer asks follow-ups and the next period arrives. The Evidence Room keeps the same baseline with versions, notes, reviewer links and a change digest so you answer from the file, not a rebuild.',
  },
  {
    q: 'Do you replace a verifier, consultant or field team?',
    a: 'No. VVBs, consultants and field teams verify and interpret. We make the evidence file they read faster to check and harder to misread.',
  },
  {
    q: 'Is this a certification or compliance verdict?',
    a: 'No. It is source-traced baseline and change evidence, not legal advice, a certification, a compliance verdict or independent assurance.',
  },
  {
    q: 'How does annual billing work?',
    a: 'Annual is ten times the monthly price: two months free. Starter is $5,000/year; Professional is $15,000/year. No hidden percentage.',
  },
  {
    q: 'Do you offer portfolio pricing or ZAR invoicing?',
    a: 'Yes. For 10+ active sites or multi-site programmes we scope portfolio terms under Enterprise. ZAR invoicing is available by arrangement on annual and Enterprise agreements. Until self-serve checkout is enabled, plan requests go through the contact form and we set the plan up with you.',
  },
  {
    q: 'Do you have SSO/SAML?',
    a: 'Not yet. Today you have role-based access, HttpOnly sessions, versioned sites, exports and a manifest. We will list SSO on this page when it ships — not before.',
  },
];

function EnterpriseForm() {
  const [email, setEmail] = useState('');
  const [company, setCompany] = useState('');
  const [message, setMessage] = useState('');
  const [state, setState] = useState<'idle' | 'sending' | 'done' | 'error'>('idle');
  const [error, setError] = useState<string | null>(null);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setState('sending');
    setError(null);
    const base = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    try {
      const response = await fetch(`${base}/v1/leads`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email,
          company: company || undefined,
          role: 'Enterprise enquiry',
          use_case: (message || 'Enterprise enquiry — sites, seats and terms').slice(0, 500),
          source: 'pricing_enterprise',
        }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not send that. Try again.');
      setState('done');
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not send that. Try again.');
      setState('error');
    }
  }

  if (state === 'done') {
    return (
      <div className="rounded-2xl border border-signal/30 bg-signal/[0.05] p-5">
        <p className="label text-signal">Received</p>
        <p className="mt-2 text-[0.9375rem] leading-relaxed text-ink-2">
          Thank you. We will reply to {email} with scope, terms and a time to walk through your
          portfolio.
        </p>
      </div>
    );
  }

  return (
    <form onSubmit={submit} className="rounded-2xl border border-rule bg-surface p-5">
      <p className="label">Enterprise enquiry</p>
      <p className="mt-2 text-[0.875rem] leading-relaxed text-ink-2">
        For lenders, platforms and multi-country portfolios: unlimited sites and seats, annual
        invoicing and custom terms. Tell us the shape of it and we will reply.
      </p>
      <div className="mt-4 grid gap-2 sm:grid-cols-2">
        <input
          type="email"
          required
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          placeholder="Work email"
          aria-label="Work email"
          className="h-10 rounded-lg border border-rule bg-void px-3 text-sm text-ink outline-none placeholder:text-ink-3 focus:border-signal"
        />
        <input
          type="text"
          value={company}
          onChange={(event) => setCompany(event.target.value)}
          placeholder="Organisation"
          aria-label="Organisation"
          className="h-10 rounded-lg border border-rule bg-void px-3 text-sm text-ink outline-none placeholder:text-ink-3 focus:border-signal"
        />
        <input
          type="text"
          value={message}
          onChange={(event) => setMessage(event.target.value)}
          placeholder="Sites, seats, regions or deadline"
          aria-label="Portfolio shape"
          className="h-10 rounded-lg border border-rule bg-void px-3 text-sm text-ink outline-none placeholder:text-ink-3 focus:border-signal sm:col-span-2"
        />
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <button type="submit" disabled={state === 'sending'} className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
          {state === 'sending' ? 'Sending…' : 'Request a scoping reply'}
        </button>
        <span className="text-[0.75rem] text-ink-3">No newsletter. We use this to reply once.</span>
      </div>
      {error && <p className="mt-2 text-[0.75rem] text-bare">{error}</p>}
    </form>
  );
}

export default function PricingPage() {
  const [billing, setBilling] = useState<'monthly' | 'annual'>('monthly');
  const [enterpriseOpen, setEnterpriseOpen] = useState(false);

  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 pb-12 pt-12 sm:px-8 sm:pb-16 sm:pt-16">
            <p className="label text-signal">Pricing</p>
            <div className="mt-6 grid gap-8 lg:grid-cols-[1.1fr_0.9fr] lg:items-end">
              <h1 className="display display-lg max-w-[12ch] text-ink">
                Start with the pack. <span className="mark">Keep the room.</span>
              </h1>
              <p className="lede lg:pb-2">
                One fixed price for the file you need before the meeting. One simple room for the
                questions that come after. No hidden tiers and no invented features.
              </p>
            </div>
          </div>
        </section>

        {/* Baseline Pack */}
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="grid gap-8 lg:grid-cols-[0.95fr_1.05fr] lg:gap-16">
              <div>
                <p className="label">The paid pilot · one-time</p>
                <div className="mt-4 flex flex-wrap items-end gap-x-4 gap-y-2">
                  <h2 className="display display-md text-ink">Baseline Pack</h2>
                  <p className="fig pb-1 text-[1.3rem] text-ink">
                    $2,500 <span className="font-sans text-[0.8125rem] text-ink-3">/ site</span>
                  </p>
                </div>
                <p className="lede mt-4">
                  The whole point of the product in one file: what is here, what changed, how
                  confident we are and what is missing. Read the area first; order the pack when the
                  boundary and window are right.
                </p>
                <div className="mt-7 flex flex-wrap gap-3">
                  <Link href="/app" className="btn btn-primary h-11 px-5 text-sm font-semibold">
                    Read your boundary
                    <ArrowUpRight className="h-4 w-4" />
                  </Link>
                  <Link href="/sample" className="btn btn-ghost h-11 px-5 text-sm font-semibold">
                    See a sample pack
                  </Link>
                </div>
                <p className="mt-4 text-[0.8125rem] leading-relaxed text-ink-3">
                  One boundary, one window. One revision round included. The paid pilot is the pack —
                  no annual commitment and no “free pilot” runaround.
                </p>
              </div>

              <div className="rounded-2xl border border-rule bg-void p-6 sm:p-7">
                <p className="label">In every pack</p>
                <ul className="mt-4 space-y-0">
                  {PACK_INCLUDES.map((line) => (
                    <li key={line} className="flex items-start gap-3 border-t border-rule py-3.5 text-[0.875rem] leading-relaxed text-ink-2">
                      <Check className="mt-1 h-4 w-4 shrink-0 text-signal" aria-hidden />
                      {line}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </section>

        {/* Evidence Room */}
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="grid gap-6 lg:grid-cols-[1fr_0.8fr] lg:items-end">
              <div>
                <p className="label">The Evidence Room</p>
                <h2 className="display display-md mt-3 max-w-[16ch] text-ink">
                  For the questions that come <span className="mark">after acceptance.</span>
                </h2>
              </div>
              <p className="text-[0.9375rem] leading-relaxed text-ink-2 lg:pb-1">
                Re-reads, versions, reviewer notes, change digests and a reviewer link. Start from the
                bundled month; go annual and get two months free.
              </p>
            </div>

            <div className="mt-8 flex flex-wrap items-center gap-3">
              <div role="group" aria-label="Billing period" className="segmented">
                {(['monthly', 'annual'] as const).map((period) => (
                  <button
                    key={period}
                    type="button"
                    aria-pressed={billing === period}
                    onClick={() => setBilling(period)}
                    className="segmented-item"
                  >
                    {period === 'monthly' ? 'Monthly' : 'Annual · 2 months free'}
                  </button>
                ))}
              </div>
              <p className="text-[0.75rem] text-ink-3">
                {billing === 'monthly'
                  ? 'Billed monthly. Cancel any time.'
                  : 'Billed once a year — ten times the monthly price.'}
                {' '}Self-serve checkout is being enabled; plan requests are handled through the contact form until then.
              </p>
            </div>

            <div className="mt-8 grid gap-5 lg:grid-cols-3">
              {ROOM_PLANS.map((plan) => (
                <article key={plan.id} className="flex flex-col rounded-2xl border border-rule bg-surface p-6">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="label">{plan.name}</p>
                      <p className="serif mt-2 text-[2rem] leading-none text-ink">{plan.line}</p>
                    </div>
                  </div>
                  <p className="label mt-5 normal-case tracking-[0.06em]">{plan.limits}</p>
                  <div className="mt-5 border-t border-rule pt-5">
                    <p className="fig text-[2.1rem] leading-none text-ink">
                      {billing === 'monthly' ? `$${plan.monthly.toLocaleString()}` : `$${plan.annual.toLocaleString()}`}
                      <span className="font-sans text-[0.8125rem] text-ink-3">
                        {billing === 'monthly' ? ' / month' : ' / year'}
                      </span>
                    </p>
                    {billing === 'annual' && (
                      <p className="mt-1.5 text-[0.75rem] text-ink-3">
                        Two months free · equivalent to ${plan.monthly.toLocaleString()}/mo billed monthly
                      </p>
                    )}
                  </div>
                  <ul className="mt-5 flex-1 space-y-2.5 border-t border-rule pt-4">
                    {plan.features.map((line) => (
                      <li key={line} className="flex items-start gap-2.5 text-[0.8125rem] leading-relaxed text-ink-2">
                        <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-signal" aria-hidden />
                        {line}
                      </li>
                    ))}
                  </ul>
                  <Link href={plan.href} className={`mt-6 h-10 px-4 text-[0.8125rem] font-semibold ${plan.id === 'professional' ? 'btn btn-primary' : 'btn btn-ghost'} w-full`}>
                    {plan.cta}
                  </Link>
                </article>
              ))}

              <article className="flex flex-col rounded-2xl border border-rule bg-surface p-6">
                <p className="label">Enterprise</p>
                <p className="serif mt-2 text-[2rem] leading-none text-ink">For the whole portfolio.</p>
                <p className="label mt-5 normal-case tracking-[0.06em]">Unlimited sites · unlimited seats</p>
                <div className="mt-5 border-t border-rule pt-5">
                  <p className="fig text-[2.1rem] leading-none text-ink">Custom</p>
                  <p className="mt-1.5 text-[0.75rem] text-ink-3">Annual invoicing · custom terms</p>
                </div>
                <ul className="mt-5 flex-1 space-y-2.5 border-t border-rule pt-4">
                  {[
                    'Everything in Professional',
                    'Unlimited sites and seats',
                    'API access and partner evidence jobs',
                    'Team roles: admin, analyst and viewer',
                    'Onboarding and custom terms',
                    'Portfolio volume terms for 10+ sites',
                    'USD or ZAR invoicing by arrangement',
                    'Annual invoicing — no card required',
                  ].map((line) => (
                    <li key={line} className="flex items-start gap-2.5 text-[0.8125rem] leading-relaxed text-ink-2">
                      <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-signal" aria-hidden />
                      {line}
                    </li>
                  ))}
                </ul>
                <button
                  type="button"
                  onClick={() => setEnterpriseOpen(true)}
                  className="btn btn-ghost mt-6 h-10 w-full px-4 text-[0.8125rem] font-semibold"
                >
                  Request enterprise
                </button>
              </article>
            </div>

            {enterpriseOpen && (
              <div className="mt-6 max-w-[760px]">
                <EnterpriseForm />
              </div>
            )}

            <div className="mt-10 overflow-x-auto rounded-2xl border border-rule bg-surface">
              <table className="w-full min-w-[720px] border-collapse text-left">
                <caption className="sr-only">Evidence Room plan comparison</caption>
                <thead>
                  <tr>
                    <th scope="col" className="label border-b border-rule px-5 py-4">Compare</th>
                    <th scope="col" className="label border-b border-rule px-5 py-4">Starter</th>
                    <th scope="col" className="label border-b border-rule px-5 py-4">Professional</th>
                    <th scope="col" className="label border-b border-rule px-5 py-4">Enterprise</th>
                  </tr>
                </thead>
                <tbody>
                  {COMPARE.map(([label, starter, professional, enterprise]) => (
                    <tr key={label} className="border-b border-rule/70 last:border-b-0">
                      <th scope="row" className="px-5 py-3.5 text-left text-[0.8125rem] font-medium text-ink">{label}</th>
                      {[starter, professional, enterprise].map((value, index) => (
                        <td key={index} className="px-5 py-3.5 text-[0.8125rem] text-ink-2">
                          {value === '—' ? <Minus className="h-3.5 w-3.5 text-ink-3" aria-label="Not included" /> : value}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-6 grid gap-4 rounded-2xl border border-rule bg-surface p-5 text-[0.8125rem] leading-relaxed text-ink-2 sm:grid-cols-2">
              <div>
                <p className="label">Live today</p>
                <p className="mt-2">
                  Role-based access, HttpOnly sessions, versioned sites, reviewer links, notes, change
                  digests, field-data enrichment, exports and an evidence manifest.
                </p>
              </div>
              <div>
                <p className="label">Not live yet</p>
                <p className="mt-2">
                  SSO/SAML. We will list it on this page when it ships — not before. The 14-day trial
                  gives you 10 sites and 1 seat; reads and exports keep working if it ends.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* FAQ */}
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[0.8fr_1.2fr] lg:gap-16">
            <div>
              <p className="label">Questions</p>
              <h2 className="display display-md mt-3 max-w-[10ch] text-ink">
                Ask <span className="mark">before</span> you buy.
              </h2>
              <p className="mt-5 text-[0.9375rem] leading-relaxed text-ink-2">
                If something is not here, it is not a feature we can promise. Ask us and we will tell
                you plainly.
              </p>
            </div>
            <div className="border-t-2 border-line-2">
              {FAQS.map((item) => (
                <details key={item.q} className="group border-b border-rule py-5">
                  <summary className="flex cursor-pointer list-none items-baseline justify-between gap-4 text-[1rem] font-medium text-ink">
                    {item.q}
                    <span aria-hidden className="font-mono text-lg leading-none text-ink-3 transition group-open:rotate-45">+</span>
                  </summary>
                  <p className="mt-3 max-w-[68ch] text-[0.875rem] leading-relaxed text-ink-2">{item.a}</p>
                </details>
              ))}
            </div>
          </div>
        </section>

        <section className="band-moss">
          <div className="mx-auto flex max-w-[1360px] flex-col items-start justify-between gap-6 px-5 py-14 sm:flex-row sm:items-end sm:px-8 sm:py-16">
            <div>
              <p className="label">The fastest way to decide</p>
              <h2 className="display display-md mt-3 max-w-[15ch] text-[#F4F0E6]">
                Read a boundary. Then <span className="mark">pitch the pack.</span>
              </h2>
            </div>
            <div className="flex flex-wrap gap-3">
              <Link href="/app" className="btn btn-paper h-11 px-5 text-sm font-semibold">
                Read your boundary
                <ArrowUpRight className="h-4 w-4" />
              </Link>
              <Link href="/sample" className="btn btn-paper-ghost h-11 px-5 text-sm font-semibold">
                See a sample pack
              </Link>
            </div>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
