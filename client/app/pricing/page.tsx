import Link from 'next/link';
import { ArrowUpRight, Check, Minus } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { NotForBlock } from '@/components/NotForBlock';
import { UncomfortableQuestions } from '@/components/UncomfortableQuestions';
import { EnterpriseEnquiryForm } from '@/components/EnterpriseEnquiryForm';
import {
  PLAN_OFFERS_JSON_LD,
  SERVICE_CATALOG_JSON_LD,
  breadcrumbJsonLd,
  faqJsonLd,
  pageMetadata,
} from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Pricing — Baseline Pack and Evidence Room plans',
  description:
    'Transparent pricing: Baseline Pack $2,500 per site one-time, Evidence Room Starter $500/month or $5,000/year, Professional $1,500/month or $15,000/year, Enterprise custom. Free Studio reads are marked DRAFT.',
  path: '/pricing',
  ogTitle: 'Pricing',
  ogDescription: 'Baseline Pack $2,500/site. Evidence Room from $500/month. No hidden tiers.',
  ogKicker: 'Pricing',
});

const PACK_INCLUDES = [
  'One boundary and one time window, confirmed before work starts',
  'Elevation & terrain, land cover, land-cover history, vegetation and rainfall (CHIRPS v3.0 by default)',
  'Field-data enrichment: CSV, GeoJSON, Kobo/ODK/Survey123 exports, ArcGIS/EarthRanger',
  'Human-checked final reviewer PDF dossier, CSV, JSON and final evidence manifest',
  'Shareable reviewer link through the Evidence Room',
  'One revision round after the first read',
  'Evidence Room onboarding for the first site',
];

const ROOM_PLANS = [
  {
    id: 'starter',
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
      '14-day trial · card billing when enabled',
    ],
    cta: 'Request Starter',
    href: '/contact?plan=starter',
  },
  {
    id: 'professional',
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
      '14-day trial · card billing when enabled',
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
    a: 'Yes. Reading one area is free and produces a clearly marked DRAFT reading (PDF/CSV/JSON/manifest with status “draft”, no reviewer link). You order the Baseline Pack only when the boundary and window are right. The pack is fixed-scope and paid before delivery.',
  },
  {
    q: 'What is the difference between a DRAFT reading and the $2,500 Baseline Pack?',
    a: 'The free Studio reading is self-serve and not human-checked: its PDF is stamped DRAFT READING — not a reviewed Baseline Pack and its manifest carries status “draft”. The $2,500 Baseline Pack is a human-checked, fixed-scope final pack with a final manifest and PDF, one revision round, a reviewer link and Evidence Room onboarding.',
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
    a: 'The Baseline Pack. One boundary, one window, all five sources, field data, final PDF/JSON/CSV/manifest, reviewer link and one revision round — no annual commitment.',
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
    a: 'Yes. For 10+ active sites or multi-site programmes we scope portfolio terms under Enterprise. ZAR invoicing is available by arrangement on annual and Enterprise agreements. Self-serve checkout is not configured yet, so plan requests go through the contact form and we set the plan up with you.',
  },
  {
    q: 'Which data sources are included, and under what licence?',
    a: 'Copernicus DEM GLO-30, Esri 10 m annual land cover, MODIS/Landsat/Sentinel-2 vegetation and CHIRPS v3.0 rainfall (ERA5 outside CHIRPS’s 60°N–60°S domain). Licences, DOIs, attribution and reference periods are on the Sources & licences page and in every manifest and PDF.',
  },
];

export default function PricingPage() {
  const data = [
    SERVICE_CATALOG_JSON_LD,
    {
      '@context': 'https://schema.org',
      '@type': 'OfferCatalog',
      name: 'GeoContextualize pricing',
      url: 'https://geocontextualize.tech/pricing',
      itemListElement: PLAN_OFFERS_JSON_LD,
    },
    faqJsonLd(FAQS),
    breadcrumbJsonLd([
      { name: 'Home', path: '/' },
      { name: 'Pricing', path: '/pricing' },
    ]),
  ];

  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd data={data} id="pricing-jsonld" />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 pb-12 pt-12 sm:px-8 sm:pb-16 sm:pt-16">
            <p className="label text-signal">Pricing</p>
            <div className="mt-6 grid gap-8 lg:grid-cols-[1.1fr_0.9fr] lg:items-end">
              <h1 className="display display-lg max-w-[15ch] text-ink">
                Simple pricing for <span className="mark">reviewer-ready evidence.</span>
              </h1>
              <p className="lede lg:pb-2">
                One fixed price for a human-checked Baseline Pack. One simple subscription for the
                Evidence Room that answers the questions after acceptance. No hidden tiers and no
                invented features.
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
                  The whole point of the product in one checked file: what is here, what changed, how
                  confident we are and what is missing. Read the boundary in the Studio first; the
                  free output is a DRAFT reading. Order the pack when the boundary and window are right.
                </p>
                <div className="mt-7 flex flex-wrap gap-3">
                  <Link href="/app" className="btn btn-primary h-11 px-5 text-sm font-semibold">
                    Read your boundary
                    <ArrowUpRight className="h-4 w-4" />
                  </Link>
                  <Link href="/sample" className="btn btn-ghost h-11 px-5 text-sm font-semibold">
                    See a sample pack
                  </Link>
                  <Link href="/contact?plan=baseline-pack" className="btn btn-ghost h-11 px-5 text-sm font-semibold">
                    Order a Baseline Pack
                  </Link>
                </div>
                <p className="mt-4 text-[0.8125rem] leading-relaxed text-ink-3">
                  One boundary, one window. One revision round included. The paid pilot is the final
                  pack — no annual commitment and no “free pilot” runaround. Billing checkout is not
                  configured yet; orders and plan requests are handled through the contact form.
                </p>
              </div>

              <div className="rounded-2xl border border-rule bg-void p-6 sm:p-7">
                <p className="label">In every Baseline Pack</p>
                <ul className="mt-4 space-y-0">
                  {PACK_INCLUDES.map((line) => (
                    <li key={line} className="flex items-start gap-3 border-t border-rule py-3.5 text-[0.875rem] leading-relaxed text-ink-2">
                      <Check className="mt-1 h-4 w-4 shrink-0 text-signal" aria-hidden />
                      {line}
                    </li>
                  ))}
                </ul>
                <p className="mt-4 text-[0.75rem] leading-relaxed text-ink-3">
                  Not included: carbon, biodiversity or soil quantification, legal advice, certification
                  or independent assurance. Sources and CC-BY-4.0 licences are listed on the{' '}
                  <Link href="/sources" className="link">Sources &amp; licences</Link> page and in the
                  final manifest.
                </p>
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
                Re-reads, versions, reviewer notes, change digests and a reviewer link. Seats are
                editor seats — reviewer links are free and unlimited. Billed monthly or annually;
                annual is ten times the monthly price (two months free). Self-serve checkout is not
                configured yet — plan requests go through the contact form.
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
                      ${plan.monthly.toLocaleString()}
                      <span className="font-sans text-[0.8125rem] text-ink-3"> / month</span>
                    </p>
                    <p className="mt-2 text-[0.875rem] text-ink-2">
                      or <strong className="text-ink">${plan.annual.toLocaleString()} / year</strong>
                      <span className="text-ink-3"> · two months free</span>
                    </p>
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
                <Link href="/contact?plan=enterprise" className="btn btn-ghost mt-6 h-10 w-full px-4 text-[0.8125rem] font-semibold">
                  Request enterprise
                </Link>
              </article>
            </div>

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
                  Self-serve billing checkout and SSO/SAML. We will list each on this page when it
                  ships — not before. The 14-day trial gives you 10 sites and 1 seat; reads and exports
                  keep working if it ends.
                </p>
              </div>
            </div>

            <div className="mt-6 max-w-[760px]">
              <EnterpriseEnquiryForm />
            </div>
          </div>
        </section>

        <section className="border-b border-rule" aria-labelledby="compare-alternatives-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="grid gap-6 lg:grid-cols-[0.9fr_1.1fr] lg:items-end">
              <div>
                <p className="label">What you are actually comparing</p>
                <h2 id="compare-alternatives-heading" className="display display-md mt-3 max-w-[16ch] text-ink">
                  Three ways to get a baseline. <span className="mark">Choose the one that fits.</span>
                </h2>
              </div>
              <p className="text-[0.9375rem] leading-relaxed text-ink-2 lg:pb-1">
                A consultant brings local judgement and fieldwork; a specialist platform brings deeper
                carbon or enterprise analytics; GeoContextualize brings a fixed-scope reviewer-ready
                file and a room for the follow-up questions. Read the honest buyer&apos;s guide:{' '}
                <Link href="/library/how-to-choose-a-geospatial-evidence-vendor" className="link">how to choose a geospatial evidence vendor</Link>.
              </p>
            </div>
            <div className="mt-8 overflow-x-auto rounded-2xl border border-rule bg-surface">
              <table className="w-full min-w-[780px] border-collapse text-left">
                <caption className="sr-only">Comparison of consultant rebuild, specialist platform and GeoContextualize</caption>
                <thead>
                  <tr>
                    <th scope="col" className="label border-b border-rule px-5 py-4">Option</th>
                    <th scope="col" className="label border-b border-rule px-5 py-4">What you get</th>
                    <th scope="col" className="label border-b border-rule px-5 py-4">Price signal</th>
                    <th scope="col" className="label border-b border-rule px-5 py-4">Trade-off</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    [
                      'Consultant rebuild',
                      'Bespoke judgement, fieldwork, local context and a named professional accountable for the assessment.',
                      'Project fee, scope-driven; usually quoted per engagement.',
                      'Slower and not a persistent, versioned record unless they build one for you.',
                    ],
                    [
                      'Specialist carbon or nature platform',
                      'Deeper carbon, biomass, biodiversity or enterprise risk models and reporting.',
                      'Annual licence or quote; e.g. Space Intelligence screening from £7,000/year per country, or enterprise plans from Earth Blox / Sylvera / NatureAlpha.',
                      'Built for specialist science or enterprise portfolios; may not produce a fixed-scope reviewer handover for a single site.',
                    ],
                    [
                      'GeoContextualize',
                      'One boundary, one window: reviewer-ready Baseline Pack with sources, limits, manifest and reviewer link; Evidence Room for versions, notes and change digests.',
                      '$2,500 per site one-time; Evidence Room from $500/month. Free Studio reading marked DRAFT.',
                      'Not carbon/biodiversity quantification, certification or independent assurance. It does not replace a VVB or field team.',
                    ],
                  ].map(([option, gets, price, tradeoff]) => (
                    <tr key={option} className="border-b border-rule/70 last:border-b-0">
                      <th scope="row" className="px-5 py-4 text-left align-top text-[0.875rem] font-semibold text-ink">{option}</th>
                      <td className="px-5 py-4 align-top text-[0.8125rem] leading-relaxed text-ink-2">{gets}</td>
                      <td className="px-5 py-4 align-top text-[0.8125rem] leading-relaxed text-ink-2">{price}</td>
                      <td className="px-5 py-4 align-top text-[0.8125rem] leading-relaxed text-ink-2">{tradeoff}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 text-[0.75rem] leading-relaxed text-ink-3">
              Competitor price signals are public list prices or quote-only ranges checked in December 2026;
              they are not like-for-like. A specialist may be the better choice when you need carbon
              quantification, certified methodology alignment or enterprise-wide risk analytics.
            </p>
          </div>
        </section>

        <UncomfortableQuestions />
        <NotForBlock />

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
                you plainly. More answers in the <Link href="/faq" className="link">FAQ</Link> and{' '}
                <Link href="/library" className="link">Library</Link>.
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
