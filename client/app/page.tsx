import Image from 'next/image';
import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'GeoContextualize — evidence a reviewer can trace',
  description:
    'Turn one project boundary and time window into a reviewer-ready environmental Baseline Pack from public satellite data — source, date, method and limit beside every number, with an evidence manifest and a versioned Evidence Room.',
  path: '/',
  ogTitle: 'Evidence a reviewer can trace.',
  ogDescription:
    'Reviewer-ready environmental evidence for land and nature projects. One boundary, one file, every number traceable.',
  ogKicker: 'GeoContextualize',
  ogVariant: 'home',
});

const SOURCES = ['Copernicus DEM GLO-30', 'Esri 10 m Land Cover', 'MODIS / Landsat / Sentinel-2', 'CHIRPS v3.0 / ERA5'];

const PACK_QUESTIONS = [
  {
    n: '01',
    title: 'What is here',
    body: 'Terrain, land cover, vegetation and rainfall — plain-language findings first, then the figures and their sources.',
  },
  {
    n: '02',
    title: 'What changed',
    body: 'Land-cover transitions and rainfall and vegetation against a stated normal for the same window.',
  },
  {
    n: '03',
    title: 'How confident we are',
    body: 'Each figure carries its source, date, resolution and method. Confidence stays in rows with reasons, never one score.',
  },
  {
    n: '04',
    title: 'What is missing',
    body: 'The gap is named, not hidden. Field observations join the same baseline and carry flags where they disagree.',
  },
];

const ROOM_POINTS = [
  { title: 'One link for the reviewer', body: 'The finding, sources, caveats and manifest in one read-only page. No call required.' },
  { title: 'Versioned by default', body: 'A re-read becomes a new version with a what-changed digest — not a replacement PDF.' },
  { title: 'Built for the next question', body: 'Reviewer notes, a review queue and field observations live beside the same baseline.' },
];

const SAMPLE_TRIO = [
  {
    id: 'greater-mara',
    label: 'Kenya · Greater Mara Ecosystem',
    title: 'Greater Mara',
    map: '/samples/greater-mara-dashboard.webp',
    stat: '8,076 km² · 80.3% rangeland · 10.1% change · 1,003 mm',
  },
  {
    id: 'eastern-cape',
    label: 'South Africa · Eastern Cape',
    title: 'O.R. Tambo',
    map: '/samples/eastern-cape-dashboard.webp',
    stat: '12,151 km² · 52.6% rangeland · 17.7% change · 905 mm',
  },
  {
    id: 'xingu',
    label: 'Brazil · Xingu basin',
    title: 'Brasil Novo',
    map: '/samples/xingu-dashboard.webp',
    stat: '6,390 km² · 67.8% trees · 7.6% change · 2,208 mm',
  },
];

const AUDIENCES = [
  {
    title: 'Project developers & land teams',
    line: 'Capital raise, credit issuance, land acquisition or verification — the file arrives ready to read.',
  },
  {
    title: 'MRV & ESG consultancies',
    line: 'Deliver a reviewer-ready baseline in days, with a manifest and a room behind it.',
  },
  {
    title: 'Funds, lenders & IC teams',
    line: 'Compare sites on one source-traced standard. Send one reviewer link instead of another questionnaire.',
  },
];

function HeroPreview() {
  return (
    <figure className="min-w-0">
      <div className="overflow-hidden rounded-2xl border border-rule bg-surface shadow-[0_28px_70px_-48px_rgba(26,33,29,0.55)]">
        <div className="relative aspect-[16/10] overflow-hidden border-b border-rule bg-void">
          <Image
            src="/samples/eastern-cape-dashboard.webp"
            alt="A GeoContextualize reviewer dashboard for O.R. Tambo in the Eastern Cape: 2023 land-cover map over satellite imagery, 12,151 square kilometres, 52.6 percent rangeland and 905 millimetres of CHIRPS rainfall"
            fill
            priority
            sizes="(max-width: 1024px) 100vw, 560px"
            className="object-cover object-top"
          />
        </div>
        <figcaption className="flex items-center justify-between gap-3 px-4 py-3 text-[0.75rem] text-ink-2">
          <span>Real reading · O.R. Tambo, South Africa · 12,151 km²</span>
          <Link href="/sample" className="font-semibold text-signal hover:underline">
            Open the sample
          </Link>
        </figcaption>
      </div>
      <p className="mt-2.5 text-[0.75rem] leading-relaxed text-ink-3">
        An actual reading, not a mock-up. Every number carries its source, date, resolution and limit.
      </p>
    </figure>
  );
}

export default function HomePage() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader />

      <main className="relative z-10">
        {/* Hero — one promise, one primary action. */}
        <section className="border-b border-rule bg-void">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 pb-12 pt-10 sm:px-8 lg:grid-cols-12 lg:gap-12 lg:items-center lg:pb-20 lg:pt-16">
            <div className="min-w-0 lg:col-span-7">
              <p className="label">Land &amp; nature projects · reviewer-ready evidence</p>
              <h1 className="display display-xl mt-4 max-w-[12ch] text-ink">
                Evidence a <span className="mark">reviewer</span> can trace.
              </h1>
              <p className="lede mt-6 max-w-[56ch]">
                One boundary and one time window in. A <strong className="font-semibold text-ink">Baseline Pack</strong> out —
                every number stamped with its source, date and limit, with an evidence manifest and a
                version-ready <strong className="font-semibold text-ink">Evidence Room</strong> for the questions that follow.
              </p>
              <div className="mt-8 flex flex-wrap items-center gap-x-7 gap-y-4">
                <Link href="/app" className="btn btn-primary h-12 px-6 text-sm font-semibold">
                  Read your boundary
                  <ArrowUpRight className="h-4 w-4" aria-hidden />
                </Link>
                <Link
                  href="/sample"
                  className="inline-flex items-center gap-1 text-sm font-semibold text-signal underline decoration-signal/30 underline-offset-4 hover:decoration-signal"
                >
                  See a real sample pack
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
                </Link>
              </div>
              <p className="mt-3 text-[0.8125rem] text-ink-3">
                Free to read one area · Baseline Pack $2,500 per site · Evidence Room from $500/month
              </p>

              <div className="mt-8 flex flex-wrap gap-x-6 gap-y-2 border-t border-rule pt-5 text-[0.75rem] text-ink-2">
                <span className="font-medium">PDF · CSV · JSON · manifest</span>
                <span>Source and limit beside every number</span>
                <span>Reviewer link · versions · change digest</span>
              </div>
            </div>

            <div className="lg:col-span-5">
              <HeroPreview />
            </div>
          </div>

          <div className="border-t border-rule bg-surface">
            <div className="mx-auto flex max-w-[1360px] flex-wrap items-center gap-x-5 gap-y-2 px-5 py-3.5 text-[0.75rem] text-ink-3 sm:px-8">
              <span className="font-medium text-ink-2">Built on public data</span>
              {SOURCES.map((source) => (
                <span key={source} className="inline-flex items-center gap-1.5">
                  <span aria-hidden className="h-1 w-1 rounded-full bg-signal/60" />
                  {source}
                </span>
              ))}
            </div>
          </div>
        </section>

        {/* The reframe — make the cost of the status quo visible. */}
        <section className="band-moss" aria-labelledby="evidence-trail-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="grid gap-10 lg:grid-cols-12 lg:gap-12">
              <div className="lg:col-span-5">
                <p className="label">The real cost</p>
                <h2 id="evidence-trail-heading" className="display display-lg mt-3 max-w-[11ch] text-[#F4F0E6]">
                  The expensive part is not the data.
                </h2>
                <p className="lede mt-5 max-w-[42ch] text-[#D5E0D8]">
                  It is the evidence trail. Scattered files, untraceable numbers and the same questions asked again —
                  that is where the weeks and the money go.
                </p>
              </div>

              <div className="flex flex-col justify-end lg:col-span-7">
                <dl className="grid gap-6 border-t border-[#4C725B] pt-7 sm:grid-cols-3">
                  <div>
                    <dt className="label text-[#B8C9BD]">Developer time</dt>
                    <dd className="mt-1 font-display text-5xl text-[#E8C98D]">60%</dd>
                    <p className="mt-2 text-sm leading-relaxed text-[#D5E0D8]">
                      spent managing duplicative data requests
                    </p>
                  </div>
                  <div>
                    <dt className="label text-[#B8C9BD]">Buyer due diligence</dt>
                    <dd className="mt-1 font-display text-5xl text-[#E8C98D]">18 mo</dd>
                    <p className="mt-2 text-sm leading-relaxed text-[#D5E0D8]">
                      can pass before a project is understood
                    </p>
                  </div>
                  <div>
                    <dt className="label text-[#B8C9BD]">Transaction cost</dt>
                    <dd className="mt-1 font-display text-5xl text-[#E8C98D]">$100k+</dd>
                    <p className="mt-2 text-sm leading-relaxed text-[#D5E0D8]">
                      data-related cost per project
                    </p>
                  </div>
                </dl>
                <p className="mt-5 text-[0.7rem] text-[#B8C9BD]">
                  Source: RMI, Carbon Crediting Data Framework, 2025.
                </p>
                <p className="mt-5 max-w-[52ch] text-[0.95rem] font-medium text-[#F4F0E6]">
                  We give you the filed answer: one traceable reading, one link, kept current in a room.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* What the pack answers. */}
        <section className="border-b border-rule bg-surface" aria-labelledby="pack-answers-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="max-w-[62ch]">
              <p className="label">The Baseline Pack</p>
              <h2 id="pack-answers-heading" className="display display-lg mt-3 text-ink">
                Four questions. One file. <span className="mark">No invented answers.</span>
              </h2>
            </div>
            <div className="mt-10 grid gap-px overflow-hidden rounded-2xl border border-rule bg-rule sm:grid-cols-2 lg:grid-cols-4">
              {PACK_QUESTIONS.map((item) => (
                <article key={item.n} className="bg-raised p-5 sm:p-6">
                  <p className="fig text-[0.6875rem] text-signal">{item.n}</p>
                  <h3 className="mt-3 font-display text-2xl leading-tight text-ink">{item.title}</h3>
                  <p className="mt-2 text-sm leading-relaxed text-ink-2">{item.body}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* The Evidence Room — the part that keeps the answer alive. */}
        <section className="border-b border-rule bg-void" aria-labelledby="room-heading">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-12 lg:gap-12">
            <div className="lg:col-span-5">
              <p className="label">The Evidence Room</p>
              <h2 id="room-heading" className="display display-lg mt-3 max-w-[12ch] text-ink">
                Acceptance is not the finish line.
              </h2>
              <p className="lede mt-5 max-w-[44ch]">
                It is the first follow-up. The room keeps the version, the reviewer link and the answer beside the
                original reading — so the next question does not become another rebuild.
              </p>
              <Link
                href="/workspace"
                className="mt-6 inline-flex items-center gap-1 text-sm font-semibold text-signal underline decoration-signal/30 underline-offset-4 hover:decoration-signal"
              >
                Open the Evidence Room
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
              </Link>
            </div>
            <ul className="grid gap-0 self-end border-t border-rule lg:col-span-7">
              {ROOM_POINTS.map((point, index) => (
                <li key={point.title} className="grid gap-2 border-b border-rule py-5 sm:grid-cols-[2.5rem_1fr]">
                  <span className="fig text-[0.6875rem] text-signal">{String(index + 1).padStart(2, '0')}</span>
                  <div>
                    <h3 className="text-[0.95rem] font-semibold text-ink">{point.title}</h3>
                    <p className="mt-1 text-sm leading-relaxed text-ink-2">{point.body}</p>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </section>

        {/* Real proof. */}
        <section className="border-b border-rule bg-surface" aria-labelledby="samples-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <p className="label">Sample packs</p>
                <h2 id="samples-heading" className="display display-lg mt-3 text-ink">
                  Three real readings. <span className="mark">Take them apart.</span>
                </h2>
              </div>
              <Link
                href="/sample"
                className="inline-flex items-center gap-1 text-sm font-semibold text-signal underline decoration-signal/30 underline-offset-4 hover:decoration-signal"
              >
                Open a sample
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
              </Link>
            </div>

            <div className="mt-9 grid gap-6 md:grid-cols-3">
              {SAMPLE_TRIO.map((sample) => (
                <Link key={sample.id} href="/sample" className="group block overflow-hidden rounded-2xl border border-rule bg-raised transition hover:border-line-2">
                  <div className="relative aspect-[4/3] overflow-hidden border-b border-rule bg-void">
                    <Image
                      src={sample.map}
                      alt={`GeoContextualize dashboard for ${sample.label}`}
                      fill
                      sizes="(max-width: 768px) 100vw, 420px"
                      className="object-cover object-top transition duration-500 group-hover:scale-[1.015]"
                    />
                  </div>
                  <div className="p-4">
                    <p className="label">{sample.label}</p>
                    <h3 className="mt-1 font-display text-2xl leading-tight text-ink">{sample.title}</h3>
                    <p className="mt-2 text-[0.75rem] leading-relaxed text-ink-2">{sample.stat}</p>
                  </div>
                </Link>
              ))}
            </div>
          </div>
        </section>

        {/* Who it is for. */}
        <section className="border-b border-rule bg-void" aria-labelledby="audience-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <p className="label">Who it is for</p>
            <h2 id="audience-heading" className="display display-lg mt-3 max-w-[14ch] text-ink">
              For the people who have to answer.
            </h2>
            <div className="mt-9 grid gap-px overflow-hidden rounded-2xl border border-rule bg-rule md:grid-cols-3">
              {AUDIENCES.map((audience) => (
                <article key={audience.title} className="bg-surface p-5 sm:p-6">
                  <h3 className="font-display text-2xl leading-tight text-ink">{audience.title}</h3>
                  <p className="mt-2 text-sm leading-relaxed text-ink-2">{audience.line}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* Price and next step. */}
        <section className="border-b border-rule bg-void" aria-labelledby="pricing-heading">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="grid gap-8 lg:grid-cols-12">
              <div className="lg:col-span-5">
                <p className="label">The offer</p>
                <h2 id="pricing-heading" className="display display-lg mt-3 max-w-[10ch] text-ink">
                  Start with one boundary.
                </h2>
                <p className="lede mt-5 max-w-[38ch]">
                  Read one area free. Pay for the human-checked pack when it is ready to travel under your name.
                </p>
              </div>
              <div className="lg:col-span-7">
                <div className="grid gap-px overflow-hidden rounded-2xl border border-rule bg-rule sm:grid-cols-3">
                  <div className="bg-raised p-5">
                    <p className="label">Read one area</p>
                    <p className="mt-2 font-display text-4xl leading-none text-ink">Free</p>
                    <p className="mt-3 text-sm leading-relaxed text-ink-2">One boundary, one window, one draft reading.</p>
                  </div>
                  <div className="bg-raised p-5">
                    <p className="label">Baseline Pack</p>
                    <p className="mt-2 font-display text-4xl leading-none text-ink">$2,500</p>
                    <p className="mt-1 text-[0.75rem] text-ink-3">per site</p>
                    <p className="mt-3 text-sm leading-relaxed text-ink-2">
                      Human-checked. PDF, CSV, JSON, manifest and reviewer link.
                    </p>
                  </div>
                  <div className="bg-raised p-5">
                    <p className="label">Evidence Room</p>
                    <p className="mt-2 font-display text-4xl leading-none text-ink">$500</p>
                    <p className="mt-1 text-[0.75rem] text-ink-3">per month</p>
                    <p className="mt-3 text-sm leading-relaxed text-ink-2">
                      Versions, notes, change digests and a reviewer link that stays current.
                    </p>
                  </div>
                </div>
                <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rule bg-surface px-4 py-3.5">
                  <p className="text-sm text-ink-2">
                    <strong className="font-semibold text-ink">Land acquisition team?</strong> Send one parcel boundary — a pilot land evidence pack returns in five working days.
                  </p>
                  <Link
                    href="/contact"
                    className="inline-flex shrink-0 items-center gap-1 text-sm font-semibold text-signal underline decoration-signal/30 underline-offset-4 hover:decoration-signal"
                  >
                    Talk to us
                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
                  </Link>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Close. */}
        <section className="bg-void">
          <div className="mx-auto grid max-w-[1360px] gap-8 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-12">
            <div className="lg:col-span-8">
              <p className="label">Begin</p>
              <h2 className="display display-lg mt-3 max-w-[16ch] text-ink">
                Give us a boundary. <span className="mark">See the file a reviewer gets.</span>
              </h2>
              <p className="lede mt-4 max-w-[50ch]">
                No account is needed to read one area. For a live site, a fund or a board paper, talk to us — we will
                tell you plainly whether this is the right evidence for the decision.
              </p>
              <div className="mt-7 flex flex-wrap items-center gap-x-7 gap-y-3">
                <Link href="/app" className="btn btn-primary h-12 px-6 text-sm font-semibold">
                  Read your boundary
                  <ArrowUpRight className="h-4 w-4" aria-hidden />
                </Link>
                <Link
                  href="/contact"
                  className="inline-flex items-center gap-1 text-sm font-semibold text-signal underline decoration-signal/30 underline-offset-4 hover:decoration-signal"
                >
                  Talk to us
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
                </Link>
                <a
                  href="/lead-magnet/reviewer-baseline-checklist.pdf"
                  target="_blank"
                  rel="noreferrer"
                  className="text-sm text-ink-2 underline decoration-rule underline-offset-4 hover:text-ink"
                >
                  Reviewer&apos;s checklist (PDF)
                </a>
              </div>
            </div>
            <div className="flex items-end lg:col-span-4">
              <p className="font-mono text-[0.6875rem] uppercase tracking-[0.1em] text-ink-3">
                Evidence, not a verdict.
              </p>
            </div>
          </div>
        </section>
      </main>

      <SiteFooter />
    </div>
  );
}
