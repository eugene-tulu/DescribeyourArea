import Link from 'next/link';
import { ArrowUpRight, X } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { NotForBlock } from '@/components/NotForBlock';
import { UncomfortableQuestions } from '@/components/UncomfortableQuestions';
import { CopyBlock } from '@/components/CopyBlock';
import { breadcrumbJsonLd, faqJsonLd, pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Pitch it without us — the whole argument in one screen',
  description:
    'The GeoContextualize argument, copy blocks, reviewer questions, honest limits and what not to say — written so a colleague, lender or reviewer can understand it without a call.',
  path: '/pitch',
  ogTitle: 'Pitch it without us',
  ogDescription: 'The whole argument in one screen: the trigger, the evidence, the limits and the room after acceptance.',
  ogKicker: 'Pitch',
});

const PITCH_30 =
  'When a capital raise, loan, verification or disclosure deadline arrives, someone has to prove what a site looked like, what changed and how confident we are. GeoContextualize turns one boundary and one window into a reviewer-ready baseline pack — every figure traced to a source, with the gaps stated plainly. And because acceptance is only the first question, the pack lives in an Evidence Room with versions, notes and a change digest. It is not a certification. It is the evidence file that makes the next review faster.';

const PITCH_ONE =
  'One boundary, one window, one source-traced baseline pack your reviewer can follow — and keep asking questions against.';

const PITCH_EMAIL = `Subject: Baseline evidence for [Site] — reviewer-ready

Hi [Name],

Here is the baseline pack for [Site] covering [window]. It records what is there, what changed, how confident the evidence is, and what is missing. Every figure carries a source, date and method, and the pack includes a manifest so the reading can be checked later.

It is not a certification or a replacement for field verification. It is the evidence file that should make your review and our next conversation faster.

Reviewer link: [link]

The PDF, CSV, JSON and manifest are attached. If you have a question about a figure, the room has the version, source and caveat beside it — reply with the question and I'll answer from the file.

[Your name]`;

const QUESTIONS = [
  {
    q: 'Is this a certification?',
    a: 'No. It is source-traced baseline and change evidence. VVBs, consultants and field teams still verify. What changes is how quickly you can answer their questions.',
  },
  {
    q: 'Why not just use a GIS consultant?',
    a: 'You can, and many teams do. A consultant gives you judgment and context. GeoContextualize gives you a repeatable pack in days with a manifest and a living room — and consultancies can use it to deliver more sites without lowering their standard.',
  },
  {
    q: 'What happens after the baseline is accepted?',
    a: 'That is the problem we built for. The reviewer asks about an assumption, the next period arrives, the boundary changes. The pack lives in the Evidence Room with versions, notes, reviewer links and a change digest, so you answer from the file instead of rebuilding it.',
  },
  {
    q: 'What does it cost?',
    a: '$2,500 per site for the Baseline Pack: one boundary, one window, all five sources, field-data enrichment, PDF/JSON/CSV/manifest, reviewer link and one revision round. The Evidence Room is $500/month for 10 sites or $1,500/month for 100 sites with 5 seats and API access. Annual billing is two months free. Read an area first; order the pack when the boundary and window are right.',
  },
  {
    q: 'Who owns the evidence?',
    a: 'You do. The boundary, readings and observations stay yours; everything exports as PDF, CSV, JSON and a manifest. Public sources are cited so anyone can check them.',
  },
  {
    q: 'Does it replace our field team, verifier or lawyer?',
    a: 'No. It joins field observations to the same baseline and makes the evidence legible. It is not legal advice, a compliance verdict or independent assurance.',
  },
  {
    q: 'Can you prove that confidence score?',
    a: 'We do not sell a black-box confidence number. Each figure shows its source, date, resolution, method, caveats and what is missing. The manifest pins the boundary, summary and sources so the reading can be reproduced.',
  },
  {
    q: 'Is the free reading the same as the $2,500 Baseline Pack?',
    a: 'No. A free Studio reading is a DRAFT: the PDF is stamped DRAFT READING — not a reviewed Baseline Pack, the manifest carries status “draft” and no reviewer link is issued. The $2,500 Baseline Pack is a human-checked final pack with final manifest/PDF, one revision round, a reviewer link and Evidence Room onboarding.',
  },
  {
    q: 'What is it not?',
    a: 'Not a certification. Not legal advice. Not a field verification. Not a compliance verdict. Not a replacement for a VVB or consultant. Saying so is part of why the pack can be trusted.',
  },
];

const ASK_REVIEWER = [
  'What decision does this evidence need to support? (raise, loan, issuance, verification, disclosure)',
  'Which boundary, date and period do you expect — so the window and outline are not rebuilt later?',
  'What would you need to see to accept the number? (source, method, caveat, field check — point them to that row in the pack)',
];

const IN_A_BREATH = [
  ['The pack', 'What is here, what changed, how confident, what is missing — source-traced.'],
  ['The room', 'Versions, notes, reviewer link, change digest — the evidence stays answerable.'],
  ['The boundary', 'One site, one window, one price.'],
  ['The standard', 'Source-traced evidence a reviewer can follow.'],
  ['The limit', 'Evidence, not certification. If there is no deadline, wait.'],
];

const DO_NOT_SAY = [
  'AI-powered geospatial intelligence platform',
  'Certified / compliance-ready / verifier-approved',
  'Replaces your consultant / verifier / field team',
  'Unlimited insights',
  'Free pilot (the Baseline Pack is the paid pilot; reading one area is free)',
];

export default function PitchPage() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd
        data={[
          faqJsonLd(QUESTIONS.map((item) => ({ q: item.q, a: item.a }))),
          breadcrumbJsonLd([
            { name: 'Home', path: '/' },
            { name: 'Pitch it without us', path: '/pitch' },
          ]),
        ]}
        id="pitch-jsonld"
      />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1360px] px-5 pb-14 pt-12 sm:px-8 sm:pb-20 sm:pt-16">
            <p className="label text-signal">Pitch it without us</p>
            <div className="mt-6 grid gap-8 lg:grid-cols-[1.05fr_0.95fr] lg:items-end">
              <h1 className="display display-lg max-w-[13ch] text-ink">
                The whole argument, in <span className="mark">one screen.</span>
              </h1>
              <p className="lede lg:pb-2">
                Send this page to a colleague, a lender or a reviewer. It is what we would say if we
                were in the room — in your voice, without the superlatives, and with the limits left in.
                The reasoning behind it is in the <Link href="/library" className="link">Library</Link>.
              </p>
            </div>
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[0.85fr_1.15fr] lg:gap-16">
            <div>
              <p className="label">The 30-second version</p>
              <h2 className="display display-md mt-3 max-w-[11ch] text-ink">
                Say it once. <span className="mark">Say it plainly.</span>
              </h2>
              <p className="mt-5 text-[0.9375rem] leading-relaxed text-ink-2">
                Lead with the trigger, name the evidence, state the limit, end with the room. Do not
                add adjectives; the pack does the persuading.
              </p>
            </div>
            <div className="space-y-5">
              <CopyBlock label="30 seconds · spoken or pasted" text={PITCH_30} />
              <CopyBlock label="One line" text={PITCH_ONE} />
            </div>
          </div>
        </section>

        <section className="border-b border-rule">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[0.85fr_1.15fr] lg:gap-16">
            <div>
              <p className="label">The email with the pack</p>
              <h2 className="display display-md mt-3 max-w-[12ch] text-ink">
                Let the file <span className="mark">do the talking.</span>
              </h2>
              <p className="mt-5 text-[0.9375rem] leading-relaxed text-ink-2">
                This is the note a developer, consultancy or platform can send with the reviewer link
                and exports. Replace the bracketed fields; keep the honesty.
              </p>
            </div>
            <CopyBlock label="Email · copy and fill the brackets" text={PITCH_EMAIL} />
          </div>
        </section>

        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
            <div className="grid gap-6 lg:grid-cols-[1fr_0.8fr] lg:items-end">
              <div>
                <p className="label">If they ask</p>
                <h2 className="display display-md mt-3 text-ink">
                  Nine questions. <span className="mark">Short answers.</span>
                </h2>
              </div>
              <p className="text-[0.9375rem] leading-relaxed text-ink-2 lg:pb-1">
                The questions a reviewer, lender or board member actually asks — answered the same way
                every time, by anyone on the team.
              </p>
            </div>
            <div className="mt-10 grid gap-x-12 border-t-2 border-line-2 md:grid-cols-2">
              {QUESTIONS.map((item) => (
                <article key={item.q} className="border-b border-rule py-6">
                  <h3 className="text-[1rem] font-semibold tracking-[-0.01em] text-ink">{item.q}</h3>
                  <p className="mt-2 text-[0.875rem] leading-relaxed text-ink-2">{item.a}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section className="border-b border-rule">
          <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[0.95fr_1.05fr] lg:gap-16">
            <div>
              <p className="label">Before you send</p>
              <h2 className="display display-md mt-3 max-w-[12ch] text-ink">
                Three questions for the <span className="mark">reviewer.</span>
              </h2>
              <p className="mt-5 text-[0.9375rem] leading-relaxed text-ink-2">
                Ask these before the pack is built — then point the reviewer to the row that answers
                them. It turns a vague request into a scoped boundary and window.
              </p>
              <ol className="mt-7 space-y-0 border-t-2 border-line-2">
                {ASK_REVIEWER.map((line, index) => (
                  <li key={line} className="grid grid-cols-[2.5rem_1fr] gap-4 border-b border-rule py-5">
                    <span className="fig text-[0.75rem] text-signal">{String(index + 1).padStart(2, '0')}</span>
                    <span className="text-[0.9375rem] leading-relaxed text-ink-2">{line}</span>
                  </li>
                ))}
              </ol>
            </div>

            <div className="space-y-5">
              <div className="rounded-2xl border border-rule bg-surface p-6">
                <p className="label">How to describe it in one breath</p>
                <dl className="mt-4 space-y-0">
                  {IN_A_BREATH.map(([term, line]) => (
                    <div key={term} className="grid gap-1 border-t border-rule py-3.5 sm:grid-cols-[7.5rem_1fr] sm:gap-4">
                      <dt className="text-[0.8125rem] font-semibold text-ink">{term}</dt>
                      <dd className="text-[0.8125rem] leading-relaxed text-ink-2">{line}</dd>
                    </div>
                  ))}
                </dl>
              </div>

              <div className="rounded-2xl border border-rule bg-surface p-6">
                <p className="label">What not to say</p>
                <ul className="mt-4 space-y-2.5">
                  {DO_NOT_SAY.map((line) => (
                    <li key={line} className="flex items-start gap-2.5 text-[0.875rem] leading-relaxed text-ink-2">
                      <X className="mt-1 h-3.5 w-3.5 shrink-0 text-caution" aria-hidden />
                      {line}
                    </li>
                  ))}
                </ul>
                <p className="mt-4 border-t border-rule pt-3 text-[0.75rem] leading-relaxed text-ink-3">
                  If you would not say it to a lender across a table, do not say it here.
                </p>
              </div>
            </div>
          </div>
        </section>

        <UncomfortableQuestions />
        <NotForBlock />

        <section className="band-moss">
          <div className="mx-auto flex max-w-[1360px] flex-col items-start justify-between gap-6 px-5 py-14 sm:flex-row sm:items-end sm:px-8 sm:py-16">
            <div>
              <p className="label">Show them, don&apos;t tell them</p>
              <h2 className="display display-md mt-3 max-w-[16ch] text-[#F4F0E6]">
                Send the sample. Then read <span className="mark">their boundary.</span>
              </h2>
            </div>
            <div className="flex flex-wrap gap-3">
              <Link href="/sample" className="btn btn-paper h-11 px-5 text-sm font-semibold">
                Open the sample pack
                <ArrowUpRight className="h-4 w-4" />
              </Link>
              <Link href="/app" className="btn btn-paper-ghost h-11 px-5 text-sm font-semibold">
                Read a boundary
              </Link>
            </div>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
