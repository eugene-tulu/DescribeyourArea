'use client';

import { useState } from 'react';

const USE_CASES = [
  'Raising capital',
  'Applying for a loan or credit',
  'Preparing for verification or issuance',
  'Investor or lender due diligence',
  'Internal planning / other',
];

interface LeadMagnetCardProps {
  source?: string;
  compact?: boolean;
}

const CHECKLIST_PDF = '/lead-magnet/reviewer-baseline-checklist.pdf';

export default function LeadMagnetCard({ source = 'checklist', compact = false }: LeadMagnetCardProps) {
  const [email, setEmail] = useState('');
  const [company, setCompany] = useState('');
  const [useCase, setUseCase] = useState(USE_CASES[0]);
  const [state, setState] = useState<'idle' | 'sending' | 'done' | 'error'>('idle');
  const [error, setError] = useState<string | null>(null);
  const [download, setDownload] = useState<string | null>(null);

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
          use_case: useCase,
          source,
        }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not save your email.');
      setDownload(body?.download_url ?? CHECKLIST_PDF);
      setState('done');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save your email.');
      setState('error');
    }
  }

  return (
    <div className={`rounded-2xl border border-signal/30 bg-signal/[0.06] ${compact ? 'p-4' : 'p-5 sm:p-6'}`}>
      <p className="label text-signal">Free field guide</p>
      <h2 className={`mt-1.5 font-semibold tracking-tight text-ink ${compact ? 'text-lg' : 'text-xl'}`}>
        The Reviewer&apos;s Baseline Checklist
      </h2>
      <p className="mt-2 max-w-[58ch] text-sm leading-relaxed text-ink-2">
        12 questions and evidence checks before you raise, borrow, or verify a
        conservation project — plus a site brief, evidence checklist, and red flags.
      </p>
      {state === 'done' ? (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <a
            href={download ?? CHECKLIST_PDF}
            download
            className="btn btn-primary h-9 px-4 text-[0.8125rem]"
          >
            Download the checklist (PDF)
          </a>
          <a
            href={CHECKLIST_PDF}
            target="_blank"
            rel="noreferrer"
            className="text-[0.75rem] text-ink-3 underline"
          >
            Preview
          </a>
          <span className="text-[0.75rem] text-ink-3">Sent to {email}</span>
        </div>
      ) : (
        <form onSubmit={submit} className="mt-4 grid gap-2 sm:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)_auto]">
          <input
            type="email"
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            placeholder="Work email"
            aria-label="Work email"
            className="h-9 rounded-lg border border-rule bg-void/70 px-3 text-[0.8125rem] text-ink outline-none placeholder:text-ink-3 focus:border-signal"
          />
          <input
            type="text"
            value={company}
            onChange={(event) => setCompany(event.target.value)}
            placeholder="Organisation (optional)"
            aria-label="Organisation"
            className="h-9 rounded-lg border border-rule bg-void/70 px-3 text-[0.8125rem] text-ink outline-none placeholder:text-ink-3 focus:border-signal"
          />
          <select
            value={useCase}
            onChange={(event) => setUseCase(event.target.value)}
            aria-label="What are you preparing for?"
            className="h-9 rounded-lg border border-rule bg-void/70 px-2 text-[0.8125rem] text-ink outline-none focus:border-signal"
          >
            {USE_CASES.map((option) => <option key={option} value={option}>{option}</option>)}
          </select>
          <button
            type="submit"
            disabled={state === 'sending'}
            className="btn btn-primary h-9 px-4 text-[0.8125rem] font-semibold sm:col-span-2"
          >
            {state === 'sending' ? 'Sending…' : 'Send the checklist'}
          </button>
          {error && <p className="text-[0.75rem] text-bare sm:col-span-3">{error}</p>}
          <p className="text-[0.6875rem] text-ink-3 sm:col-span-3">
            We use your email to send the checklist and occasional product notes. No spam; unsubscribe any time.
          </p>
          <p className="text-[0.6875rem] sm:col-span-3">
            <a href={CHECKLIST_PDF} target="_blank" rel="noreferrer" className="underline">
              Preview the checklist (PDF)
            </a>
          </p>
        </form>
      )}
    </div>
  );
}