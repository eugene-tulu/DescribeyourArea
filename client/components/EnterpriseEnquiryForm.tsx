'use client';

import { useState } from 'react';

export function EnterpriseEnquiryForm() {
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
