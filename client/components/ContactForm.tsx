'use client';

import { useEffect, useState } from 'react';
import { Check } from 'lucide-react';

export function ContactForm() {
  const [email, setEmail] = useState('');
  const [company, setCompany] = useState('');
  const [message, setMessage] = useState('');
  const [state, setState] = useState<'idle' | 'sending' | 'done' | 'error'>('idle');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const plan = new URLSearchParams(window.location.search).get('plan');
    if (plan) setMessage(`I'd like to start the ${plan[0].toUpperCase()}${plan.slice(1)} Evidence Room plan. Sites: ... Deadline: ...`);
  }, []);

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
          role: 'Contact',
          use_case: message.slice(0, 500),
          source: 'contact',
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
      <div className="rounded-2xl border border-signal/30 bg-signal/[0.05] p-6">
        <Check className="h-5 w-5 text-signal" aria-hidden />
        <p className="label mt-3 text-signal">Message received</p>
        <p className="mt-2 text-[0.9375rem] leading-relaxed text-ink-2">
          Thank you. We will reply to {email} — usually within one working day.
        </p>
      </div>
    );
  }

  return (
    <form onSubmit={submit} className="rounded-2xl border border-rule bg-surface p-6">
      <div className="grid gap-3 sm:grid-cols-2">
        <input
          type="email"
          required
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          placeholder="Work email"
          aria-label="Work email"
          className="h-11 rounded-lg border border-rule bg-void px-3 text-sm text-ink outline-none placeholder:text-ink-3 focus:border-signal"
        />
        <input
          type="text"
          value={company}
          onChange={(event) => setCompany(event.target.value)}
          placeholder="Organisation (optional)"
          aria-label="Organisation"
          className="h-11 rounded-lg border border-rule bg-void px-3 text-sm text-ink outline-none placeholder:text-ink-3 focus:border-signal"
        />
      </div>
      <textarea
        required
        value={message}
        onChange={(event) => setMessage(event.target.value)}
        placeholder="Where are your sites, what is the deadline, and what does your reviewer need?"
        aria-label="Message"
        rows={5}
        className="mt-3 w-full rounded-lg border border-rule bg-void px-3 py-2.5 text-sm leading-relaxed text-ink outline-none placeholder:text-ink-3 focus:border-signal"
      />
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button type="submit" disabled={state === 'sending'} className="btn btn-primary h-11 px-5 text-sm font-semibold">
          {state === 'sending' ? 'Sending…' : 'Send message'}
        </button>
        <span className="text-[0.75rem] text-ink-3">No newsletter. We use this to reply once.</span>
      </div>
      {error && <p className="mt-2 text-[0.75rem] text-bare">{error}</p>}
    </form>
  );
}
