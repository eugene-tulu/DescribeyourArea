'use client';

import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface CopyBlockProps {
  label: string;
  text: string;
}

export function CopyBlock({ label, text }: CopyBlockProps) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="rounded-2xl border border-rule bg-surface">
      <div className="flex items-center justify-between gap-3 border-b border-rule px-4 py-3 sm:px-5">
        <p className="label">{label}</p>
        <button
          type="button"
          onClick={() => void copy()}
          className="btn btn-ghost h-8 px-3 text-[0.75rem] font-semibold"
        >
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <div className="whitespace-pre-wrap px-4 py-4 text-[0.9375rem] leading-relaxed text-ink-2 sm:px-5">
        {text}
      </div>
    </div>
  );
}
