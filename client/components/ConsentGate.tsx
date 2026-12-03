'use client';

import { useEffect, useState } from 'react';

const CONSENT_KEY = 'geocontext_analytics_consent';

export function ConsentGate() {
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    setVisible(!localStorage.getItem(CONSENT_KEY));
  }, []);

  function decide(granted: boolean) {
    localStorage.setItem(CONSENT_KEY, granted ? 'granted' : 'denied');
    setVisible(false);
    if (granted) window.dispatchEvent(new Event('geocontext:analytics-consent'));
  }

  if (!visible) return null;
  return (
    <div className="fixed inset-x-0 bottom-0 z-50 border-t border-slate-200 bg-white/95 p-4 shadow-lg backdrop-blur">
      <div className="mx-auto flex max-w-4xl flex-wrap items-center gap-3 text-sm text-slate-700">
        <p className="flex-1">
          We use privacy-preserving product analytics. Area geometry, map URLs and
          invitation tokens are never sent; you can decline without losing any feature.
        </p>
        <button
          type="button"
          onClick={() => decide(false)}
          className="rounded-md border border-slate-300 px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-50"
        >
          Decline
        </button>
        <button
          type="button"
          onClick={() => decide(true)}
          className="rounded-md bg-emerald-700 px-3 py-1.5 font-medium text-white hover:bg-emerald-800"
        >
          Allow analytics
        </button>
      </div>
    </div>
  );
}
