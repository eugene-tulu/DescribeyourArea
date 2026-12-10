'use client';

import { useEffect, useState } from 'react';

const CONSENT_KEY = 'geocontext_analytics_consent';

/** A consent note that looks like part of the instrument.
 *
 * The first version rendered a full-width white banner on a dark page, with
 * slate and emerald buttons borrowed from another design system. It was the
 * first thing a reader saw and it read as a bolted-on widget. This is the same
 * choice, stated plainly, in the product's own materials and placed where it
 * does not cover the reading.
 */
export function ConsentGate() {
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    if (localStorage.getItem(CONSENT_KEY)) return;
    // Arrive after the first screen has spoken, not on top of it: a consent
    // card over the headline reads as a legal interruption, not an instrument.
    const timer = window.setTimeout(() => setVisible(true), 4000);
    return () => window.clearTimeout(timer);
  }, []);

  function decide(granted: boolean) {
    localStorage.setItem(CONSENT_KEY, granted ? 'granted' : 'denied');
    setVisible(false);
    if (granted) window.dispatchEvent(new Event('geocontext:analytics-consent'));
  }

  if (!visible) return null;
  return (
    <div
      role="dialog"
      aria-label="Analytics consent"
      data-print-hide
      className="fixed inset-x-4 bottom-4 z-[1200] sm:inset-x-auto sm:right-6 sm:bottom-6 sm:w-[24rem]"
    >
      <div className="rounded-xl border border-rule bg-raised/95 p-4 leading-relaxed text-ink-2 shadow-2xl shadow-black/40 backdrop-blur-xl">
        <p className="label text-signal">Analytics</p>
        <p className="mt-1.5 text-[0.8125rem] leading-relaxed text-ink-2">
          We use privacy-preserving product analytics. Area geometry, map URLs and
          invitation tokens are never sent. You can decline without losing any feature.
        </p>
        <div className="mt-3 flex items-center gap-2">
          <button type="button" onClick={() => decide(false)} className="btn btn-ghost h-8 px-3 text-[0.8125rem]">
            Decline
          </button>
          <button type="button" onClick={() => decide(true)} className="btn btn-primary h-8 px-3 text-[0.8125rem] font-semibold">
            Allow analytics
          </button>
        </div>
      </div>
    </div>
  );
}
