import posthog from 'posthog-js';
import type { CaptureResult } from 'posthog-js';

const projectToken = process.env.NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN;
export const CONSENT_KEY = 'geocontext_analytics_consent';

/**
 * Strip location data from every event PostHog sends.
 *
 * The manual $pageview below already used only the pathname, but the SDK's
 * defaults attach $current_url and $session_entry_url to each event. Those
 * carry the full href, including ?area=<GeoJSON> and ?invite=<token>, which
 * disclosed tenant boundaries and single-use invitation secrets to a third
 * party. before_send is the one place that catches both the automatic and the
 * manual properties, so it is where the policy is enforced.
 */
function scrubEvent(event: CaptureResult): CaptureResult | null {
  const properties = (event.properties || {}) as Record<string, unknown>;
  if (typeof properties.$snapshot === 'object') return null; // no replay payloads
  for (const key of Object.keys(properties)) {
    const value = properties[key];
    if (typeof value !== 'string') continue;
    if (!/url|referrer/i.test(key)) continue;
    try {
      const parsed = new URL(value, window.location.origin);
      properties[key] = `${parsed.origin}${parsed.pathname}`;
    } catch {
      properties[key] = window.location.pathname;
    }
  }
  delete properties.$session_entry_url;
  return event;
}

function capturePageview() {
  posthog.capture('$pageview', {
    $current_url: `${window.location.origin}${window.location.pathname}`,
  });
}

let started = false;

function start() {
  if (started || !projectToken) return;
  started = true;
  posthog.init(projectToken, {
    api_host: process.env.NEXT_PUBLIC_POSTHOG_HOST || 'https://us.i.posthog.com',
    defaults: '2026-05-30',
    capture_pageview: false,
    capture_pageleave: false,
    autocapture: false,
    // Replay is a remote toggle away in the project settings; pin it off and
    // mask everything if a future operator turns it on anyway.
    disable_session_recording: true,
    session_recording: { maskAllInputs: true, maskTextSelector: '*' },
    respect_dnt: true,
    before_send: scrubEvent,
    person_profiles: 'identified_only',
  });
  capturePageview();
}

if (typeof window !== 'undefined') {
  if (localStorage.getItem(CONSENT_KEY) === 'granted') start();
  window.addEventListener('geocontext:analytics-consent', start);
}

/** Next.js App Router hook for client navigation, with query parameters removed. */
export function onRouterTransitionStart(url: string) {
  if (!projectToken || !started || typeof window === 'undefined') return;
  const pathname = new URL(url, window.location.origin).pathname;
  posthog.capture('$pageview', {
    $current_url: `${window.location.origin}${pathname}`,
  });
}
