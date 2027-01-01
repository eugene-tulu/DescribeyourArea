'use client';

import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { SiteHeader } from '@/components/SiteHeader';

type Site = {
  id: string; name: string; portfolio?: string | null; status?: string | null;
  review_status?: string | null; version?: number | null; updated_at?: string | null;
  area_ha?: number | null; terrain_type?: string | null;
  dominant_landcover?: string | null; dominant_landcover_pct?: number | null;
  ndvi_mean?: number | null; has_reading?: boolean;
};

export default function WorkspaceComparePage() {
  const base = useMemo(() => (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, ''), []);
  const [sites, setSites] = useState<Site[]>([]);
  const [state, setState] = useState<'loading' | 'ready' | 'signed-out' | 'error'>('loading');
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const response = await fetch(`${base}/v1/workspace/compare`, { credentials: 'include' });
        if (response.status === 401) {
          if (!cancelled) setState('signed-out');
          return;
        }
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail || 'Could not compare sites.');
        if (!cancelled) {
          setSites(body.sites || []);
          setState('ready');
        }
      } catch (caught) {
        if (!cancelled) {
          setError(caught instanceof Error ? caught.message : 'Could not load the comparison.');
          setState('error');
        }
      }
    })();
    return () => { cancelled = true; };
  }, [base]);

  return (
    <div className="min-h-screen bg-paper text-ink">
      <SiteHeader />
      <main className="mx-auto max-w-6xl px-6 py-12">
        <p className="label text-signal">Investment committee file</p>
        <h1 className="mt-2 font-display text-4xl">Compare your sites</h1>
        <p className="mt-3 max-w-2xl text-ink-2">
          One table across the portfolio: area, terrain, land cover, vegetation and review state.
          Each row is the same evidence pack your reviewer receives — no scoring, no verdict.
        </p>

        {state === 'loading' && <p className="mt-10 text-ink-3">Loading sites…</p>}
        {state === 'signed-out' && (
          <p className="mt-10 text-ink-2">
            <Link href="/workspace" className="underline">Sign in to your workspace</Link> to compare sites.
          </p>
        )}
        {state === 'error' && <p className="mt-10 text-stressed">{error}</p>}
        {state === 'ready' && sites.length === 0 && (
          <p className="mt-10 text-ink-3">No sites yet. Add a site in the workspace to compare it here.</p>
        )}
        {state === 'ready' && sites.length > 0 && (
          <div className="mt-8 overflow-x-auto border border-rule">
            <table className="w-full min-w-[900px] text-left text-sm">
              <thead>
                <tr className="border-b border-rule bg-surface text-ink-3">
                  <th className="px-4 py-3 font-medium">Site</th>
                  <th className="px-4 py-3 font-medium">Portfolio</th>
                  <th className="px-4 py-3 text-right font-medium">Area (ha)</th>
                  <th className="px-4 py-3 font-medium">Terrain</th>
                  <th className="px-4 py-3 font-medium">Dominant cover</th>
                  <th className="px-4 py-3 text-right font-medium">NDVI mean</th>
                  <th className="px-4 py-3 font-medium">Review</th>
                  <th className="px-4 py-3 text-right font-medium">Version</th>
                </tr>
              </thead>
              <tbody>
                {sites.map((site) => (
                  <tr key={site.id} className="border-b border-rule/60 last:border-0">
                    <td className="px-4 py-3 font-medium">{site.name}</td>
                    <td className="px-4 py-3 text-ink-2">{site.portfolio || '—'}</td>
                    <td className="px-4 py-3 text-right tabular-nums">{site.area_ha ?? '—'}</td>
                    <td className="px-4 py-3">{site.terrain_type || '—'}</td>
                    <td className="px-4 py-3">
                      {site.dominant_landcover ? `${site.dominant_landcover} (${site.dominant_landcover_pct ?? '—'}%)` : '—'}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums">
                      {typeof site.ndvi_mean === 'number' ? site.ndvi_mean.toFixed(2) : '—'}
                    </td>
                    <td className="px-4 py-3">{site.review_status || '—'}</td>
                    <td className="px-4 py-3 text-right tabular-nums">{site.version ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <p className="mt-6 text-xs text-ink-3">
          Site values are the same source-traced readings shown in each evidence pack. Blank cells mean no reading is attached yet.
        </p>
      </main>
    </div>
  );
}
