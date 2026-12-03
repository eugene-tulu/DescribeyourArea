'use client';

import Link from 'next/link';
import { useMemo, useRef, useState } from 'react';

interface PortfolioRow {
  id: string;
  name: string;
  status: 'waiting' | 'running' | 'done' | 'error';
  areaKm2?: number | null;
  rainfallMm?: number | null;
  rainfallAnomalyPct?: number | null;
  landcover?: string | null;
  landcoverPct?: number | null;
  ndvi?: number | null;
  changedPct?: number | null;
  message?: string | null;
}

interface Feature {
  type: 'Feature';
  properties?: Record<string, unknown>;
  geometry: unknown;
}

function fmt(value: number | null | undefined, digits = 1): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(value)
    : '—';
}

function isoDate(date: Date): string {
  return date.toISOString().slice(0, 10);
}

export default function PortfolioPage() {
  const [rows, setRows] = useState<PortfolioRow[]>([]);
  const [fileName, setFileName] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const features = useRef<Feature[]>([]);
  const input = useRef<HTMLInputElement | null>(null);

  const summary = useMemo(() => ({
    total: rows.length,
    done: rows.filter((row) => row.status === 'done').length,
    failed: rows.filter((row) => row.status === 'error').length,
  }), [rows]);

  async function onFile(file: File) {
    setError(null);
    try {
      const parsed = JSON.parse(await file.text()) as { type?: string; features?: Feature[] };
      const collection = parsed.type === 'FeatureCollection' ? parsed.features ?? [] : [];
      if (!collection.length) throw new Error('Upload a GeoJSON FeatureCollection with one feature per site.');
      features.current = collection.filter((feature) => feature?.geometry);
      if (!features.current.length) throw new Error('None of the features has a geometry.');
      setFileName(file.name);
      setRows(features.current.map((feature, index) => ({
        id: String(feature.properties?.id ?? index),
        name: String(feature.properties?.name ?? feature.properties?.Name ?? `Site ${index + 1}`),
        status: 'waiting',
      })));
    } catch (err) {
      setRows([]);
      features.current = [];
      setError(err instanceof Error ? err.message : 'Could not read that file.');
    }
  }

  async function analyse() {
    if (!features.current.length) {
      setError('Choose a GeoJSON file first.');
      return;
    }
    setRunning(true);
    setError(null);
    const base = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    const end = new Date();
    const start = new Date(end);
    start.setFullYear(start.getFullYear() - 1);
    const params = new URLSearchParams({
      include_ndvi: 'true',
      datasets: 'dem,landcover,landcover_history,ndvi,rainfall',
      window_start: isoDate(start),
      window_end: isoDate(end),
    });

    let next = 0;
    async function worker() {
      while (next < features.current.length) {
        const index = next++;
        const feature = features.current[index];
        setRows((current) => current.map((row, i) => i === index ? { ...row, status: 'running' } : row));
        try {
          const response = await fetch(`${base}/generate-context?${params.toString()}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              geojson: { type: 'Feature', properties: {}, geometry: feature.geometry },
              product: 'chirps',
            }),
          });
          const body = await response.json().catch(() => null);
          if (!response.ok) {
            throw new Error(body?.detail || `Read failed (${response.status})`);
          }
          const snap = body?.summary ?? {};
          const rain = snap.rainfall ?? {};
          const rowsRain = rain.series ?? [];
          const rainTotal = rowsRain.reduce((sum: number, item: { precip_mm?: number }) => sum + (item.precip_mm ?? 0), 0);
          const rainNormal = rowsRain.reduce((sum: number, item: { normal_mm?: number }) => sum + (item.normal_mm ?? 0), 0);
          const classes = snap.landcover?.classes ?? {};
          const top = Object.entries(classes).sort((a, b) => Number(b[1]) - Number(a[1]))[0];
          const change = snap.landcover_history?.change ?? {};
          setRows((current) => current.map((row, i) => i === index ? {
            ...row,
            status: 'done',
            areaKm2: snap.analysis?.bbox_area_km2 ?? null,
            rainfallMm: rowsRain.length ? rainTotal : null,
            rainfallAnomalyPct: rainNormal > 0 ? ((rainTotal - rainNormal) / rainNormal) * 100 : null,
            landcover: top ? String(top[0]) : null,
            landcoverPct: top ? Number(top[1]) : null,
            ndvi: snap.ndvi?.mean ?? null,
            changedPct: change?.status === 'ok' ? change.changed_pct : null,
          } : row));
        } catch (err) {
          setRows((current) => current.map((row, i) => i === index ? {
            ...row,
            status: 'error',
            message: err instanceof Error ? err.message : 'Read failed',
          } : row));
        }
      }
    }

    try {
      await Promise.all([worker(), worker()]);
    } finally {
      setRunning(false);
    }
  }

  function exportCsv() {
    const header = ['name', 'status', 'area_km2', 'rainfall_mm', 'rainfall_anomaly_pct', 'landcover', 'landcover_pct', 'ndvi', 'changed_pct', 'message'];
    const lines = [header.join(',')];
    for (const row of rows) {
      lines.push([
        row.name, row.status, row.areaKm2 ?? '', row.rainfallMm ?? '', row.rainfallAnomalyPct ?? '',
        row.landcover ?? '', row.landcoverPct ?? '', row.ndvi ?? '', row.changedPct ?? '', row.message ?? '',
      ].map((value) => `"${String(value).replaceAll('"', '""')}"`).join(','));
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'portfolio-readings.csv';
    anchor.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="min-h-screen bg-void text-ink">
      <header className="sticky top-0 z-50 border-b border-rule/60 bg-void/90 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1300px] items-center gap-4 px-5 py-3 sm:px-8">
          <Link href="/" className="text-sm font-semibold tracking-tight">GeoContextualize</Link>
          <Link href="/pricing" className="btn btn-ghost ml-auto h-8 px-3 text-[0.8125rem]">Pricing</Link>
          <Link href="/workspace" className="btn btn-ghost h-8 px-3 text-[0.8125rem]">Workspace</Link>
          <Link href="/app" className="btn btn-primary h-8 px-3 text-[0.8125rem]">Open the map</Link>
        </div>
      </header>
      <main className="mx-auto max-w-[1300px] px-5 py-10 sm:px-8">
        <p className="label text-ink-3">Portfolio</p>
        <h1 className="display display-md mt-2">Read a portfolio</h1>
        <p className="mt-3 max-w-[62ch] text-sm leading-relaxed text-ink-2">
          Upload a GeoJSON FeatureCollection with one feature per site. Each feature is read
          against the last 12 months. This is a screening pass: sites that exceed the quick-read
          limit are reported individually so they can be opened on the map.
        </p>

        <section className="mt-7 flex flex-wrap items-center gap-3 rounded-xl border border-rule bg-surface p-4">
          <input
            ref={input}
            type="file"
            accept=".geojson,.json,application/geo+json,application/json"
            className="hidden"
            onChange={(event) => { const file = event.target.files?.[0]; if (file) void onFile(file); }}
          />
          <button type="button" className="btn btn-ghost h-9 px-3" onClick={() => input.current?.click()}>
            Choose GeoJSON
          </button>
          <button
            type="button"
            className="btn btn-ghost h-9 px-3"
            onClick={async () => {
              const response = await fetch('/lead-magnet/sample-portfolio.geojson');
              const blob = await response.blob();
              await onFile(new File([blob], 'sample-portfolio.geojson', { type: 'application/geo+json' }));
            }}
          >
            Load sample
          </button>
          <span className="text-[0.8125rem] text-ink-3">{fileName ?? 'No file selected'}</span>
          <button type="button" className="btn btn-primary h-9 px-4" onClick={() => void analyse()} disabled={running || !rows.length}>
            {running ? 'Reading portfolio…' : 'Analyse portfolio'}
          </button>
          {rows.length > 0 && (
            <button type="button" className="btn btn-ghost h-9 px-3" onClick={exportCsv}>Download CSV</button>
          )}
          <span className="fig ml-auto text-[0.75rem] text-ink-3">
            {summary.done}/{summary.total} read{summary.failed ? ` · ${summary.failed} failed` : ''}
          </span>
        </section>

        {error && <p className="mt-4 rounded-lg border border-stressed/40 bg-stressed/10 p-3 text-sm text-stressed">{error}</p>}

        {rows.length > 0 && (
          <div className="mt-6 overflow-x-auto rounded-xl border border-rule">
            <table className="w-full min-w-[980px] text-left text-[0.8125rem]">
              <thead className="bg-surface text-[0.6875rem] uppercase tracking-[0.1em] text-ink-3">
                <tr>
                  <th className="px-3 py-2 font-medium">Site</th>
                  <th className="px-3 py-2 font-medium">Status</th>
                  <th className="px-3 py-2 text-right font-medium">Area</th>
                  <th className="px-3 py-2 text-right font-medium">Rain</th>
                  <th className="px-3 py-2 text-right font-medium">Anomaly</th>
                  <th className="px-3 py-2 font-medium">Land cover</th>
                  <th className="px-3 py-2 text-right font-medium">NDVI</th>
                  <th className="px-3 py-2 text-right font-medium">Changed</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.id + row.name} className="border-t border-rule/70">
                    <td className="px-3 py-2 text-ink">{row.name}</td>
                    <td className="px-3 py-2 text-ink-2">
                      {row.status === 'error' ? <span className="text-stressed" title={row.message ?? ''}>failed</span> : row.status}
                    </td>
                    <td className="fig px-3 py-2 text-right text-ink-2">{row.areaKm2 != null ? `${fmt(row.areaKm2, 1)} km²` : '—'}</td>
                    <td className="fig px-3 py-2 text-right text-ink-2">{row.rainfallMm != null ? `${fmt(row.rainfallMm, 0)} mm` : '—'}</td>
                    <td className="fig px-3 py-2 text-right text-ink-2">{row.rainfallAnomalyPct != null ? `${row.rainfallAnomalyPct > 0 ? '+' : ''}${fmt(row.rainfallAnomalyPct, 1)}%` : '—'}</td>
                    <td className="px-3 py-2 text-ink-2">{row.landcover ?? '—'}{row.landcoverPct != null ? ` · ${fmt(row.landcoverPct, 1)}%` : ''}</td>
                    <td className="fig px-3 py-2 text-right text-ink-2">{row.ndvi != null ? fmt(row.ndvi, 2) : '—'}</td>
                    <td className="fig px-3 py-2 text-right text-ink-2">{row.changedPct != null ? `${fmt(row.changedPct, 1)}%` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </main>
    </div>
  );
}
