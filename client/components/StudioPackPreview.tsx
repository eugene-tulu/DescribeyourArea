'use client';

import { useEffect, useMemo, useState } from 'react';
import { Check, FileJson, FileSpreadsheet, FileText, Link2, Loader2, X } from 'lucide-react';
import type { GeoJsonObject } from 'geojson';
import { buildSeriesCsv } from '@/lib/exportCsv';
import Link from 'next/link';
import { buildEvidenceManifest } from '@/lib/manifest';
import {
  buildFindings, formatArea, formatNumber, isOk, landcoverEntries, rainfallTotals,
  type ClimateVegSeries, type Summary,
} from '@/lib/studio';
import { LANDCOVER_LABELS } from '@/lib/landcover';
import type { EnrichedObservation, Observation } from '@/lib/observations';

interface StudioPackPreviewProps {
  open: boolean;
  onClose: () => void;
  summary: Summary;
  windowStart: string;
  windowEnd: string;
  areaKm2: number | null;
  location: string;
  rainProduct: 'rainfall' | 'chirps';
  activeCacheKey: string | null;
  vegetation: ClimateVegSeries | null;
  fieldObservations: Observation[];
  fieldRows: EnrichedObservation[];
  fieldFileName: string | null;
  aoiGeojson: GeoJsonObject | null;
}

function downloadBlob(filename: string, content: BlobPart, type: string) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function StudioPackPreview({
  open,
  onClose,
  summary,
  windowStart,
  windowEnd,
  areaKm2,
  location,
  rainProduct,
  activeCacheKey,
  vegetation,
  fieldObservations,
  fieldRows,
  fieldFileName,
  aoiGeojson,
}: StudioPackPreviewProps) {
  const [orderOpen, setOrderOpen] = useState(false);
  const [pdfBusy, setPdfBusy] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);
  const records = fieldRows.length ? fieldRows : fieldObservations;
  const [email, setEmail] = useState('');
  const [company, setCompany] = useState('');
  const [orderState, setOrderState] = useState<'idle' | 'sending' | 'done' | 'error'>('idle');
  const [orderError, setOrderError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = previous;
    };
  }, [open, onClose]);

  const findings = useMemo(
    () => buildFindings({ summary, fieldCount: records.length, fieldFileName }),
    [summary, records.length, fieldFileName],
  );

  if (!open) return null;

  const dem = summary.dem;
  const lc = summary.landcover;
  const change = summary.landcover_history?.change;
  const ndvi = summary.ndvi;
  const rain = summary.rainfall;
  const lcEntries = lc && isOk(lc) ? landcoverEntries(lc) : [];
  const topClass = lcEntries[0];
  const totals = rain && isOk(rain) ? rainfallTotals(rain) : null;
  const pdfReady = Boolean(activeCacheKey && rain && isOk(rain));
  const backendBase = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');

  const figures = [
    { label: 'Area', value: formatArea(areaKm2) },
    {
      label: 'Elevation',
      value: dem && isOk(dem) && dem.mean != null ? `${formatNumber(dem.mean, 0)} m` : '—',
    },
    {
      label: 'Land cover',
      value: topClass ? `${formatNumber(topClass[1], 1)}% ${(LANDCOVER_LABELS[topClass[0]] || topClass[0]).toLowerCase()}` : '—',
    },
    {
      label: 'Class changed',
      value: change && change.status === 'ok' ? `${formatNumber(change.changed_pct, 1)}%` : '—',
    },
    {
      label: 'Mean NDVI',
      value: ndvi && isOk(ndvi) && ndvi.mean != null ? formatNumber(ndvi.mean, 2) : '—',
    },
    {
      label: 'Rainfall',
      value: totals && totals.months > 0 ? `${formatNumber(totals.total, 0)} mm` : '—',
    },
  ];

  function downloadCsv() {
    const csv = buildSeriesCsv({
      areaId: activeCacheKey,
      windowStart,
      windowEnd,
      generatedAt: new Date().toISOString(),
      rainfall: rain
        ? {
            product: rain.product ?? rainProduct,
            source: rain.evidence?.source ?? rain.source ?? null,
            doi: rain.evidence?.doi ?? null,
            resolution_km: rain.resolution_km ?? null,
            series: (rain.series ?? []) as never,
          }
        : null,
      vegetation: ndvi
        ? {
            source: ndvi.evidence?.source ?? ndvi.sensor?.label ?? null,
            doi: ndvi.evidence?.doi ?? null,
            resolution_km: (ndvi.resolution_m ?? null) != null ? Number(ndvi.resolution_m) / 1000 : null,
            series: (vegetation?.series ?? []) as never,
          }
        : null,
    });
    downloadBlob(`geocontextualize-${(location || 'site').toLowerCase().replace(/[^a-z0-9]+/g, '-')}-series.csv`, csv, 'text/csv;charset=utf-8');
  }

  function downloadJson() {
    const payload = {
      schema: 'geocontext.baseline-reading.v1',
      generated_at: new Date().toISOString(),
      site: {
        label: location || 'Selected boundary',
        window: { start: windowStart, end: windowEnd },
        area_km2: areaKm2,
        boundary: aoiGeojson,
      },
      summary,
      field_observations: {
        file_name: fieldFileName,
        count: records.length,
        observations: records,
      },
      status: 'draft',
      limits: 'DRAFT READING — not a reviewed Baseline Pack. Source-traced baseline and change evidence; not a certification, compliance verdict, legal advice or field verification.',
    };
    downloadBlob(`geocontextualize-${(location || 'site').toLowerCase().replace(/[^a-z0-9]+/g, '-')}-reading.json`, JSON.stringify(payload, null, 2), 'application/json');
  }

  async function downloadManifest() {
    const manifest = await buildEvidenceManifest({
      summary: summary as unknown as Record<string, unknown>,
      geojson: aoiGeojson,
      quality: summary.confidence,
      cacheKey: activeCacheKey,
      windowStart,
      windowEnd,
      datasets: summary.analysis?.datasets,
      appVersion: summary.analysis?.app_version ?? null,
      observations: records as unknown[],
      fieldFileName,
      status: 'draft',
    });
    downloadBlob(`geocontextualize-${(location || 'site').toLowerCase().replace(/[^a-z0-9]+/g, '-')}-manifest.json`, JSON.stringify(manifest, null, 2), 'application/json');
  }

  async function downloadPdf() {
    setPdfBusy(true);
    setPdfError(null);
    try {
      const response = await fetch(`${backendBase}/v1/report`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          summary,
          geometry: aoiGeojson,
          records,
          file_name: fieldFileName,
          label: location || 'Selected boundary',
          window_start: windowStart,
          window_end: windowEnd,
          cache_key: activeCacheKey,
          product: rain?.product ?? rainProduct,
          vegetation_series: vegetation,
          app_version: summary.analysis?.app_version ?? null,
        }),
      });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        throw new Error(body?.detail || 'The PDF could not be generated. Try again.');
      }
      const blob = await response.blob();
      downloadBlob(`geocontextualize-${(location || 'site').toLowerCase().replace(/[^a-z0-9]+/g, '-')}-draft.pdf`, blob, 'application/pdf');
    } catch (caught) {
      setPdfError(caught instanceof Error ? caught.message : 'The PDF could not be generated.');
    } finally {
      setPdfBusy(false);
    }
  }

  async function submitOrder(event: React.FormEvent) {
    event.preventDefault();
    setOrderState('sending');
    setOrderError(null);
    try {
      const response = await fetch(`${backendBase}/v1/leads`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email,
          company: company || undefined,
          role: 'Baseline pack order',
          use_case: `Baseline Pack — ${location || 'selected boundary'} · ${windowStart} to ${windowEnd} · ${formatArea(areaKm2)}`.slice(0, 500),
          source: 'pack_order',
        }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not send the order. Try again.');
      setOrderState('done');
    } catch (caught) {
      setOrderError(caught instanceof Error ? caught.message : 'Could not send the order. Try again.');
      setOrderState('error');
    }
  }

  return (
    <div
      className="fixed inset-0 z-[1300] flex items-start justify-center overflow-y-auto bg-[#1A211D]/55 p-3 backdrop-blur-sm sm:items-center sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-labelledby="pack-preview-title"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="relative my-auto w-full max-w-[1080px] rounded-[24px] border border-rule bg-void shadow-[0_50px_120px_-40px_rgba(26,33,29,0.65)]">
        <div className="flex items-start justify-between gap-4 border-b border-rule px-5 py-4 sm:px-7 sm:py-5">
          <div>
            <p className="label text-signal">Draft preview · free self-serve output</p>
            <h2 id="pack-preview-title" className="serif mt-1.5 text-[1.9rem] leading-none tracking-[-0.02em] text-ink">
              DRAFT reading · {location || 'Selected boundary'}
            </h2>
            <p className="fig mt-2 text-[0.75rem] text-ink-3">
              {windowStart} → {windowEnd} · {formatArea(areaKm2)} · {records.length} field observation{records.length === 1 ? '' : 's'}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close pack preview"
            className="btn btn-ghost h-9 w-9 shrink-0 px-0"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="border-b border-caution/30 bg-[var(--stressed-wash)] px-5 py-3 sm:px-7">
          <p className="text-[0.8125rem] leading-relaxed text-ink-2">
            <strong className="text-ink">DRAFT READING — not a reviewed Baseline Pack.</strong> These free
            downloads carry manifest status &ldquo;draft&rdquo;, the PDF is stamped DRAFT and no reviewer link
            is issued. The $2,500 Baseline Pack is human-checked: final manifest and PDF, one revision
            round, reviewer link and Evidence Room onboarding.
          </p>
        </div>

        <div className="grid gap-8 p-5 sm:p-7 lg:grid-cols-[1.15fr_0.85fr]">
          <div>
            <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-rule bg-rule sm:grid-cols-3">
              {figures.map((figure) => (
                <div key={figure.label} className="bg-surface px-3.5 py-3.5">
                  <dt className="label">{figure.label}</dt>
                  <dd className="fig mt-1.5 text-[1.05rem] leading-tight text-ink">{figure.value}</dd>
                </div>
              ))}
            </dl>

            <div className="mt-6 border-t-2 border-line-2">
              {findings.map((finding) => (
                <div key={finding.n} className="grid grid-cols-[2rem_1fr] gap-3 border-b border-rule py-4">
                  <span className="fig pt-0.5 text-[0.75rem] text-signal">{finding.n}</span>
                  <div>
                    <p className="text-[0.875rem] font-semibold text-ink">{finding.title}</p>
                    <p className="mt-1 text-[0.8125rem] leading-relaxed text-ink-2">{finding.body}</p>
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-5 grid gap-4 sm:grid-cols-2">
              <div>
                <p className="label">In the file</p>
                <ul className="mt-2.5 space-y-1.5 text-[0.8125rem] text-ink-2">
                  {[
                    'Draft PDF dossier (stamped DRAFT)',
                    'Draft CSV and JSON (status: draft)',
                    'Draft manifest with hashes and sources',
                    'Paid pack adds human check, final manifest/PDF, one revision round, reviewer link',
                  ].map((line) => (
                    <li key={line} className="flex items-start gap-2">
                      <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-signal" aria-hidden />
                      {line}
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <p className="label">What it is not</p>
                <p className="mt-2.5 text-[0.8125rem] leading-relaxed text-ink-2">
                  Not a certification, not legal advice, not a field verification, not a compliance
                  verdict. The limits are part of the pack.
                </p>
              </div>
            </div>
          </div>

          <div className="space-y-4">
            <div className="rounded-2xl border border-rule bg-surface p-5">
              <div className="flex items-baseline justify-between gap-3">
                <p className="label">Baseline Pack</p>
                <span className="font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">One-time</span>
              </div>
              <p className="serif mt-2 text-[2.1rem] leading-none text-ink">
                $2,500 <span className="font-sans text-[0.8125rem] text-ink-3">/ site</span>
              </p>
              <p className="mt-3 text-[0.8125rem] leading-relaxed text-ink-2">
                The human-checked final pack: one boundary, one window, all five sources, field-data
                enrichment, final PDF/CSV/JSON/manifest, reviewer link, one revision round and Evidence
                Room onboarding.
              </p>
              {orderState === 'done' ? (
                <div className="mt-4 rounded-xl border border-signal/30 bg-signal/[0.05] p-4">
                  <p className="label text-signal">Pack request received</p>
                  <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
                    We will confirm the boundary, window and invoice at {email}. The reading stays here
                    while you wait.
                  </p>
                </div>
              ) : orderOpen ? (
                <form onSubmit={submitOrder} className="mt-4 space-y-2.5">
                  <input
                    type="email"
                    required
                    value={email}
                    onChange={(event) => setEmail(event.target.value)}
                    placeholder="Work email"
                    aria-label="Work email"
                    className="h-10 w-full rounded-lg border border-rule bg-void px-3 text-sm text-ink outline-none placeholder:text-ink-3 focus:border-signal"
                  />
                  <input
                    type="text"
                    value={company}
                    onChange={(event) => setCompany(event.target.value)}
                    placeholder="Organisation (optional)"
                    aria-label="Organisation"
                    className="h-10 w-full rounded-lg border border-rule bg-void px-3 text-sm text-ink outline-none placeholder:text-ink-3 focus:border-signal"
                  />
                  <button
                    type="submit"
                    disabled={orderState === 'sending'}
                    className="btn btn-primary h-10 w-full px-4 text-[0.8125rem] font-semibold"
                  >
                    {orderState === 'sending' ? 'Sending…' : 'Send pack request'}
                  </button>
                  {orderError && <p className="text-[0.75rem] text-bare">{orderError}</p>}
                  <p className="text-[0.6875rem] leading-relaxed text-ink-3">
                    This sends the site and window with your request. We confirm scope and invoice before
                    work starts; this is the paid pilot, not a subscription.
                  </p>
                </form>
              ) : (
                <button
                  type="button"
                  onClick={() => setOrderOpen(true)}
                  className="btn btn-primary mt-4 h-10 w-full px-4 text-[0.8125rem] font-semibold"
                >
                  Order this pack — $2,500
                </button>
              )}
            </div>

            <div className="rounded-2xl border border-rule bg-surface p-5">
              <p className="label">Draft exports · free, not human-checked</p>
              <div className="mt-3 space-y-2">
                {pdfReady ? (
                  <button
                    type="button"
                    onClick={() => void downloadPdf()}
                    disabled={pdfBusy}
                    className="btn btn-ghost h-10 w-full justify-start px-4 text-[0.8125rem] font-semibold"
                  >
                    {pdfBusy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <FileText className="h-4 w-4" aria-hidden />}
                    {pdfBusy ? 'Building the PDF…' : 'Download draft PDF'}
                  </button>
                ) : (
                  <button type="button" disabled className="btn btn-ghost h-10 w-full justify-start px-4 text-[0.8125rem] font-semibold">
                    <Loader2 className="h-4 w-4" aria-hidden />
                    PDF ready when rainfall finishes
                  </button>
                )}
                {pdfError && <p className="text-[0.75rem] text-bare">{pdfError}</p>}
                <button
                  type="button"
                  onClick={downloadCsv}
                  className="btn btn-ghost h-10 w-full justify-start px-4 text-[0.8125rem] font-semibold"
                >
                  <FileSpreadsheet className="h-4 w-4" aria-hidden />
                  Download draft CSV series
                </button>
                <button
                  type="button"
                  onClick={downloadJson}
                  className="btn btn-ghost h-10 w-full justify-start px-4 text-[0.8125rem] font-semibold"
                >
                  <FileJson className="h-4 w-4" aria-hidden />
                  Download draft JSON reading
                </button>
                <button
                  type="button"
                  onClick={() => void downloadManifest()}
                  className="btn btn-ghost h-10 w-full justify-start px-4 text-[0.8125rem] font-semibold"
                >
                  <Link2 className="h-4 w-4" aria-hidden />
                  Download draft manifest
                </button>
              </div>
              <p className="mt-3 border-t border-rule pt-3 text-[0.6875rem] leading-relaxed text-ink-3">
                Exports are generated from this reading and carry status &ldquo;draft&rdquo;. A reviewer link
                with versions and notes is part of the paid Baseline Pack / Evidence Room.
              </p>
              <p className="mt-2 text-[0.6875rem] leading-relaxed text-ink-3">
                <Link href="/library/how-to-review-a-baseline-pack" className="underline decoration-line-2 underline-offset-2">How to read this reading</Link>
                {' · '}
                <Link href="/library/what-your-lender-or-verifier-will-ask-next" className="underline decoration-line-2 underline-offset-2">What your reviewer may ask next</Link>
                {' · '}
                <Link href="/sources" className="underline decoration-line-2 underline-offset-2">Sources &amp; licences</Link>
              </p>
            </div>

            <div className="rounded-2xl border border-rule bg-void px-4 py-3.5">
              <p className="label">After acceptance</p>
              <p className="mt-1.5 text-[0.8125rem] leading-relaxed text-ink-2">
                The reviewer asks a follow-up. The next period arrives. The Evidence Room keeps this
                baseline with versions and a change digest.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
