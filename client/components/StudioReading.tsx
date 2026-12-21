'use client';

import { useMemo } from 'react';
import Link from 'next/link';
import type { GeoJsonObject } from 'geojson';
import { AlertTriangle, ArrowUpRight } from 'lucide-react';
import type { EnrichedObservation, Observation } from '@/lib/observations';
import TimeSection, { type RainPoint, type VegPoint } from '@/components/TimeSection';
import { FieldDataPanel } from '@/components/FieldDataPanel';
import {
  formatNumber, formatArea, isOk, landcoverEntries, rainfallTotals, buildFindings, deriveConfidence,
  type ClimateVegSeries, type Summary,
} from '@/lib/studio';
import { LANDCOVER_LABELS } from '@/lib/landcover';

interface StudioReadingProps {
  summary: Summary;
  windowStart: string;
  windowEnd: string;
  areaKm2: number | null;
  location: string;
  rainProduct: 'rainfall' | 'chirps';
  onOpenPack: () => void;
  fieldObservations: Observation[];
  fieldFileName: string | null;
  fieldRows: EnrichedObservation[];
  onObservationsChange: (observations: Observation[], fileName: string | null) => void;
  aoiGeojson: GeoJsonObject | null;
  vegetation: ClimateVegSeries | null;
  datasets: string[];
  onBuildVegetation?: () => void;
  buildingVegetation?: boolean;
  vegetationJobState?: string | null;
  vegetationNotice?: string | null;
}

function statusTone(ok: boolean): string {
  return ok ? 'status-observed' : 'status-modelled';
}

function displayStatus(status: string): string {
  if (status === 'ok') return 'read';
  if (status === 'not_computed') return 'preparing';
  if (status === 'not_requested') return 'not requested';
  return status.replace(/_/g, ' ');
}

function gradeLabel(grade: string): string {
  return grade === 'high' ? 'High' : grade === 'medium' ? 'Medium' : grade === 'low' ? 'Low' : grade;
}

export function StudioReading({
  summary,
  windowStart,
  windowEnd,
  areaKm2,
  location,
  rainProduct,
  onOpenPack,
  fieldObservations,
  fieldFileName,
  fieldRows,
  onObservationsChange,
  aoiGeojson,
  vegetation,
  datasets,
  onBuildVegetation,
  buildingVegetation,
  vegetationJobState,
  vegetationNotice,
}: StudioReadingProps) {
  const findings = useMemo(
    () => buildFindings({ summary, fieldCount: fieldObservations.length, fieldFileName }),
    [summary, fieldObservations.length, fieldFileName],
  );

  const dem = summary.dem;
  const lc = summary.landcover;
  const history = summary.landcover_history;
  const ndvi = summary.ndvi;
  const rain = summary.rainfall;
  const change = history?.change;
  const lcEntries = lc && isOk(lc) ? landcoverEntries(lc) : [];
  const topClass = lcEntries[0];
  const rainTotals = rain && isOk(rain) ? rainfallTotals(rain) : null;
  const hasMonthly = (rain?.series?.length ?? 0) > 0 || (vegetation?.series?.length ?? 0) > 0;

  const figures: Array<{ label: string; value: string; note: string }> = [];
  figures.push({ label: 'Area', value: formatArea(areaKm2), note: 'Boundary · equal-area calculation' });
  if (dem && isOk(dem) && dem.mean != null) {
    figures.push({
      label: 'Elevation',
      value: `${formatNumber(dem.mean, 0)} m`,
      note: `Mean${dem.terrain_type ? ` · ${dem.terrain_type}` : ''} · Copernicus DEM`,
    });
  }
  if (topClass) {
    figures.push({
      label: 'Land cover',
      value: `${formatNumber(topClass[1], 1)}% ${(LANDCOVER_LABELS[topClass[0]] || topClass[0]).toLowerCase()}`,
      note: `${lc?.year ?? 'latest'} classification · Esri 10 m`,
    });
  }
  if (change && change.status === 'ok') {
    figures.push({
      label: 'Land-cover change',
      value: `${formatNumber(change.changed_pct, 1)}%`,
      note: `${change.from_year}–${change.to_year} · ≈${formatNumber(change.changed_area_km2, 0)} km² changed`,
    });
  }
  if (ndvi && isOk(ndvi) && ndvi.mean != null) {
    figures.push({
      label: 'Vegetation',
      value: `NDVI ${formatNumber(ndvi.mean, 2)}`,
      note: `${ndvi.sensor?.label ?? 'Satellite NDVI'}${ndvi.resolution_m ? ` · ${ndvi.resolution_m} m` : ''}`,
    });
  }
  if (rainTotals && rainTotals.months > 0) {
    figures.push({
      label: 'Rainfall',
      value: `${formatNumber(rainTotals.total, 0)} mm`,
      note: `${rainTotals.months} months · ${rainTotals.anomalyPct != null ? `${rainTotals.anomalyPct > 0 ? '+' : ''}${formatNumber(rainTotals.anomalyPct, 1)}% vs normal` : 'normal not available'}`,
    });
  } else {
    figures.push({
      label: 'Rainfall',
      value: '—',
      note: rain?.status === 'not_computed' ? 'Series being prepared in the background' : 'Not available in this reading',
    });
  }

  const confidence = useMemo(() => deriveConfidence(summary), [summary]);
  const confidenceRows = confidence.rows;
  const verdict = confidence.label;

  const evidenceRows = [
    {
      name: 'Boundary',
      detail: `${formatArea(areaKm2)} · ${aoiGeojson ? 'outline pinned' : 'outline supplied'}`,
      source: 'Customer outline',
      status: 'observed',
      ok: true,
      confidence: confidenceRows.find((row) => row.label === 'Boundary'),
      limit: 'Depends on the outline supplied; no cadastral or legal verification.',
    },
    {
      name: 'Elevation & terrain',
      detail: dem && isOk(dem)
        ? `${formatNumber(dem.mean, 0)} m mean · ${formatNumber(dem.min, 0)}–${formatNumber(dem.max, 0)} m${dem.terrain?.slope_mean_deg != null ? ` · slope ${formatNumber(dem.terrain.slope_mean_deg, 1)}°` : ''}`
        : 'Not available in this reading',
      source: dem?.evidence?.source || 'Copernicus DEM GLO-30 · 30 m',
      status: dem?.status ?? 'not_requested',
      ok: Boolean(dem && isOk(dem)),
      confidence: confidenceRows.find((row) => row.label === 'Elevation'),
      limit: '30 m terrain smoothing; no ground survey. Extrema may be flagged as outliers.',
    },
    {
      name: 'Land cover',
      detail: lc && isOk(lc)
        ? `${formatNumber(topClass?.[1], 1)}% ${(LANDCOVER_LABELS[topClass?.[0] ?? ''] || topClass?.[0] || '—').toLowerCase()} · ${lc.year ?? 'latest'}${lc.resolution_m ? ` · ${lc.resolution_m} m` : ''}`
        : 'Not available in this reading',
      source: lc?.evidence?.source || 'Esri 10 m Land Cover',
      status: lc?.status ?? 'not_requested',
      ok: Boolean(lc && isOk(lc)),
      confidence: confidenceRows.find((row) => row.label === 'Land cover'),
      limit: 'Annual classification; rangeland and shrub can be confused in dry seasons.',
    },
    {
      name: 'Land-cover history',
      detail: change && change.status === 'ok'
        ? `${formatNumber(change.changed_pct, 1)}% changed, ${change.from_year}–${change.to_year} · ≈${formatNumber(change.changed_area_km2, 0)} km²`
        : history?.series?.length
          ? `${history.series.length} annual maps; change table still computing`
          : 'Not computed yet — read by the background pipeline',
      source: history?.evidence?.source || history?.source || 'Esri 10 m annual series',
      status: history?.status ?? 'not_computed',
      ok: Boolean(change && change.status === 'ok'),
      confidence: confidenceRows.find((row) => row.label === 'Land-cover history'),
      limit: 'Class changes can reflect classifier drift; inspect the transition table.',
    },
    {
      name: 'Vegetation',
      detail: ndvi && isOk(ndvi) && ndvi.mean != null
        ? `Mean NDVI ${formatNumber(ndvi.mean, 3)} · ${ndvi.scene_count ?? '—'} scenes${ndvi.warning ? ` · ${ndvi.warning}` : ''}`
        : 'Not available in this reading',
      source: ndvi?.evidence?.source || ndvi?.sensor?.label || 'MODIS / Landsat / Sentinel-2',
      status: ndvi?.status ?? 'not_requested',
      ok: Boolean(ndvi && isOk(ndvi)),
      confidence: confidenceRows.find((row) => row.label === 'Vegetation'),
      limit: 'Cloud and composite gaps are flagged; coarse pixels may not represent small parcels.',
    },
    {
      name: 'Rainfall',
      detail: rain && isOk(rain) && rainTotals && rainTotals.months > 0
        ? `${formatNumber(rainTotals.total, 0)} mm over ${rainTotals.months} months${rainTotals.anomalyPct != null ? ` · ${rainTotals.anomalyPct > 0 ? '+' : ''}${formatNumber(rainTotals.anomalyPct, 1)}% vs normal` : ''} · ${rain.product === 'chirps' ? 'CHIRPS' : 'ERA5'}${rain.resolution_km ? ` ${rain.resolution_km} km` : ''}`
        : rain?.status === 'not_computed'
          ? 'Being prepared for this outline; the series appears when ready'
          : 'Not available in this reading',
      source: rain?.evidence?.source || rain?.source || (rainProduct === 'chirps' ? 'CHIRPS v3.0 · 5.6 km' : 'ERA5 · 27.8 km'),
      status: rain?.status ?? 'not_requested',
      ok: Boolean(rain && isOk(rain)),
      confidence: confidenceRows.find((row) => row.label === 'Rainfall'),
      limit: [
        'Gridded product; coarser than the boundary. Anomaly is a landscape signal, not a site gauge.',
        rain?.preliminary_months?.length ? `${rain.preliminary_months.length} preliminary CHIRPS v3.0 month${rain.preliminary_months.length === 1 ? '' : 's'} — provisional.` : null,
        rain?.fallback?.message || null,
      ].filter(Boolean).join(' '),
    },
    {
      name: 'Field observations',
      detail: fieldObservations.length
        ? `${fieldObservations.length} observation${fieldObservations.length === 1 ? '' : 's'}${fieldFileName ? ` · ${fieldFileName}` : ''} · joined to this baseline`
        : 'None attached — ground agreement is untested',
      source: fieldFileName || 'Upload CSV/GeoJSON or connect a field tool',
      status: fieldObservations.length ? 'observed' : 'unconfirmed',
      ok: true,
      confidence: undefined,
      limit: 'Field points are samples; they do not prove the whole boundary.',
    },
  ];

  return (
    <div className="space-y-14">
      <section id="reading-results" className="scroll-mt-24">
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-rule pb-5">
          <div>
            <p className="label text-signal">The reading · {location || 'Selected boundary'}</p>
            <h2 className="display display-md mt-3 max-w-[18ch] text-ink">
              The finding first. <span className="mark">The evidence follows.</span>
            </h2>
            <p className="fig mt-3 text-[0.75rem] text-ink-3">
              {windowStart} → {windowEnd} · {formatArea(areaKm2)}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {verdict && (
              <span className="rounded-full border border-signal/35 bg-signal/[0.06] px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-signal">
                {verdict}
              </span>
            )}
            <button type="button" onClick={onOpenPack} className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
              Preview the pack
              <ArrowUpRight className="h-4 w-4" />
            </button>
          </div>
        </div>

        <dl className="mt-6 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-rule bg-rule md:grid-cols-3 xl:grid-cols-6">
          {figures.map((figure) => (
            <div key={figure.label} className="bg-surface px-4 py-4">
              <dt className="label">{figure.label}</dt>
              <dd className="fig mt-2 text-[1.15rem] leading-tight text-ink">{figure.value}</dd>
              <dd className="mt-2 text-[0.6875rem] leading-relaxed text-ink-3">{figure.note}</dd>
            </div>
          ))}
        </dl>

        <div className="mt-10 grid gap-x-12 border-t-2 border-line-2 md:grid-cols-2">
          {findings.map((finding) => (
            <article key={finding.n} className="grid grid-cols-[2.5rem_1fr] gap-4 border-b border-rule py-7">
              <span className="fig pt-0.5 text-[0.8rem] text-signal">{finding.n}</span>
              <div>
                <h3 className="serif text-[1.75rem] leading-none tracking-[-0.015em] text-ink">{finding.title}</h3>
                <p className="mt-3 text-[0.9375rem] leading-relaxed text-ink-2">{finding.body}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section>
        <div className="grid gap-6 lg:grid-cols-[1fr_0.8fr] lg:items-end">
          <div>
            <p className="label">Evidence register</p>
            <h2 className="display display-md mt-3 max-w-[15ch] text-ink">
              Source, status, <span className="mark">limit.</span>
            </h2>
          </div>
          <p className="text-[0.9375rem] leading-relaxed text-ink-2 lg:pb-1">
            Every source in the reading with its status and what it cannot tell you. Field observations
            join the same table when you attach them.
          </p>
        </div>

        <div className="mt-8 overflow-x-auto rounded-2xl border border-rule">
          <table className="w-full min-w-[900px] border-collapse text-left">
            <thead className="bg-surface">
              <tr>
                {['Source', 'What it found', 'Where it comes from', 'Status', 'Confidence', 'Limit'].map((heading) => (
                  <th key={heading} scope="col" className="label border-b border-rule px-4 py-3">{heading}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {evidenceRows.map((row) => (
                <tr key={row.name} className="border-b border-rule/70 last:border-b-0">
                  <th scope="row" className="px-4 py-4 text-left align-top text-[0.8125rem] font-semibold text-ink">{row.name}</th>
                  <td className="px-4 py-4 align-top text-[0.8125rem] leading-relaxed text-ink-2">{row.detail}</td>
                  <td className="px-4 py-4 align-top text-[0.8125rem] leading-relaxed text-ink-2">{row.source}</td>
                  <td className="px-4 py-4 align-top">
                    <span className={`status ${statusTone(row.ok)}`}>{displayStatus(row.status)}</span>
                  </td>
                  <td className="px-4 py-4 align-top">
                    {row.confidence ? (
                      <span className={`status ${row.confidence.grade === 'high' ? 'status-observed' : 'status-modelled'}`}>
                        {gradeLabel(row.confidence.grade)}
                      </span>
                    ) : (
                      <span className="text-[0.75rem] text-ink-3">—</span>
                    )}
                    {row.confidence?.reasons?.[0] && (
                      <p className="mt-1 max-w-[22ch] text-[0.6875rem] leading-snug text-ink-3">{row.confidence.reasons[0]}</p>
                    )}
                  </td>
                  <td className="px-4 py-4 align-top text-[0.8125rem] leading-relaxed text-ink-2">{row.limit}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {(summary.caveats?.length || rain?.suspect_months?.length) ? (
          <div className="mt-5 rounded-2xl border border-caution/30 bg-[var(--stressed-wash)] px-5 py-4">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-caution" aria-hidden />
              <div>
                <p className="label text-caution">Caveats in this reading</p>
                <ul className="mt-2 space-y-1.5 text-[0.8125rem] leading-relaxed text-ink-2">
                  {(summary.caveats ?? []).map((line) => (
                    <li key={line} className="flex items-start gap-2">
                      <span aria-hidden className="mt-[0.55rem] h-1 w-1 shrink-0 rounded-full bg-caution" />
                      {line}
                    </li>
                  ))}
                  {rain?.suspect_months?.length ? (
                    <li className="flex items-start gap-2">
                      <span aria-hidden className="mt-[0.55rem] h-1 w-1 shrink-0 rounded-full bg-caution" />
                      Rainfall months flagged as suspect: {rain.suspect_months.slice(0, 6).join(', ')}{rain.suspect_months.length > 6 ? '…' : ''}.
                    </li>
                  ) : null}
                </ul>
              </div>
            </div>
          </div>
        ) : null}

        <div className="mt-4 flex flex-wrap gap-x-5 gap-y-2 text-[0.8125rem] text-ink-2">
          <Link href="/library/how-to-review-a-baseline-pack" className="underline decoration-line-2 underline-offset-2 hover:text-ink">
            How to read this reading
          </Link>
          <Link href="/library/what-your-lender-or-verifier-will-ask-next" className="underline decoration-line-2 underline-offset-2 hover:text-ink">
            What your reviewer may ask next
          </Link>
          <Link href="/glossary#confidence-grade" className="underline decoration-line-2 underline-offset-2 hover:text-ink">
            What does a confidence grade mean?
          </Link>
          <Link href="/sources" className="underline decoration-line-2 underline-offset-2 hover:text-ink">
            Sources &amp; licences
          </Link>
        </div>
      </section>

      <section>
        <div className="grid gap-6 lg:grid-cols-[1fr_0.8fr] lg:items-end">
          <div>
            <p className="label">Monthly context</p>
            <h2 className="display display-md mt-3 max-w-[15ch] text-ink">
              Rainfall and vegetation, <span className="mark">year on year.</span>
            </h2>
          </div>
          <p className="text-[0.9375rem] leading-relaxed text-ink-2 lg:pb-1">
            The monthly series behind the figures above, with the same window and normal used in the
            reading. Missing months are gaps in the record, not zeroes.
          </p>
        </div>
        {hasMonthly ? (
          <div className="mt-7 rounded-2xl border border-rule bg-surface p-4 sm:p-6">
            <TimeSection
              rain={(rain?.series ?? []) as RainPoint[]}
              vegetation={(vegetation?.series ?? []) as VegPoint[]}
              windowStart={windowStart}
              windowEnd={windowEnd}
              rainfallProduct={rain?.product ?? rainProduct}
              vegetationSource={ndvi?.sensor?.label ?? 'MODIS'}
              onBuildVegetation={onBuildVegetation}
              buildingVegetation={buildingVegetation}
              jobState={vegetationJobState}
              vegetationNotice={vegetationNotice}
            />
          </div>
        ) : (
          <div className="mt-7 rounded-2xl border border-dashed border-line-2 bg-surface px-5 py-6">
            <p className="text-[0.875rem] leading-relaxed text-ink-2">
              The monthly rainfall and vegetation series are being prepared in the background. They
              will appear here, and in the pack, when ready.
            </p>
          </div>
        )}
      </section>

      <section>
        <div className="grid gap-6 lg:grid-cols-[1fr_0.8fr] lg:items-end">
          <div>
            <p className="label">Field data, joined</p>
            <h2 className="display display-md mt-3 max-w-[15ch] text-ink">
              What the ground <span className="mark">says.</span>
            </h2>
          </div>
          <p className="text-[0.9375rem] leading-relaxed text-ink-2 lg:pb-1">
            Upload CSV or GeoJSON, or connect ArcGIS, Kobo/ODK and EarthRanger. Every point is enriched
            with the same baseline and flagged where it does not fit.
          </p>
        </div>
        <div className="mt-7">
          <FieldDataPanel
            rows={fieldRows}
            fileName={fieldFileName}
            aoiGeojson={aoiGeojson}
            windowStart={windowStart}
            windowEnd={windowEnd}
            datasets={datasets}
            bboxAreaKm2={areaKm2}
            onObservationsChange={onObservationsChange}
          />
        </div>
      </section>

      <section className="flex flex-col items-start justify-between gap-5 rounded-2xl border border-rule bg-surface px-6 py-6 sm:flex-row sm:items-center">
        <div>
          <p className="label">Preview the outputs</p>
          <p className="serif mt-2 text-[1.7rem] leading-[1.05] tracking-[-0.015em] text-ink">
            Take the draft apart. <span className="mark">Order the checked pack.</span>
          </p>
          <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
            Free exports here are a clearly marked DRAFT reading (no reviewer link). The $2,500 Baseline
            Pack is human-checked: final PDF and manifest, one revision round, reviewer link and Evidence
            Room onboarding.
          </p>
        </div>
        <button type="button" onClick={onOpenPack} className="btn btn-primary h-11 shrink-0 px-5 text-sm font-semibold">
          Preview the pack
          <ArrowUpRight className="h-4 w-4" />
        </button>
      </section>
    </div>
  );
}
