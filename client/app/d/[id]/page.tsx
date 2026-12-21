'use client';

import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { useParams } from 'next/navigation';
import dynamic from 'next/dynamic';
import { Download, FileText } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { Button } from '@/components/ui/button';
import { useToast } from '@/hooks/use-toast';
import type { FeatureCollection, GeoJsonObject } from 'geojson';
import TimeSection, { type RainPoint, type VegPoint } from '@/components/TimeSection';
import MapLegend, { type LegendClass } from '@/components/MapLegend';
import { observationsToCsv, observationsToGeojson, type EnrichedObservation } from '@/lib/observations';
import { buildEvidenceManifest } from '@/lib/manifest';
import { BASEMAPS, type BasemapId } from '@/lib/basemaps';
import { LANDCOVER_COLOURS, LANDCOVER_LABELS, LANDCOVER_NAME_TO_CODE } from '@/lib/landcover';
import { DEM_FALLBACK, NDVI_FALLBACK, numericRange, rangeQuery } from '@/lib/mapScales';
import {
  buildFindings, deriveConfidence, formatArea, formatNumber, geometryAreaKm2, normalizeSummary, type Summary,
} from '@/lib/studio';

interface ProjectRecord {
  id?: string | null;
  lon: number;
  lat: number;
  timestamp?: string | null;
  ndvi?: number | null;
  landcover?: string | null;
  rainfall_mm?: number | null;
  elevation_m?: number | null;
  flags?: string[];
}

interface ProjectSnapshot {
  dem?: {
    mean?: number | null; terrain_type?: string | null;
    terrain?: {
      slope_mean_deg?: number | null; slope_p95_deg?: number | null;
      aspect_dominant?: string | null; aspect_dominant_pct?: number | null;
      ruggedness_mean_m?: number | null; ruggedness_p95_m?: number | null;
    } | null;
    evidence?: { source?: string | null } | null;
  } | null;
  landcover?: {
    dominant_class?: string | null; dominant_percentage?: number | null;
    classes?: Record<string, number> | null; year?: number | null;
    evidence?: { source?: string | null } | null;
  } | null;
  ndvi?: {
    mean?: number | null;
    sensor?: { label?: string | null } | null;
    window?: { start?: string | null; end?: string | null } | null;
  } | null;
  landcover_history?: {
    series?: Array<{
      year?: number | null;
      dominant_class?: string | null;
      classes?: Record<string, number> | null;
    }> | null;
  } | null;
  rainfall?: { series?: RainPoint[]; product?: string | null; suspect_months?: string[] } | null;
  vegetation_series?: { series?: VegPoint[] } | null;
  confidence?: { rows?: Array<{ label: string; grade: string; reasons?: string[] }>; label?: string; verdict?: string } | null;
  caveats?: string[] | null;
  analysis?: { area_km2?: number | null; bbox_area_km2?: number | null; app_version?: string | null } | null;
}

type ThematicLayer = 'dem' | 'landcover' | 'ndvi' | 'landcover_history';

interface LegendData {
  title: string;
  subtitle?: string | null;
  gradient?: string;
  minLabel?: string;
  maxLabel?: string;
  classes?: LegendClass[];
}

interface ProjectView {
  id: string;
  name: string;
  type: string;
  geojson: GeoJsonObject;
  bbox_area_km2?: number | null;
  window_start?: string | null;
  window_end?: string | null;
  cache_key?: string | null;
  field_file_name?: string | null;
  records: ProjectRecord[];
  snapshot?: ProjectSnapshot | null;
  version?: number;
  versions?: Array<{ version: number; at: string; event: string; by: string }>;
  comments?: Array<{ id: string; text: string; by: string; at: string }>;
  review_status?: string | null;
  watch?: { enabled?: boolean } | null;
}

function landcoverClassesFromCodes(classes: Record<string, number>): LegendClass[] {
  return Object.entries(classes)
    .filter(([, percentage]) => Number.isFinite(percentage) && percentage > 0.05)
    .sort(([, first], [, second]) => second - first)
    .map(([code, percentage]) => ({
      label: LANDCOVER_LABELS[code] || code,
      color: LANDCOVER_COLOURS[code] || '#6b7280',
      value: `${formatNumber(percentage, 1)}%`,
    }));
}

function landcoverClassesFromNames(classes: Record<string, number>): LegendClass[] {
  return Object.entries(classes)
    .filter(([, percentage]) => Number.isFinite(percentage) && percentage > 0.05)
    .sort(([, first], [, second]) => second - first)
    .map(([name, percentage]) => {
      const code = LANDCOVER_NAME_TO_CODE[name.toLowerCase()];
      return { label: name, color: code ? LANDCOVER_COLOURS[code] : '#6b7280', value: `${formatNumber(percentage, 1)}%` };
    });
}

function landcoverClasses(classes: Record<string, number>): LegendClass[] {
  const numericCodes = Object.keys(classes).some((key) => /^\d+$/.test(key));
  return numericCodes ? landcoverClassesFromCodes(classes) : landcoverClassesFromNames(classes);
}

function boundsOf(input: GeoJsonObject): [number, number, number, number] | undefined {
  let west = Infinity, south = Infinity, east = -Infinity, north = -Infinity;
  const walk = (value: unknown): void => {
    if (!Array.isArray(value)) return;
    if (typeof value[0] === 'number' && typeof value[1] === 'number') {
      west = Math.min(west, value[0]); east = Math.max(east, value[0]);
      south = Math.min(south, value[1]); north = Math.max(north, value[1]);
      return;
    }
    value.forEach(walk);
  };
  const visit = (geojson: GeoJsonObject): void => {
    const value = geojson as unknown as {
      type: string; features?: Array<{ geometry?: GeoJsonObject | null }>;
      geometry?: GeoJsonObject | null; geometries?: GeoJsonObject[]; coordinates?: unknown;
    };
    if (value.type === 'FeatureCollection') value.features?.forEach((feature) => feature.geometry && visit(feature.geometry));
    else if (value.type === 'Feature') { if (value.geometry) visit(value.geometry); }
    else if (value.type === 'GeometryCollection') value.geometries?.forEach(visit);
    else walk(value.coordinates);
  };
  visit(input);
  return Number.isFinite(west) ? [west, south, east, north] : undefined;
}

function download(name: string, content: string, type: string): void {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  URL.revokeObjectURL(url);
}

function gradeTone(grade: string): string {
  if (grade === 'high') return 'status-observed';
  if (grade === 'low') return 'status-unconfirmed';
  return 'status-modelled';
}

const MapComponent = dynamic(() => import('@/components/MapComponent'), {
  ssr: false,
  loading: () => <div className="h-[440px] w-full rounded-xl border border-rule bg-raised sm:h-[540px]" />,
});

export default function DashboardPage() {
  const { toast } = useToast();
  const params = useParams();
  const id = typeof params.id === 'string' ? params.id : Array.isArray(params.id) ? params.id[0] : '';
  const [project, setProject] = useState<ProjectView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [vegetation, setVegetation] = useState<VegPoint[]>([]);
  const [basemap, setBasemap] = useState<BasemapId>('hybrid');
  const [activeLayer, setActiveLayer] = useState<ThematicLayer>('landcover');
  const [historyYear, setHistoryYear] = useState<number | null>(null);

  const historyYears = useMemo(
    () => (project?.snapshot?.landcover_history?.series ?? [])
      .map((row) => row.year)
      .filter((year): year is number => typeof year === 'number'),
    [project?.snapshot?.landcover_history?.series],
  );
  const demStretch = useMemo(
    () => project?.snapshot?.dem ? numericRange(project.snapshot.dem as never, DEM_FALLBACK) : null,
    [project?.snapshot?.dem],
  );
  const ndviStretch = useMemo(
    () => project?.snapshot?.ndvi
      ? numericRange(project.snapshot.ndvi as never, NDVI_FALLBACK, [-0.1, 1])
      : null,
    [project?.snapshot?.ndvi],
  );
  useEffect(() => {
    if (historyYear === null && historyYears.length) setHistoryYear(historyYears[historyYears.length - 1]);
  }, [historyYear, historyYears]);

  useEffect(() => {
    if (!id) return;
    fetch(`/api/v1/projects/${id}`)
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error('Project not found'))))
      .then((data: ProjectView) => setProject(data))
      .catch((err: Error) => {
        setError(err.message);
        toast({ title: 'Could not open this reviewer view', description: err.message, variant: 'destructive' });
      });
  }, [id, toast]);

  useEffect(() => {
    if (!project) return;
    const attached = project.snapshot?.vegetation_series?.series;
    if (attached && attached.length) {
      setVegetation(attached);
      return;
    }
    if (!project.cache_key || !project.window_start || !project.window_end) return;
    const url = `/api/rainfall?cache_key=${project.cache_key}&indicator=vegetation_series&window_start=${project.window_start}&window_end=${project.window_end}`;
    fetch(url)
      .then((response) => (response.ok ? response.json() : null))
      .then((data: { rainfall?: { series?: VegPoint[] } } | null) => setVegetation(data?.rainfall?.series ?? []))
      .catch(() => setVegetation([]));
  }, [project]);

  const snapshot = useMemo(
    () => (project?.snapshot ? normalizeSummary(project.snapshot as unknown as Summary) : null),
    [project?.snapshot],
  );
  const rain = useMemo(() => snapshot?.rainfall?.series ?? [], [snapshot?.rainfall?.series]);
  const rainTotal = rain.reduce((sum, month) => sum + (month.precip_mm ?? 0), 0);
  const rainNormal = rain.reduce((sum, month) => sum + (month.normal_mm ?? 0), 0);
  const rows: EnrichedObservation[] = useMemo(() => (project?.records ?? []).map((record) => ({
    id: record.id ?? '',
    timestamp: record.timestamp ?? null,
    lon: record.lon,
    lat: record.lat,
    observer: null,
    type: null,
    attributes: {},
    ndvi: record.ndvi ?? null,
    landcover: record.landcover ?? null,
    rainfall_mm: record.rainfall_mm ?? null,
    elevation_m: record.elevation_m ?? null,
    flags: record.flags ?? [],
  })), [project?.records]);

  const confidence = useMemo(() => (snapshot ? deriveConfidence(snapshot) : null), [snapshot]);
  const findings = useMemo(() => (snapshot ? buildFindings({
    summary: snapshot,
    fieldCount: rows.length,
    fieldFileName: project?.field_file_name ?? null,
  }) : []), [snapshot, rows.length, project?.field_file_name]);

  const tileLayers = useMemo(() => {
    if (!project?.cache_key) return undefined;
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    const bounds = boundsOf(project.geojson);
    const opacity = 0.86;
    const tileUrl = (indicator: string, year?: number, stretch?: [number, number] | null) => {
      const query: string[] = [];
      if (year) query.push(`year=${year}`);
      const range = rangeQuery(stretch);
      if (range) query.push(range);
      return `${backendUrl}/tiles/${project.cache_key}/${indicator}/{z}/{x}/{y}.png${query.length ? `?${query.join('&')}` : ''}`;
    };
    const layers: Array<{
      id: string; url: string; attribution: string;
      opacity?: number; zIndex?: number; bounds?: [number, number, number, number];
    }> = [];
    if (activeLayer === 'dem') layers.push({ id: 'dem', url: tileUrl('dem', undefined, demStretch), attribution: 'Elevation', opacity, zIndex: 400, bounds });
    if (activeLayer === 'landcover') layers.push({ id: 'landcover', url: tileUrl('landcover'), attribution: 'Land cover', opacity, zIndex: 410, bounds });
    if (activeLayer === 'ndvi') layers.push({ id: 'ndvi', url: tileUrl('ndvi', undefined, ndviStretch), attribution: 'NDVI', opacity, zIndex: 420, bounds });
    if (activeLayer === 'landcover_history' && historyYear) {
      layers.push({ id: 'lch', url: tileUrl('landcover_history', historyYear), attribution: `Land cover ${historyYear}`, opacity, zIndex: 430, bounds });
    }
    return layers;
  }, [project?.cache_key, project?.geojson, activeLayer, historyYear, demStretch, ndviStretch]);

  const activeLegend = useMemo<LegendData | null>(() => {
    if (activeLayer === 'dem' && demStretch) {
      return {
        title: 'Elevation',
        subtitle: snapshot?.dem?.evidence?.source?.split('(')[0]?.trim() || 'Copernicus DEM GLO-30',
        gradient: 'linear-gradient(90deg,#1A3A5C,#2E6B3A,#C8A84A,#F5F5F5)',
        minLabel: `${formatNumber(demStretch[0], 0)} m`,
        maxLabel: `${formatNumber(demStretch[1], 0)} m`,
      };
    }
    if (activeLayer === 'ndvi' && ndviStretch) {
      return {
        title: 'Vegetation · NDVI',
        subtitle: snapshot?.ndvi?.sensor?.label || 'Vegetation index',
        gradient: 'linear-gradient(90deg,#E9E5D6,#9DB66A,#3A6420)',
        minLabel: formatNumber(ndviStretch[0], 2),
        maxLabel: formatNumber(ndviStretch[1], 2),
      };
    }
    if (activeLayer === 'landcover' && snapshot?.landcover?.classes) {
      return {
        title: `Land cover${snapshot.landcover.year ? ` · ${snapshot.landcover.year}` : ''}`,
        subtitle: 'Esri 10 m annual classification',
        classes: landcoverClasses(snapshot.landcover.classes),
      };
    }
    if (activeLayer === 'landcover_history' && historyYear) {
      const row = snapshot?.landcover_history?.series?.find((entry) => entry.year === historyYear);
      if (!row) return null;
      return {
        title: `Land cover · ${historyYear}`,
        subtitle: 'Esri 10 m annual classification',
        classes: landcoverClassesFromNames(row.classes ?? {}),
      };
    }
    return null;
  }, [activeLayer, snapshot, historyYear, demStretch, ndviStretch]);

  async function downloadManifest() {
    if (!project || !snapshot) return;
    const manifest = await buildEvidenceManifest({
      summary: snapshot as unknown as Record<string, unknown>,
      geojson: project.geojson,
      cacheKey: project.cache_key ?? null,
      windowStart: project.window_start ?? null,
      windowEnd: project.window_end ?? null,
      datasets: snapshot.analysis?.datasets as string[] | undefined,
      appVersion: (snapshot.analysis?.app_version as string | undefined) ?? 'unknown',
      observations: rows as unknown[],
      fieldFileName: project.field_file_name ?? null,
      status: 'final',
    });
    download('evidence-manifest.json', JSON.stringify(manifest, null, 2), 'application/json');
    toast({ title: 'Manifest downloaded', description: 'Source, method and version for every figure.' });
  }

  if (error) {
    return (
      <div className="min-h-screen bg-void text-ink">
        <SiteHeader />
        <main className="mx-auto max-w-[900px] px-5 py-16">
          <p className="label text-signal">Reviewer view</p>
          <h1 className="display display-sm mt-2 text-ink">This reading could not be opened</h1>
          <p className="mt-2 text-sm text-ink-3">{error}</p>
          <p className="mt-4 text-sm text-ink-2">Ask for a fresh reviewer link from the Evidence Room.</p>
        </main>
      </div>
    );
  }
  if (!project || !snapshot) {
    return (
      <div className="min-h-screen bg-void text-ink">
        <SiteHeader />
        <main className="mx-auto max-w-[900px] px-5 py-16">
          <span className="label">Loading reviewer view</span>
        </main>
      </div>
    );
  }

  const caveats = (snapshot.caveats ?? []).filter(Boolean);
  const suspectMonths = snapshot.rainfall?.suspect_months ?? [];
  const terrain = snapshot.dem?.terrain;
  const hasTerrain = terrain?.slope_mean_deg != null || terrain?.aspect_dominant != null || terrain?.ruggedness_mean_m != null;
  const polygonArea = geometryAreaKm2(project.geojson) ?? snapshot.analysis?.area_km2 ?? null;
  const stats = [
    { label: 'Polygon area', value: formatArea(polygonArea), caption: 'geodesic area of the outline' },
    { label: 'Elevation', value: `${formatNumber(snapshot.dem?.mean, 0)} m`, caption: snapshot.dem?.terrain_type || 'mean elevation' },
    { label: 'Slope', value: hasTerrain && terrain?.slope_mean_deg != null ? `${formatNumber(terrain.slope_mean_deg, 1)}°` : 'Not in this reading', caption: hasTerrain && terrain?.slope_p95_deg != null ? `p95 ${formatNumber(terrain.slope_p95_deg, 1)}°` : 'This saved DEM artefact has no terrain derivatives' },
    { label: 'Aspect / relief', value: hasTerrain ? (terrain?.aspect_dominant || 'Not graded') : 'Not in this reading', caption: hasTerrain && terrain?.ruggedness_mean_m != null ? `TRI ${formatNumber(terrain.ruggedness_mean_m, 1)} m mean` : 'Not derived from this saved DEM artefact' },
    { label: 'Land cover', value: snapshot.landcover?.dominant_class ?? '—', caption: snapshot.landcover?.dominant_percentage != null ? `${formatNumber(snapshot.landcover.dominant_percentage, 1)}% dominant` : '—' },
    { label: 'NDVI', value: formatNumber(snapshot.ndvi?.mean, 3), caption: snapshot.ndvi?.sensor?.label || 'mean NDVI' },
    { label: 'Rainfall', value: rain.length ? `${formatNumber(rainTotal, 0)} mm` : '—', caption: rain.length ? `${rain.length} months · ${formatNumber(rainNormal, 0)} mm normal` : 'no months' },
    { label: 'Field observations', value: String(rows.length), caption: project.field_file_name || (rows.length ? 'attached' : 'none attached') },
  ];
  const basemapOptions = Object.entries(BASEMAPS).filter(([entry]) => entry !== 'dark');
  const windowText = `${project.window_start?.slice(0, 10) ?? '—'} → ${project.window_end?.slice(0, 10) ?? '—'}`;
  const pdfHref = `/api/v1/projects/${project.id}/report.pdf`;

  return (
    <div className="min-h-screen overflow-x-hidden bg-void text-ink">
      <SiteHeader />
      <main className="mx-auto max-w-[1360px] px-5 py-8 sm:px-8">
        <header className="flex flex-wrap items-end justify-between gap-4 border-b border-rule pb-5">
          <div className="min-w-0">
            <p className="label text-signal">Reviewer view · Evidence Room</p>
            <h1 className="display display-sm mt-2 break-words text-ink">{project.name}</h1>
            <p className="fig mt-2 text-[0.75rem] text-ink-3">
              {windowText} · {rows.length} observation{rows.length === 1 ? '' : 's'}
              {project.version ? ` · v${project.version}` : ''}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2" data-print-hide>
            <Button asChild size="sm" className="font-semibold">
              <a href={pdfHref}>
                <FileText className="h-4 w-4" /> Download pack (PDF)
              </a>
            </Button>
            <Button variant="outline" size="sm" onClick={() => void downloadManifest()}>
              <Download className="h-4 w-4" /> Evidence manifest
            </Button>
            <Button variant="ghost" size="sm" onClick={() => window.print()}>Print</Button>
          </div>
        </header>

        <section className="mt-5 flex flex-wrap items-center gap-3 rounded-2xl border border-rule bg-surface px-4 py-3">
          <span className={`status ${confidence?.label === 'Defensible' ? 'status-observed' : confidence?.label?.startsWith('Not') ? 'status-unconfirmed' : 'status-modelled'}`}>
            {confidence?.label ?? 'Reading'}
          </span>
          <p className="min-w-0 flex-1 text-[0.8125rem] leading-relaxed text-ink-2">
            Source-traced baseline evidence — not a certification, compliance verdict, legal advice or field verification.
            The confidence grades and limits below are part of the reading.
          </p>
        </section>

        <section className="mt-8">
          <p className="label text-signal">The finding in four questions</p>
          <div className="mt-4 grid gap-x-10 border-t-2 border-line-2 md:grid-cols-2">
            {findings.map((finding) => (
              <article key={finding.n} className="grid grid-cols-[2.25rem_1fr] gap-3 border-b border-rule py-5">
                <span className="fig pt-0.5 text-[0.75rem] text-signal">{finding.n}</span>
                <div className="min-w-0">
                  <h2 className="serif text-[1.5rem] leading-none tracking-[-0.015em] text-ink">{finding.title}</h2>
                  <p className="mt-2.5 text-[0.875rem] leading-relaxed text-ink-2">{finding.body}</p>
                </div>
              </article>
            ))}
          </div>
        </section>

        <dl className="mt-8 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-rule bg-rule sm:grid-cols-4">
          {stats.map((stat) => (
            <div key={stat.label} className="min-w-0 bg-surface px-4 py-3.5">
              <dt className="label">{stat.label}</dt>
              <dd className="fig mt-1 break-words text-[1.05rem] leading-tight text-ink">{stat.value}</dd>
              <dd className="mt-0.5 truncate text-[0.6875rem] text-ink-3">{stat.caption}</dd>
            </div>
          ))}
        </dl>

        <section className="mt-8 grid gap-6 lg:grid-cols-[1.2fr_0.8fr]">
          <div className="min-w-0">
            <div className="mb-3 flex flex-wrap items-center gap-2" data-print-hide>
              <label className="flex items-center gap-1.5 text-[0.75rem] text-ink-3">
                Basemap
                <select
                  value={basemap}
                  onChange={(event) => setBasemap(event.target.value as BasemapId)}
                  className="h-8 rounded-full border border-rule bg-surface px-3 text-[0.75rem] text-ink-2 outline-none focus:border-signal"
                >
                  {basemapOptions.map(([entryId, base]) => (
                    <option key={entryId} value={entryId}>{base.label}</option>
                  ))}
                </select>
              </label>
              <span className="label">Layer</span>
              <div role="group" aria-label="Thematic layer" className="flex flex-wrap items-center gap-1.5">
                {([
                  ['landcover', 'Land cover'],
                  ['ndvi', 'NDVI'],
                  ['dem', 'Elevation'],
                  ['landcover_history', 'History'],
                ] as const).map(([entryId, label]) => (
                  <button
                    key={entryId}
                    type="button"
                    aria-pressed={activeLayer === entryId}
                    disabled={entryId === 'landcover_history' && historyYears.length === 0}
                    onClick={() => setActiveLayer(entryId)}
                    className={`rounded-full border px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.08em] transition ${
                      activeLayer === entryId
                        ? 'border-signal bg-signal text-[#FFFFFF]'
                        : 'border-rule bg-surface text-ink-2 hover:border-line-2'
                    } disabled:cursor-not-allowed disabled:opacity-40`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {activeLayer === 'landcover_history' && historyYears.length > 0 && (
                <select
                  value={historyYear ?? historyYears[historyYears.length - 1]}
                  onChange={(event) => setHistoryYear(Number(event.target.value))}
                  aria-label="Land-cover history year"
                  className="h-8 rounded-full border border-rule bg-surface px-3 text-[0.75rem] text-ink-2 outline-none focus:border-signal"
                >
                  {historyYears.map((year) => <option key={year} value={year}>{year}</option>)}
                </select>
              )}
            </div>
            <div className="relative overflow-hidden rounded-2xl border border-rule">
              <MapComponent
                aoiGeoJSON={project.geojson as FeatureCollection}
                onBoundingBoxCreated={() => {}}
                onSaveFeatures={() => {}}
                points={rows.map((record) => ({ id: record.id, lon: record.lon, lat: record.lat }))}
                tileLayers={tileLayers}
                basemap={basemap}
                readOnly
              />
              {activeLegend && <MapLegend {...activeLegend} />}
            </div>
            <p className="mt-2 text-[0.75rem] text-ink-3">
              The outline is the site boundary; points are the saved field observations. The raster layer is the selected thematic source, clipped to the outline.
            </p>
          </div>
          <div className="min-w-0 rounded-2xl border border-rule bg-surface p-4 sm:p-5">
            <p className="label">Monthly context</p>
            <h2 className="serif mt-2 text-[1.5rem] leading-none tracking-[-0.015em] text-ink">Rainfall and vegetation</h2>
            <p className="mt-2 text-sm leading-relaxed text-ink-3">
              The monthly series behind the figures, for the same window and normal stated in this reading.
            </p>
            <div className="mt-3">
              {(rain.length > 0 || vegetation.length > 0) ? (
                <TimeSection
                  rain={rain}
                  vegetation={vegetation}
                  windowStart={project.window_start ?? ''}
                  windowEnd={project.window_end ?? ''}
                  rainfallProduct={snapshot.rainfall?.product ?? 'chirps'}
                  vegetationSource={snapshot.ndvi?.sensor?.label ?? 'MODIS'}
                  compact
                />
              ) : (
                <p className="rounded-xl border border-dashed border-line-2 px-4 py-5 text-[0.8125rem] leading-relaxed text-ink-2">
                  No monthly series are available for this window. The snapshot figures and limits remain in the reading above.
                </p>
              )}
            </div>
          </div>
        </section>

        <section className="mt-8">
          <div className="grid gap-6 lg:grid-cols-[1fr_0.9fr]">
            <div className="min-w-0">
              <p className="label">Confidence</p>
              <h2 className="display display-sm mt-2 text-ink">What the sources support.</h2>
              <div className="mt-4 border-t-2 border-line-2">
                {(confidence?.rows ?? []).map((row) => (
                  <div key={row.label} className="flex items-start justify-between gap-4 border-b border-rule py-3">
                    <div className="min-w-0">
                      <p className="text-[0.875rem] font-semibold text-ink">{row.label}</p>
                      <p className="mt-1 text-[0.75rem] leading-relaxed text-ink-3">{row.reasons?.[0]}</p>
                    </div>
                    <span className={`status ${gradeTone(row.grade)}`}>{row.grade}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="min-w-0">
              <p className="label">Limits and caveats</p>
              <h2 className="display display-sm mt-2 text-ink">What this pack does not prove.</h2>
              <ul className="mt-4 space-y-2 border-t-2 border-line-2 pt-3">
                {caveats.map((line) => (
                  <li key={line} className="flex items-start gap-2.5 text-[0.8125rem] leading-relaxed text-ink-2">
                    <span aria-hidden className="mt-[0.55rem] h-1 w-1 shrink-0 rounded-full bg-caution" />
                    {line}
                  </li>
                ))}
                {suspectMonths.length > 0 && (
                  <li className="flex items-start gap-2.5 text-[0.8125rem] leading-relaxed text-ink-2">
                    <span aria-hidden className="mt-[0.55rem] h-1 w-1 shrink-0 rounded-full bg-caution" />
                    Rainfall months flagged as suspect: {suspectMonths.slice(0, 8).join(', ')}{suspectMonths.length > 8 ? '…' : ''}.
                  </li>
                )}
                {rows.length === 0 && (
                  <li className="flex items-start gap-2.5 text-[0.8125rem] leading-relaxed text-ink-2">
                    <span aria-hidden className="mt-[0.55rem] h-1 w-1 shrink-0 rounded-full bg-caution" />
                    No field observations are attached; land-cover agreement with the ground is untested.
                  </li>
                )}
                {caveats.length === 0 && suspectMonths.length === 0 && rows.length > 0 && (
                  <li className="text-[0.8125rem] leading-relaxed text-ink-2">No material caveats were recorded for this window beyond the source limits above.</li>
                )}
              </ul>
              <p className="mt-4 text-[0.75rem] leading-relaxed text-ink-3">
                Reading this pack as a reviewer?{' '}
                <Link href="/library/how-to-review-a-baseline-pack" className="underline decoration-line-2 underline-offset-2 hover:text-ink">How to review a baseline pack</Link>
                {' · '}
                <Link href="/library/what-a-baseline-can-and-cannot-prove" className="underline decoration-line-2 underline-offset-2 hover:text-ink">What a baseline can and cannot prove</Link>
                {' · '}
                <Link href="/sources" className="underline decoration-line-2 underline-offset-2 hover:text-ink">Sources &amp; licences</Link>
              </p>
            </div>
          </div>
        </section>

        <section className="mt-8 min-w-0">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div className="min-w-0">
              <p className="label">Field observations</p>
              <h2 className="display display-sm mt-2 text-ink">
                What the ground {rows.length ? `says · ${rows.length}` : 'has not yet said'}
              </h2>
              <p className="mt-1 text-sm text-ink-3">
                {rows.length
                  ? `${rows.length} observation${rows.length === 1 ? '' : 's'}${project.field_file_name ? ` from ${project.field_file_name}` : ''}, joined to this baseline and flagged where they do not fit.`
                  : 'No observations saved with this project.'}
              </p>
            </div>
            {rows.length > 0 && (
              <div className="flex items-center gap-2" data-print-hide>
                <button type="button" onClick={() => download('observations.csv', observationsToCsv(rows), 'text/csv')} className="btn btn-ghost h-9 px-3 text-sm">Export CSV</button>
                <button type="button" onClick={() => download('observations.geojson', observationsToGeojson(rows), 'application/geo+json')} className="btn btn-ghost h-9 px-3 text-sm">Export GeoJSON</button>
              </div>
            )}
          </div>
          <div className="mt-3 max-h-[32rem] overflow-auto rounded-2xl border border-rule">
            <table className="w-full min-w-[760px] border-collapse text-[0.8125rem]">
              <thead>
                <tr>
                  {['ID', 'Date', 'Lon, lat', 'Elevation (m)', 'Land cover', 'NDVI', 'Rain (mm)', 'Flags'].map((column) => (
                    <th key={column} scope="col" className="sticky top-0 bg-surface px-3 py-2 text-left font-semibold text-ink-2">{column}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.id} className="border-t border-rule/60">
                    <td className="px-3 py-1.5 text-ink-2">{row.id}</td>
                    <td className="px-3 py-1.5 text-ink-3">{row.timestamp?.slice(0, 10) ?? '—'}</td>
                    <td className="fig px-3 py-1.5 text-ink-3">{row.lon.toFixed(4)}, {row.lat.toFixed(4)}</td>
                    <td className="fig px-3 py-1.5 text-ink-2">{formatNumber(row.elevation_m, 0)}</td>
                    <td className="px-3 py-1.5 text-ink-2">{row.landcover ?? '—'}</td>
                    <td className="fig px-3 py-1.5 text-ink">{formatNumber(row.ndvi, 2)}</td>
                    <td className="fig px-3 py-1.5 text-ink-2">{formatNumber(row.rainfall_mm, 0)}</td>
                    <td className="px-3 py-1.5">{row.flags.length === 0 ? <span className="text-ink-3">ok</span> : <span className="text-caution">{row.flags.join('; ')}</span>}</td>
                  </tr>
                ))}
                {rows.length === 0 && (
                  <tr><td colSpan={8} className="px-3 py-6 text-center text-ink-3">No observations saved with this project.</td></tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        {((project.versions?.length ?? 0) > 0 || (project.comments?.length ?? 0) > 0) && (
          <details className="mt-6 rounded-2xl border border-rule bg-surface" data-print-hide>
            <summary className="flex cursor-pointer flex-wrap items-center justify-between gap-2 px-4 py-3">
              <span className="label text-ink-3">History and notes</span>
              <span className="fig text-[0.6875rem] text-ink-3">
                v{project.version ?? 1} · {project.versions?.length ?? 0} event{(project.versions?.length ?? 0) === 1 ? '' : 's'} · {project.comments?.length ?? 0} note{(project.comments?.length ?? 0) === 1 ? '' : 's'}
              </span>
            </summary>
            <div className="grid gap-5 border-t border-rule px-4 py-4 lg:grid-cols-2">
              <div>
                <p className="label text-ink-3">Versions</p>
                <ul className="mt-2 space-y-2">
                  {(project.versions ?? []).slice(-6).reverse().map((event) => (
                    <li key={`${event.version}-${event.at}`} className="border-l-2 border-rule pl-3 text-[0.8125rem] leading-relaxed text-ink-2">
                      <span className="block text-[0.6875rem] text-ink-3">v{event.version} · {event.at.slice(0, 10)} · {event.by}</span>
                      {event.event}
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <p className="label text-ink-3">Notes</p>
                {(project.comments?.length ?? 0) === 0 ? (
                  <p className="mt-2 text-[0.8125rem] text-ink-3">No notes yet. Add one from the Evidence Room.</p>
                ) : (
                  <ul className="mt-2 space-y-2">
                    {(project.comments ?? []).slice(-6).map((comment) => (
                      <li key={comment.id} className="border-l-2 border-rule pl-3 text-[0.8125rem] leading-relaxed text-ink-2">
                        <span className="block text-[0.6875rem] text-ink-3">{comment.by} · {comment.at.slice(0, 10)}</span>
                        {comment.text}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          </details>
        )}
      </main>
    </div>
  );
}
