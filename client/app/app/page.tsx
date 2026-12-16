"use client";

import { useState, useRef, useCallback, useEffect, useMemo, type ReactNode } from 'react';
import dynamic from 'next/dynamic';
import {
  MapPin, Loader2, Globe, Satellite, Download,
  Link2, FileText, Info, Upload, Share2, ChevronDown, Check, X, Copy, Bell
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { SiteHeader } from '@/components/SiteHeader';
import { Input } from '@/components/ui/input';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Label } from '@/components/ui/label';
import { FeatureCollection, Geometry, GeoJsonObject } from "geojson";
import TimeSection, { type RainPoint, type VegPoint } from '@/components/TimeSection';
import { FieldDataPanel } from '@/components/FieldDataPanel';
import { useToast } from '@/hooks/use-toast';
import { computeStartDate } from '@/lib/window';
import { fractionOfEstimate, secondsSince } from '@/lib/elapsed';
import { trackEvent } from '@/lib/analytics';
import { enrichObservations, type EnrichedObservation, type Observation } from '@/lib/observations';
import { BASEMAPS, type BasemapId } from '@/lib/basemaps';
import MapLegend, { type LegendClass } from '@/components/MapLegend';
import { LANDCOVER_COLOURS, LANDCOVER_LABELS, LANDCOVER_NAME_TO_CODE } from '@/lib/landcover';
import { DEM_FALLBACK, NDVI_FALLBACK, numericRange, rangeQuery } from '@/lib/mapScales';


import { buildSeriesCsv, type RainRow, type VegRow } from '@/lib/exportCsv';
import { buildEvidenceManifest } from '@/lib/manifest';
// Dynamic imports to avoid SSR issues with Leaflet
const MapComponent = dynamic(() => import('@/components/MapComponent'), {
  ssr: false,
  loading: () => (
    <div className="flex h-[600px] items-center justify-center bg-void">
      <div className="flex items-center gap-2.5">
        <Globe className="h-5 w-5 animate-spin text-signal" />
        <span className="label">Loading map</span>
      </div>
    </div>
  )
});

/* The four public datasets this reads, named in the open.

   This is the credibility move, and it is placed above the headline on purpose:
   a land manager or an EIA reviewer can look up every one of these and find what
   they claim to be. No adjective a marketing department could invent would make
   the same argument, and putting the evidence before the claim is also the more
   confident order — it says the product does not need the claim to be believed. */
interface SearchResult {
  place_id: number;
  display_name: string;
  lat: string;
  lon: string;
  boundingbox: [string, string, string, string];
}

interface BoundingBox {
  north: number;
  south: number;
  east: number;
  west: number;
}

interface AnalysisWarning {
  message: string;
  status?: string;
}

interface SubmissionState {
  state: string;
  reason?: string | null;
  cacheKey?: string;
}

interface WorkPlan {
  indicator?: string;
  resolution_m?: number;
  resolution_km?: number;
  reason?: string;
  months?: number;
  /** Months actually read: the series plus the years forming its normal. */
  months_to_read?: number;
  pixels_analysed?: number;
  estimated_seconds?: number;
  estimate_basis?: string;
}

interface OfflineOffer {
  areaKm2: number;
  limitKm2: number;
  plans: Array<WorkPlan & { already_computed?: boolean }>;
  queued: string[];
  /** Modules that were asked for and never reached the reading room. */
  refused?: string[];
}

interface ClimateVegSeries {
  status: string;
  source?: string | null;
  resolution_km?: number | null;
  months?: number | null;
  thin_months?: string[];
  caveat?: string | null;
  climatology?: { standard?: string | null; start?: string | null; end?: string | null } | null;
  series?: Array<{
    month: string; value: number; min?: number; max?: number;
    normal?: number; anomaly?: number; anomaly_pct?: number | null;
  }>;
}

interface JobProgress {
  state: string;
  indicator: string;
  submittedAt?: string | null;
  startedAt?: string | null;
  finishedAt?: string | null;
  attempts?: number;
  reason?: string | null;
  months?: number | null;
}

type DatasetId = 'dem' | 'landcover' | 'landcover_history' | 'ndvi' | 'rainfall';
type ThematicLayer = 'dem' | 'landcover' | 'ndvi' | 'landcover_history' | 'landcover_change';

interface LegendData {
  title: string;
  subtitle?: string | null;
  gradient?: string;
  minLabel?: string;
  maxLabel?: string;
  classes?: LegendClass[];
}

// Pasted above roughly this length and chat clients, email servers and proxies
// start truncating, so the link stops being a link.
const SHARE_URL_LIMIT = 8000;

const DATASET_IDS: readonly DatasetId[] = ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'];

const DATASET_OPTIONS: Array<{
  id: DatasetId | 'landcover_history';
  label: string;
  description: string;
}> = [
  { id: 'dem', label: 'Elevation & terrain', description: 'Elevation range and terrain type' },
  { id: 'landcover', label: 'Land cover', description: 'Land-cover classes from Esri 10 m Land Cover' },
  { id: 'landcover_history', label: 'Land cover history (per year)', description: 'Annual classes 2017–2023, one percentage per class per year' },
  { id: 'ndvi', label: 'Vegetation (NDVI)', description: 'Vegetation greenness from satellite imagery' },
  { id: 'rainfall', label: 'Rainfall & drought', description: 'Rainfall totals and comparison with the long-term average' },
];


// These mirror the declared contract in contract.py. Generate them from
// /openapi.json rather than keeping a hand-written copy: a duplicated literal
// that drifted once already and shipped a stale limit to production.
type EvidenceStatus = 'observed' | 'derived' | 'modelled' | 'unconfirmed';
type ModuleStatus =
  | 'ok' | 'not_requested' | 'not_computed' | 'area_exceeded'
  | 'no_valid_pixels' | 'unavailable' | 'skipped' | 'error' | 'busy';

interface ModuleEvidence {
  status: EvidenceStatus;
  source?: string | null;
  method?: string | null;
  note?: string | null;
  doi?: string | null;
  license?: string | null;
  retrieved?: string | null;
}

interface TerrainStats {
  slope_mean_deg?: number | null;
  slope_p95_deg?: number | null;
  slope_classes_pct?: Record<string, number> | null;
  aspect_dominant?: string | null;
  aspect_dominant_pct?: number | null;
  north_facing_pct?: number | null;
  south_facing_pct?: number | null;
  ruggedness_mean_m?: number | null;
  ruggedness_p95_m?: number | null;
}

interface DemStats {
  status: ModuleStatus;
  evidence?: ModuleEvidence;
  valid_pixel_count?: number;
  valid_pixel_fraction?: number;
  mean?: number;
  min?: number;
  max?: number;
  std?: number;
  p05?: number;
  p95?: number;
  min_is_outlier?: boolean;
  max_is_outlier?: boolean;
  elevation_range_m?: number;
  robust_range_m?: number;
  terrain_range_basis?: string;
  terrain_type?: string;
  terrain?: TerrainStats | null;
  error?: string;
}

interface SensorProvenance {
  id: string;
  label: string;
  collection: string;
  native_resolution_m: number;
  archive_start: string;
  ndvi: string;
  cloud_mask: string;
  scale?: number;
  offset?: number;
  mask_authoritative?: boolean;
}

interface DemStats {
  status: ModuleStatus;
  evidence?: ModuleEvidence;
  mean?: number;
  min?: number;
  max?: number;
  std?: number;
  terrain_type?: string;
  terrain?: TerrainStats | null;
  valid_pixel_fraction?: number;
  tiles?: string[];
  [key: string]: unknown;
}

interface NdviStats {
  status: ModuleStatus;
  evidence?: ModuleEvidence;
  mean?: number;
  min?: number;
  max?: number;
  std?: number;
  p25?: number;
  p75?: number;
  scene_count?: number;
  resolution_m?: number;
  method?: string;
  warning?: string;
  source?: string;
  valid_pixel_count?: number;
  valid_pixel_fraction?: number;
  scenes_examined?: number;
  sensor?: SensorProvenance;
  sensor_reason?: string;
  window?: { start?: string; end?: string };
  scene_ids?: string[];
  scene_dates?: string[];
}

interface LandcoverStats {
  status: ModuleStatus;
  evidence?: ModuleEvidence;
  classes?: Record<string, number>;
  dominant_class?: string;
  dominant_percentage?: number;
  valid_pixel_count?: number;
  year?: number;
  tiles?: string[];
  // Declared explicitly: the index signature below would otherwise make this
  // `unknown`, and the arithmetic in the working panel would not type-check.
  valid_pixel_fraction?: number;
  resolution_m?: number;
  error?: string;
  [key: string]: unknown;
}

interface LandcoverHistoryYear {
  year: number;
  month?: string;
  classes?: Record<string, number>;
  dominant_class?: string;
  dominant_percentage?: number;
}

interface AoiQuality {
  status: string;
  valid: boolean;
  vertices?: number;
  reasons?: string[];
}

interface ConfidenceRow {
  label: string;
  grade: 'high' | 'medium' | 'low';
  reasons: string[];
}

interface AlertBreach {
  rule: string;
  summary?: string | null;
  value?: number | null;
  threshold?: number | null;
  month?: string | null;
  source?: string | null;
}

interface AlertsResponse {
  status: string;
  breaches?: AlertBreach[];
  delivery?: { email?: boolean; webhook?: boolean };
}

interface BenchmarkResponse {
  status: string;
  reason?: string;
  area?: { name?: string | null; level?: number | null; country?: string | null; area_km2?: number | null };
  year?: number | null;
  landcover?: { classes?: Record<string, number>; resolution_m?: number | null };
}

interface LandcoverTransition {
  from_code: number;
  to_code: number;
  from_label: string;
  to_label: string;
  area_km2: number;
  changed_pct: number;
}

interface LandcoverChange {
  status: ModuleStatus;
  from_year: number;
  to_year: number;
  changed_area_km2: number;
  changed_pct: number;
  stable_pct: number;
  total_area_km2: number;
  resolution_m?: number;
  transitions?: LandcoverTransition[];
  net?: Array<{
    code: number; label: string; from_pct: number; to_pct: number;
    delta_pct: number; delta_km2: number;
  }>;
}

interface LandcoverHistoryStats {
  status: ModuleStatus;
  evidence?: ModuleEvidence;
  indicator?: string;
  source?: string;
  collection?: string;
  resolution_m?: number;
  resolution_coarser_than_target?: boolean;
  window?: { start?: string; end?: string };
  requested_window?: { start?: string; end?: string };
  series?: LandcoverHistoryYear[];
  change?: LandcoverChange | null;
  source_collection?: string;
  reason?: string;
  message?: string;
  error?: string;
}

interface RainfallSummary {
  latest_month?: string;
  latest_precip_mm?: number;
  latest_anomaly_pct?: number | null;
  driest_month?: { month: string; precip_mm: number };
  wettest_month?: { month: string; precip_mm: number };
  trailing_12m?: {
    ending: string; months: number; precip_mm: number;
    normal_mm: number; anomaly_mm: number; anomaly_pct: number | null;
  } | null;
  suspect_months?: string[];
}

interface RainfallClimatology {
  standard?: string | null;
  start?: string | null;
  end?: string | null;
  annual_mean_mm?: number | null;
  monthly_mean_mm?: Record<string, number>;
}

interface RainfallResult {
  status: ModuleStatus;
  evidence?: ModuleEvidence;
  label?: string | null;
  indicator?: string | null;
  source?: string | null;
  doi?: string | null;
  license?: string | null;
  retrieved?: string | null;
  resolution_km?: number | null;
  grid_cells?: number | null;
  product?: string | null;
  processing_version?: string | null;
  window?: { start?: string; end?: string } | null;
  climatology?: RainfallClimatology | null;
  suspect_months?: string[];
  series?: Array<{ month: string; precip_mm: number; normal_mm: number; anomaly_mm?: number | null; anomaly_pct: number | null }>;
  summary?: RainfallSummary;
  message?: string;
  reason?: string;
}

interface AnalysisMetadata {
  bbox_area_km2?: number;
  /** The box, so "which unit is this in?" needs no second measurement. */
  bbox?: number[];
  datasets?: string[];
  mode?: string;
  /** Short-lived key for the stored outline, so tiles do not carry geometry. */
  area_key?: string;
  applied_resolution_m?: Record<string, number>;
}

interface Summary {
  dem?: DemStats | null;
  ndvi?: NdviStats | null;
  landcover?: LandcoverStats | null;
  landcover_history?: LandcoverHistoryStats | null;
  rainfall?: RainfallResult | null;
  country?: string | null;
  /** Administrative chain from the boundary service: country, region, district. */
  admin?: {
    country?: string | null;
    admin1?: string | null;
    admin2?: string | null;
  } | null;
  analysis?: AnalysisMetadata;
  caveats?: string[];
}

/* The results pane is driven by a phase machine rather than a string protocol.
   `response` used to hold either prose or "Error: ..."; the two were told apart
   by prefix-splitting at render time, which made the error branch a fragile parse
   of its own output. Phases make "what shows now" a single switch that every
   async handler dispatches into. */
type ResultPhase = 'idle' | 'searching' | 'error' | 'success';
/* The administrative place this outline sits in, as specific as we know it:
   country · region (ADM1) · district (ADM2). A country alone names a large unit;
   the chain under it names the place. Falls back to the country when the finer
   levels did not resolve. */
function locationLabel(summary: Summary): string {
  const admin = summary.admin;
  const parts = [admin?.country ?? summary.country, admin?.admin1, admin?.admin2];
  return parts.filter((part): part is string => Boolean(part)).join(' · ');
}

interface ResultError {
  headline: string;
  detail?: string;
}

function isDatasetId(value: string): value is DatasetId {
  return DATASET_OPTIONS.some((dataset) => dataset.id === value);
}

function formatNumber(value: number | null | undefined, maximumFractionDigits = 1): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return new Intl.NumberFormat(undefined, { maximumFractionDigits }).format(value);
}

/** The lon/lat bounds of any supported GeoJSON shape, or null. */
function geojsonBbox(geojson: unknown): [number, number, number, number] | null {
  let minLon = Infinity;
  let minLat = Infinity;
  let maxLon = -Infinity;
  let maxLat = -Infinity;
  const walk = (node: unknown): void => {
    if (!Array.isArray(node)) return;
    if (typeof node[0] === 'number' && typeof node[1] === 'number') {
      const lon = node[0];
      const lat = node[1];
      if (lon < minLon) minLon = lon;
      if (lon > maxLon) maxLon = lon;
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
      return;
    }
    node.forEach(walk);
  };
  const collect = (g: unknown): void => {
    if (!g || typeof g !== 'object') return;
    const geo = g as {
      type?: string;
      coordinates?: unknown;
      geometry?: unknown;
      features?: unknown[];
      geometries?: unknown[];
    };
    if (geo.type === 'FeatureCollection' && Array.isArray(geo.features)) {
      geo.features.forEach(collect);
      return;
    }
    if (geo.type === 'Feature') {
      collect(geo.geometry);
      return;
    }
    if (geo.type === 'GeometryCollection' && Array.isArray(geo.geometries)) {
      geo.geometries.forEach(collect);
      return;
    }
    walk(geo.coordinates);
  };
  collect(geojson);
  if (!Number.isFinite(minLon) || !Number.isFinite(minLat)) return null;
  return [minLon, minLat, maxLon, maxLat];
}

/** An approximate ground area for a lon/lat box, in km². */
function bboxAreaKm2(bbox: [number, number, number, number] | null): number | null {
  if (!bbox) return null;
  const [minLon, minLat, maxLon, maxLat] = bbox;
  const lat = ((minLat + maxLat) / 2) * Math.PI / 180;
  const width = (maxLon - minLon) * 111.32 * Math.cos(lat);
  const height = (maxLat - minLat) * 110.57;
  return Math.abs(width * height);
}

function landcoverEntries(landcover: LandcoverStats): Array<[string, number]> {
  const classes = landcover.classes && typeof landcover.classes === 'object'
    ? landcover.classes
    : Object.fromEntries(
        Object.entries(landcover).filter(
          ([code, value]) => /^\d+$/.test(code) && typeof value === 'number',
        ),
      ) as Record<string, number>;

  return Object.entries(classes)
    .filter(([, value]) => typeof value === 'number' && Number.isFinite(value) && value > 0.05)
    .sort(([, first], [, second]) => second - first);
}

function landcoverLegendFromCodes(classes: Record<string, number>): LegendClass[] {
  return landcoverEntries({ status: 'ok', classes } as LandcoverStats).map(([code, percentage]) => ({
    label: LANDCOVER_LABELS[code] || code,
    color: LANDCOVER_COLOURS[code] || '#6b7280',
    value: `${formatNumber(percentage, 1)}%`,
  }));
}

function landcoverLegend(classes: Record<string, number>): LegendClass[] {
  const codes = Object.keys(classes).some((key) => /^\d+$/.test(key));
  return codes ? landcoverLegendFromCodes(classes) : landcoverLegendFromNames(classes);
}

function landcoverLegendFromNames(classes: Record<string, number>): LegendClass[] {
  return Object.entries(classes)
    .filter(([, percentage]) => typeof percentage === 'number' && Number.isFinite(percentage) && percentage > 0.05)
    .sort(([, first], [, second]) => second - first)
    .map(([name, percentage]) => {
      const code = LANDCOVER_NAME_TO_CODE[name.toLowerCase()];
      return {
        label: name,
        color: code ? LANDCOVER_COLOURS[code] : '#6b7280',
        value: `${formatNumber(percentage, 1)}%`,
      };
    });
}

// Least-squares slope of the series per year. A mean tells you where a place is;
// a trend tells you which way it is going, and that is the question a manager
// actually asks.
function trendPerYear(series: Array<{ month: string; precip_mm: number }>): number | null {
  if (series.length < 24) return null;
  const first = Date.parse(series[0].month + '-01T00:00:00Z');
  if (Number.isNaN(first)) return null;
  const xs = series.map((r) => (Date.parse(r.month + '-01T00:00:00Z') - first) / (365.25 * 86400000));
  const ys = series.map((r) => r.precip_mm);
  const n = xs.length;
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0; let den = 0;
  for (let i = 0; i < n; i += 1) {
    num += (xs[i] - meanX) * (ys[i] - meanY);
    den += (xs[i] - meanX) ** 2;
  }
  return den === 0 ? null : num / den;
}

/**
 * Backend error codes, in words.
 *
 * These used to arrive as the evidence note verbatim, so a user read
 * `landcover_area_exceeded` where a sentence belonged. Translating at the
 * presentation boundary rather than in the API means a code added later cannot
 * leak: anything unrecognised falls through to a sentence that at least says
 * something went wrong and what to try.
 */
const ERROR_COPY: Record<string, string> = {
  elevation_unavailable:
    'No elevation data covers this area. Try a location nearer a land mass, or check the coordinates.',
  no_valid_elevation_pixels:
    'Elevation data exists for this region but not inside the boundary. The outline may be in the sea or on the wrong side of the antimeridian.',
  landcover_unavailable:
    'No land-cover data covers this area.',
  no_valid_landcover_pixels:
    'Land-cover data exists for this region but not inside the boundary.',
  landcover_area_exceeded:
    // Promised a coarser offline read that the async path does not implement:
    // both the DEM and the land-cover readers take their tiles at native
    // resolution, so a large area queued for them still reads 10 m. Saying so is
    // better than offering a remedy that does not exist.
    'Land cover is read at 10 m and a large area still is, so drawing a smaller boundary is the only way to get it. Elevation and vegetation layers cover large areas at a coarser resolution.',
};

/** An untranslated code is a defect, so never render one. */
function readableNote(note?: string | null): string | null {
  if (!note) return null;
  const known = ERROR_COPY[note];
  if (known) return known;
  if (/^[a-z0-9]+(_[a-z0-9]+)+$/.test(note)) {
    return 'This source could not be read for the area. Try a smaller boundary.';
  }
  return note;
}

function EvidenceLine({
  evidence,
  status,
}: {
  evidence?: ModuleEvidence;
  status: ModuleStatus;
}) {
  if (!evidence && status === 'ok') return null;
  const kind = evidence?.status;
  return (
    <p className="fig mt-2 flex flex-wrap items-baseline gap-x-2 gap-y-1 text-xs">
      {kind && <span className={`status status-${kind}`}>{kind}</span>}
      {evidence?.source && <span className="text-ink-2">{evidence.source}</span>}
      {readableNote(evidence?.note) && (
        <span className="text-ink-2">{readableNote(evidence?.note)}</span>
      )}
      {status !== 'ok' && <span className="text-ink-3">{STATUS_COPY[status]}</span>}
    </p>
  );
}

const STATUS_COPY: Record<ModuleStatus, string> = {
  ok: 'reported',
  not_requested: 'not requested',
  not_computed: 'not computed',
  area_exceeded: 'area too large',
  no_valid_pixels: 'no valid pixels',
  unavailable: 'unavailable',
  skipped: 'skipped',
  error: 'error',
  busy: 'busy',
};

/** The sentence a rainfall figure needs when the grid is coarser than the outline.
 *
 * An ERA5 "area mean" over a small paddock is one 28 km cell, which says the same
 * thing about 10 km2 and about 600 km2. Saying so is cheap; leaving it in a
 * collapsed disclosure is how a reader ends up trusting four square kilometres of
 * precision that is not there.
 */
function overSpecified(rain: {
  grid_cells?: number | null;
  resolution_km?: number | null;
  bbox_area_km2?: number | null;
  label?: string | null;
}): string | null {
  const cell = rain.resolution_km ?? 27.8;
  const cellKm2 = cell * cell;
  // The strongest case for this warning is exactly one cell standing for a small
  // outline, and the first version of this function suppressed it by requiring
  // two or more cells. Found by driving the page, not by reading it.
  if (rain.bbox_area_km2 == null) {
    return rain.grid_cells === 1
      ? `One grid cell of about ${Math.round(cellKm2 / 100) * 100} km² covers this outline, so the figure is the cell's and not the outline's.`
      : null;
  }
  if (rain.bbox_area_km2 >= cellKm2 * 0.7) return null;
  return `This outline is about ${Math.round(rain.bbox_area_km2).toLocaleString()} km² and one grid cell is about ${Math.round(cellKm2 / 100) * 100} km², so the figure is the cell's rather than the outline's.`;
}

function stamp(value?: string | null): string | null {
  return value ? value.replace('T', ' ').slice(0, 19) : null;
}

/** Totals over the months actually served, not over the requested window.
 *
 * `summary.trailing_12m` is null for any window with fewer than 12 observed
 * months, so the card used to show "—" beside a measure that showed a total.
 * Summing the served series keeps the headline, the card and the chart on the
 * same span, and the same-span normal beside it makes the comparison honest.
 */
function rainfallTotals(rain: RainfallResult) {
  const series = rain.series ?? [];
  const total = series.reduce((sum, month) => sum + (month.precip_mm ?? 0), 0);
  const normal = series.reduce((sum, month) => sum + (month.normal_mm ?? 0), 0);
  const months = series.length;
  const anomalyPct = normal > 0 ? ((total - normal) / normal) * 100 : null;
  return {
    series,
    total,
    normal,
    months,
    anomalyPct,
    first: series[0]?.month ?? null,
    last: series.at(-1)?.month ?? null,
  };
}

/* Show your working, one section at a time. Everything here was already computed
   and discarded: grid cells, pixels, scenes examined, valid-pixel fraction, and
   the resolution actually read against the one requested. */
function Working({
  rows,
}: {
  rows?: Array<[string, string | number | null | undefined]>;
}) {
  const present = (rows || []).filter(
    ([, value]) => value !== null && value !== undefined && value !== '',
  );
  if (!present.length) return null;
  return (
    <details className="working">
      <summary>Show the working</summary>
      <dl className="working-grid">
        {present.map(([term, value]) => (
          <div key={term} style={{ display: 'contents' }}>
            <dt>{term}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
    </details>
  );
}

/* A wait, described. The stages the worker actually goes through, and the
   conditions it will run under, instead of a spinner over a pending. */
function minutes(seconds?: number | null): string {
  if (seconds == null) return 'under a minute';
  if (seconds < 90) return `about ${Math.round(seconds / 15) * 15} seconds`;
  return `about ${Math.round(seconds / 60)} minutes`;
}

/** Seconds since `when`, ticking while the caller wants it live.

   The job record carries timestamps, so the elapsed figure is read from those
   rather than measured from mount -- a page refreshed mid-job shows the same
   wait it would have shown without the refresh, instead of restarting at zero.
   It ticks only when asked to, because an always-on interval is a battery cost
   paid for a number nobody is looking at.
 */
function useElapsedSince(when?: string | null, live = false): number | null {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!live || !when) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [live, when]);
  return secondsSince(when, now);
}

/* Everything that leaves the app, behind one action. Six buttons in a row --
   copy link, CSV, JSON, print, remove -- read as a toolbar and were read as
   clutter; the reading itself was what the page was about. One trigger that
   opens a short list keeps the export reachable without competing with the
   finding, and groups "take this with me" apart from "delete it". */
function ReadingActions({
  shareLink,
  summaryText,
  onCopyLink,
  onCsv,
  onJson,
  reportUrl,
  onManifest,
  linkCopied,
  vegetationPending,
}: {
  shareLink?: string;
  summaryText?: string;
  onCopyLink: () => void;
  onCsv: () => void;
  onJson: () => void;
  reportUrl?: string;
  onManifest?: () => void;
  linkCopied?: boolean;
  vegetationPending?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [summaryCopied, setSummaryCopied] = useState(false);
  const wrap = useRef<HTMLDivElement | null>(null);
  const copySummary = async () => {
    if (!summaryText) return;
    try {
      await navigator.clipboard.writeText(summaryText);
      setSummaryCopied(true);
      window.setTimeout(() => setSummaryCopied(false), 2000);
    } catch {
      /* clipboard unavailable; the JSON export is the fallback */
    }
  };

  useEffect(() => {
    if (!open) return;
    const onPointer = (event: MouseEvent) => {
      if (wrap.current && !wrap.current.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onPointer);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onPointer);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const item =
    'fig flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-[0.8125rem] text-ink-2 transition-colors duration-150 hover:bg-surface hover:text-ink';

  return (
    <div className="relative" ref={wrap} data-print-hide>
      <Button
        size="sm"
        variant="outline"
        aria-expanded={open}
        aria-haspopup="menu"
        onClick={() => setOpen((value) => !value)}
      >
        <Share2 className="h-3.5 w-3.5" />
        Share / export
        <ChevronDown className={`h-3.5 w-3.5 transition-transform duration-200 ${open ? 'rotate-180' : ''}`} />
      </Button>

      {open && (
        <div
          role="menu"
          className="fig absolute left-0 z-30 mt-2 w-64 overflow-hidden rounded-xl border border-rule bg-raised p-1.5 shadow-[0_18px_50px_-12px_rgba(0,0,0,0.65)]"
        >
          <p className="label px-2.5 pb-1.5 pt-1 text-ink-3">Share or export</p>
          {summaryText && (
            <button type="button" role="menuitem" className={item} onClick={() => void copySummary()}>
              {summaryCopied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
              {summaryCopied ? 'Summary copied' : 'Copy the summary'}
            </button>
          )}
          {shareLink && (
            <button type="button" role="menuitem" className={item} onClick={onCopyLink}>
              {linkCopied ? <Check className="h-3.5 w-3.5" /> : <Link2 className="h-3.5 w-3.5" />}
              {linkCopied ? 'Link copied' : 'Copy the link'}
            </button>
          )}
          <button type="button" role="menuitem" className={item} onClick={onCsv}>
            <Download className="h-3.5 w-3.5" />
            Download the monthly series (CSV)
          </button>
          {vegetationPending && (
            <p className="px-2.5 py-1 text-[0.75rem] text-ink-3">
              Vegetation is still loading — the CSV will be rainfall only until it finishes.
            </p>
          )}
          <button type="button" role="menuitem" className={item} onClick={onJson}>
            <Download className="h-3.5 w-3.5" />
            Download the reading (JSON)
          </button>
          {reportUrl && (
            <a href={reportUrl} download className={item} role="menuitem">
              <FileText className="h-3.5 w-3.5" />
              Download report (PDF)
            </a>
          )}
          {onManifest && (
            <button type="button" role="menuitem" className={item} onClick={onManifest}>
              <FileText className="h-3.5 w-3.5" />
              Download evidence manifest
            </button>
          )}
          {shareLink && (
            <code className="mx-2.5 mt-1.5 block truncate rounded-md border border-rule bg-void px-2 py-1 text-[0.75rem] text-ink-3">
              {shareLink}
            </code>
          )}
        </div>
      )}
    </div>
  );
}

const PACK_DATASET_LABELS: Record<string, string> = {
  dem: 'Elevation',
  landcover: 'Land cover',
  landcover_history: 'Land-cover history',
  ndvi: 'Vegetation (NDVI)',
  rainfall: 'Rainfall',
};

function PackPreview({
  open,
  onClose,
  location,
  windowLabel,
  datasets,
  reportUrl,
  onManifest,
}: {
  open: boolean;
  onClose: () => void;
  location: string;
  windowLabel: string | null;
  datasets: string[];
  reportUrl?: string;
  onManifest: () => void;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;
  const labels = datasets.map((id) => PACK_DATASET_LABELS[id] || id).join(' · ');

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-void/70 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="pack-preview-title"
      data-print-hide
    >
      <button
        type="button"
        className="absolute inset-0 cursor-default"
        onClick={onClose}
        aria-label="Close pack preview"
        tabIndex={-1}
      />
      <div className="relative max-h-[85vh] w-full max-w-2xl overflow-auto rounded-2xl border border-rule bg-surface p-5 shadow-2xl sm:p-6">
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="label text-signal">Pack preview</p>
            <h2 id="pack-preview-title" className="mt-1 text-xl font-semibold tracking-tight">
              What the reviewer receives
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-rule text-ink-2 transition-colors hover:bg-surface hover:text-ink"
            aria-label="Close pack preview"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 grid gap-2 sm:grid-cols-2">
          <div className="rounded-xl border border-rule bg-raised/40 p-3">
            <p className="text-[0.625rem] uppercase tracking-[0.12em] text-ink-3">Site</p>
            <p className="mt-1 text-sm text-ink">{location || '—'}</p>
          </div>
          <div className="rounded-xl border border-rule bg-raised/40 p-3">
            <p className="text-[0.625rem] uppercase tracking-[0.12em] text-ink-3">Window</p>
            <p className="mt-1 text-sm text-ink">{windowLabel || '—'}</p>
          </div>
          <div className="rounded-xl border border-rule bg-raised/40 p-3">
            <p className="text-[0.625rem] uppercase tracking-[0.12em] text-ink-3">Datasets</p>
            <p className="mt-1 text-sm text-ink">{labels || '—'}</p>
          </div>
          <div className="rounded-xl border border-rule bg-raised/40 p-3">
            <p className="text-[0.625rem] uppercase tracking-[0.12em] text-ink-3">Evidence</p>
            <p className="mt-1 text-sm text-ink">Source, date, method, confidence, caveats</p>
          </div>
        </div>

        <div className="mt-4 rounded-xl border border-rule bg-raised/40 p-4">
          <p className="label text-ink-3">Contents</p>
          <ul className="mt-2 space-y-1.5 text-sm leading-relaxed text-ink-2">
            <li>PDF dossier with findings, measures, provenance and limitations.</li>
            <li>JSON and CSV for machines, tables and follow-up.</li>
            <li>Evidence manifest: sources, dates, methods, processing versions.</li>
            <li>Tiles where the reading produced them.</li>
            <li>Field observations, if attached, with enrichment and flags.</li>
          </ul>
        </div>

        <div className="mt-4 rounded-xl border border-caution/30 bg-caution/10 p-4 text-sm leading-relaxed text-caution">
          <p className="font-medium text-ink">What it is not</p>
          <p className="mt-1">
            Certification, legal advice, field verification, or a compliance verdict.
            Missing sources are shown as queued/limited; confidence and caveats are
            part of the pack.
          </p>
        </div>

        <div className="mt-5 flex flex-wrap gap-2">
          {reportUrl && (
            <a href={reportUrl} target="_blank" rel="noreferrer" className="btn btn-primary h-9 px-4 text-sm font-semibold">
              Download report (PDF)
            </a>
          )}
          <button type="button" onClick={onManifest} className="btn btn-ghost h-9 px-4 text-sm font-semibold">
            Download manifest
          </button>
          <button type="button" onClick={onClose} className="btn btn-ghost h-9 px-4 text-sm font-semibold">
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

/* The per-source detail, behind one disclosure.

   The page used to stack the reading, four source cards and the measures into
   one column, so the finding -- the prose -- was the fourth thing down the page
   and the wall of panels said nothing about which part mattered. The reading and
   the headline measures are now the page; the provenance for each source is one
   disclosure away, and that disclosure names how many sources are behind it and
   how each was read, so opening it is a choice rather than a scroll.
 */
function SourceDetail({
  summary,
  selectedDatasets,
  submission,
  vegetationSeries,
}: {
  summary: Summary;
  selectedDatasets: string[];
  submission?: SubmissionState;
  vegetationSeries?: ClimateVegSeries | null;
}) {
  // Closed on arrival. The summary line ("4 of 4 selected data sources
  // available, with resolution and method") is enough to say the evidence is
  // there; the cards are one disclosure away, not the first thing on the page.
  const [open, setOpen] = useState(false);
  const requested = new Set((summary.analysis?.datasets || selectedDatasets).filter(isDatasetId));
  const datasets = DATASET_IDS.filter((dataset) => requested.has(dataset));
  const read = datasets.filter(
    (dataset) => (summary[dataset as keyof Summary] as { status?: string } | undefined)?.status === 'ok',
  );
  const missing = datasets.filter((dataset) => !read.includes(dataset));
  const missingText = missing.length
    ? ` — ${missing.map((dataset) => WORK_LABELS[dataset] || dataset).join(', ')} missing`
    : '';
  return (
    <div className="rule-t pt-5" data-print-hide={open ? undefined : true}>
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="group flex w-full items-baseline justify-between gap-4 text-left"
      >
        <span>
          <span className="block text-sm font-semibold text-ink">
            {open ? 'Hide evidence and method' : 'Evidence and method'}
          </span>
          <span className="mt-1 block text-sm font-medium text-ink-2">
            {read.length} of {datasets.length} sources have results{missingText}.
          </span>
        </span>
        <ChevronDown
          className={`h-4 w-4 shrink-0 text-ink-3 transition-transform duration-200 group-hover:text-ink ${
            open ? 'rotate-180' : ''
          }`}
        />
      </button>
      {open && (
        <div className="grid gap-x-10 gap-y-2 pt-5">
          {datasets.map((dataset) => (
            <DatasetResultCard
              key={dataset}
              dataset={dataset}
              summary={summary}
              submission={submission}
              vegetationSeries={vegetationSeries}
            />
          ))}
        </div>
      )}
    </div>
  );
}

/** What each module is called, for the reading room's rows. */
const WORK_LABELS: Record<string, string> = {
  dem: 'Elevation',
  landcover: 'Land cover',
  landcover_history: 'Land cover history',
  ndvi: 'Vegetation',
  rainfall: 'Rainfall',
  vegetation_series: 'Veg. series',
};

/* Words for the waiting, one per module, cycling while it reads.
   These are not flavour text: each names the step the pipeline is actually taking
   at that moment, so a reader who waits three minutes learns what the wait is
   made of. That is the difference between a wait that feels served and one that
   feels ignored -- the Underground's best satisfaction investment was not faster
   trains, it was a board telling you when the next one came. */
const WORKING_WORDS: Record<string, string[]> = {
  rainfall: [
    'reading one CHIRPS month at a time',
    'each month is one 5.6 km grid cell',
    'averaging the satellite band and the gauges',
    'forming the 1991–2020 normal beside it',
  ],
  ndvi: [
    'reading MODIS 16-day composites',
    'NASA cloud-masked them, so no cloud call here',
    'stacking the months into one series',
    'building the normal the anomaly is measured against',
  ],
  vegetation_series: [
    'reading MODIS 16-day composites',
    'NASA cloud-masked them, so no cloud call here',
    'stacking the months into one series',
    'building the normal the anomaly is measured against',
  ],
  dem: [
    'reading Copernicus DEM at 30 m',
    'TanDEM-X radar, so no cloud gaps',
    'taking the range across the outline',
  ],
  landcover: [
    'reading Esri 10 m Land Cover',
    'one annual classification, so it reflects the year',
    'sorting every pixel into its class',
  ],
  landcover_history: [
    'reading one annual land-cover map',
    'one classification per year, not a continuous series',
    'sorting each year into its dominant class',
  ],
};

/** One module's row while it is being read in the reading room. */
function WorkRow({
  indicator,
  product,
  label,
  state,
  reads,
  startedAt,
  submittedAt,
}: {
  indicator: string;
  product?: 'rainfall' | 'chirps';
  label: string;
  state: 'waiting' | 'active' | 'refused' | 'already';
  reads?: number;
  startedAt?: string | null;
  submittedAt?: string | null;
}) {
  // A slow cycle on purpose: fast enough to feel alive, slow enough to be read.
  const [tick, setTick] = useState(0);
  const words = indicator === 'rainfall'
    ? product === 'chirps'
      ? ['reading one CHIRPS month at a time', 'each month is one 5.6 km grid cell',
        'averaging the satellite band and the gauges', 'forming the 1991–2020 normal beside it']
      : ['reading one ERA5 month at a time', 'each month is one 27.8 km grid cell',
        'reading the reanalysis record', 'forming the 1991–2020 normal beside it']
    : WORKING_WORDS[indicator] ?? ['reading'];
  const live = state === 'active';
  const elapsed = useElapsedSince(startedAt ?? submittedAt, live);

  useEffect(() => {
    if (!live) return;
    const id = setInterval(() => setTick((value) => value + 1), 2600);
    return () => clearInterval(id);
  }, [live]);

  const refused = state === 'refused';
  return (
    <div className="fig flex items-center gap-3 border-b border-rule/60 py-2.5 last:border-b-0">
      <span className="w-[7.5rem] shrink-0 text-[0.8125rem] text-ink">{label}</span>
      <span className="min-w-0 flex-1">
        {refused ? (
          <span className="text-[0.8125rem] text-bare">never reached the reading room</span>
        ) : state === 'already' ? (
          // The plan above already says the module is computed, so the row says
          // the same thing. "Waiting its turn" over a finished module is the
          // page contradicting itself.
          <span className="text-[0.8125rem] text-ink-3">already read</span>
        ) : live ? (
          <>
            {/* Indeterminate, and said to be. There is no per-month progress to
                report -- the worker publishes none -- so a percentage would be an
                invention. What is real is that it is working, which months it is
                working through, and how long it has been. */}
            <span className="relative block h-1 w-full overflow-hidden rounded-full bg-surface">
              <span
                className="absolute inset-y-0 w-1/3 rounded-full bg-signal/70"
                style={{ animation: 'sweep 1.4s var(--ease) infinite' }}
              />
            </span>
            <span className="mt-1 block text-[0.8125rem] text-ink-2">
              {words[tick % words.length]}
              {reads ? ` · ${reads} monthly reads` : ''}
            </span>
          </>
        ) : (
          <span className="text-[0.8125rem] text-ink-3">waiting its turn</span>
        )}
      </span>
      {live && elapsed != null && (
        <span className="w-16 shrink-0 text-right text-[0.8125rem] tabular-nums text-ink-3">
          {elapsed < 60 ? `${elapsed}s` : `${Math.floor(elapsed / 60)}m ${elapsed % 60}s`}
        </span>
      )}
    </div>
  );
}

function JobProgressLine({
  progress,
  planned,
  onDismiss,
  queued,
}: {
  progress: JobProgress;
  planned?: WorkPlan | null;
  onDismiss: () => void;
  /** The ordered list of modules still to be read for this area, if any. */
  queued?: string[];
}) {
  const stage: Record<string, string> = {
    pending: 'Queued — it will be read in turn.',
    running: 'Being read now, one month at a time, at native resolution.',
    ready: 'Done.',
    failed: 'Could not be read.',
  };
  const active = progress.state === 'pending' || progress.state === 'running';
  const elapsed = useElapsedSince(progress.startedAt ?? progress.submittedAt, active);
  const estimate = planned?.estimated_seconds ?? null;
  // Elapsed against the plan. It is a fraction of an *estimate*, so it is
  // labelled as one and never drawn as a promise: a read that stalls at 90% is
  // a read that is still honest about where it is.
  const fraction = fractionOfEstimate(elapsed, estimate);
  const queuedAhead = (queued ?? []).filter((name) => name && name !== progress.indicator);
  return (
    <div className="rule-t mt-4 pt-3">
      <div className="flex items-baseline justify-between gap-3">
        <p className="fig text-sm">
          <span className={`status ${active ? 'status-modelled' : 'status-observed'}`}>
            {progress.state}
          </span>{' '}
          <span className="text-ink">{stage[progress.state] || progress.state}</span>{' '}
          <span className="text-ink-2">{progress.indicator}</span>
        </p>
        {!active && (
          <button type="button" onClick={onDismiss} className="label hover:text-ink">
            dismiss
          </button>
        )}
      </div>

      {active && fraction != null && (
        <div className="mt-2.5">
          <div className="h-1 w-full overflow-hidden rounded-full bg-surface">
            <div
              className="h-full rounded-full bg-signal transition-[width] duration-1000 ease-linear"
              style={{ width: `${Math.round(fraction * 100)}%` }}
            />
          </div>
          <p className="fig mt-1.5 text-xs text-ink-2">
            {Math.round(fraction * 100)}% of the estimate — {Math.floor(elapsed! / 60)}
            {Math.floor(elapsed! / 60) === 1 ? ' minute' : ' minutes'} in.
            {' '}An estimate, not a promise.
          </p>
        </div>
      )}

      {estimate != null && (
        <p className="fig mt-1 text-sm text-ink">
          Ready in {minutes(estimate)}.
          {planned?.months ? ` ${planned.months} monthly reads` : null}
          {planned?.months_to_read && planned.months_to_read !== planned.months
            ? ` (${planned.months_to_read} read, to form the normal as well as the series)`
            : null}
          {planned?.resolution_m ? ` at ${planned.resolution_m} m` : null}
          {planned?.resolution_km ? ` on a ${planned.resolution_km} km grid` : null}.
        </p>
      )}
      {planned?.reason && <p className="fig mt-1 text-xs text-ink-2">{planned.reason}</p>}

      {queuedAhead.length > 0 && (
        <p className="fig mt-2 text-xs text-ink-2">
          <span className="text-ink-3">Queued behind it: </span>
          {queuedAhead.join(' → ')}
        </p>
      )}
      <Working
        rows={[
          ['resolution', planned?.resolution_m ? `${planned.resolution_m} m` : null],
          ['pixels', planned?.pixels_analysed?.toLocaleString() ?? null],
          ['submitted', stamp(progress.submittedAt)],
          ['started', stamp(progress.startedAt)],
          ['finished', stamp(progress.finishedAt)],
          ['attempts', progress.attempts ?? null],
          ['months', progress.months ?? null],
          ['reason', progress.reason],
        ]}
      />
    </div>
  );
}



/* One module, one section. Divided by a rule rather than enclosed in a card,
   because a card grid reads as a dashboard and this is a survey document.

   Every module takes a top rule, including the first. Suppressing it on the
   first child is right for a single column and wrong for the two-column grid
   this becomes on a wide screen, where it leaves a rule hanging above the
   right-hand module and none above its neighbour. */
function ModuleBlock({
  title,
  description,
  children,
}: {
  title: string;
  description: string;
  children?: ReactNode;
}) {
  return (
    <section className="module rule-t py-7">
      <div>
        <h3 className="headline text-[1.125rem] font-semibold">{title}</h3>
        <p className="mt-1 text-sm font-semibold leading-relaxed text-ink-2">{description}</p>
      </div>
      <div className="mt-4">{children}</div>
    </section>
  );
}

/* The number the reader came for.

   The old version set this at 24px next to a 15px caption, which is a
   comfortable size for a document and a completely forgettable one for a tool.
   A land manager opening a result is scanning for a magnitude, and magnitude is
   a size relationship, not a value. So the figure is now the largest thing in
   its section, set in the same monospace as every other figure on the page, and
   the caption sits under it rather than beside it. Nothing about the number
   changed; everything about how loudly it arrives did. */
function Headline({ value, caption }: { value: string; caption: string }) {
  return (
    <div className="fig mb-5">
      <p className="text-[clamp(2.25rem,5.5vw,3.5rem)] font-medium leading-[0.9] tracking-[-0.03em] text-signal">
        {value}
      </p>
      <p className="mt-2.5 text-sm font-semibold leading-relaxed text-ink-2">{caption}</p>
    </div>
  );
}

function Figure({ term, value }: { term: string; value: string }) {
  return (
    <div className="hoverline flex items-baseline justify-between gap-4 px-2 -mx-2 py-2">
      <dt className="text-sm text-ink-2">{term}</dt>
      <dd className="fig text-sm text-ink">{value}</dd>
    </div>
  );
}

/** The four numbers a reader scans for, without repeating the cards below.
 *
 * The old Measures section showed only the products that happened to have a
 * measure -- usually elevation and rainfall -- so it looked incomplete next to
 * four modules while duplicating two of them. This is the summary, not a second
 * copy: the per-source cards remain the canonical detail.
 */
function HeadlineStrip({
  summary,
  selectedDatasets,
}: {
  summary: Summary;
  selectedDatasets?: DatasetId[];
}) {
  const dem = summary.dem;
  const landcover = summary.landcover;
  const ndvi = summary.ndvi;
  const rain = summary.rainfall;
  const requested = new Set<DatasetId>(
    selectedDatasets?.length ? selectedDatasets : ['dem', 'landcover', 'ndvi', 'rainfall'],
  );
  const landcoverTop = landcover && !landcover.error ? landcoverEntries(landcover)[0] : null;
  const rainTotals = rain?.status === 'ok' ? rainfallTotals(rain) : null;
  const stats: Array<{ label: string; value: string; caption: string }> = [];

  if (requested.has('dem')) {
    stats.push({
      label: 'Elevation',
      value: dem && !dem.error && dem.mean != null ? `${formatNumber(dem.mean, 0)} m` : '—',
      caption: dem?.terrain_type || 'mean elevation',
    });
  }
  if (requested.has('landcover')) {
    // The class is the finding; the percentage is its qualifier. Showing the
    // percentage first made the reader decode the caption to learn what it was.
    stats.push({
      label: 'Land cover',
      value: landcoverTop ? (LANDCOVER_LABELS[landcoverTop[0]] || landcoverTop[0]) : '—',
      caption: landcoverTop ? `${formatNumber(landcoverTop[1], 1)}% of the area` : 'dominant class',
    });
  }
  if (requested.has('ndvi')) {
    stats.push({
      label: 'Vegetation',
      value: ndvi?.mean != null ? formatNumber(ndvi.mean, 2) : '—',
      caption: 'mean NDVI, 0–1 scale',
    });
  }
  if (requested.has('rainfall')) {
    const months = rainTotals?.months ?? 0;
    if (rainTotals && months > 0) {
      const anomaly = rainTotals.anomalyPct;
      stats.push({
        label: 'Rainfall',
        value: `${formatNumber(rainTotals.total, 0)} mm`,
        caption: anomaly != null
          ? `${months} months · ${anomaly > 0 ? '+' : ''}${formatNumber(anomaly, 1)}% vs normal`
          : `${months} months to ${rainTotals.last?.slice(0, 7) ?? 'date'}`,
      });
    } else {
      stats.push({
        label: 'Rainfall',
        value: 'Not read',
        caption: 'add a rainfall reading below',
      });
    }
  }

  if (stats.length === 0) return null;
  return (
    <dl className="mb-7 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-rule bg-rule lg:grid-cols-4">
      {stats.map((stat) => (
        <div key={stat.label} className="bg-surface px-4 py-3.5">
          <dt className="text-[0.75rem] uppercase tracking-[0.12em] text-ink-3">{stat.label}</dt>
          <dd className="fig mt-1 text-xl text-ink">{stat.value}</dd>
          <dd className="mt-0.5 text-[0.8125rem] leading-snug text-ink-3">{stat.caption}</dd>
        </div>
      ))}
    </dl>
  );
}

function DatasetResultCard({
  dataset,
  summary,
  submission,
  vegetationSeries,
}: {
  dataset: DatasetId;
  summary: Summary;
  submission?: SubmissionState;
  vegetationSeries?: ClimateVegSeries | null;
}) {
  const option = DATASET_OPTIONS.find((item) => item.id === dataset);
  if (!option) return null;

  if (dataset === 'dem') {
    const dem = summary.dem;
    if (!dem || dem.status !== 'ok') {
      return (
        <ModuleBlock title={option.label} description={option.description}>
          <EvidenceLine evidence={dem?.evidence} status={dem?.status || 'not_requested'} />
        </ModuleBlock>
      );
    }
    const demCoverage: number | null = dem.valid_pixel_fraction ?? null;
    // The map is stretched from p05 to p95 so one void pixel cannot flatten the
    // terrain. The headline must use the same basis: a raw min-max range that
    // includes a flagged 0 m void tells the reader 5,159 m while the map and the
    // terrain label describe the middle 90% (602 m). Keep the full range as a
    // row for anyone who wants it, but lead with what the map shows.
    const demOutlier = !!(dem.min_is_outlier || dem.max_is_outlier);
    const headlineRange = demOutlier && dem.robust_range_m != null
      ? dem.robust_range_m
      : dem.elevation_range_m;
    return (
      <ModuleBlock title={option.label} description={option.description}>
        <Headline
          value={`${formatNumber(headlineRange ?? 0, 0)} m`}
          caption={demOutlier ? 'elevation range · middle 90%' : 'elevation range'}
        />
        <dl className="rows">
          <Figure term="mean elevation" value={`${formatNumber(dem.mean, 0)} m`} />
          <Figure
            term="lowest"
            value={dem.min == null ? '—' : `${formatNumber(dem.min, 0)} m${dem.min_is_outlier ? ' (flagged)' : ''}`}
          />
          <Figure
            term="highest"
            value={dem.max == null ? '—' : `${formatNumber(dem.max, 0)} m${dem.max_is_outlier ? ' (flagged)' : ''}`}
          />
          <Figure term="variation" value={dem.std == null ? '—' : `σ ${formatNumber(dem.std, 0)} m`} />
          <Figure term="full range" value={dem.elevation_range_m == null ? '—' : `${formatNumber(dem.elevation_range_m, 0)} m`} />
          <Figure term="terrain" value={dem.terrain_type || '—'} />
          {dem.terrain?.slope_mean_deg != null && (
            <Figure
              term="slope"
              value={`${formatNumber(dem.terrain.slope_mean_deg, 1)}° mean · ${formatNumber(dem.terrain.slope_p95_deg ?? 0, 1)}° p95`}
            />
          )}
          {dem.terrain?.aspect_dominant && (
            <Figure
              term="aspect"
              value={`${dem.terrain.aspect_dominant} · ${formatNumber(dem.terrain.aspect_dominant_pct ?? 0, 0)}% of sloped ground`}
            />
          )}
          {dem.terrain?.ruggedness_mean_m != null && (
            <Figure
              term="ruggedness"
              value={`TRI ${formatNumber(dem.terrain.ruggedness_mean_m, 1)} m mean`}
            />
          )}
        </dl>
        {(dem.min_is_outlier || dem.max_is_outlier) && (
          <p className="fig mt-2 text-xs text-caution">
            The {dem.min_is_outlier ? 'lowest' : 'highest'} value is far outside the bulk
            of the terrain and may be a void or water pixel. Terrain is classified
            from the middle 90% of the data
            {dem.robust_range_m != null ? ` (${formatNumber(dem.robust_range_m, 0)} m)` : ''}.
          </p>
        )}
        <EvidenceLine evidence={dem.evidence} status={dem.status} />
        <Working
          rows={[
            ['valid pixels', dem.valid_pixel_count?.toLocaleString()],
            ['coverage', demCoverage == null ? null : `${formatNumber(demCoverage * 100, 1)}%`],
            ['middle 90%', dem.p05 == null || dem.p95 == null ? null : `${formatNumber(dem.p05, 0)}–${formatNumber(dem.p95, 0)} m`],
            ['slope profile', dem.terrain?.slope_classes_pct == null ? null :
              Object.entries(dem.terrain.slope_classes_pct)
                .map(([name, pct]) => `${name} ${formatNumber(pct, 0)}%`).join(' · ')],
            ['slope basis', 'Horn gradient on Copernicus GLO-30; p95 includes cliffs'],
            ['ruggedness', dem.terrain?.ruggedness_p95_m == null ? null :
              `Riley TRI, p95 ${formatNumber(dem.terrain.ruggedness_p95_m, 1)} m`],
            ['source product', 'Copernicus DEM GLO-30 30 m'],
          ]}
        />
      </ModuleBlock>
    );
  }

  if (dataset === 'landcover') {
    const landcover = summary.landcover;
    const entries: Array<[string, number]> = landcover
      ? (Object.entries(landcover.classes || {}) as Array<[string, number]>)
      : [];
    if (!landcover || landcover.status !== 'ok' || entries.length === 0) {
      return (
        <ModuleBlock title={option.label} description={option.description}>
          <EvidenceLine evidence={landcover?.evidence} status={landcover?.status || 'not_requested'} />
        </ModuleBlock>
      );
    }
    const coverage: number | null = landcover.valid_pixel_fraction ?? null;
    const dominant = entries.reduce((a, b) => (a[1] >= b[1] ? a : b)) as [string, number];
    const year = landcover.year;
    return (
      <ModuleBlock title={option.label} description={option.description}>
        <Headline
          value={`${formatNumber(dominant[1], 1)}%`}
          caption={LANDCOVER_LABELS[dominant[0]] || dominant[0]}
        />
        {year && (
          <p className="fig mt-1 text-[0.8125rem] text-ink-3">
            {year} classification (Esri 10 m Land Cover)
          </p>
        )}
        <dl className="rows">
          {entries.map(([code, percentage]) => (
            <Figure key={code} term={LANDCOVER_LABELS[code] || code} value={`${formatNumber(percentage, 1)}%`} />
          ))}
        </dl>
        <EvidenceLine evidence={landcover.evidence} status={landcover.status} />
        <Working
          rows={[
            ['classes', entries.length],
            ['valid pixels', landcover.valid_pixel_count?.toLocaleString()],
            ['coverage', coverage == null ? null : `${formatNumber(coverage * 100, 1)}%`],
            ['source product', 'Esri 10 m Land Cover'],
            ['year', year ?? 'latest'],
          ]}
        />
      </ModuleBlock>
    );
  }

  if (dataset === 'rainfall') {
    const rain = summary.rainfall;
    if (!rain || rain.status !== 'ok') {
      const state = submission?.state;
      const pending = state === 'pending' || state === 'running';
      const rejected = state === 'rejected';
      const productLabel = rain?.product === 'chirps' ? 'CHIRPS' : 'ERA5';
      return (
        <ModuleBlock title={`${option.label} · ${productLabel}`} description={option.description}>
          <p className="fig text-sm text-ink-2">
            {pending
              ? `Queued. ${productLabel} rainfall is being prepared at its native resolution; the results will appear here when the reading is complete.`
              : rejected
                ? submission?.reason || 'The queue is full at the moment. Try again shortly.'
                : `${productLabel} for this exact outline has not been computed yet. The reading is underway or waiting its turn.`}
          </p>
          <EvidenceLine evidence={rain?.evidence} status={rain?.status || 'not_computed'} />
        </ModuleBlock>
      );
    }
    const s = rain.summary || {};
    const totals = rainfallTotals(rain);
    const { total, normal, months, anomalyPct, last } = totals;
    const trend = trendPerYear(rain.series || []);
    const suspect = rain.suspect_months || [];
    const over = overSpecified({ ...rain, bbox_area_km2: summary.analysis?.bbox_area_km2 });
    const requestedEnd = rain.window?.end ?? null;
    const shortOfWindow = !!(last && requestedEnd && last.slice(0, 7) !== requestedEnd.slice(0, 7));
    return (
      <ModuleBlock title={option.label} description={option.description}>
        <Headline
          value={
            anomalyPct == null
              ? '—'
              : `${anomalyPct > 0 ? '+' : ''}${formatNumber(anomalyPct, 0)}%`
          }
          caption={
            months > 0
              ? `${months} month${months === 1 ? '' : 's'} to ${last?.slice(0, 7)} vs 1991–2020 normal`
              : 'no months in this window'
          }
        />
        <dl className="rows">
          <Figure
            term={months > 0 ? `${months}-month total (to ${last?.slice(0, 7)})` : 'total'}
            value={months > 0 ? `${formatNumber(total, 0)} mm` : '—'}
          />
          <Figure
            term="same-span normal"
            value={months > 0 && normal > 0 ? `${formatNumber(normal, 0)} mm` : '—'}
          />
          <Figure
            term="annual normal"
            value={
              rain.climatology?.annual_mean_mm == null
                ? '—'
                : `${formatNumber(rain.climatology.annual_mean_mm, 0)} mm`
            }
          />
          <Figure
            // The slope is fitted over the whole record, not the chosen window.
            // Labelling it "trend per year" next to a 1y window button invites
            // the reader to attribute sixteen years of slope to their year.
            term={`trend per year (${(rain.series || []).length} months)`}
            value={trend == null ? '—' : `${trend > 0 ? '+' : ''}${formatNumber(trend, 1)} mm`}
          />
          <Figure
            term="driest month"
            value={s.driest_month ? `${s.driest_month.month} · ${formatNumber(s.driest_month.precip_mm, 0)} mm` : '—'}
          />
          <Figure
            term="wettest month"
            value={s.wettest_month ? `${s.wettest_month.month} · ${formatNumber(s.wettest_month.precip_mm, 0)} mm` : '—'}
          />
        </dl>
        {shortOfWindow && (
          <p className="fig mt-2 text-xs text-caution">
            The series stops at {last?.slice(0, 7)}; the requested window ended {requestedEnd?.slice(0, 10)}.
            The total above covers {months} month{months === 1 ? '' : 's'}, not the full window.
          </p>
        )}
        {suspect.length > 0 && (
          <p className="fig mt-2 text-xs text-caution">
            {suspect.length} month{suspect.length === 1 ? '' : 's'} reported near-zero totals
            and are worth review: {suspect.slice(0, 3).join(', ')}
            {suspect.length > 3 ? ' …' : ''}
          </p>
        )}
        {/* Extent and freshness, on the card rather than inside a disclosure.
            Both were already computed and then filed under "show your working",
            which is where a number goes to stop being read. Four products sit in
            one row and can be six months apart; a reader deserves to see that
            without opening anything. */}
        <p className="fig mt-2 text-xs text-ink-2">
          {(() => {
            const isChirps = rain.product === 'chirps' || (rain.source || '').toLowerCase().includes('chirps');
            const name = isChirps ? 'CHIRPS' : 'ERA5';
            const res = rain.resolution_km ?? (isChirps ? 5.6 : 27.8);
            return rain.grid_cells != null
              ? `${rain.grid_cells} ${name} grid cell${rain.grid_cells === 1 ? '' : 's'} of ${rain.resolution_km ?? res} km`
              : `${name} grid of ${rain.resolution_km ?? res} km`;
          })()}
          {(() => {
            // The month the data actually stops, not the end of the window that
            // was asked for. Reading window.end claimed a series ran to today
            // when the newest ERA5 month is six months behind -- which is the
            // exact confusion this line exists to remove.
            return last ? ` · series ends ${last.slice(0, 7)}` : '';
          })()}
          {rain.label ? ` · ${rain.label}` : ''}
        </p>
        {over && (
          <p className="fig mt-1 text-xs text-caution">
            {over}
          </p>
        )}
        <EvidenceLine evidence={rain.evidence} status={rain.status} />
        {rain.status === 'ok' && (
          <a href="#rainfall-results" className="btn btn-ghost mt-2 h-8 px-3 text-xs font-semibold">
            View the monthly charts
          </a>
        )}
        {/* The charts used to live here, inside a module, inside a two-column
            grid — which left each plot about 480x150 rendered pixels with 9px
            type. They now live in their own full-width section under the
            dossier, where each one is a chart rather than a caption. */}
        {vegetationSeries && vegetationSeries.thin_months?.length ? (
          <p className="fig mt-1 text-xs text-caution">
            {vegetationSeries.thin_months.length} vegetation month(s) had thin
            coverage and may not reflect a real change.
          </p>
        ) : null}
        <Working
          rows={[
            ['area', rain.label],
            ['grid', rain.resolution_km == null ? null : `${rain.resolution_km} km`],
            ['grid cells', rain.grid_cells],
            ['months', months],
            ['climatology', rain.climatology?.standard],
            ['doi', rain.evidence?.doi],
            ['licence', rain.evidence?.license],
            ['retrieved', rain.evidence?.retrieved],
            ['series ends', last],
            ['requested end', requestedEnd],
          ]}
        />
      </ModuleBlock>
    );
  }

  if (dataset === 'landcover_history') {
    const history = summary.landcover_history;
    const years = history?.series ?? [];
    if (!history || history.status !== 'ok' || years.length === 0) {
      return (
        <ModuleBlock title={option.label} description={option.description}>
          <p className="fig text-sm text-ink-2">
            {history?.message
              ? history.message
              : 'Land cover history is read offline, one year at a time. It will appear here when the reading is complete.'}
          </p>
          <EvidenceLine evidence={history?.evidence} status={history?.status || 'not_computed'} />
        </ModuleBlock>
      );
    }
    const latest = years.at(-1)!;
    const maxPct = Math.max(1, ...years.map((entry) => entry.dominant_percentage ?? 0));
    const label = (code?: string) => (code ? LANDCOVER_LABELS[code] || code : '—');
    return (
      <ModuleBlock title={option.label} description={option.description}>
        <Headline
          value={`${formatNumber(latest.dominant_percentage ?? 0, 1)}%`}
          caption={`${latest.year} · ${label(latest.dominant_class)}`}
        />
        <div className="mt-3 space-y-1.5">
          {years.map((entry) => (
            <div
              key={entry.year}
              className="grid grid-cols-[3rem_1fr_7.5rem] items-center gap-2"
            >
              <span className="fig text-[0.8125rem] text-ink-3">{entry.year}</span>
              <span className="h-2 overflow-hidden rounded-full bg-raised">
                <span
                  className="block h-full rounded-full bg-signal/70"
                  style={{ width: `${((entry.dominant_percentage ?? 0) / maxPct) * 100}%` }}
                />
              </span>
              <span className="truncate text-right text-[0.8125rem] text-ink-2">
                {label(entry.dominant_class)}
                <span className="fig ml-1 text-ink-3">{formatNumber(entry.dominant_percentage ?? 0, 0)}%</span>
              </span>
            </div>
          ))}
        </div>
        <dl className="rows mt-3">
          <Figure term="years" value={`${years.length}`} />
          <Figure term="first year" value={`${years[0].year}`} />
          <Figure term="latest year" value={`${latest.year}`} />
          <Figure term="source" value="Esri 10 m Land Cover" />
        </dl>
        <EvidenceLine evidence={history.evidence} status={history.status} />
        <Working
          rows={[
            ['years', years.length],
            ['resolution', history.resolution_m == null ? null : `${history.resolution_m} m`],
            ['source collection', history.source_collection],
            ['window', history.window?.start && history.window?.end ? `${history.window.start} → ${history.window.end}` : null],
          ]}
        />
      </ModuleBlock>
    );
  }

  const ndvi = summary.ndvi;
  if (!ndvi || ndvi.status !== 'ok') {
    return (
      <ModuleBlock title={option.label} description={option.description}>
        <EvidenceLine evidence={ndvi?.evidence} status={ndvi?.status || 'not_requested'} />
        {ndvi?.warning && <p className="fig mt-2 text-xs text-ink-2">{ndvi.warning}</p>}
      </ModuleBlock>
    );
  }
  const ndviCoverage: number | null = ndvi.valid_pixel_fraction ?? null;
  return (
    <ModuleBlock title={option.label} description={option.description}>
      <Headline value={formatNumber(ndvi.mean ?? 0, 3)} caption="mean of median composite NDVI" />
      <dl className="rows">
        <Figure term="middle 50%" value={`${formatNumber(ndvi.p25 ?? 0, 3)} – ${formatNumber(ndvi.p75 ?? 0, 3)}`} />
        <Figure term="range" value={`${formatNumber(ndvi.min ?? 0, 3)} – ${formatNumber(ndvi.max ?? 0, 3)}`} />
        <Figure term="scenes" value={ndvi.scene_count == null ? '—' : `${ndvi.scene_count}`} />
        <Figure term="grid" value={ndvi.resolution_m == null ? '—' : `${ndvi.resolution_m} m`} />
      </dl>
      {/* A persistently cloudy area reads low. That is documented in the README
          and reachable through the product registry, and a reader of the number
          never sees it -- because the coverage figure describes how much of the
          outline was measured, not how much cloud was in it. A low index over a
          thin composite is the case most likely to be quoted wrongly, so it is
          stated here rather than filed under show-your-working. */}
      {(ndvi.mean ?? 1) < 0.2 && (
        <p className="fig mt-2 text-[0.8125rem] leading-relaxed text-caution">
          A figure below about 0.2 is worth reading as uncertain rather than as bare
          ground. Cloud and thin cover depress the index, and the coverage figure
          below describes the outline rather than the cloud in it.
        </p>
      )}
      <EvidenceLine evidence={ndvi.evidence} status={ndvi.status} />
      <Working
        rows={[
          ['source', ndvi.sensor?.label],
          ['collection', ndvi.sensor?.collection],
          ['cloud mask', ndvi.sensor?.cloud_mask],
          ['why this source', ndvi.sensor_reason],
          ['valid pixels', ndvi.valid_pixel_count?.toLocaleString()],
          ['coverage', ndviCoverage == null ? null : `${formatNumber(ndviCoverage * 100, 1)}%`],
          ['scenes examined', ndvi.scenes_examined],
          ['window', ndvi.window?.start && ndvi.window?.end ? `${ndvi.window.start} to ${ndvi.window.end}` : null],
          ['scene dates', (ndvi.scene_dates || []).slice(0, 2).join(', ')],
        ]}
      />
    </ModuleBlock>
  );
}

/* ---- Results-pane presentational pieces ----
   Pure given a phase + data, so the pane renders as a single switch over
   `resultPhase`/`isLoading`/`prose` instead of a nest of string checks.
   Splitting them out is what makes the four journeys -- live read, 413->offline,
   poll->complete, and error/retry -- readable as state transitions rather than
   as interleaved ternaries. */
function LoadingState({
  requestedDatasets,
  rainProduct,
}: {
  requestedDatasets?: DatasetId[];
  rainProduct?: 'rainfall' | 'chirps';
}) {
  // The old loading state listed the four catalogue sources, whether or not
  // they were requested, and gave no per-source status. The reading room's
  // rows already do that job; reuse them so a skipped or failed source is
  // visible as it happens.
  const datasets: DatasetId[] = requestedDatasets?.length
    ? requestedDatasets
    : ['dem', 'landcover', 'ndvi', 'rainfall'];
  return (
    <div className="flex flex-col gap-5 py-8">
      <div className="flex items-center gap-3">
        <span className="beat h-2 w-2 rounded-full bg-signal" />
        <span className="label">Reading the sources</span>
      </div>
      <div className="h-px w-full overflow-hidden bg-raised">
        <div className="scan h-px w-full" />
      </div>
      <div className="rounded-xl border border-rule bg-raised/40 px-4 py-2">
        {datasets.map((id) => (
          <WorkRow
            key={id}
            indicator={id}
            product={id === 'rainfall' ? rainProduct : undefined}
            label={WORK_LABELS[id] || id}
            state="active"
          />
        ))}
      </div>
      <p className="max-w-[52ch] text-[0.8125rem] leading-relaxed text-ink-3">
        Each source is read at its native resolution. The first area takes longer;
        repeat readings come from the cache. Progress for each source is shown above.
      </p>
    </div>
  );
}

function ErrorView({ error, onRetry }: { error: ResultError; onRetry: () => void }) {
  return (
    <div role="alert" className="rounded-xl border border-bare/40 bg-bare/10 p-4">
      <p className="mb-2 flex items-center gap-2 text-sm font-semibold text-bare">
        <span aria-hidden>!</span>
        {error.headline}
      </p>
      {error.detail && (
        <p className="text-sm text-bare/90">{error.detail}</p>
      )}
      <p className="mt-2 text-xs text-bare/75">
        Try again in a moment. Large areas may take longer.
      </p>
      <Button size="sm" variant="outline" className="mt-3.5" onClick={onRetry}>
        Try again
      </Button>
    </div>
  );
}

function EmptyState() {
  return (
    <div className="flex flex-col items-start gap-5 py-10">
      <p className="display display-md max-w-[24ch] text-ink">
        Choose an area to get started.
      </p>
      <p className="max-w-[52ch] text-[0.9375rem] leading-relaxed text-ink-3">
        Search for a place, draw an area on the map, or upload a GeoJSON file.
        You’ll see its terrain, land cover, vegetation and rainfall, with the data
        sources shown.
      </p>
    </div>
  );
}

/** Parse an API response without ever surfacing a proxy's HTML page as JSON. */
async function readApiJson<T = Record<string, unknown>>(response: Response): Promise<T> {
  const text = await response.text();
  if (!text) return {} as T;
  try {
    return JSON.parse(text) as T;
  } catch {
    if (response.status === 429) {
      throw new Error('The server is receiving too many requests. Wait a moment and try again.');
    }
    if (response.status >= 500) {
      throw new Error('The server is busy. Try again in a moment.');
    }
    throw new Error(`The server returned an unexpected response (${response.status}).`);
  }
}

export default function Home() {
   const { toast } = useToast();
   const [boundingBox, setBoundingBox] = useState<BoundingBox | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [resultPhase, setResultPhase] = useState<ResultPhase>('idle');
  const [resultError, setResultError] = useState<ResultError | null>(null);
  const [analysisWarnings, setAnalysisWarnings] = useState<AnalysisWarning[]>([]);
   const [selectedDatasets, setSelectedDatasets] = useState<DatasetId[]>(['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall']);
   const [analysisSummary, setAnalysisSummary] = useState<Summary | null>(null);
  // Field observations uploaded from Survey123/Kobo/ODK/CSV, enriched against
  // the current AOI's evidence. Kept at page level so the map and the table
  // share one source of truth.
  const [fieldObservations, setFieldObservations] = useState<Observation[]>([]);
  const [fieldFileName, setFieldFileName] = useState<string | null>(null);
  const [fieldRows, setFieldRows] = useState<EnrichedObservation[]>([]);
  // The cache key the backend reported for this analysis, so a submission state
  // can be matched to the area that produced it and the map can request tiles.
  const [activeCacheKey, setActiveCacheKey] = useState<string | null>(null);
  const [packPreviewOpen, setPackPreviewOpen] = useState(false);
  // A synchronous read has no artefact, but the worker wrote its NDVI composite
  // under the geometry hash; this key addresses that tile route.
  const syncKey = (analysisSummary?.ndvi as { sync_key?: string } | null | undefined)?.sync_key
    ?? (analysisSummary?.rainfall as { cache_key?: string } | null | undefined)?.cache_key
    ?? null;
  // Per-point enrichment runs on the backend so every connector (CSV, ArcGIS,
  // EarthRanger, COPA) gets the same record. The AOI-level result is the
  // fallback when the tiles are unavailable or the API is unreachable.
  useEffect(() => {
    if (fieldObservations.length === 0) {
      setFieldRows([]);
      return;
    }
    const fallback = enrichObservations(fieldObservations, analysisSummary);
    const demTiles = (analysisSummary?.dem as { tiles?: string[] } | null | undefined)?.tiles ?? [];
    const landcoverTiles = (analysisSummary?.landcover as { tiles?: string[] } | null | undefined)?.tiles ?? [];
    if (!analysisSummary || (demTiles.length === 0 && landcoverTiles.length === 0)) {
      setFieldRows(fallback);
      return;
    }
    const controller = new AbortController();
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    fetch(`${backendUrl}/v1/enrich`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        observations: fieldObservations.map(({ id, lon, lat, timestamp }) => ({ id, lon, lat, timestamp })),
        dem_tiles: demTiles,
        landcover_tiles: landcoverTiles,
        ndvi_mean: analysisSummary.ndvi?.mean ?? null,
        ndvi_cache_key: activeCacheKey ?? undefined,
        ndvi_sync_key: activeCacheKey ? undefined : syncKey ?? undefined,
        landcover_dominant: analysisSummary.landcover?.dominant_class ?? null,
        rainfall_series: analysisSummary.rainfall?.series ?? [],
        bbox: analysisSummary.analysis?.bbox ?? null,
      }),
    })
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error('enrich failed'))))
      .then((data: { records?: Array<{
        id?: string | null;
        ndvi?: number | null;
        landcover?: string | null;
        rainfall_mm?: number | null;
        elevation_m?: number | null;
        flags?: string[];
      }> }) => {
        const byId = new Map((data.records ?? []).map((record) => [record.id ?? '', record]));
        setFieldRows(fieldObservations.map((observation) => {
          const record = byId.get(observation.id);
          const local = fallback.find((row) => row.id === observation.id);
          return {
            ...observation,
            ndvi: record?.ndvi ?? local?.ndvi ?? null,
            landcover: record?.landcover ?? local?.landcover ?? null,
            rainfall_mm: record?.rainfall_mm ?? local?.rainfall_mm ?? null,
            elevation_m: record?.elevation_m ?? local?.elevation_m ?? null,
            flags: record?.flags ?? local?.flags ?? [],
          };
        }));
      })
      .catch(() => {
        if (!controller.signal.aborted) setFieldRows(fallback);
      });
    return () => controller.abort();
  }, [fieldObservations, analysisSummary, activeCacheKey, syncKey]);
  // The overlay is a reading aid, not part of the result. Clearing it must not
  // clear the numbers (the old onClearOverlay reset the whole summary).
  const [overlayVisible, setOverlayVisible] = useState(true);
  const [basemap, setBasemap] = useState<BasemapId>('hybrid');
  const [terrain3d, setTerrain3d] = useState(false);
  const [layerOpacity, setLayerOpacity] = useState(0.85);
  const [activeLayer, setActiveLayer] = useState<ThematicLayer>('landcover');
  const [historyYear, setHistoryYear] = useState<number | null>(null);
  const demStretch = useMemo(
    () => analysisSummary?.dem ? numericRange(analysisSummary.dem, DEM_FALLBACK) : null,
    [analysisSummary?.dem],
  );
  const ndviStretch = useMemo(
    () => analysisSummary?.ndvi
      ? numericRange(analysisSummary.ndvi, NDVI_FALLBACK, [-0.1, 1])
      : null,
    [analysisSummary?.ndvi],
  );
  const ndviAvailable = !!activeCacheKey || !!syncKey;
  const historyAvailable = (analysisSummary?.landcover_history?.series?.length ?? 0) > 0;
  const change = analysisSummary?.landcover_history?.change ?? null;
  const changeAvailable = !!activeCacheKey && change?.status === 'ok';
  useEffect(() => {
    if (activeLayer === 'ndvi' && !ndviAvailable) setActiveLayer('landcover');
    if (activeLayer === 'landcover_history' && !historyAvailable) setActiveLayer('landcover');
    if (activeLayer === 'landcover_change' && !changeAvailable) setActiveLayer('landcover');
  }, [activeLayer, ndviAvailable, historyAvailable, changeAvailable]);
  useEffect(() => {
    const years = analysisSummary?.landcover_history?.series ?? [];
    if (years.length && historyYear == null) {
      setHistoryYear(years.at(-1)?.year ?? null);
    } else if (historyYear == null && analysisSummary?.landcover?.year != null) {
      // A synchronous read has no history artefact, but the land-cover year is
      // a valid year to request from the bbox tile route.
      setHistoryYear(analysisSummary.landcover.year);
    }
  }, [analysisSummary?.landcover_history, analysisSummary?.landcover?.year, historyYear]);


  const [periodAmount, setPeriodAmount] = useState<number>(1);
  const [periodUnit, setPeriodUnit] = useState<'years' | 'months' | 'days'>('years');
  const [customEnd, setCustomEnd] = useState('');
  // End-date + lookback model. The window is always (end − period): the reader
  // sets an end date (default today) and a lookback (default one year), and the
  // start is derived. A custom start can still be set; when it is, it overrides
  // the derived start so an asymmetric window ("since the last rains") is
  // reachable. Legacy exact start/end links are honoured too, so shared links
  // keep working.
  const [customStart, setCustomStart] = useState('');
  // The prerendered page must not bake in the build day. If it does, a page
  // built on the 30th and hydrated on the 2nd renders two different windows and
  // React tears the tree down. Both dates start empty on the server and are set
  // from the browser clock after mount.
  const [defaultEnd, setDefaultEnd] = useState('');
  const [today, setToday] = useState('');
  function todayISO(): string {
    const d = new Date();
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  }
  useEffect(() => {
    const value = todayISO();
    setToday(value);
    setDefaultEnd(value);
  }, []);
  // The inclusive end of the window, in YYYY-MM-DD. A set value wins; otherwise
  // the window ends at today.
  const endDate = customEnd || defaultEnd;
  // The start is derived from the end + lookback unless the reader set one.
  const startDate = customStart || (endDate ? computeStartDate(endDate, periodAmount, periodUnit) : '');
  // Stopped before the request rather than surprised: the window must end at or
  // before today, and the start must not be after the end.
  const customRangeValid = !!endDate && !!today && endDate <= today && startDate <= endDate;
    const [selectedSensor, setSelectedSensor] = useState('auto');
  // Which precipitation product. Two providers for one measure, differing in
  // resolution, freshness and evidence class -- so it is a choice with a reason,
  // not a preference, and the reader is told what the choice costs.
  const [rainProduct, setRainProduct] = useState<'rainfall' | 'chirps'>('rainfall');
  const rainProductRef = useRef(rainProduct);
  useEffect(() => { rainProductRef.current = rainProduct; }, [rainProduct]);
  // The product is auto-defaulted by area until the reader touches the select.
  // Without this, an auto-switch would look like a manual change and trigger a
  // second read on top of the one the reader is about to start.
  const rainProductTouched = useRef(false);
  const rainProductAuto = useRef(false);
  // Whether the share link was just copied, so the action can say so. The
  // clipboard API reports nothing, so this is the only honest confirmation.
  const [linkCopied, setLinkCopied] = useState(false);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [workspaceProjectId, setWorkspaceProjectId] = useState<string | null>(null);
  const [aoiQuality, setAoiQuality] = useState<AoiQuality | null>(null);
  const workspaceAttachRef = useRef<string>('');
  const [areaAlerts, setAreaAlerts] = useState<AlertsResponse | null>(null);
  const benchmarkKeyRef = useRef<string>('');
  const autoSeriesRef = useRef<Set<string>>(new Set());
   const [drawnFeatures, setDrawnFeatures] = useState<FeatureCollection<Geometry> | null>(null);
  // Read the share link back on arrival. Without this the link was write-only:
  // it encoded the area, the datasets, the sensor and the window, and nothing
  // ever decoded any of it, so a colleague opened a blank page.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const adminId = params.get('admin');
    if (adminId) {
      void (async () => {
        try {
          const response = await fetch(
            `/api/areas/resolve?id=${encodeURIComponent(adminId)}&level=${params.get('level') ?? '1'}`);
          if (!response.ok) return;
          const area = await response.json();
          setUploadedGeojson(area.geometry as GeoJsonObject);
          setAreaKm2(typeof area.area_km2 === 'number' ? area.area_km2 : null);
          setAdminArea({ id: area.id ?? adminId, name: area.name ?? null, level: area.level ?? null });
          setSharedAreaLoaded(true);
        } catch {
        }
      })();
    }
    const area = params.get('area');
    if (!area) return;
    try {
      const parsed = JSON.parse(decodeURIComponent(area));
      if (!parsed || typeof parsed !== 'object') return;
      setUploadedGeojson(parsed as GeoJsonObject);
      setAreaKm2(bboxAreaKm2(geojsonBbox(parsed)));
      setSharedAreaLoaded(true);
    } catch {
      return;
    }
    const datasets = (params.get('datasets') || '')
      .split(',')
      .map((d) => d.trim())
      .filter((d): d is DatasetId => DATASET_IDS.includes(d as DatasetId));
    if (datasets.length) setSelectedDatasets(datasets);
    const sensor = params.get('sensor');
    if (sensor) setSelectedSensor(sensor);
    const rain = params.get('rain');
    if (rain === 'rainfall' || rain === 'chirps') setRainProduct(rain);
    // Prefer the dates/period a link was built with. The new model is end +
    // period; a custom start, if present, overrides the derived start. Legacy
    // links wrote absolute start/end, so both still round-trip.
    const end = params.get('end') || params.get('window_end') || null;
    const start = params.get('start') || params.get('window_start') || null;
    const period = params.get('period');
    const unit = params.get('unit');
    const years = params.get('years');
    if (end) setCustomEnd(end);
    if (start) setCustomStart(start);
    const unitValid = unit === 'years' || unit === 'months' || unit === 'days';
    if (period && unitValid) {
      setPeriodAmount(Number(period) || 1);
      setPeriodUnit(unit as 'years' | 'months' | 'days');
    } else if (years) {
      setPeriodAmount(Math.max(1, Number(years) || 10));
      setPeriodUnit('years');
    }
  }, []);

  // State of a request to have an area's precipitation processed. Keyed by the
  // area, so switching areas does not show another area's progress.
  const [submission, setSubmission] = useState<Record<string, SubmissionState>>({});
  // Progress for a queued area. A spinner is a decorated wait; this shows the
  // conditions the work happens under, which we already compute and discard.
  const [progress, setProgress] = useState<JobProgress | null>(null);
  // The per-area monthly vegetation series, fetched alongside the summary.
  const [vegetationSeries, setVegetationSeries] = useState<ClimateVegSeries | null>(null);
  const [plan, setPlan] = useState<WorkPlan | null>(null);
  const [pendingIndicator, setPendingIndicator] = useState<string | null>(null);
  // A study area past the synchronous cap is not an error to read but a route to
  // take: it is answered offline at a coarser resolution, and the user should see
  // what they would get before committing.
  const [offline, setOffline] = useState<OfflineOffer | null>(null);
  // The synchronous cap is a server setting, not a constant. The banner used to
  // hard-code 100 km², which meant a deployment that raised or lowered the cap
  // published a number its own API disagreed with. The plan response carries the
  // real value, so prefer that and fall back to the documented default.
   const [syncLimitKm2, setSyncLimitKm2] = useState<number | null>(null);
   const [uploadedGeojson, setUploadedGeojson] = useState<GeoJsonObject | null>(null);
  // An administrative boundary, named rather than drawn.
  const [adminArea, setAdminArea] = useState<{ id: string | null; name: string | null; level: number | null } | null>(null);
  const [adminQuery, setAdminQuery] = useState('');
  const [adminBusy, setAdminBusy] = useState(false);
  const [drawnInfo, setDrawnInfo] = useState<{ areaKm2: number; lon: number; lat: number } | null>(null);
  // The selected outline's approximate ground area, known before the first read
  // so the rainfall product can default to the one whose cell fits the area.
  const [areaKm2, setAreaKm2] = useState<number | null>(null);
  const [rainProductNote, setRainProductNote] = useState<string | null>(null);
  // A shared link used to restore the area into the rail and leave the reader
  // at the marketing hero, so the link looked like it had done nothing. The
  // area is loaded here, and the page moves to the workspace to show it.
  const [sharedAreaLoaded, setSharedAreaLoaded] = useState(false);
  // A shared link should land on the workspace, not the hero.
  useEffect(() => {
    if (!sharedAreaLoaded) return;
    const id = window.setTimeout(() => {
      document.getElementById('workspace')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 0);
    return () => window.clearTimeout(id);
  }, [sharedAreaLoaded]);
  const [containingArea, setContainingArea] = useState<{ name: string; level: number; id: string | null; area_km2: number } | null>(null);
  const [containingBusy, setContainingBusy] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  const [showResults, setShowResults] = useState(false);
  const [placeBounds, setPlaceBounds] = useState<[[number, number], [number, number]] | null>(null);
  const [placeSearching, setPlaceSearching] = useState(false);
  const searchTimeout = useRef<NodeJS.Timeout | null>(null);

  // The copy target is derived from `summary` rather than mirrored from the
  // prose string. `summaryText` used to track `response` in three places; one of
  // them ran in the error branch and copied the *previous* success prose while
  // the screen showed an error. Deriving from the summary makes that impossible:
  // there is no summary to copy from while an error is shown.
  const prose = analysisSummary ? summarizeData(analysisSummary) : '';


  /** What the chosen window means, in the words the person chose it with.
   *
   * A window is more than a pair of dates: a bar every month and a bar every year
   * are different claims, and a sensor that does not reach back to the start is a
   * refusal rather than a thin answer. All three are consequences of the dates
   * rather than choices offered beside them, so they are stated here.
   */
  const windowExplanation = (() => {
    const months = Math.max(1, (Number(endDate.slice(0, 4)) - Number(startDate.slice(0, 4))) * 12
      + Number(endDate.slice(5, 7)) - Number(startDate.slice(5, 7)) + 1);
    const parts: string[] = [];
    parts.push(customStart
      ? ` — dates you set (${startDate} → ${endDate})`
      : ` — ends ${endDate}, ${periodAmount} ${periodUnit.replace(/s$/, '')}${periodAmount === 1 ? '' : 's'} back`);
    // Landsat is the archive that reaches furthest back; if it cannot answer then
    // nothing can.
    const reaches = new Date('1982-08-22');
    if (new Date(startDate) < reaches) {
      parts.push(' — no sensor archive reaches back this far, so there will be no vegetation value');
    } else {
      parts.push(months > 120
        ? ` — ${months} monthly samples, so the charts bin it yearly; one bar a month would not be readable`
        : ` — ${months} monthly sample${months === 1 ? '' : 's'} (inclusive of both dates)`);
    }
    return parts.join('');
  })();

  // Search for places using Nominatim
  const searchPlaces = async (query: string) => {
    if (query.length < 3) {
      setSearchResults([]);
      setShowResults(false);
      return;
    }

    try {
      setPlaceSearching(true);
      const response = await fetch(
        `https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(query)}&limit=5&addressdetails=1`
      );
      if (!response.ok) throw new Error('Place search failed');
      const data = await response.json();
      setSearchResults(Array.isArray(data) ? data : []);
      setShowResults(true);
    } catch (error) {
      console.error('Search error:', error);
      setSearchResults([]);
      setShowResults(false);
      toast({
        title: 'Place search is unavailable',
        description:
          'Could not reach the search service. You can still draw the area on the map, or upload a GeoJSON file.',
      });
    } finally {
      setPlaceSearching(false);
    }
  };

  /** Ask the boundary service what this outline sits inside, and offer to use it. */
  const findContainingArea = async () => {
    if (!drawnInfo) return;
    setContainingBusy(true);
    try {
      const response = await fetch(
        `/api/areas/resolve?lat=${drawnInfo.lat}&lon=${drawnInfo.lon}`);
      if (!response.ok) {
        const failure = await response.json().catch(() => null);
        throw new Error(failure?.detail || 'no administrative unit contains that point');
      }
      const area = await response.json();
      setContainingArea({ name: area.name ?? 'that area', level: area.level ?? 0,
                          id: area.id ?? null, area_km2: area.area_km2 ?? 0 });
    } catch (error) {
      setContainingArea(null);
      toast({
        title: 'Could not find a containing area',
        description: error instanceof Error ? error.message : 'Unknown error',
        variant: 'destructive',
      });
    } finally {
      setContainingBusy(false);
    }
  };

  /** Adopt the containing unit, replacing the drawn outline with it. */
  const adoptContainingArea = async () => {
    if (!containingArea?.id) return;
    setContainingBusy(true);
    try {
      const response = await fetch(
        `/api/areas/resolve?id=${encodeURIComponent(containingArea.id)}&level=${containingArea.level}`);
      if (!response.ok) throw new Error('could not fetch that boundary');
      const area = await response.json();
      setDrawnFeatures(null);
      setBoundingBox(null);
      setUploadedGeojson(area.geometry as GeoJsonObject);
      setAdminArea({ id: area.id ?? containingArea.id, name: area.name ?? containingArea.name,
                     level: area.level ?? containingArea.level });
      setContainingArea(null);
      toast({
        title: 'Area replaced',
        description: `Now using ${area.name}. Its outline is the whole administrative unit, which covers ${Math.round(area.area_km2).toLocaleString()} km² rather than the ${Math.round(drawnInfo!.areaKm2).toLocaleString()} km² you drew.`,
      });
    } catch (error) {
      toast({
        title: 'Could not use that area',
        description: error instanceof Error ? error.message : 'Unknown error',
        variant: 'destructive',
      });
    } finally {
      setContainingBusy(false);
    }
  };

  /** Resolve a country and administrative area through the GAUL name resolver. */
  const resolveAdminArea = async () => {
    const query = adminQuery.trim();
    if (!query) return;
    setAdminBusy(true);
    try {
      const response = await fetch(`/api/areas/resolve?name=${encodeURIComponent(query)}`);
      if (!response.ok) {
        const failure = await response.json().catch(() => null);
        throw new Error(failure?.detail || `No administrative area found for ${query}`);
      }
      const area = await response.json();
      setDrawnFeatures(null);
      setBoundingBox(null);
      setUploadedGeojson(area.geometry as GeoJsonObject);
      setAreaKm2(typeof area.area_km2 === 'number' ? area.area_km2 : null);
      setAdminArea({ id: area.id ?? null, name: area.name ?? query, level: area.level ?? null });
      setAdminQuery('');
      const km2 = Math.round(area.area_km2 ?? 0);
      const levelName = { 0: 'country', 1: 'region or county', 2: 'district' }[area.level as 0 | 1 | 2]
        ?? `level ${area.level ?? '?'}`;
      const fallbackNote = area.level === 1 ? ' Fell back to the region/county (level 1); no district matched.' : '';
      toast({
        title: `${area.name} selected`,
        description: (km2 > (syncLimitKm2 ?? 100)
          ? `The full ${levelName} boundary covers ${km2.toLocaleString()} km², too large to read live, so it is read offline at a coarser resolution.`
          : `The full ${levelName} boundary covers ${km2.toLocaleString()} km². The map has moved to it.`) + fallbackNote,
        duration: 9000,
      });
    } catch (error) {
      toast({
        title: 'Could not resolve that area',
        description: error instanceof Error
          ? `${error.message} You can still draw it on the map or upload a file.`
          : 'You can still draw it on the map or upload a file.',
        variant: 'destructive',
      });
    } finally {
      setAdminBusy(false);
    }
  };

  /* --- place suggestions --------------------------------------------------- */
  const handleSearchChange = (value: string) => {
    setSearchQuery(value);
    if (searchTimeout.current) {
      clearTimeout(searchTimeout.current);
    }
    searchTimeout.current = setTimeout(() => {
      searchPlaces(value);
    }, 300);
  };

  const handleLocationSelect = (result: SearchResult) => {
    setSearchQuery(result.display_name);
    setShowResults(false);
    setSearchResults([]);
    const [south, north, west, east] = result.boundingbox.map(Number);
    if ([south, north, west, east].every(Number.isFinite)) {
      setPlaceBounds([[south, west], [north, east]]);
    } else {
      const lat = Number(result.lat), lon = Number(result.lon);
      if (Number.isFinite(lat) && Number.isFinite(lon)) {
        setPlaceBounds([[lat - 0.08, lon - 0.08], [lat + 0.08, lon + 0.08]]);
      }
    }
  };

  // Handle bounding box creation from map
  // Stable identity: the map's draw-control effect depends on these, and a new
  // function on every render tore down and re-registered the control each time.
  // Changing the area invalidates everything downstream of the old one. None of
  // this was cleared: the results pane kept showing the previous area's numbers
  // under a freshly drawn boundary, and the offline panel survived every later
  // analysis until a page reload. Both read as "these are the numbers for this
  // area", which was the one thing they were not.
  const clearAnalysis = useCallback(() => {
    setAnalysisSummary(null);
    setResultPhase('idle');
    setResultError(null);
    setPlan(null);
    setOffline(null);
    setProgress(null);
    setSubmission({});
    setActiveCacheKey(null);
    setVegetationSeries(null);
  }, []);

  const handleBoundingBoxCreated = useCallback((bbox: BoundingBox | null) => {
    setBoundingBox(bbox);
    setAreaKm2(bbox ? bboxAreaKm2([bbox.west, bbox.south, bbox.east, bbox.north]) : null);
    if (bbox) trackEvent('area_selected', { source: 'map_bounds' });
    clearAnalysis();
  }, [clearAnalysis]);

  const handleFeaturesChange = useCallback((geojson: FeatureCollection) => {
    // A draw replaces the searched/uploaded area (and its admin context).
    setUploadedGeojson(null);
    setAdminArea(null);
    setDrawnFeatures(geojson);
    setAreaKm2(bboxAreaKm2(geojsonBbox(geojson)));
    trackEvent('area_selected', { source: 'drawn', feature_count: geojson.features.length });
    clearAnalysis();
  }, [clearAnalysis]);

  // Handle file upload
  const handleGeojsonUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    const file = e.target.files?.[0];
    if (!file) return;

    if (file.size > 500_000) {
      toast({
        title: "File is too large",
        description: "GeoJSON uploads are limited to 500 KB. Simplify the geometry and try again.",
        variant: "destructive",
      });
      e.target.value = '';
      return;
    }

    const reader = new FileReader();
    reader.onload = async (event) => {
      try {
        const parsed = JSON.parse(event.target?.result as string);
        if (!parsed || typeof parsed !== 'object' || !('type' in parsed)) {
          throw new Error('The file is not a GeoJSON object.');
        }
        const response = await fetch(`${backendUrl}/areas/canonicalize`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ geojson: parsed }),
        });
        if (!response.ok) {
          const failure = await response.json().catch(() => null);
          throw new Error(failure?.detail || 'The file could not be read as WGS84.');
        }
        const canonical = await response.json();
        setDrawnFeatures(null);
        setBoundingBox(null);
        setAdminArea(null);
        setUploadedGeojson((canonical?.geometry ?? canonical) as GeoJsonObject);
        setAreaKm2(bboxAreaKm2(geojsonBbox(canonical?.geometry ?? canonical)));
        trackEvent('area_selected', { source: 'geojson_upload' });
        toast({
          title: "Success",
          description: "GeoJSON file uploaded and reprojected to WGS84 where needed.",
        });
      } catch (err) {
        console.error("Invalid GeoJSON file", err);
        toast({
          title: "Error",
          description: err instanceof Error ? err.message : 'Invalid GeoJSON file. Please check the file format and CRS.',
          variant: "destructive",
        });
      }
    };
    reader.readAsText(file);
  };
  // Build a concise text fallback for copying and for the results pane. The
  // structured cards below remain the authoritative presentation of values.
  function summarizeData(summary: Summary): string {
    const lines: string[] = [];
    const requested = new Set<DatasetId>(selectedDatasets);

    if (requested.has('dem')) {
      const dem = summary.dem;
      if (dem && !dem.error && dem.mean != null) {
        const terrain = dem.terrain_type ? ` and the terrain is ${dem.terrain_type.toLowerCase()}` : '';
        lines.push(`Elevation averages ${formatNumber(dem.mean, 0)} m${terrain}.`);
        const slope = dem.terrain?.slope_mean_deg;
        const aspect = dem.terrain?.aspect_dominant;
        const rugged = dem.terrain?.ruggedness_mean_m;
        if (slope != null) {
          const aspectText = aspect ? `, mostly ${aspect}-facing` : '';
          const ruggedText = rugged != null ? `, TRI ${formatNumber(rugged, 1)} m` : '';
          lines.push(`Mean slope is ${formatNumber(slope, 1)}°${aspectText}${ruggedText}.`);
        }
      }
    }

    if (requested.has('landcover')) {
      const landcover = summary.landcover;
      if (landcover && !landcover.error) {
        const parts = landcoverEntries(landcover);
        if (parts.length > 0) {
          const [code, percentage] = parts[0];
          const second = parts[1];
          const secondText = second
            ? `, with ${(LANDCOVER_LABELS[second[0]] || second[0]).toLowerCase()} (${formatNumber(second[1], 0)}%)`
            : '';
          lines.push(`Land cover is mostly ${(LANDCOVER_LABELS[code] || code).toLowerCase()} (${formatNumber(percentage, 0)}%)${secondText}.`);
        }
      }
    }

    if (requested.has('ndvi')) {
      const ndvi = summary.ndvi;
      if (ndvi?.mean != null) {
        lines.push(`NDVI averaged ${formatNumber(ndvi.mean, 2)} on a 0–1 scale.`);
      }
    }

    if (requested.has('rainfall')) {
      const rain = summary.rainfall;
      if (rain?.status === 'ok') {
        const totals = rainfallTotals(rain);
        if (totals.months > 0) {
          const productLabel = rain.product === 'chirps' ? 'CHIRPS' : 'ERA5';
          const anomaly = totals.anomalyPct;
          const anomalyText = anomaly != null
            ? `, ${anomaly > 0 ? '+' : ''}${formatNumber(anomaly, 1)}% against the 1991–2020 normal`
            : '';
          lines.push(`Rainfall (${productLabel}) was ${formatNumber(totals.total, 0)} mm over ${totals.months} month${totals.months === 1 ? '' : 's'}${anomalyText}.`);
        } else {
          lines.push('Rainfall has not been read for this area yet.');
        }
      } else {
        lines.push('Rainfall has not been read for this area yet.');
      }
    }

    return lines.join(' ') || 'The selected sources did not return a usable value for this outline.';
  }

  // Send request to backend
  // The window bounds (startDate, endDate) are derived above from the end-date +
  // lookback state, replacing the old windowStartISO()/windowEndISO() pair.

  // Queue any indicator for this area and report when it will be ready.
  //
  // The wait is stated rather than implied: a vegetation series is a few minutes
  // of monthly reads, and a spinner over an unquantified wait is the thing this
  // replaces. The estimate is the backend's measured rate, and it is labelled an
  // estimate everywhere it appears.
  /* Submits one module. Returns the area's cache key, or null if it was refused.
     The key doubles as the success signal: a submission the server accepted
     always names the area it was recorded against. */
  async function submitIndicator(
    indicator: string,
    options?: { silent?: boolean },
  ): Promise<{ key: string; state: string } | null> {
    const geojson = currentGeojson();
    if (!geojson) return null;
    // A caller submitting a batch of modules reveals once at the end. Revealing
    // per module re-read the same reading once per module -- four identical
    // /context calls and four identical /rainfall calls for one result, which is
    // eight duplicated requests before the first has even been shown.
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    setPendingIndicator(indicator);
    try {
      const query = new URLSearchParams({
        window_start: startDate,
        window_end: endDate,
      });
      const response = await fetch(`${backendUrl}/rainfall/submit?${query.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ geojson, indicator, product: rainProduct }),
      });
      const data = await readApiJson<{
        detail?: string; cache_key?: string; planned?: unknown;
        submission?: { state?: string; reason?: string };
      }>(response);
      if (!response.ok) {
        throw new Error(data?.detail || 'Submission failed');
      }
      const key: string | null = data.cache_key ?? null;
      setActiveCacheKey(key);
      setPlan(data.planned || null);
      setProgress({
        state: data.submission?.state || 'pending',
        indicator,
        attempts: 0,
        reason: data.submission?.reason ?? null,
      });
      if (data.submission?.state === 'ready') {
        // Already read. A cached area comes back `ready` before any polling
        // happens -- the worker is never involved -- so the reading still has to
        // be fetched and shown. Reaching only for the vegetation series here left
        // the pane on its empty state, so an area whose modules were already
        // computed looked stuck while nothing was wrong at all.
        if (key) {
          // Even an automatic submission that does not reveal a panel must
          // refresh the reading, otherwise a ready land-cover history artefact
          // never reaches the summary and the change section never appears.
          void showComputedResult(key);
          void loadVegetationSeries(key);
        }
      } else if (key) {
        void pollSubmission(key, indicator);
      }
      return key ? { key, state: data.submission?.state || 'pending' } : null;
    } catch (error) {
      if (!options?.silent) {
        reportError(error instanceof Error ? error.message : 'Submission failed');
      }
      return null;
    } finally {
      setPendingIndicator(null);
    }
  }

  // Ask what the worker would do for this area. Read-only, so nothing is queued
  // until the user says so.
  async function loadOfflineOffer(geojson: GeoJsonObject) {
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    try {
      // The indicator belongs in the body. It used to ride along as a query
      // parameter, where the server ignored it and fell back to planning
      // rainfall alone -- so a user who selected every dataset was offered
      // "process 1 module offline" and only rainfall was ever queued.
      const query = new URLSearchParams({
        window_start: startDate,
        window_end: endDate,
      });
      const response = await fetch(`${backendUrl}/rainfall/plan?${query.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          geojson,
          indicator: selectedDatasets.join(','),
          product: rainProduct,
        }),
      });
      if (!response.ok) return;
      const body = await response.json();
      if (typeof body.analysis.synchronous_limit_km2 === 'number') {
        setSyncLimitKm2(body.analysis.synchronous_limit_km2);
      }
      setOffline({
        areaKm2: body.analysis.bbox_area_km2,
        limitKm2: body.analysis.synchronous_limit_km2,
        plans: body.plans || [],
        queued: [],
      });
    } catch {
      /* the existing error path reports the 413 */
    }
  }

  async function queueOffline() {
    if (!offline) return;
    // Reflect what actually happened, not what was intended. The queued line used
    // to be written before a single request was sent, so a submission that failed
    // was reported as queued -- the reader was told work was under way that had
    // never begun, and nothing on the page ever contradicted it.
    const submitted: string[] = [];
    const refused: string[] = [];
    let key: string | null = null;
    let allReady = true;
    for (const plan of offline.plans) {
      const indicator = plan.indicator;
      if (!indicator) continue;
      const accepted = await submitIndicator(indicator);
      if (accepted) {
        submitted.push(indicator);
        key = accepted.key;
        if (accepted.state !== 'ready') allReady = false;
      } else {
        refused.push(indicator);
      }
    }
    setOffline({ ...offline, queued: submitted, refused });
    // A ready result can be shown once after the batch. Pending jobs will reveal
    // their result when polling confirms completion; fetching here used to race
    // the worker and turn "not computed yet" into a misleading retry error.
    if (key && allReady && submitted.length) {
      setActiveCacheKey(key);
      void showComputedResult(key);
      void loadVegetationSeries(key);
    }
    if (refused.length > 0) {
      toast({
        title: `${refused.length} module${refused.length === 1 ? '' : 's'} could not be queued`,
        description: `${refused.join(', ')} never reached the reading room. Read this area again, or draw a smaller boundary.`,
        variant: 'destructive',
      });
    }
  }

  // The monthly vegetation series lives in its own artefact, keyed by area, so it
  // is fetched after the summary rather than returned inside it.
  /** Show a finished reading from the artefacts the worker wrote.
   *
   * `/generate-context` refuses anything past the synchronous cap, and it always
   * will -- so re-running it to display a queued area's results returned the same
   * refusal and the page showed an error over four completed modules. This reads
   * what exists, which is the same summary the synchronous path returns, so the
   * interface does not need to know how the area was read.
   */
  async function showComputedResult(cacheKey: string | null) {
    if (!cacheKey) return;
    try {
      // Retried on anything transient, not only 5xx. nginx in front of the API
      // caps concurrency and rate per reader and answers 429 when either is
      // exceeded -- a "slow down", not a "broken" -- and it clears the moment the
      // requests in flight finish, so a short pause then a retry recovers. A 429
      // read as terminal sent a reader an error over a finished reading.
      const retryable = (status: number) => status >= 500 || status === 429;
      let response: Response | null = null;
      for (let attempt = 0; attempt < 6; attempt += 1) {
        response = await fetch(
          `${(process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '')}/context?cache_key=${cacheKey}` +
          `&window_start=${startDate}&window_end=${endDate}&product=${rainProductRef.current}`);
        if (response.ok || !retryable(response.status)) break;
        if (attempt < 5) await new Promise((resolve) => setTimeout(resolve, 500 * (attempt + 1)));
      }
      if (response?.status === 404) {
        // The artefacts are not all written yet. This is expected while a queued
        // run is still in progress, so keep the current reading and try again later.
        return;
      }
      if (!response || !response.ok) {
        const failure = await response?.json().catch(() => null);
        throw new Error(
          failure?.detail ||
          `could not read the stored result (${response?.status ?? 'no response'}).`);
      }
      const data = await readApiJson(response) as { summary?: Summary };
      const summary = data.summary || {};
      const nextArea = summary.analysis?.bbox_area_km2;
      if (nextArea != null) setAreaKm2(nextArea);
      // Fold this read-from-artefacts result into what is already on screen;
      // do not replace it. The synchronous read fills dem/landcover/ndvi, and
      // this path fills rainfall once the worker wrote it (and the other modules
      // for a fully offline area). Replacing dropped the synchronous modules the
      // moment precipitation completed -- and /context names only the modules it
      // assembled, so its analysis.datasets shrank to "rainfall" and the page
      // showed rainfall alone. Keep the synchronous reading's analysis, datasets
      // and caveats (which describe every module) and take only the modules this
      // read now has; a fully offline area has nothing before this (previous is
      // null) so it receives exactly what was stored.
      setAnalysisSummary((previous) => {
        if (!previous) return summary;
        const merged: Summary = { ...previous };
        if (summary.dem) merged.dem = summary.dem;
        if (summary.landcover) merged.landcover = summary.landcover;
        if (summary.landcover_history) merged.landcover_history = summary.landcover_history;
        if (summary.ndvi) merged.ndvi = summary.ndvi;
        if ('rainfall' in summary) merged.rainfall = summary.rainfall ?? null;
        merged.analysis = {
          ...previous.analysis,
          ...summary.analysis,
          datasets: [
            ...new Set([
              ...((previous.analysis?.datasets as string[] | undefined) ?? []),
              ...((summary.analysis?.datasets as string[] | undefined) ?? []),
            ]),
          ],
          bbox_area_km2:
            previous.analysis?.bbox_area_km2 ?? summary.analysis?.bbox_area_km2,
        };
        // /context's caveats describe its own modules; its "not yet available"
        // line would contradict modules the synchronous read already shows, so
        // adopt them only once the read covers everything on screen.
        const coversAll = (['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'] as const).every(
          (key) => previous[key] == null || summary[key] != null,
        );
        if (coversAll) merged.caveats = summary.caveats ?? merged.caveats;
        return merged;
      });
      setAnalysisWarnings([]);
      setResultPhase('success');
      setActiveCacheKey(cacheKey);
      void loadVegetationSeries(cacheKey);
    } catch (error) {
      reportError(error instanceof Error ? error.message : 'could not read the stored result.');
    }
  }

  async function loadVegetationSeries(cacheKey: string) {
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    const params = new URLSearchParams({
      cache_key: cacheKey,
      indicator: 'vegetation_series',
      window_start: startDate,
      window_end: endDate,
    });
    try {
      const response = await fetch(
        `${backendUrl}/rainfall?${params.toString()}`,
      );
      if (!response.ok) return;
      const body = await response.json();
      const loaded = (body.rainfall as ClimateVegSeries) ?? null;
      setVegetationSeries(loaded);
      if (loaded?.status === 'ok') {
        setProgress(null);
        setPlan(null);
      }
    } catch {
      /* the chart falls back to rainfall alone */
    }
  }

  // `handleAnalyze` is declared below this poller, so reaching for it directly
  // is a temporal-dead-zone error. The ref is assigned on every render, and by
  // the time a poll can run the current function is in it.
  const analyzeRef = useRef<() => Promise<void>>(async () => {});

  // Route a failure into the phase machine. Centralising this keeps every error
  // branch consistent and removes the prefix-splitting protocol that used to
  // decide whether the pane was showing prose or an error. Clearing the summary
  // here too stops a stale success panel from lingering behind a new error.
  const reportError = (headline: string, detail?: string) => {
    setResultError(detail ? { headline, detail } : { headline });
    setResultPhase('error');
    setAnalysisSummary(null);
    toast({
      title: headline,
      description: detail,
      variant: 'destructive',
    });
  };

  // Poll a queued area and describe what the worker is actually doing. The job
  // record already holds the timestamps, the indicator and the reason; all that
  // was missing was showing it.
  async function pollSubmission(cacheKey: string, indicator: string) {
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    for (let attempt = 0; attempt < 600; attempt += 1) {
      let data: { submission?: Record<string, unknown> } = {};
      try {
        const statusParams = new URLSearchParams({
          cache_key: cacheKey,
          indicator,
          product: rainProductRef.current,
          window_start: startDate,
          window_end: endDate,
        });
        const response = await fetch(
          `${backendUrl}/rainfall/status?${statusParams.toString()}`,
        );
        if (response.status === 429) {
          // nginx rate-limited us: grow the pause rather than surfacing an
          // error; the worker is still computing in the background.
          await new Promise((resolve) => setTimeout(resolve, 1000 + attempt * 300));
          continue;
        }
        if (response.ok) data = await response.json();
      } catch {
        /* tolerate a transient failure rather than abandoning the job */
      }
      const submission = (data.submission || {}) as Record<string, unknown>;
      const state = String(submission.state || 'pending');
      setProgress({
        state,
        indicator,
        submittedAt: (submission.submitted_at as string) ?? null,
        startedAt: (submission.started_at as string) ?? null,
        finishedAt: (submission.finished_at as string) ?? null,
        attempts: (submission.attempts as number) ?? 0,
        reason: (submission.reason as string) ?? null,
        months: (submission.months as number) ?? null,
      });
      if (state === 'ready' || state === 'failed' || state === 'not_submitted') {
        if (state === 'ready') {
          setSubmission((previous) => ({ ...previous, [cacheKey]: { state, cacheKey } }));
          // A queued area cannot be re-computed -- it was refused synchronously --
          // so read the artefacts the worker wrote rather than re-running. Reading
          // `cacheKey` (not the closure-captured `activeCacheKey`, which is null on
          // the offline path) is what actually surfaces a completed offline result.
          if (indicator === 'vegetation_series') {
            // The vegetation series lives in its own artefact, read by
            // GET /rainfall?indicator=vegetation_series -- not by /context, which
            // only carries the summary. Routing the completed job through
            // showComputedResult here left the chart on "not computed" forever.
            void loadVegetationSeries(cacheKey);
          } else {
            void showComputedResult(cacheKey);
          }
        }
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 3000));
    }
  }

  // The server queues rainfall itself when a sync read lands not_computed.
  // Poll that job from here so the reading completes in place (and the PDF,
  // composed from artefacts, gains its rainfall module) without a manual reload.
  const autoPolledRainfall = useRef<string | null>(null);
  useEffect(() => {
    const queued = (analysisSummary as any)?.rainfall?.queued;
    const key = activeCacheKey;
    if (!queued || !key || autoPolledRainfall.current === key) return;
    autoPolledRainfall.current = key;
    void pollSubmission(key, 'rainfall');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysisSummary, activeCacheKey]);

  // A link that reproduces this exact analysis, so a result can be sent to a
  // colleague instead of described. The area has to travel somehow; encoding the
  // drawn geometry is smaller than uploading a file.
  // Withdraw this area. The app holds a series derived from the submitted
  // geometry and a job record naming it, and there are no accounts to ask
  // through, so without this the user has no way to take any of it back. The
  // cache key is the capability: only someone who submitted that geometry has it.
  async function forgetThisArea() {
    if (!activeCacheKey) return;
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    try {
      const response = await fetch(`${backendUrl}/rainfall/forget`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cache_key: activeCacheKey }),
      });
      if (!response.ok) {
        const failure = await response.json().catch(() => null);
        throw new Error(failure?.detail || `Request failed (${response.status}).`);
      }
      const body = await response.json();
      toast({
        title: 'Area removed',
        description: body.removed
          ? 'The stored series for this area has been deleted from this server and from object storage.'
          : 'Nothing was stored for this area, so there was nothing to delete.',
      });
      clearAnalysis();
    } catch (error) {
      toast({
        title: 'Could not remove the area',
        description: error instanceof Error ? error.message : 'Unknown error',
        variant: 'destructive',
      });
    }
  }

  /**
   * The numbers as a file.
   *
   * Prose to the clipboard was the only way out, and prose is the wrong shape for
   * the likely actual need: someone who wants the monthly figures for a report,
   * a spreadsheet or another tool. CSV carries the series; JSON carries everything
   * the cards show, so a result can be re-read later without the server.
   */
  function exportCsv(): string {
    const rain = analysisSummary?.rainfall as
      | { product?: string | null; source?: string | null; resolution_km?: number | null;
          evidence?: { doi?: string | null } | null;
          series?: RainRow[] | null }
      | undefined;
    return buildSeriesCsv({
      areaId: activeCacheKey,
      windowStart: startDate,
      windowEnd: endDate,
      generatedAt: new Date().toISOString(),
      rainfall: rain
        ? { ...rain, doi: (rain as any)?.doi ?? rain.evidence?.doi ?? null }
        : null,
      vegetation: vegetationSeries?.status === 'ok'
        ? {
            source: vegetationSeries.source,
            doi: (vegetationSeries as any)?.evidence?.doi ?? (vegetationSeries as any)?.doi ?? null,
            resolution_km: vegetationSeries.resolution_km,
            series: (vegetationSeries.series ?? []) as VegRow[],
          }
        : null,
    });
  }

  function exportJson(): string {
    return JSON.stringify(
      {
        exported_at: new Date().toISOString(),
        note: 'Derived from public satellite and reanalysis products. '
          + 'Every figure carries an evidence label; read them before relying on them.',
        country: analysisSummary?.country ?? null,
        area_km2: (analysisSummary?.rainfall as { label?: string } | undefined)?.label ?? null,
        summary: analysisSummary,
      },
      null,
      2,
    );
  }

  function download(filename: string, contents: string, type: string) {
    trackEvent('result_exported', { format: type === 'text/csv' ? 'csv' : 'json' });
    // A data URL keeps this a single click with no round trip and no server
    // round trip to hold a file. The byte cap matters: a 195-month series is
    // small, but an unbounded summary is not something to base64 into a URL.
    const blob = new Blob([contents], { type });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    URL.revokeObjectURL(url);
  }

  // A link that reproduces this exact analysis, so a result can be sent to a
  // colleague instead of described. The area travels in the query string because
  // there is no account, no storage, and no id to point at.
  //
  // This used to be gated on an *uploaded* file, so a drawn area never got a
  // link at all, which is the common case: drawing is what the map invites.
  const shareLink = (() => {
    const geojson = currentGeojson();
    if (!geojson) return '';
    try {
      const q = new URLSearchParams({
        area: encodeURIComponent(JSON.stringify(geojson)),
        // An administrative id is stable, short, and is what another system
        // already holds -- so a link from globe or a colleague's bookmark
        // resolves rather than carrying a megabyte of coordinates.
        datasets: selectedDatasets.join(','),
        sensor: selectedSensor,
        rain: rainProduct,
        // An administrative id is stable, short, and is what another system
        // already holds -- so a link from globe or a colleague's bookmark
        // resolves rather than carrying a megabyte of coordinates.
        ...(adminArea?.id ? { admin: adminArea.id, level: String(adminArea.level ?? 1) } : {}),
        // The window that was actually analysed, encoded as an end-date plus a
        // lookback (and a custom start, when one was set) so a shared link
        // reproduces the thing itself, not a preset the sender may no longer
        // still be looking at.
        end: endDate,
        ...(customStart ? { start: customStart } : {}),
        period: String(periodAmount),
        unit: periodUnit,
      });
      const link = `${window.location.origin}${window.location.pathname}?${q.toString()}`;
      // A detailed boundary is a megabyte of coordinates and the link silently
      // dies the moment it is pasted into a chat client or an email. Better to
      // say so than to hand over something that looks shareable and is not.
      return link.length > SHARE_URL_LIMIT ? '' : link;
    } catch {
      return '';
    }
  })();

  // Why there is no link, when there is no link. Silent absence would read as
  // "this app cannot be shared", which is the wrong conclusion.
  const shareLinkUnavailable = (() => {
    if (currentGeojson() && !shareLink) {
      return 'This boundary is too detailed for a link. Download the GeoJSON and share the file instead.';
    }
    return '';
  })();

  // Preserve the source geometry whenever one was supplied. A bounding box is
  // only a fallback for selections created by older map interactions.
  function currentGeojson(): GeoJsonObject | undefined {
    if (uploadedGeojson) return uploadedGeojson;
    if (drawnFeatures?.features.length) return drawnFeatures;
    if (!boundingBox) return undefined;
    return {
      type: "Feature",
      geometry: {
        type: "Polygon",
        coordinates: [[
          [boundingBox.west, boundingBox.south],
          [boundingBox.east, boundingBox.south],
          [boundingBox.east, boundingBox.north],
          [boundingBox.west, boundingBox.north],
          [boundingBox.west, boundingBox.south]
        ]]
      },
      properties: {}
    } as GeoJsonObject;
  }

  // Queue a precomputation for the current area. This is the path that makes
  // "bring your own polygon" real: a drawn or uploaded boundary with no series
  // can be queued without leaving the page.
  async function submitForPreprocessing(silent = false) {
    const geojson = currentGeojson();
    if (!geojson) return;
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    setIsLoading(true);
    try {
      // The window travels with the request. It used to be absent here, so the
      // rain compute ran the default window whatever the reader had chosen --
      // the compute ignoring the window that frames the price just above it.
      const query = new URLSearchParams({
        window_start: startDate,
        window_end: endDate,
      });
      const response = await fetch(`${backendUrl}/rainfall/submit?${query.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ geojson, product: rainProduct }),
      });
      const data = await readApiJson<{
        detail?: string; cache_key?: string; planned?: unknown; indicator?: string;
        submission?: { state?: string; reason?: string };
      }>(response);
      if (!response.ok) {
        throw new Error(data?.detail || 'Submission failed');
      }
      const cacheKey: string | null = data.cache_key ?? null;
      if (!cacheKey) throw new Error('The rainfall request returned no result key.');
      setActiveCacheKey(cacheKey);
      setPlan(data.planned || null);
      setSubmission((previous) => ({
        ...previous,
        [cacheKey]: {
          state: data.submission?.state || 'pending',
          reason: data.submission?.reason,
          cacheKey,
        },
      }));
      if (data.submission?.state === 'ready') {
        // The series may already be cached even though this reading's summary
        // was assembled before it existed (or for a different product). A ready
        // submission does not start the poller, so refresh the canvas here too.
        setProgress(null);
        void showComputedResult(cacheKey);
        void loadVegetationSeries(cacheKey);
      } else {
        void pollSubmission(cacheKey, data.indicator || 'rainfall');
      }
    } catch (error) {
      if (!silent) reportError(error instanceof Error ? error.message : 'Submission failed');
    } finally {
      setIsLoading(false);
    }
  }

  const handleAnalyze = async () => {
    if (!uploadedGeojson && !drawnFeatures?.features.length && !boundingBox) return;
    if (selectedDatasets.length === 0) {
      toast({
        title: "Choose at least one dataset",
        description: "Select the information you want to include before running the analysis.",
        variant: "destructive",
      });
      return;
    }

    setIsLoading(true);
    trackEvent('analysis_started', {
      datasets: selectedDatasets,
      sensor: selectedSensor,
      period_unit: periodUnit,
    });
    setResultPhase('searching');
    setResultError(null);
    setAnalysisWarnings([]);
    setAnalysisSummary(null);

    try {
      // Same-origin requests work through the reverse proxy in production and
      // through the Next.js rewrite in local Docker development.
      const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
      const geojson = currentGeojson();
      if (!geojson) return;

      const params = new URLSearchParams({
        include_ndvi: String(selectedDatasets.includes('ndvi')),
        datasets: selectedDatasets.join(','),
        sensor: selectedSensor,
        window_start: startDate,
        window_end: endDate,
      });
      const response = await fetch(`${backendUrl}/generate-context?${params.toString()}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ geojson, product: rainProduct }),
      });

      if (!response.ok) {
        const failure = await response.json().catch(() => null);
        // A 413 is not one thing. Only the area-too-large case has an offline
        // route to offer; "too many vertices" and "payload too large" are
        // answered by simplifying the geometry, and sending those to the
        // offline panel told the user to wait for a job that would never help.
        const detail = String(failure?.detail || '');
        const isAreaTooLarge = detail.includes('synchronous limit');
        if (response.status === 413) {
          if (geojson && isAreaTooLarge) {
            await loadOfflineOffer(geojson);
            setResultPhase('idle');
            return;
          }
          // Other 413 cases (payload too large, too many vertices) are also
          // retryable by simplifying the geometry, but we surface the error
          // so the user knows what happened and can retry with a simpler shape.
          throw new Error(
            `Area too large or payload too large. Try a smaller boundary or ` +
            `fewer vertices. ${failure?.detail ? `: ${failure.detail}` : ``}`
          );
        }
        throw new Error(failure?.detail || `Analysis request failed (${response.status}).`);
      }

      const data = await readApiJson(response) as { summary?: Summary };
      const analysis = data.summary?.analysis;
      const box = analysis?.bbox;
      if (analysis?.bbox_area_km2 != null) {
        setAreaKm2(analysis.bbox_area_km2);
      }
      if (Array.isArray(box) && box.length === 4 && analysis?.bbox_area_km2 != null) {
        setDrawnInfo({
          areaKm2: analysis.bbox_area_km2,
          lon: (Number(box[0]) + Number(box[2])) / 2,
          lat: (Number(box[1]) + Number(box[3])) / 2,
        });
      }
      const summary = data.summary || {};
      const ndviWarning = summary.ndvi?.warning;
      setAnalysisWarnings(ndviWarning ? [{ message: ndviWarning, status: summary.ndvi?.status }] : []);
      setAnalysisSummary(summary);
      setOverlayVisible(true);
      setResultPhase('success');
      trackEvent('analysis_completed', {
        datasets: selectedDatasets,
        result_modules: Object.keys(summary),
      });
      // The rainfall cache key is not the artefact cache key: using it here
      // sent /tiles to a key with no artefacts, so the map showed only the AOI.
      // The sync path has no artefact and uses the bbox tile route instead.
      const areaKey = (summary.rainfall as { cache_key?: string } | undefined)?.cache_key;
      if (areaKey) void loadVegetationSeries(areaKey);
    } catch (err) {
      console.error(err);
      trackEvent('analysis_failed', { datasets: selectedDatasets });
      reportError((err as Error).message);
    } finally {
      setIsLoading(false);
    }
  };
  const prevRainProduct = useRef(rainProduct);
  useEffect(() => {
    if (prevRainProduct.current !== rainProduct && (uploadedGeojson || drawnFeatures || boundingBox)) {
      prevRainProduct.current = rainProduct;
      // An auto-default (the reader has not chosen a product) is not a new
      // reading request: it happened because the area changed, and the reader
      // still has to press Read this area.
      if (rainProductAuto.current) {
        rainProductAuto.current = false;
        return;
      }
      // A product change is a new reading: drop the previous rainfall result so
      // its series, source and copy cannot leak into the new one.
      setAnalysisSummary(null);
      setActiveCacheKey(null);
      setOffline(null);
      void handleAnalyze();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rainProduct]);

  // ERA5 is one ~780 km2 cell below that size, so a small outline is described
  // by a cell rather than by its own ground. CHIRPS is finer and fresher, so it
  // is the honest default there. The reader can still choose ERA5 explicitly.
  useEffect(() => {
    if (rainProductTouched.current || areaKm2 == null) return;
    const next: 'rainfall' | 'chirps' = areaKm2 < 780 ? 'chirps' : 'rainfall';
    if (next === rainProduct) {
      setRainProductNote(null);
      return;
    }
    rainProductAuto.current = true;
    setRainProduct(next);
    setRainProductNote(
      next === 'chirps'
        ? `Switched to CHIRPS: this area is about ${Math.round(areaKm2).toLocaleString()} km², smaller than one ERA5 cell (~780 km²). Choose ERA5 above if you want the modelled record.`
        : null,
    );
  }, [areaKm2, rainProduct]);

  // A window change is a new reading: the displayed summary was computed
  // against the old window, and showing it under the new window's label is
  // the 1-year results for a 5-year question. Clear the previous reading and
  // re-run so the charts, measures and CSV all match the window selected.
  const prevWindowKey = useRef<string | null>(null);
  const hasResult = useRef(false);
  useEffect(() => {
    if (analysisSummary) hasResult.current = true;
    const key = `${startDate}→${endDate}`;
    if (prevWindowKey.current === null) {
      prevWindowKey.current = key;
      return;
    }
    if (prevWindowKey.current === key) return;
    prevWindowKey.current = key;
    const hasArea = !!(uploadedGeojson || drawnFeatures || boundingBox);
    if (!hasResult.current || !hasArea) return;
    clearAnalysis();
    void handleAnalyze();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [startDate, endDate]);

  // Keep the poller's view of the analysis current.
  analyzeRef.current = handleAnalyze;

  const rainfallSubmission = activeCacheKey ? submission[activeCacheKey] : undefined;
  const rainfallPending = rainfallSubmission?.state === 'queued'
    || rainfallSubmission?.state === 'pending'
    || rainfallSubmission?.state === 'running'
    || (progress?.indicator === 'rainfall'
      && (progress.state === 'pending' || progress.state === 'running'));
  const rainfallFailed = rainfallSubmission?.state === 'rejected'
    || (progress?.indicator === 'rainfall' && progress.state === 'failed');

  // A rainfall request can take long enough that its result is added well below
  // the fold. Move the reader to the chart when that result first arrives.
  const rainfallScrollKey = useRef<string | null>(null);
  useEffect(() => {
    if (!activeCacheKey || analysisSummary?.rainfall?.status !== 'ok'
        || rainfallScrollKey.current === activeCacheKey) return;
    rainfallScrollKey.current = activeCacheKey;
    requestAnimationFrame(() => {
      document.getElementById('rainfall-results')?.scrollIntoView({
        behavior: 'smooth', block: 'start',
      });
    });
  }, [activeCacheKey, analysisSummary?.rainfall?.status]);

  const aoiGeojson = useMemo(
    () => currentGeojson(),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- currentGeojson closes over these three values
    [uploadedGeojson, drawnFeatures, boundingBox],
  );

  // One XYZ tile URL per requested layer. Offline readings use the cache-key
  // route; synchronous readings have no artefact, so they use the bbox route.
  const tileLayers = useMemo(() => {
    if (!analysisSummary || !overlayVisible) return undefined;
    const bbox = analysisSummary.analysis?.bbox;
    // A synchronous read has no raster artefacts. A cache key can appear later
    // when its monthly series is queued, but that key is not evidence that DEM
    // and land-cover artefacts exist. Keep the bbox route for the raster layers
    // of a synchronous area, otherwise the map asks an artefact route that has
    // nothing behind it and every tile becomes a 404.
    const useBboxRoute = !!syncKey && Array.isArray(bbox) && bbox.length === 4;
    const canTile = !!activeCacheKey || useBboxRoute;
    if (!canTile) return undefined;
    const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    const base = useBboxRoute || !activeCacheKey
      ? `${backendUrl}/tiles/bbox`
      : `${backendUrl}/tiles/${activeCacheKey}`;
    const bboxQuery = useBboxRoute && bbox
      ? `bbox=${bbox.map((value) => value.toFixed(5)).join(',')}`
      : '';
    // Synchronous reads have no artefact; the AOI geometry travels with the tile
    // request so the server can alpha-clip to it.
    // A detailed outline cannot travel in a tile URL: nginx and Cloudflare cap
    // request URIs below the size of a 1,600-vertex MultiPolygon, so the layer
    // silently disappeared. The analysis returns an area_key pointing at the
    // stored outline; use it when present and keep the inline form only for
    // results created before the key existed.
    const areaKey = (analysisSummary?.analysis as { area_key?: string } | null | undefined)?.area_key;
    const geomQuery = useBboxRoute && aoiGeojson
      ? `geom=${encodeURIComponent(JSON.stringify(aoiGeojson))}`
      : '';
    const areaQuery = useBboxRoute && areaKey
      ? `area_key=${encodeURIComponent(areaKey)}`
      : geomQuery;
    const tileUrl = (indicator: string, year?: number,
                     stretch?: [number, number] | null) => {
      const query: string[] = [];
      if (bboxQuery) query.push(bboxQuery);
      if (areaQuery) query.push(areaQuery);
      if (year) query.push(`year=${year}`);
      const range = rangeQuery(stretch);
      if (range) query.push(range);
      return `${base}/${indicator}/{z}/{x}/{y}.png${query.length ? `?${query.join('&')}` : ''}`;
    };
    const sourceBounds = (Array.isArray(bbox) && bbox.length === 4
      ? [bbox[0], bbox[1], bbox[2], bbox[3]]
      : aoiGeojson ? geojsonBbox(aoiGeojson) : null) as
      [number, number, number, number] | null;
    const layers: Array<{
      id: string; url: string; attribution: string;
      opacity?: number; zIndex?: number; bounds?: [number, number, number, number];
    }> = [];
    if (activeLayer === 'dem') {
      layers.push({ id: 'dem', url: tileUrl('dem', undefined, demStretch), attribution: 'Elevation', opacity: layerOpacity, zIndex: 400, bounds: sourceBounds ?? undefined });
    }
    if (activeLayer === 'landcover') {
      layers.push({ id: 'landcover', url: tileUrl('landcover'), attribution: 'Land cover', opacity: layerOpacity, zIndex: 410, bounds: sourceBounds ?? undefined });
    }
    if (activeLayer === 'ndvi') {
      if (useBboxRoute && syncKey) {
        const syncRange = rangeQuery(ndviStretch);
        layers.push({
          id: 'ndvi',
          url: `${backendUrl}/tiles/sync/${syncKey}/ndvi/{z}/{x}/{y}.png?${[areaQuery, syncRange].filter(Boolean).join('&')}`,
          attribution: 'NDVI',
          opacity: layerOpacity,
          zIndex: 420,
          bounds: sourceBounds ?? undefined,
        });
      } else if (activeCacheKey) {
        layers.push({ id: 'ndvi', url: tileUrl('ndvi', undefined, ndviStretch), attribution: 'NDVI', opacity: layerOpacity, zIndex: 420, bounds: sourceBounds ?? undefined });
      }
    }
    if (activeLayer === 'landcover_history' && historyYear) {
      layers.push({
        id: 'lch',
        url: tileUrl('landcover_history', historyYear),
        attribution: `Land cover ${historyYear}`,
        opacity: Math.max(layerOpacity, 0.8),
        zIndex: 430,
        bounds: sourceBounds ?? undefined,
      });
    }
    return layers;
  }, [activeCacheKey, syncKey, analysisSummary, overlayVisible, activeLayer, historyYear, aoiGeojson, layerOpacity, demStretch, ndviStretch]);

  useEffect(() => {
    if (!analysisSummary || resultPhase !== 'success' || !aoiGeojson) return;
    const base = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    let cancelled = false;
    fetch(`${base}/v1/aoi/quality`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ geometry: aoiGeojson }),
    })
      .then((response) => response.ok ? response.json() : null)
      .then((body) => { if (!cancelled) setAoiQuality(body?.quality ?? null); })
      .catch(() => { if (!cancelled) setAoiQuality(null); });
    return () => { cancelled = true; };
  }, [analysisSummary, resultPhase, aoiGeojson]);

  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get('workspace_project');
    if (id) setWorkspaceProjectId(id);
  }, []);

  useEffect(() => {
    if (!workspaceProjectId || !analysisSummary || resultPhase !== 'success') return;
    const key = workspaceProjectId;
    if (workspaceAttachRef.current === key) return;
    workspaceAttachRef.current = key;
    const base = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    void fetch(`${base}/v1/workspace/projects/${workspaceProjectId}/attach`, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ summary: analysisSummary, cache_key: activeCacheKey }),
    }).catch(() => undefined);
  }, [workspaceProjectId, analysisSummary, resultPhase, activeCacheKey]);

  // A reading without its monthly context is only a snapshot. Rainfall and the
  // vegetation series are therefore started once automatically for a completed
  // area, rather than being an optional "build" a reader has to discover.
  useEffect(() => {
    if (!analysisSummary || resultPhase !== 'success') return;
    const key = activeCacheKey ?? syncKey ?? 'sync';
    const windowKey = `${key}:${startDate}:${endDate}`;
    const rainRequested = selectedDatasets.includes('rainfall');
    const rainReady = analysisSummary.rainfall?.status === 'ok';
    if (rainRequested && !rainReady && !autoSeriesRef.current.has(`rain:${windowKey}`)) {
      autoSeriesRef.current.add(`rain:${windowKey}`);
      void submitForPreprocessing(true);
      return;
    }
    const historyRequested = selectedDatasets.includes('landcover_history');
    const historyReady = (analysisSummary.landcover_history?.series?.length ?? 0) > 0;
    const changeReady = analysisSummary.landcover_history?.change?.status === 'ok';
    if (rainReady && historyRequested && (!historyReady || !changeReady)
        && !autoSeriesRef.current.has(`history:${windowKey}`)) {
      autoSeriesRef.current.add(`history:${windowKey}`);
      void submitIndicator('landcover_history', { silent: true });
      return;
    }
    const vegReady = (vegetationSeries?.series?.length ?? 0) > 0;
    const vegRequested = selectedDatasets.includes('ndvi');
    if (rainReady && (!historyRequested || historyReady)
        && vegRequested && !vegReady
        && !autoSeriesRef.current.has(`veg:${windowKey}`)) {
      autoSeriesRef.current.add(`veg:${windowKey}`);
      void submitIndicator('vegetation_series');
    }
  // The submit helpers are stable within this render and intentionally omitted;
  // the attempt keys above prevent a second automatic submission.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysisSummary, resultPhase, activeCacheKey, syncKey, startDate, endDate,
      selectedDatasets, vegetationSeries?.series?.length]);

  useEffect(() => {
    if (!activeCacheKey || resultPhase !== 'success') return;
    const base = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    let cancelled = false;
    fetch(`${base}/v1/alerts/${activeCacheKey}`)
      .then((response) => response.ok ? response.json() : null)
      .then((body) => { if (!cancelled) setAreaAlerts(body as AlertsResponse | null); })
      .catch(() => { if (!cancelled) setAreaAlerts(null); });
    return () => { cancelled = true; };
  }, [activeCacheKey, resultPhase, analysisSummary]);

  useEffect(() => {
    if (!analysisSummary || resultPhase !== 'success' || !aoiGeojson) return;
    const box = geojsonBbox(aoiGeojson);
    if (!box) return;
    const lat = (box[1] + box[3]) / 2;
    const lon = (box[0] + box[2]) / 2;
    const year = analysisSummary.landcover?.year ?? analysisSummary.landcover_history?.change?.to_year ?? null;
    const key = `${lat.toFixed(4)},${lon.toFixed(4)},${year ?? ''}`;
    if (benchmarkKeyRef.current === key) return;
    benchmarkKeyRef.current = key;
    const base = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    const query = new URLSearchParams({ lat: String(lat), lon: String(lon) });
    if (year) query.set('year', String(year));
    let cancelled = false;
    fetch(`${base}/v1/benchmarks?${query.toString()}`)
      .then((response) => response.ok ? response.json() : null)
      .then((body) => { if (!cancelled) setBenchmark(body as BenchmarkResponse | null); })
      .catch(() => { if (!cancelled) setBenchmark(null); });
    return () => { cancelled = true; };
  }, [analysisSummary, resultPhase, aoiGeojson]);

  const activeLegend = useMemo<LegendData | null>(() => {
    if (!analysisSummary) return null;
    if (activeLayer === 'dem' && demStretch) {
      return {
        title: 'Elevation',
        subtitle: analysisSummary.dem?.evidence?.source?.split('(')[0]?.trim() || 'Copernicus DEM GLO-30',
        gradient: 'linear-gradient(90deg,#1a3a5c,#2e6b3a,#78964c,#a8844a,#cdbea0,#f5f5f5)',
        minLabel: `${formatNumber(demStretch[0], 0)} m`,
        maxLabel: `${formatNumber(demStretch[1], 0)} m`,
      };
    }
    if (activeLayer === 'ndvi' && ndviStretch) {
      const sensor = analysisSummary.ndvi?.sensor?.label?.split('(')[0]?.trim();
      const start = analysisSummary.ndvi?.window?.start?.slice(0, 10);
      const end = analysisSummary.ndvi?.window?.end?.slice(0, 10);
      return {
        title: 'NDVI',
        subtitle: [sensor || 'Vegetation index', start && end ? `${start} → ${end}` : null].filter(Boolean).join(' · '),
        gradient: 'linear-gradient(90deg,#78542e,#c49e5a,#e7e0a0,#b4da8c,#67b761,#2b8144,#084d2c)',
        minLabel: formatNumber(ndviStretch[0], 2),
        maxLabel: formatNumber(ndviStretch[1], 2),
      };
    }
    if (activeLayer === 'landcover') {
      const classes = analysisSummary.landcover?.classes;
      if (!classes || Object.keys(classes).length === 0) return null;
      return {
        title: `Land cover${analysisSummary.landcover?.year ? ` · ${analysisSummary.landcover.year}` : ''}`,
        subtitle: 'Esri 10 m annual classification',
        classes: landcoverLegend(classes),
      };
    }
    if (activeLayer === 'landcover_history' && historyYear) {
      const year = analysisSummary.landcover_history?.series?.find((entry) => entry.year === historyYear);
      if (!year) return null;
      return {
        title: `Land cover · ${historyYear}`,
        subtitle: 'Esri 10 m annual classification',
        classes: landcoverLegendFromNames(year.classes ?? {}),
      };
    }
    if (activeLayer === 'landcover_change' && change?.status === 'ok') {
      return {
        title: `Land-cover change · ${change.from_year}–${change.to_year}`,
        subtitle: `${formatNumber(change.changed_pct, 1)}% changed · stable land is transparent`,
        classes: [{
          label: 'Changed cell',
          color: '#ff7a45',
          value: `${formatNumber(change.changed_area_km2, 1)} km²`,
        }],
      };
    }
    return null;
  }, [activeLayer, analysisSummary, historyYear, demStretch, ndviStretch, change]);

  // Read the window from the result itself, not from the controls the reader may
  // have changed since the read. A header that says this week while the numbers
  // are last year's is worse than no date at all.
  const resultWindow = analysisSummary?.rainfall?.window ?? analysisSummary?.ndvi?.window;
  const resultWindowLabel = resultWindow?.start && resultWindow?.end
    ? `${resultWindow.start.slice(0, 10)} → ${resultWindow.end.slice(0, 10)}`
    : null;

  const confidenceRows = useMemo<ConfidenceRow[]>(() => {
    if (!analysisSummary) return [];
    const rows: ConfidenceRow[] = [];
    if (aoiQuality) {
      rows.push({
        label: 'Boundary',
        grade: aoiQuality.valid ? 'high' : 'low',
        reasons: aoiQuality.valid
          ? [`Valid polygon with ${aoiQuality.vertices ?? '—'} vertices.`]
          : (aoiQuality.reasons?.length ? aoiQuality.reasons : ['Boundary did not pass validation.']),
      });
    }
    const selected = new Set(selectedDatasets);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- heterogenous summary payloads
    const add = (id: DatasetId, label: string, payload: any, high = true, extra: string[] = []) => {
      if (!selected.has(id)) return;
      if (!payload || payload.status !== 'ok' || payload.error) {
        rows.push({ label, grade: 'low', reasons: [payload?.warning || payload?.caveat || 'No usable result for this source.'] });
        return;
      }
      const reasons = [...extra];
      if (payload.warning) reasons.push(payload.warning);
      if (payload.caveat) reasons.push(payload.caveat);
      rows.push({ label, grade: high && reasons.length === 0 ? 'high' : 'medium',
        reasons: reasons.length ? reasons : ['Source returned a complete result for the selected window.'] });
    };
    add('dem', 'Elevation', analysisSummary.dem, true,
      analysisSummary.dem?.min_is_outlier || analysisSummary.dem?.max_is_outlier ? ['Elevation extrema are flagged as outliers.'] : []);
    add('landcover', 'Land cover', analysisSummary.landcover,
      (analysisSummary.landcover?.resolution_m ?? 10) <= 30,
      (analysisSummary.landcover?.resolution_m ?? 10) > 30 ? [`Resolution is ${analysisSummary.landcover?.resolution_m} m.`] : []);
    add('landcover_history', 'Land-cover history', analysisSummary.landcover_history,
      !analysisSummary.landcover_history?.resolution_coarser_than_target,
      analysisSummary.landcover_history?.resolution_coarser_than_target ? ['History had to use a coarser grid than requested.'] : []);
    add('ndvi', 'Vegetation', analysisSummary.ndvi, true);
    const rain = analysisSummary.rainfall;
    const months = rain?.series?.length ?? 0;
    add('rainfall', 'Rainfall', rain, months >= 10, months > 0 && months < 10 ? [`Only ${months} months are available in this window.`] : []);
    return rows;
  }, [analysisSummary, selectedDatasets, aoiQuality]);

  const meaningSignals = useMemo(() => {
    const items: Array<{
      label: string; value: string; note: string; rule: string;
      tone: 'stable' | 'watch' | 'stressed' | 'unknown';
    }> = [];
    const rain = analysisSummary?.rainfall;
    if (rain?.status === 'ok') {
      const anomaly = rainfallTotals(rain).anomalyPct;
      if (anomaly != null) {
        items.push({
          label: 'Rainfall',
          value: anomaly <= -20 ? 'Drier than normal'
            : anomaly >= 20 ? 'Wetter than normal' : 'Near normal',
          note: `${anomaly > 0 ? '+' : ''}${formatNumber(anomaly, 1)}% against the 1991–2020 normal`,
          rule: 'Bands at ±20% departure',
          tone: anomaly <= -20 ? 'stressed' : anomaly >= 20 ? 'watch' : 'stable',
        });
      }
    }
    const veg = (vegetationSeries?.series ?? [])
      .slice(-12)
      .map((row) => row.anomaly_pct)
      .filter((value): value is number => typeof value === 'number' && Number.isFinite(value));
    if (veg.length > 0) {
      const mean = veg.reduce((sum, value) => sum + value, 0) / veg.length;
      items.push({
        label: 'Vegetation',
        value: mean <= -10 ? 'Below its own normal'
          : mean >= 10 ? 'Above its own normal' : 'Near its own normal',
        note: `${mean > 0 ? '+' : ''}${formatNumber(mean, 1)}% NDVI anomaly, last ${veg.length} months`,
        rule: 'Bands at ±10% of monthly normals',
        tone: mean <= -10 ? 'stressed' : mean >= 10 ? 'watch' : 'stable',
      });
    }
    if (change?.status === 'ok') {
      items.push({
        label: 'Land cover',
        value: change.changed_pct <= 2 ? 'Stable'
          : change.changed_pct <= 10 ? 'Moderate turnover' : 'Large turnover',
        note: `${formatNumber(change.changed_pct, 1)}% of cells changed ${change.from_year}–${change.to_year}`,
        rule: 'Bands at 2% and 10% changed area',
        tone: change.changed_pct <= 2 ? 'stable' : change.changed_pct <= 10 ? 'watch' : 'stressed',
      });
    }
    return items;
  }, [analysisSummary?.rainfall, vegetationSeries?.series, change]);

  const evidenceVerdict = useMemo(() => {
    if (!analysisSummary) return null;
    const core: DatasetId[] = ['dem', 'landcover', 'ndvi', 'rainfall'];
    const missing = core.filter((id) => {
      const payload = analysisSummary[id as keyof Summary] as { status?: string } | undefined;
      return selectedDatasets.includes(id) && payload?.status !== 'ok';
    });
    const boundaryBad = aoiQuality ? !aoiQuality.valid : false;
    const low = confidenceRows.filter((row) => row.grade === 'low').map((row) => row.label);
    const caveats = confidenceRows.filter((row) => row.grade === 'medium').map((row) => row.label);
    let grade: 'defensible' | 'caveats' | 'not_yet' = 'defensible';
    const reasons: string[] = [];
    if (boundaryBad) {
      grade = 'not_yet';
      reasons.push('The boundary did not pass geometry validation.');
    }
    if (missing.length > 0) {
      if (missing.includes('landcover') || missing.includes('ndvi')) grade = 'not_yet';
      else if (grade === 'defensible') grade = 'caveats';
      reasons.push(`No usable result from ${missing.map((id) => WORK_LABELS[id] || id).join(', ')}.`);
    }
    if (low.length > 0) {
      grade = 'not_yet';
      reasons.push(`Low confidence in ${low.join(', ')}.`);
    }
    if (caveats.length > 0 && grade === 'defensible') {
      grade = 'caveats';
      reasons.push(`Caveats remain for ${caveats.join(', ')}.`);
    }
    if (reasons.length === 0) {
      reasons.push('The selected sources are complete for this window and the boundary is valid.');
    }
    const inspect: string[] = [];
    for (const signal of meaningSignals) {
      if (signal.tone === 'stressed') inspect.push(signal.label + ': ' + signal.note);
    }
    const change = analysisSummary.landcover_history?.change;
    if (change?.status === 'ok' && change.changed_pct > 10) {
      inspect.push('Large land-cover turnover: inspect the top transitions on the map.');
    }
    if (inspect.length === 0) inspect.push('No priority exception is flagged; review the change map at the next planning cycle.');
    return {
      grade,
      title: grade === 'defensible' ? 'Defensible'
        : grade === 'caveats' ? 'Defensible with caveats' : 'Not yet defensible',
      reasons,
      inspect,
    };
  }, [analysisSummary, selectedDatasets, aoiQuality, confidenceRows, meaningSignals]);

  const benchmarkTop = benchmark?.status === 'ok'
    ? landcoverEntries({ status: 'ok', classes: benchmark.landcover?.classes ?? {} } as LandcoverStats)[0] ?? null
    : null;
  const aoiTop = analysisSummary?.landcover ? landcoverEntries(analysisSummary.landcover)[0] ?? null : null;
  const benchmarkLevel = benchmark?.area?.level === 0 ? 'country'
    : benchmark?.area?.level === 1 ? 'region/county'
      : benchmark?.area?.level === 2 ? 'district' : 'containing unit';

  // Missing rainfall is a module state, not a caveat about the other numbers;
  // it is handled by the Rainfall call-to-action. Never show the API error code.
  const evidenceNotes = useMemo(
    () => (analysisSummary?.caveats ?? []).filter(
      (caveat) => !/no_precomputed_series|^rainfall:\s*unavailable/i.test(caveat),
    ),
    [analysisSummary?.caveats],
  );

  async function downloadManifest() {
    if (!analysisSummary) return;
    const manifest = await buildEvidenceManifest({
      summary: analysisSummary as unknown as Record<string, unknown>,
      geojson: currentGeojson(),
      quality: aoiQuality ?? undefined,
      cacheKey: activeCacheKey,
      windowStart: startDate,
      windowEnd: endDate,
      datasets: selectedDatasets,
      appVersion: (analysisSummary as any)?.analysis?.app_version ?? 'unknown',
    });
    download('evidence-manifest.json', JSON.stringify(manifest, null, 2), 'application/json');
  }

  return (
    <div className="min-h-screen bg-void text-ink">
      {/* The glow off the instrument. One radial in the signal hue, low enough
          to read as a lit surface rather than as a gradient background. */}
      <div
        aria-hidden
        className="pointer-events-none fixed inset-x-0 top-0 z-0 h-[560px]"
        style={{
          background:
            'radial-gradient(1200px 460px at 16% -12%, rgba(135,158,225,0.13), transparent 62%),' +
            'radial-gradient(900px 400px at 84% -16%, rgba(91,112,170,0.09), transparent 60%)',
        }}
      />

      <SiteHeader />

      <main className="relative z-10">
        {/* --------------------------------------------------------- workspace */}
        <section
          id="workspace"
          className="mx-auto max-w-[1440px] scroll-mt-20 px-5 pt-8 sm:px-8"
        >
          {sharedAreaLoaded && (
            <div className="mb-4 flex items-center gap-2 rounded-xl border border-signal/30 bg-signal/10 px-4 py-2.5 text-[0.8125rem] text-signal">
              <span className="h-1.5 w-1.5 rounded-full bg-signal" />
              Shared area loaded. Check the window and press Read this area.
            </div>
          )}
          {/* The cap used to be an amber alarm across the top of the page, read
              on arrival and never again. It is a fact about the service, so it
              now sits with the controls it constrains, as a quiet note. */}
          <div data-print-hide className="mb-6 flex items-start gap-2.5 rounded-xl border border-rule bg-surface/60 px-4 py-3">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-ink-3" />
            <p className="text-[0.8125rem] leading-relaxed text-ink-3">
              A study area is read live up to{' '}
              <span className="fig text-ink-2">{formatNumber(syncLimitKm2 ?? 100, 0)} km²</span>.
              Anything larger is not refused — it is queued and read offline at a
              coarser resolution, and the app tells you which before you commit.
            </p>
          </div>

          <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,380px)_minmax(0,1fr)]">
            {/* ---------------------------------------------------- the rail */}
            <aside
              data-print-hide
              className="rail self-start"
            >
              <div className="border-b border-rule px-5 py-4">
                <p className="fig mb-1 text-[0.75rem] tracking-[0.12em] text-signal uppercase">01 · Area</p>
                <h2 className="text-[0.9375rem] font-semibold tracking-[-0.01em]">
                  Choose your area
                </h2>
                <p className="mt-1 text-[0.8125rem] leading-relaxed text-ink-3">
                  Pick the whole administrative area or define your own outline.
                </p>
              </div>

              {/* Administrative boundary search */}
              <div className="rule-t px-5 py-4">
                <Label htmlFor="admin-area" className="label mb-2 block">Find an administrative area</Label>
                <div className="flex gap-2">
                  <Input id="admin-area" type="text" aria-describedby="admin-area-help" placeholder="Kenya, Nairobi" value={adminQuery} onChange={(event) => setAdminQuery(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') void resolveAdminArea(); }} />
                  <Button size="sm" variant="outline" disabled={adminBusy || !adminQuery.trim()} onClick={() => void resolveAdminArea()}>{adminBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : 'Find area'}</Button>
                </div>
                <p id="admin-area-help" className="mt-1.5 text-[0.8125rem] leading-relaxed text-ink-3">Searches FAO GAUL first, then the live geoBoundaries open dataset if GAUL cannot resolve it. Enter the country first, then the area, for example <span className="text-ink-2">Kenya, Nairobi</span>.</p>
                {adminArea && <p className="fig mt-2 text-xs text-ink-2">Using {adminArea.name}, administrative level {adminArea.level}. Its outline is the whole unit, not something you drew.</p>}
              </div>

              {/* Find a place */}
              <div className="rule-t px-5 py-4">
                <Label htmlFor="place-search" className="label mb-2 block">Search the map</Label>
                <div className="relative">
                  <Input id="place-search" type="text" placeholder="Nairobi, Kajiado, Mara North…" value={searchQuery} onChange={(e) => handleSearchChange(e.target.value)} />
                </div>
                <p className="mt-1.5 text-[0.8125rem] leading-relaxed text-ink-3">Search a town or landmark to move the map. This finds a place to look at; choose an area below or draw its outline to select what to analyse.</p>
                {placeSearching && <p className="mt-2 flex items-center gap-2 text-xs text-ink-3"><Loader2 className="h-3 w-3 animate-spin" />Searching places…</p>}
                {showResults && searchResults.length > 0 && (
                  <div role="listbox" aria-label="Place suggestions" className="mt-2 overflow-hidden rounded-xl border border-rule bg-raised">
                    {searchResults.map((result) => (
                      <button role="option" aria-selected="false" key={result.place_id} type="button" onClick={() => handleLocationSelect(result)} className="hoverline flex w-full items-start gap-2.5 border-b border-rule/60 px-3.5 py-2.5 text-left last:border-b-0">
                        <MapPin className="mt-0.5 h-3.5 w-3.5 shrink-0 text-signal-dim" />
                        <span className="text-[0.8125rem] leading-snug text-ink-2">{result.display_name}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {/* Upload */}
              <div className="rule-t px-5 py-4">
                <Label htmlFor="geojson-upload" className="label mb-2 block">
                  Upload a GeoJSON area
                </Label>
                <input
                  id="geojson-upload"
                  type="file"
                  accept=".geojson,application/geo+json,application/json"
                  onChange={handleGeojsonUpload}
                  className="peer sr-only"
                />
                {/* The native file input renders an unstyleable "Choose File /
                    No file chosen" pair. It is kept in the DOM for the label and
                    for keyboard focus, and replaced by a control that can
                    actually be designed. */}
                <label
                  htmlFor="geojson-upload"
                  className="btn btn-ghost h-10 w-full cursor-pointer px-3.5 text-[0.8125rem] peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-signal"
                >
                  <Upload className="h-4 w-4" />
                  Choose a .geojson
                </label>
                <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-3">
                  Upload a GeoJSON Polygon or MultiPolygon (up to 500 KB). It becomes the selected analysis area.
                </p>
              </div>

              {/* Containing unit */}
              <div className="rule-t px-5 py-4">
                {drawnInfo && !adminArea && (
                  <div>
                    <Button size="sm" variant="outline" disabled={containingBusy} onClick={() => void findContainingArea()}>
                      {containingBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : 'Which unit is this in?'}
                    </Button>
                    {containingArea && (
                      <div className="mt-2">
                        <p className="fig text-xs text-ink-2">
                          Your {drawnInfo.areaKm2} km² outline sits inside {containingArea.name}, which covers {containingArea.area_km2} km².
                        </p>
                        <Button size="sm" variant="ghost" className="mt-1.5" disabled={containingBusy} onClick={() => void adoptContainingArea()}>
                          Use the whole {containingArea.name} instead
                        </Button>
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="rule-t px-5 py-4">
                <p className="fig mb-3 text-[0.75rem] tracking-[0.12em] text-signal uppercase">02 · Time window</p>

                <div className="space-y-5">
                  <div className="space-y-2">
                    {/* Dates first and presets second, because the dates are the
                        question. The preset row used to lead, which made "the 2019/20
                        drought" and "since the last rains" -- the ranger's and the NRT
                        manager's actual questions -- inexpressible without finding a
                        date field second. */}
                    <div className="mb-2.5 flex flex-wrap items-center gap-1.5">
                      <Label className="mr-1 text-[0.8125rem] text-ink-2">Window</Label>
                      <input
                        type="date"
                        value={customStart || startDate}
                        min="1980-01-01"
                        max={endDate}
                        onChange={(e) => { setCustomStart(e.target.value); }}
                        aria-label="Window start date"
                        className="fig h-8 rounded-lg border border-rule bg-raised px-2 text-ink-2"
                      />
                      <span className="text-[0.8125rem] text-ink-3">to</span>
                      <input
                        type="date"
                        value={customEnd || endDate}
                        min={customStart || undefined}
                        max={todayISO()}
                        onChange={(e) => { setCustomEnd(e.target.value); }}
                        aria-label="Window end date"
                        className="fig h-8 rounded-lg border border-rule bg-raised px-2 text-ink-2"
                      />
                    </div>

                    <div className="fig mb-2.5 flex flex-wrap items-center gap-1.5 text-[0.8125rem] text-ink-3">
                      <span>or</span>
                      {([1, 3, 10, 30] as const).map((years) => (
                        <button
                          key={years}
                          type="button"
                          aria-pressed={!customStart && !customEnd && periodAmount === years && periodUnit === 'years'}
                          onClick={() => { setPeriodAmount(years); setPeriodUnit('years'); setCustomStart(''); setCustomEnd(''); }}
                          className={`fig h-7 rounded-lg border px-2.5 transition-colors duration-200 ${
                            !customStart && !customEnd && periodAmount === years && periodUnit === 'years'
                              ? 'border-signal bg-signal/12 text-signal'
                              : 'border-rule text-ink-3 hover:border-line-2 hover:text-ink-2'
                          }`}
                        >
                          {years}y
                        </button>
                      ))}
                      {periodUnit !== 'years' && (
                        <span className="text-ink-2">{periodAmount} {periodUnit.replace(/s$/, '')}{periodAmount === 1 ? '' : 's'}</span>
                      )}
                    </div>

                    <p className="fig mt-2.5 text-[0.8125rem] text-ink-2">
                      {startDate} → {endDate}
                      <span className="text-ink-3">{windowExplanation}</span>
                    </p>
                    {!customRangeValid && (
                      <p className="mt-1.5 text-[0.8125rem] text-stressed">
                        The start date is after the end date, or the end date is in the future.
                      </p>
                    )}
                  </div>

                  <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-3">
                    This window selects the vegetation period and how finely rainfall is sampled. Elevation and land cover have no time dimension.
                  </p>
                </div>
              </div>

              {/* The primary action sits above the data settings, not below
                  them. The rail is long enough that a bottom bar was below the
                  fold on a laptop, which made the one thing to do invisible
                  until the reader had scrolled past everything else. The
                  defaults are all selected, so reading first and adjusting
                  after is a valid path. */}
              <div className="border-y border-rule bg-surface/95 px-5 py-4">
                <Button
                  onClick={handleAnalyze}
                  disabled={
                    (!boundingBox && !uploadedGeojson && !drawnFeatures?.features.length)
                    || selectedDatasets.length === 0
                    || isLoading
                    || !customRangeValid
                  }
                  className="btn-primary h-12 w-full text-[0.9375rem]"
                >
                  {isLoading ? (
                    <>
                      <span className="h-1.5 w-1.5 rounded-full bg-void beat" />
                      Reading the sources
                    </>
                  ) : (
                    <>
                      <Satellite className="h-4 w-4" />
                      Read this area
                    </>
                  )}
                </Button>
                <p className="mt-2 text-center text-[0.8125rem] text-ink-3">
                  Choose an area, then start the read. Data settings are below.
                </p>
              </div>

              <div className="rule-t px-5 py-4">
                <p className="fig mb-3 text-[0.75rem] tracking-[0.12em] text-signal uppercase">03 · Data to include</p>

                {/* Which precipitation product. Not a preference: they differ
                    in resolution, freshness and evidence class, and the reader
                    is told what choosing costs. */}
                <p className="fig mb-2 text-[0.75rem] tracking-[0.12em] text-ink-3 uppercase">Rainfall source</p>
                <div className="mb-2 flex items-center gap-2">
                  <Label htmlFor="rain-product" className="text-[0.8125rem] text-ink-2">
                    Source
                  </Label>
                  <select
                    id="rain-product"
                    value={rainProduct}
                        onChange={(e) => {
                          const next = e.target.value as 'rainfall' | 'chirps';
                          rainProductTouched.current = true;
                          rainProductAuto.current = false;
                          setRainProductNote(null);
                          setRainProduct(next);
                      setProgress(null);
                      setSubmission({});
                      setAnalysisSummary((previous) => {
                        if (!previous?.rainfall || previous.rainfall.product === next) return previous;
                        return {
                          ...previous,
                          rainfall: {
                            status: 'not_computed', product: next,
                            reason: 'product_changed',
                            message: `${next === 'chirps' ? 'CHIRPS' : 'ERA5'} has not been computed for this area yet.`,
                          },
                          caveats: previous.caveats?.filter((note) => !note.startsWith('Rainfall:')),
                        };
                      });
                    }}
                    className="h-8 rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                  >
                    <option value="rainfall">ERA5 · 28 km · modelled</option>
                    <option value="chirps">CHIRPS · 5.6 km · observed</option>
                  </select>
                </div>
                {rainProductNote && (
                  <p className="mb-2 text-[0.8125rem] leading-relaxed text-signal">
                    {rainProductNote}
                  </p>
                )}
                <p className="text-[0.8125rem] leading-relaxed text-ink-3">
                  {rainProduct === 'chirps'
                    ? 'CHIRPS is a satellite-and-gauge blend at 0.05°, so a small area is described by one 5.6 km cell rather than by a cell covering about 780 km². It is about five months fresher than ERA5. Measured against ERA5 here it reads 0–24% higher, the difference growing as the land gets drier.'
                    : 'ERA5 is a reanalysis at 0.25°. It is modelled output, not a gauge reading, and below about 780 km² the figure is one grid cell rather than this outline. CHIRPS is finer, fresher and classified observed — switch above if your area is small.'}
                </p>

                <p className="label mb-2.5 mt-5">Sources</p>
                <div className="space-y-0.5">
                  {DATASET_OPTIONS.map((dataset) => (
                    <label
                      key={dataset.id}
                      htmlFor={`dataset-${dataset.id}`}
                      className="hoverline flex cursor-pointer items-start gap-2.5 px-2 py-2"
                    >
                      <input
                        type="checkbox"
                        id={`dataset-${dataset.id}`}
                        checked={selectedDatasets.includes(dataset.id)}
                        onChange={(event) => {
                          setSelectedDatasets((current) => event.target.checked
                            ? [...current, dataset.id]
                            : current.filter((id) => id !== dataset.id),
                          );
                        }}
                        className="mt-0.5 h-4 w-4 shrink-0 cursor-pointer appearance-none rounded-[5px] border border-line-2 bg-raised transition-colors duration-150 checked:border-signal checked:bg-signal focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-signal/20"
                        style={
                          selectedDatasets.includes(dataset.id)
                            ? {
                                backgroundImage:
                                  "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16' fill='%230a1405'%3E%3Cpath d='M6.2 11.3 3.4 8.5l1.1-1.1 1.7 1.7 4.6-4.6 1.1 1.1z'/%3E%3C/svg%3E\")",
                                backgroundSize: '100%',
                              }
                            : undefined
                        }
                      />
                      <span>
                        <span className="block text-[0.8125rem] text-ink-2">{dataset.label}</span>
                        <span className="block text-[0.8125rem] text-ink-3">{dataset.description}</span>
                      </span>
                    </label>
                  ))}
                </div>
              </div>

              <details className="rule-t px-5 py-4">
                <summary className="label cursor-pointer">Advanced</summary>
                <div className="mt-4">
                  <div>
                    <div className="mb-2.5 flex items-center gap-2">
                      <Label htmlFor="vegetation-source" className="text-[0.8125rem] text-ink-2">
                        Vegetation source
                      </Label>
                      <select
                        id="vegetation-source"
                        value={selectedSensor}
                        onChange={(event) => setSelectedSensor(event.target.value)}
                        className="h-8 rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                      >
                        <option value="auto">auto</option>
                        <option value="sentinel-2">Sentinel-2</option>
                        <option value="landsat">Landsat</option>
                        <option value="modis">MODIS</option>
                      </select>
                    </div>
                    <p className="text-[0.8125rem] leading-relaxed text-ink-3">
                      Auto picks the source whose cloud mask can be trusted, and tells
                      you why it picked it.
                    </p>
                  </div>
                </div>
              </details>
            </aside>

            {/* ---------------------------------------------------- the stage */}
            <div className="space-y-6">
              {/* Map */}
              <div data-print-hide className="panel overflow-hidden p-0">
                <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-b border-rule px-5 py-3.5">
                  <div className="flex items-center gap-2.5">
                    <Globe className="h-4 w-4 text-signal" />
                    <span className="text-[0.9375rem] font-medium">Study area</span>
                  </div>
                  <p className="fig text-[0.8125rem] text-ink-3">
                    {boundingBox || drawnFeatures?.features.length || uploadedGeojson
                      ? 'Area selected — ready to read'
                      : 'Hybrid basemap · draw, search or upload an area'}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2 border-b border-rule px-5 py-2.5" data-print-hide>
                    <label className="flex items-center gap-1.5 text-[0.75rem] text-ink-3">
                      Basemap
                      <select
                        value={basemap}
                        onChange={(event) => setBasemap(event.target.value as BasemapId)}
                        className="h-7 rounded-lg border border-rule bg-raised px-2 text-[0.75rem] text-ink-2"
                      >
                        {Object.entries(BASEMAPS).map(([id, base]) => (
                          <option key={id} value={id}>{base.label}</option>
                        ))}
                      </select>
                    </label>
                    <span className="text-[0.6875rem] text-ink-3">No API key required</span>
                    <label className="flex cursor-pointer items-center gap-1.5 rounded-full border border-rule bg-surface px-2.5 py-1 text-[0.75rem] text-ink-2">
                      <input
                        type="checkbox"
                        checked={terrain3d}
                        onChange={(event) => setTerrain3d(event.target.checked)}
                        className="h-3.5 w-3.5 accent-signal"
                      />
                      3D terrain
                    </label>
                    <label className="flex items-center gap-1.5 text-[0.75rem] text-ink-3">
                      Opacity
                      <input
                        type="range"
                        min={20}
                        max={100}
                        step={5}
                        value={Math.round(layerOpacity * 100)}
                        onChange={(event) => setLayerOpacity(Number(event.target.value) / 100)}
                        disabled={!analysisSummary}
                        title={!analysisSummary ? 'Run a read to enable raster layers' : undefined}
                        className="h-1 w-24 accent-signal disabled:opacity-40"
                      />
                    </label>
                    <span className="label text-ink-3">Thematic layer</span>
                    <div role="group" aria-label="Thematic layer" className="flex flex-wrap items-center gap-1.5">
                      {([
                        { id: 'dem' as const, label: 'Elevation', disabled: !analysisSummary },
                        { id: 'landcover' as const, label: 'Land cover', disabled: !analysisSummary },
                        { id: 'ndvi' as const, label: 'NDVI', disabled: !analysisSummary || !ndviAvailable },
                        { id: 'landcover_history' as const, label: 'History', disabled: !analysisSummary || !historyAvailable },
                        { id: 'landcover_change' as const, label: 'Change', disabled: !analysisSummary || !changeAvailable },
                      ]).map((layer) => (
                        <button
                          key={layer.id}
                          type="button"
                          aria-pressed={activeLayer === layer.id}
                          disabled={layer.disabled}
                          title={layer.id === 'ndvi' && !ndviAvailable
                            ? 'NDVI map layer is available for offline readings'
                            : layer.id === 'landcover_history' && !historyAvailable
                              ? 'Run a read with land-cover history to enable this layer'
                              : undefined}
                          onClick={() => setActiveLayer(layer.id)}
                          className={`rounded-full border px-2.5 py-1 text-[0.75rem] transition ${
                            activeLayer === layer.id
                              ? 'border-signal bg-signal/15 text-signal'
                              : 'border-rule bg-surface text-ink-2 hover:border-ink-3'
                          } disabled:cursor-not-allowed disabled:opacity-40`}
                        >
                          {layer.label}
                        </button>
                      ))}
                    </div>
                    {activeLayer === 'landcover_history' && historyAvailable && (
                      <select
                        value={historyYear ?? ''}
                        onChange={(event) => setHistoryYear(event.target.value ? Number(event.target.value) : null)}
                        aria-label="Land-cover history year"
                        className="h-7 rounded-lg border border-rule bg-raised px-2 text-[0.75rem] text-ink-2"
                      >
                        {(analysisSummary?.landcover_history?.series ?? []).map((entry) => (
                          <option key={entry.year} value={entry.year}>{entry.year}</option>
                        ))}
                      </select>
                    )}
                    <span className="text-[0.75rem] text-ink-3">
                      Rainfall and the vegetation series are charts below.
                    </span>
                </div>
                <div className="relative">
                  <MapComponent
                    onBoundingBoxCreated={handleBoundingBoxCreated}
                    aoiGeoJSON={aoiGeojson ?? null}
                    onSaveFeatures={handleFeaturesChange}
                    viewBounds={placeBounds}
                    tileLayers={tileLayers}
                    onClearOverlay={analysisSummary && overlayVisible ? () => setOverlayVisible(false) : undefined}
                    points={fieldRows.map((row) => ({ id: row.id, lon: row.lon, lat: row.lat }))}
                    basemap={basemap}
                    terrain3d={terrain3d}
                  />
                  {analysisSummary && overlayVisible && tileLayers && tileLayers.length > 0 && activeLegend && (
                    <MapLegend {...activeLegend} />
                  )}
                  {analysisSummary && !overlayVisible && (
                    <button
                      onClick={() => setOverlayVisible(true)}
                      className="btn btn-ghost absolute bottom-10 left-4 z-[1000] h-9 px-3 text-[0.8125rem]"
                    >
                      Show overlay
                    </button>
                  )}
                  {drawnFeatures && drawnFeatures.features.length > 0 && (
                    <button
                      onClick={() => {
                        const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(drawnFeatures, null, 2));
                        const downloadAnchorNode = document.createElement('a');
                        downloadAnchorNode.setAttribute("href", dataStr);
                        downloadAnchorNode.setAttribute("download", "drawn_features.geojson");
                        document.body.appendChild(downloadAnchorNode); // required for firefox
                        downloadAnchorNode.click();
                        downloadAnchorNode.remove();
                      }}
                      className="btn btn-ghost absolute bottom-10 right-4 z-[1000] h-9 px-3 text-[0.8125rem]"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Download GeoJSON
                    </button>
                  )}
                </div>
              </div>

              {/* Results */}
              <div className="panel overflow-hidden p-0">
                <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2 border-b border-rule px-5 py-3.5">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2.5">
                      <MapPin className="h-4 w-4 text-signal" />
                      <span className="text-[0.9375rem] font-medium">The reading</span>
                    </div>
                    {(isLoading || (analysisSummary && resultPhase === 'success')) && (
                      <p className="mt-1 pl-6 text-[0.75rem] text-ink-3">
                        {isLoading
                          ? 'Reading the selected sources…'
                          : [
                              locationLabel(analysisSummary!),
                              resultWindowLabel,
                            ].filter(Boolean).join(' · ')}
                      </p>
                    )}
                  </div>
                  {analysisSummary && resultPhase === 'success' && (
                    <div data-print-hide className="flex flex-wrap items-center gap-2">
                      <Button variant="outline" size="sm" onClick={() => setPackPreviewOpen(true)}>
                        <FileText className="h-4 w-4" /> Preview pack
                      </Button>
                      {activeCacheKey && (
                        <Button asChild size="sm" className="font-semibold">
                          <a
                            href={`${(process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '')}/v1/report/${activeCacheKey}.pdf?window_start=${encodeURIComponent(startDate)}&window_end=${encodeURIComponent(endDate)}&product=${encodeURIComponent(rainProduct)}`}
                            target="_blank"
                            rel="noreferrer"
                          >
                            <FileText className="h-4 w-4" /> Report (PDF)
                          </a>
                        </Button>
                      )}
                      <Button variant="outline" size="sm" onClick={() => void downloadManifest()}>
                        <Download className="h-4 w-4" /> Manifest
                      </Button>
                      {(analysisSummary as any)?.rainfall?.queued && (
                        <span className="hidden items-center gap-1.5 text-[0.75rem] text-ink-3 lg:inline-flex" role="status">
                          Rainfall computing — the PDF completes when it lands.
                        </span>
                      )}
                      <Button asChild variant="outline" size="sm">
                        <a href="/workspace" title="Save this area and we re-read it monthly; changes and all-clear digests arrive by email">
                          <Bell className="h-4 w-4" /> {workspaceProjectId ? 'Watch in workspace' : 'Watch this area'}
                        </a>
                      </Button>
                      <ReadingActions
                        shareLink={shareLink}
                        summaryText={prose}
                        linkCopied={linkCopied}
                        onCopyLink={() => {
                          if (!shareLink) return;
                          navigator.clipboard?.writeText(shareLink);
                          trackEvent('share_link_copied');
                          setLinkCopied(true);
                          window.setTimeout(() => setLinkCopied(false), 2000);
                        }}
                        onCsv={() => download('monthly-series.csv', exportCsv(), 'text/csv')}
                        onJson={() => download('analysis.json', exportJson(), 'application/json')}
                        onManifest={() => void downloadManifest()}
                        reportUrl={activeCacheKey ? `${(process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '')}/v1/report/${activeCacheKey}.pdf?window_start=${encodeURIComponent(startDate)}&window_end=${encodeURIComponent(endDate)}&product=${encodeURIComponent(rainProduct)}` : undefined}
                        vegetationPending={!!vegetationSeries && vegetationSeries.status !== 'ok'}
                      />
                    </div>
                  )}
                </div>

                <div className="px-5 py-5">
                  {shareLinkUnavailable && (
                    <div data-print-hide className="mb-4 text-xs text-ink-3">
                      {shareLinkUnavailable}
                    </div>
                  )}
                  {offline && (
                    <div data-print-hide className="mb-6 rule-t pt-5">
                    <p className="headline">
                      This area is <span className="fig text-signal">{formatNumber(offline.areaKm2, 0)} km²</span> — large enough for a curated reading.
                    </p>
                    <p className="fig mt-1.5 text-[0.8125rem] leading-relaxed text-ink-2">
                      A live preview handles up to {formatNumber(offline.limitKm2, 0)} km² in a few seconds.
                      Anything larger goes to the reading room, where each source is
                      read at its full native resolution and the chain of custody for
                      every figure is shown while it works. A coarse grid up front
                      keeps the wait short; you choose whether to wait for the full
                      reading.
                    </p>
                    <dl className="rows mt-4">
                      {offline.plans.map((plan) => (
                        <Figure
                          key={plan.indicator}
                          term={
                            plan.already_computed
                              ? `${plan.indicator} — already computed`
                              : plan.indicator || ''
                          }
                          value={`${
                            plan.resolution_m ? `${plan.resolution_m} m` : `${plan.resolution_km} km`
                          } · ${plan.estimated_seconds ?? '?'}s est.${
                            plan.reason ? ` · ${plan.reason}` : ''
                          }`}
                        />
                      ))}
                    </dl>
                      {offline.queued.length ? (
                        <div className="mt-3" data-print-hide>
                          <p className="mb-3 fig text-sm text-ink-2">
                            Nothing has been computed yet. The selected modules are being read; results will appear here when they are ready.
                          </p>
                          <div className="mb-2 flex items-baseline justify-between gap-3">
                            <p className="fig text-sm text-ink">
                              Queued in the reading room
                            </p>
                            <p className="fig text-[0.8125rem] text-ink-3">
                              {offline.queued.length} module
                              {offline.queued.length === 1 ? '' : 's'}, one at a time
                            </p>
                          </div>
                          {/* One row per module, with its own state. The flat
                              "Queued dem, landcover, ndvi, rainfall" line told you
                              four things were happening and showed you none of
                              them; this shows which one is being read, what it is
                              doing, and how long it has been at it. */}
                          <div>
                            {offline.queued.map((name) => {
                              const plan = offline.plans.find((p) => p.indicator === name);
                              const active = progress?.indicator === name
                                && (progress.state === 'running' || progress.state === 'pending');
                              return (
                                <WorkRow
                                  key={name}
                                  indicator={name}
                                  product={name === 'rainfall' ? rainProduct : undefined}
                                  label={WORK_LABELS[name] ?? name}
                                  state={
                                    active ? 'active'
                                      : plan?.already_computed ? 'already'
                                      : 'waiting'
                                  }
                                  reads={plan?.months_to_read ?? plan?.months}
                                  startedAt={active ? progress?.startedAt : null}
                                  submittedAt={active ? progress?.submittedAt : null}
                                />
                              );
                            })}
                            {(offline.refused ?? []).map((name) => (
                              <WorkRow
                                key={`refused-${name}`}
                                indicator={name}
                                product={name === 'rainfall' ? rainProduct : undefined}
                                label={WORK_LABELS[name] ?? name}
                                state="refused"
                              />
                            ))}
                          </div>
                        </div>
                      ) : (
                        <button
                          type="button"
                          onClick={queueOffline}
                          className="btn btn-primary mt-4 h-10 px-4 text-[0.8125rem]"
                        >
                          Read {offline.plans.length} module
                          {offline.plans.length === 1 ? '' : 's'} in the reading room
                        </button>
                      )}
                      <p className="fig mt-2.5 text-[0.75rem] text-ink-3">
                        Times are estimates from the measured per-read cost, not
                        guarantees. A coarser grid is a deliberate choice to bound the
                        wait, not a short-cut on provenance — the resolution each
                        module will use is listed above so the claim matches the
                        evidence.
                      </p>
                    </div>
                  )}
                  {analysisWarnings.map((warning) => (
                    <Alert key={warning.message} variant="caution" className="mb-4">
                      <Satellite className="h-4 w-4" />
                      <AlertDescription>
                        <strong className="font-semibold">
                          {warning.status === 'skipped'
                            ? 'Vegetation analysis was skipped:'
                            : 'Vegetation analysis note:'}
                        </strong>{' '}
                        {warning.message}
                      </AlertDescription>
                    </Alert>
                  ))}

                  {isLoading ? (
                    <LoadingState requestedDatasets={selectedDatasets} rainProduct={rainProduct} />
                  ) : resultPhase === 'error' && resultError ? (
                    <ErrorView
                      error={resultError}
                      onRetry={() => void handleAnalyze()}
                    />
                  ) : prose ? (
                    <>
                      {evidenceVerdict && (
                        <section className={`mb-7 rounded-xl border p-4 sm:p-5 ${
                          evidenceVerdict.grade === 'defensible'
                            ? 'border-signal/35 bg-signal/[0.06]'
                            : evidenceVerdict.grade === 'caveats'
                              ? 'border-caution/35 bg-caution/[0.06]'
                              : 'border-stressed/35 bg-stressed/[0.06]'
                        }`}>
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <p className="label text-ink-3">Evidence verdict</p>
                            <span className={`rounded-full px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] ${
                              evidenceVerdict.grade === 'defensible' ? 'bg-signal/15 text-signal'
                                : evidenceVerdict.grade === 'caveats' ? 'bg-caution/15 text-caution' : 'bg-stressed/15 text-stressed'
                            }`}>{evidenceVerdict.grade.replace('_', ' ')}</span>
                          </div>
                          <h3 className="mt-1 text-xl font-semibold tracking-tight text-ink">{evidenceVerdict.title}</h3>
                          <ul className="mt-2 space-y-1 text-[0.8125rem] leading-relaxed text-ink-2">
                            {evidenceVerdict.reasons.map((reason) => <li key={reason}>· {reason}</li>)}
                          </ul>
                          <div className="mt-3 border-t border-current/10 pt-3">
                            <p className="label mb-1 text-ink-3">What to inspect</p>
                            <ul className="space-y-1 text-[0.8125rem] leading-relaxed text-ink-2">
                              {evidenceVerdict.inspect.map((item) => <li key={item}>· {item}</li>)}
                            </ul>
                          </div>
                        </section>
                      )}
                      <div className="max-w-[68ch] text-[1.0625rem] leading-relaxed text-ink-2">
                        <h3 className="mb-2 text-sm font-semibold text-ink">Overview</h3>
                        {prose.split('\n').map((paragraph, index) => (
                          <p key={index} className="mb-3 last:mb-0">{paragraph}</p>
                        ))}
                      </div>

                      {analysisSummary && (
                        <div className="mt-8 border-t border-rule pt-7">
                          <h3 className="mb-4 text-sm font-semibold text-ink">What the sources say</h3>
                          <HeadlineStrip summary={analysisSummary} selectedDatasets={selectedDatasets} />
                          {meaningSignals.length > 0 && (
                            <section className="mb-7">
                              <h4 className="label mb-2 text-ink-3">What this means</h4>
                              <div className="grid gap-2 sm:grid-cols-3">
                                {meaningSignals.map((signal) => (
                                  <div
                                    key={signal.label}
                                    className={`rounded-xl border p-3 ${
                                      signal.tone === 'stressed'
                                        ? 'border-stressed/35 bg-stressed/10'
                                        : signal.tone === 'watch'
                                          ? 'border-signal/30 bg-signal/5'
                                          : 'border-rule bg-raised/40'
                                    }`}
                                  >
                                    <p className="text-[0.6875rem] uppercase tracking-[0.12em] text-ink-3">
                                      {signal.label}
                                    </p>
                                    <p className={`mt-1 font-medium ${
                                      signal.tone === 'stressed' ? 'text-stressed' : 'text-ink'
                                    }`}>{signal.value}</p>
                                    <p className="mt-1 text-[0.75rem] leading-snug text-ink-2">{signal.note}</p>
                                    <p className="mt-1 text-[0.625rem] text-ink-3">{signal.rule}</p>
                                  </div>
                                ))}
                              </div>
                            </section>
                          )}
                          {benchmarkTop && aoiTop && benchmark?.area?.name && (
                            <div className="mb-7 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 rounded-xl border border-rule bg-surface/60 px-4 py-3">
                              <div>
                                <p className="label text-ink-3">
                                  Benchmark · {benchmark.area.name} ({benchmarkLevel})
                                </p>
                                <p className="mt-1 text-[0.8125rem] text-ink-2">
                                  Dominant land cover here is{' '}
                                  <span className="font-medium text-ink">{LANDCOVER_LABELS[aoiTop[0]] || aoiTop[0]}</span>
                                  {' '}({formatNumber(aoiTop[1], 1)}%) versus{' '}
                                  <span className="font-medium text-ink">{LANDCOVER_LABELS[benchmarkTop[0]] || benchmarkTop[0]}</span>
                                  {' '}({formatNumber(benchmarkTop[1], 1)}%) in the {benchmarkLevel}.
                                </p>
                              </div>
                              <p className="fig text-[0.75rem] text-ink-3">
                                {benchmarkTop[0] === aoiTop[0]
                                  ? `${aoiTop[1] - benchmarkTop[1] > 0 ? '+' : ''}${formatNumber(aoiTop[1] - benchmarkTop[1], 1)} pp`
                                  : 'different dominant class'}
                                {benchmark.year ? ` · ${benchmark.year}` : ''}
                                {' · '}Esri 10 m
                              </p>
                            </div>
                          )}
                          {confidenceRows.length > 0 && (
                            <section className="mb-7">
                              <p className="label mb-2 text-ink-3">Confidence <span className="normal-case tracking-normal text-ink-3">· rule-based</span></p>
                              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                                {confidenceRows.map((row) => (
                                  <div key={row.label} className="rounded-xl border border-rule bg-surface/60 p-3">
                                    <div className="flex items-center justify-between gap-2">
                                      <p className="text-[0.8125rem] font-medium text-ink">{row.label}</p>
                                      <span className={`rounded-full px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] ${
                                        row.grade === 'high' ? 'bg-signal/10 text-signal'
                                          : row.grade === 'medium' ? 'bg-caution/10 text-caution' : 'bg-stressed/10 text-stressed'
                                      }`}>{row.grade}</span>
                                    </div>
                                    <p className="mt-1 text-[0.6875rem] leading-snug text-ink-3">{row.reasons[0]}</p>
                                  </div>
                                ))}
                              </div>
                            </section>
                          )}
                          <section className="mb-7 rounded-xl border border-signal/30 bg-signal/[0.05] p-4">
                            <div className="flex flex-wrap items-start justify-between gap-3">
                              <div>
                                <p className="label text-signal">Field data → evidence</p>
                                <p className="mt-1 max-w-[72ch] text-sm leading-relaxed text-ink-2">
                                  Upload observations or connect a source; each point is enriched with this
                                  area&apos;s elevation, land cover, NDVI and rainfall, with flags for gaps.
                                  It is the same evidence used in the pack.
                                </p>
                              </div>
                              <button
                                type="button"
                                onClick={() => document.getElementById('field-data')?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                                className="btn btn-ghost h-9 px-3 text-sm font-semibold"
                              >
                                Add field data
                              </button>
                            </div>
                          </section>
                          {areaAlerts?.status === 'ok' && (
                            <section className="mb-7 rounded-xl border border-rule bg-surface/60 p-4">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <p className="label flex items-center gap-1.5 text-ink-3">
                                  <Bell className="h-3.5 w-3.5" />
                                  Monitoring
                                </p>
                                <span className={`rounded-full px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] ${
                                  (areaAlerts.breaches?.length ?? 0) > 0
                                    ? 'bg-stressed/15 text-stressed' : 'bg-signal/10 text-signal'
                                }`}>
                                  {(areaAlerts.breaches?.length ?? 0) > 0
                                    ? `${areaAlerts.breaches?.length} active`
                                    : 'No active alerts'}
                                </span>
                              </div>
                              {(areaAlerts.breaches?.length ?? 0) > 0 ? (
                                <ul className="mt-2 space-y-1.5">
                                  {areaAlerts.breaches?.map((breach) => (
                                    <li key={breach.rule} className="text-[0.8125rem] leading-relaxed text-ink-2">
                                      <span className="font-medium text-ink">{breach.summary || breach.rule}</span>
                                      {breach.value != null && breach.threshold != null && (
                                        <span className="fig text-ink-3">
                                          {' '}· {formatNumber(breach.value, 1)} against {formatNumber(breach.threshold, 1)}
                                          {breach.month ? ` · ${breach.month}` : ''}
                                        </span>
                                      )}
                                    </li>
                                  ))}
                                </ul>
                              ) : (
                                <p className="mt-1 text-[0.8125rem] leading-relaxed text-ink-2">
                                  Rainfall, vegetation and land-cover rules are checked as new
                                  data arrives. There is no active breach for this area.
                                </p>
                              )}
                              <p className="mt-2 text-[0.6875rem] text-ink-3">
                                {areaAlerts.delivery?.email || areaAlerts.delivery?.webhook
                                  ? 'New breaches are delivered by the configured alert channel.'
                                  : 'New breaches are recorded here; configure email or a webhook for delivery.'}
                              </p>
                            </section>
                          )}
                          {progress && progress.state !== 'ready' && (
                            <div data-print-hide>
                              <JobProgressLine
                                progress={progress}
                                planned={plan}
                                onDismiss={() => setProgress(null)}
                                queued={offline?.queued}
                              />
                            </div>
                          )}
                          <SourceDetail
                            summary={analysisSummary}
                            selectedDatasets={selectedDatasets}
                            submission={activeCacheKey ? submission[activeCacheKey] : undefined}
                            vegetationSeries={vegetationSeries}
                          />
                          {analysisSummary.rainfall?.status !== 'ok' && (
                            <section data-print-hide className="mt-6 rounded-xl border border-rule bg-raised/55 p-4 sm:p-5">
                              <h4 className="text-base font-semibold text-ink">Rainfall</h4>
                              <p className="mt-1 max-w-[60ch] text-sm leading-relaxed text-ink-2">
                                Rainfall hasn’t been read for this area yet.
                              </p>
                              <Button
                                onClick={() => void submitForPreprocessing()}
                                disabled={isLoading || rainfallPending}
                                className="btn-primary mt-4 h-10 px-4 text-sm font-semibold"
                              >
                                {isLoading || rainfallPending
                                  ? 'Reading rainfall…'
                                  : rainfallFailed ? 'Try rainfall again' : 'Add rainfall'}
                              </Button>
                            </section>
                          )}
                          {resultPhase === 'success' && (
                            <div id="rainfall-results" className="mt-6 scroll-mt-24">
                              <TimeSection
                                rain={(analysisSummary.rainfall?.series ?? []) as RainPoint[]}
                                vegetation={(vegetationSeries?.series ?? []) as VegPoint[]}
                                windowStart={startDate}
                                windowEnd={endDate}
                                vegetationSource={vegetationSeries?.source}
                                rainfallProduct={rainProduct}
                                thinMonths={vegetationSeries?.thin_months}
                                onBuildVegetation={
                                  activeCacheKey
                                    ? () => submitIndicator('vegetation_series').then((result) => result?.key ?? null)
                                    : undefined
                                }
                                buildingVegetation={pendingIndicator === 'vegetation_series'}
                                jobState={
                                  progress?.indicator === 'vegetation_series' ? progress.state : null
                                }
                                jobMonths={progress?.months ?? null}
                                vegetationNotice={vegetationSeries?.caveat ?? null}
                              />
                            </div>
                          )}
                          {change?.status === 'ok' && (
                            <section className="mt-6 rounded-xl border border-rule bg-raised/45 p-4 sm:p-5">
                              <div className="flex flex-wrap items-start justify-between gap-3">
                                <div>
                                  <p className="label text-ink-3">Land-cover change</p>
                                  <h4 className="mt-1 text-lg font-semibold text-ink">
                                    {formatNumber(change.changed_pct, 1)}% of the area changed
                                    <span className="font-normal text-ink-3">
                                      {' '}between {change.from_year} and {change.to_year}
                                    </span>
                                  </h4>
                                  <p className="mt-1 text-sm leading-relaxed text-ink-2">
                                    {formatNumber(change.changed_area_km2, 1)} km² changed class;
                                    {' '}{formatNumber(change.stable_pct, 1)}% stayed in the same class.
                                    {' '}Classes are compared cell by cell at {change.resolution_m ?? '—'} m.
                                  </p>
                                </div>
                                {activeCacheKey && (
                                  <button
                                    type="button"
                                    onClick={() => setActiveLayer('landcover_change')}
                                    className="btn btn-ghost h-8 px-3 text-[0.75rem] font-semibold"
                                  >
                                    Show on map
                                  </button>
                                )}
                              </div>
                              <div className="mt-4 overflow-x-auto">
                                <table className="w-full min-w-[480px] text-left text-[0.8125rem]">
                                  <thead className="border-b border-rule text-[0.6875rem] uppercase tracking-[0.1em] text-ink-3">
                                    <tr>
                                      <th className="py-1.5 pr-3 font-medium">Transition</th>
                                      <th className="py-1.5 pr-3 text-right font-medium">Area</th>
                                      <th className="py-1.5 text-right font-medium">Share of change</th>
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {(change.transitions ?? []).slice(0, 5).map((row) => (
                                      <tr key={`${row.from_code}-${row.to_code}`} className="border-b border-rule/60 last:border-0">
                                        <td className="py-1.5 pr-3 text-ink-2">
                                          {row.from_label} <span className="text-ink-3">→</span> {row.to_label}
                                        </td>
                                        <td className="fig py-1.5 pr-3 text-right text-ink">
                                          {formatNumber(row.area_km2, 2)} km²
                                        </td>
                                        <td className="fig py-1.5 text-right text-ink-2">
                                          {formatNumber(row.changed_pct, 1)}%
                                        </td>
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              </div>
                              <p className="mt-3 text-[0.6875rem] leading-relaxed text-ink-3">
                                Change means a cell changed class between two annual maps. It is not
                                a causal attribution; the map colours changed cells by their destination class.
                              </p>
                            </section>
                          )}
                          <FieldDataPanel
                            rows={fieldRows}
                            fileName={fieldFileName}
                            aoiGeojson={currentGeojson() ?? null}
                            windowStart={startDate}
                            windowEnd={endDate}
                            datasets={selectedDatasets}
                            bboxAreaKm2={analysisSummary.analysis?.bbox_area_km2 ?? null}
                            onObservationsChange={(observations, fileName) => {
                              setFieldObservations(observations);
                              setFieldFileName(fileName);
                            }}
                          />
                          {evidenceNotes.length > 0 && (
                            <details className="mt-6 rounded-xl border border-rule bg-raised/40 p-4">
                              <summary className="cursor-pointer text-sm font-semibold text-ink">
                                Evidence notes
                              </summary>
                              <ul className="mt-2 space-y-1.5 pl-4 text-[0.8125rem] leading-relaxed text-ink-2 marker:text-ink-3">
                                {evidenceNotes.map((caveat, index) => (
                                  <li key={index} className="list-disc">{caveat}</li>
                                ))}
                              </ul>
                            </details>
                          )}
                          {activeCacheKey && resultPhase === 'success' && (
                            <div data-print-hide className="mt-8 flex justify-end border-t border-rule pt-4">
                              <button
                                type="button"
                                onClick={() => void forgetThisArea()}
                                className="flex items-center gap-1.5 text-[0.75rem] text-bare/80 transition-colors hover:text-bare"
                              >
                                <X className="h-3.5 w-3.5" />
                                Remove this area
                              </button>
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  ) : (
                    <EmptyState />
                  )}
                </div>
              </div>
            </div>
          </div>

        </section>
      </main>

      <PackPreview
        open={packPreviewOpen}
        onClose={() => setPackPreviewOpen(false)}
        location={analysisSummary ? locationLabel(analysisSummary) : ''}
        windowLabel={resultWindowLabel}
        datasets={selectedDatasets}
        reportUrl={activeCacheKey ? `${(process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '')}/v1/report/${activeCacheKey}.pdf?window_start=${encodeURIComponent(startDate)}&window_end=${encodeURIComponent(endDate)}&product=${encodeURIComponent(rainProduct)}` : undefined}
        onManifest={() => void downloadManifest()}
      />

      {/* Not hidden in print. The four sources are the provenance for every
          number below, which is exactly what belongs on the foot of a printed
          report, and the line under them is the product's own standard. */}
      <footer className="relative z-10 mt-24 border-t border-rule">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-5 py-8 sm:px-8">
          <p className="fig text-[0.8125rem] text-ink-3">
            Copernicus DEM · Esri 10 m Land Cover · Sentinel-2 / Landsat · ERA5 / CHIRPS
          </p>
        </div>
      </footer>
    </div>
  );
}
