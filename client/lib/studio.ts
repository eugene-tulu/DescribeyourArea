import type { FeatureCollection, GeoJsonObject, Geometry } from 'geojson';
import { LANDCOVER_COLOURS, LANDCOVER_LABELS, LANDCOVER_NAME_TO_CODE } from '@/lib/landcover';
import type { LegendClass } from '@/components/MapLegend';
import type { Observation } from '@/lib/observations';

export type DatasetId = 'dem' | 'landcover' | 'landcover_history' | 'ndvi' | 'rainfall';
export const DATASET_IDS: readonly DatasetId[] = ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'];

export type ThematicLayer = 'landcover' | 'ndvi' | 'dem' | 'landcover_change';
export type RainProduct = 'rainfall' | 'chirps';

export interface BoundingBox {
  north: number;
  south: number;
  east: number;
  west: number;
}

export interface Evidence {
  status?: string | null;
  product?: string | null;
  source?: string | null;
  method?: string | null;
  note?: string | null;
  version?: string | null;
  doi?: string | null;
  license?: string | null;
  licence?: string | null;
  license_url?: string | null;
  attribution?: string | null;
  reference_period?: Record<string, unknown> | null;
  retrieved?: string | null;
}

export interface TerrainStats {
  slope_mean_deg?: number | null;
  slope_p95_deg?: number | null;
  aspect_dominant?: string | null;
  aspect_dominant_pct?: number | null;
  ruggedness_mean_m?: number | null;
  ruggedness_p95_m?: number | null;
  slope_classes_pct?: Record<string, number> | null;
}

export interface DemStats {
  status?: string;
  evidence?: Evidence;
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
  terrain_type?: string;
  terrain?: TerrainStats | null;
  valid_pixel_fraction?: number;
  valid_pixel_count?: number;
  tiles?: string[];
  error?: string;
  [key: string]: unknown;
}

export interface NdviStats {
  status?: string;
  evidence?: Evidence;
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
  sensor?: { label?: string | null; name?: string | null } | null;
  window?: { start?: string; end?: string } | null;
  sync_key?: string;
  [key: string]: unknown;
}

export interface LandcoverStats {
  status?: string;
  evidence?: Evidence;
  classes?: Record<string, number>;
  dominant_class?: string;
  dominant_percentage?: number;
  valid_pixel_count?: number;
  valid_pixel_fraction?: number;
  year?: number;
  resolution_m?: number;
  tiles?: string[];
  error?: string;
  [key: string]: unknown;
}

export interface LandcoverHistoryYear {
  year: number;
  classes?: Record<string, number>;
  dominant_class?: string;
  dominant_percentage?: number;
}

export interface LandcoverTransition {
  from_code: number;
  to_code: number;
  from_label: string;
  to_label: string;
  area_km2: number;
  changed_pct: number;
}

export interface LandcoverChange {
  status?: string;
  from_year: number;
  to_year: number;
  changed_area_km2: number;
  changed_pct: number;
  stable_pct: number;
  total_area_km2: number;
  transitions?: LandcoverTransition[];
  net?: Array<{ code: number; label: string; from_pct: number; to_pct: number; delta_pct: number; delta_km2: number }>;
}

export interface LandcoverHistoryStats {
  status?: string;
  evidence?: Evidence;
  source?: string;
  resolution_m?: number;
  window?: { start?: string; end?: string };
  series?: LandcoverHistoryYear[];
  change?: LandcoverChange | null;
  message?: string;
  reason?: string;
  error?: string;
  [key: string]: unknown;
}

export interface RainPointRow {
  month: string;
  precip_mm: number;
  normal_mm: number;
  anomaly_mm?: number | null;
  anomaly_pct: number | null;
  data_status?: 'final' | 'preliminary' | string | null;
}

export interface RainfallResult {
  status?: string;
  evidence?: Evidence;
  source?: string | null;
  product?: string | null;
  requested_product?: string | null;
  version?: string | null;
  doi?: string | null;
  citation?: string | null;
  attribution?: string | null;
  licence?: string | null;
  license?: string | null;
  license_url?: string | null;
  reference_period?: { start?: string; end?: string; standard?: string } | null;
  preliminary_months?: string[];
  unreadable_months?: string[];
  incomplete_months?: Record<string, unknown>;
  final_through?: string | null;
  preliminary_through?: string | null;
  fallback?: { from?: string; to?: string; reason?: string; message?: string } | null;
  resolution_km?: number | null;
  grid_cells?: number | null;
  window?: { start?: string; end?: string } | null;
  climatology?: { standard?: string | null; annual_mean_mm?: number | null } | null;
  suspect_months?: string[];
  series?: RainPointRow[];
  summary?: {
    latest_month?: string;
    latest_precip_mm?: number;
    latest_anomaly_pct?: number | null;
    driest_month?: { month: string; precip_mm: number };
    wettest_month?: { month: string; precip_mm: number };
    trailing_12m?: { ending: string; months: number; precip_mm: number; normal_mm: number; anomaly_mm: number; anomaly_pct: number | null } | null;
    suspect_months?: string[];
  };
  label?: string | null;
  cache_key?: string;
  queued?: { state?: string; reason?: string | null } | null;
  message?: string;
  reason?: string;
  error?: string;
  [key: string]: unknown;
}

export interface ConfidenceRow {
  label: string;
  grade: 'high' | 'medium' | 'low';
  reasons: string[];
}

export interface ConfidencePayload {
  rows?: ConfidenceRow[];
  verdict?: string;
  label?: string;
}

export interface Summary {
  dem?: DemStats | null;
  ndvi?: NdviStats | null;
  landcover?: LandcoverStats | null;
  landcover_history?: LandcoverHistoryStats | null;
  rainfall?: RainfallResult | null;
  country?: string | null;
  admin?: { country?: string | null; admin1?: string | null; admin2?: string | null } | null;
  analysis?: {
    area_km2?: number;
    bbox_area_km2?: number;
    bbox?: number[];
    datasets?: string[];
    mode?: string;
    area_key?: string;
    app_version?: string;
    [key: string]: unknown;
  } | null;
  confidence?: ConfidencePayload | null;
  caveats?: string[];
  [key: string]: unknown;
}

export interface ClimateVegSeries {
  status?: string;
  series?: Array<{ month: string; value: number; min?: number; max?: number; normal?: number; anomaly?: number; anomaly_pct?: number | null }>;
  [key: string]: unknown;
}

export interface WorkPlan {
  indicator?: string;
  label?: string;
  resolution_m?: number;
  resolution_km?: number;
  reason?: string;
  months?: number;
  months_to_read?: number;
  pixels_analysed?: number;
  estimated_seconds?: number;
  already_computed?: boolean;
}

export interface OfflineOffer {
  areaKm2: number;
  bboxAreaKm2?: number | null;
  limitKm2: number;
  plans: WorkPlan[];
  queued: string[];
  refused: string[];
}

export type JobState = 'pending' | 'running' | 'ready' | 'failed' | 'rejected' | 'not_submitted';

export function formatNumber(value: number | null | undefined, digits = 1): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(value);
}

export function formatArea(km2: number | null | undefined): string {
  if (typeof km2 !== 'number' || !Number.isFinite(km2)) return '—';
  return `${formatNumber(km2, km2 < 100 ? 1 : 0)} km²`;
}

export function geojsonBbox(geojson: unknown): [number, number, number, number] | null {
  let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
  const walk = (node: unknown): void => {
    if (!Array.isArray(node)) return;
    if (typeof node[0] === 'number' && typeof node[1] === 'number') {
      const lon = node[0]; const lat = node[1];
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
    const geo = g as { type?: string; coordinates?: unknown; geometry?: unknown; features?: unknown[]; geometries?: unknown[] };
    if (geo.type === 'FeatureCollection' && Array.isArray(geo.features)) { geo.features.forEach(collect); return; }
    if (geo.type === 'Feature') { collect(geo.geometry); return; }
    if (geo.type === 'GeometryCollection' && Array.isArray(geo.geometries)) { geo.geometries.forEach(collect); return; }
    walk(geo.coordinates);
  };
  collect(geojson);
  if (!Number.isFinite(minLon) || !Number.isFinite(minLat)) return null;
  return [minLon, minLat, maxLon, maxLat];
}

export function bboxAreaKm2(bbox: [number, number, number, number] | null): number | null {
  if (!bbox) return null;
  const [minLon, minLat, maxLon, maxLat] = bbox;
  const lat = ((minLat + maxLat) / 2) * Math.PI / 180;
  const width = (maxLon - minLon) * 111.32 * Math.cos(lat);
  const height = (maxLat - minLat) * 110.57;
  return Math.abs(width * height);
}

export function landcoverEntries(landcover: LandcoverStats): Array<[string, number]> {
  const classes = landcover.classes && typeof landcover.classes === 'object'
    ? landcover.classes
    : Object.fromEntries(Object.entries(landcover).filter(([code, value]) => /^\d+$/.test(code) && typeof value === 'number')) as Record<string, number>;
  return Object.entries(classes)
    .filter(([, value]) => typeof value === 'number' && Number.isFinite(value) && value > 0.05)
    .sort(([, first], [, second]) => second - first);
}

export function landcoverLegend(classes: Record<string, number>): LegendClass[] {
  const isCodes = Object.keys(classes).some((key) => /^\d+$/.test(key));
  return Object.entries(classes)
    .filter(([, percentage]) => typeof percentage === 'number' && Number.isFinite(percentage) && percentage > 0.05)
    .sort(([, first], [, second]) => second - first)
    .map(([key, percentage]) => {
      if (isCodes) {
        return { label: LANDCOVER_LABELS[key] || key, color: LANDCOVER_COLOURS[key] || '#6b7280', value: `${formatNumber(percentage, 1)}%` };
      }
      const code = LANDCOVER_NAME_TO_CODE[key.toLowerCase()];
      return { label: key, color: code ? LANDCOVER_COLOURS[code] : '#6b7280', value: `${formatNumber(percentage, 1)}%` };
    });
}

export function rainfallTotals(rain: RainfallResult | null | undefined) {
  const series = rain?.series ?? [];
  const total = series.reduce((sum, month) => sum + (month.precip_mm ?? 0), 0);
  const normal = series.reduce((sum, month) => sum + (month.normal_mm ?? 0), 0);
  const months = series.length;
  const anomalyPct = normal > 0 ? ((total - normal) / normal) * 100 : null;
  return { series, total, normal, months, anomalyPct, first: series[0]?.month ?? null, last: series.at(-1)?.month ?? null };
}

export function trendPerYear(series: Array<{ month: string; precip_mm: number }>): number | null {
  if (series.length < 24) return null;
  const first = Date.parse(`${series[0].month}-01T00:00:00Z`);
  if (Number.isNaN(first)) return null;
  const xs = series.map((row) => (Date.parse(`${row.month}-01T00:00:00Z`) - first) / (365.25 * 86400000));
  const ys = series.map((row) => row.precip_mm);
  const n = xs.length;
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0; let den = 0;
  for (let i = 0; i < n; i += 1) { num += (xs[i] - meanX) * (ys[i] - meanY); den += (xs[i] - meanX) ** 2; }
  return den === 0 ? null : num / den;
}

export function locationLabel(summary: Summary | null | undefined): string {
  const admin = summary?.admin;
  const parts = [admin?.country ?? summary?.country, admin?.admin1, admin?.admin2];
  return parts.filter((part): part is string => Boolean(part)).join(' · ');
}

export function effectiveAreaKm2(summary: Summary | null | undefined, fallback?: number | null): number | null {
  const polygon = summary?.analysis?.area_km2;
  if (typeof polygon === 'number' && Number.isFinite(polygon)) return polygon;
  return typeof fallback === 'number' && Number.isFinite(fallback) ? fallback : null;
}

/** True polygon geodesic area in km², matching the server's area definition. */
export function geometryAreaKm2(geometry: unknown): number | null {
  const ringArea = (ring: Array<[number, number]>): number => {
    if (!Array.isArray(ring) || ring.length < 3) return 0;
    let total = 0;
    for (let i = 0; i < ring.length; i += 1) {
      const [lon1, lat1] = ring[i];
      const [lon2, lat2] = ring[(i + 1) % ring.length];
      total += ((lon2 - lon1) * Math.PI / 180) * (Math.sin(lat1 * Math.PI / 180) + Math.sin(lat2 * Math.PI / 180));
    }
    return Math.abs(total * 6371.0088 * 6371.0088 / 2);
  };
  const shape = geometry as { type?: string; coordinates?: unknown; geometry?: unknown } | null;
  if (!shape) return null;
  if (shape.type === 'Feature') return geometryAreaKm2(shape.geometry);
  if (shape.type === 'FeatureCollection') {
    const features = (shape as unknown as { features?: Array<{ geometry?: unknown }> }).features ?? [];
    const values = features.map((feature) => geometryAreaKm2(feature?.geometry)).filter((value): value is number => typeof value === 'number' && Number.isFinite(value));
    return values.length ? values.reduce((sum, value) => sum + value, 0) : null;
  }
  if (!shape.coordinates) return null;
  if (shape.type === 'Polygon') {
    const rings = shape.coordinates as Array<Array<[number, number]>>;
    if (!Array.isArray(rings) || !rings.length) return null;
    return Math.max(0, rings.slice(1).reduce((area, hole) => area - ringArea(hole), ringArea(rings[0])));
  }
  if (shape.type === 'MultiPolygon') {
    const polygons = shape.coordinates as Array<Array<Array<[number, number]>>>;
    if (!Array.isArray(polygons)) return null;
    return polygons.reduce((total, rings) => {
      if (!Array.isArray(rings) || !rings.length) return total;
      return total + Math.max(0, rings.slice(1).reduce((area, hole) => area - ringArea(hole), ringArea(rings[0])));
    }, 0);
  }
  return null;
}

export function isOk(payload: { status?: string; error?: string } | null | undefined): boolean {
  if (!payload) return false;
  if (payload.error) return false;
  return !payload.status || payload.status === 'ok';
}

export function deriveConfidence(summary: Summary): { rows: ConfidenceRow[]; verdict: string; label: string } {
  const serverRows = summary.confidence?.rows ?? [];
  const server = (label: string) => serverRows.find((row) => row.label === label);
  const rows: ConfidenceRow[] = [];
  const boundary = server('Boundary');
  rows.push(boundary ?? { label: 'Boundary', grade: 'high', reasons: ['Valid outline pinned for this reading.'] });

  const dem = summary.dem;
  if (dem && isOk(dem)) {
    const outlier = dem.min_is_outlier || dem.max_is_outlier;
    rows.push({ label: 'Elevation', grade: outlier ? 'medium' : 'high', reasons: [outlier ? 'Elevation extrema are flagged as outliers.' : 'Copernicus DEM GLO-30 at 30 m returned a complete result.'] });
  } else {
    rows.push({ label: 'Elevation', grade: 'low', reasons: [dem?.error || dem?.message as string || 'No usable elevation result.'] });
  }

  const lc = summary.landcover;
  if (lc && isOk(lc)) {
    const coarse = (lc.resolution_m ?? 10) > 30;
    rows.push({ label: 'Land cover', grade: coarse ? 'medium' : 'high', reasons: [coarse ? `Resolution is ${lc.resolution_m} m.` : 'Esri 10 m annual classification returned a complete result; it is a classification, not a field survey.'] });
  } else {
    rows.push({ label: 'Land cover', grade: 'low', reasons: [lc?.error || lc?.message as string || 'No usable land-cover result.'] });
  }

  const ndvi = summary.ndvi;
  if (ndvi && isOk(ndvi)) {
    const warn = ndvi.warning;
    rows.push({ label: 'Vegetation', grade: warn ? 'medium' : 'high', reasons: [warn || `${ndvi.sensor?.label || 'Satellite NDVI'} returned a complete result for the window.`] });
  } else {
    rows.push({ label: 'Vegetation', grade: 'low', reasons: [ndvi?.warning || 'No usable vegetation result.'] });
  }

  const rain = summary.rainfall;
  if (rain && isOk(rain)) {
    const months = (rain.series ?? []).length;
    if (months === 0) rows.push({ label: 'Rainfall', grade: 'low', reasons: ['No months are available in this window.'] });
    else {
      const reasons: string[] = [];
      if (months < 10) reasons.push(`Only ${months} months are available in this window.`);
      const prelim = rain.preliminary_months ?? [];
      if (prelim.length) reasons.push(`Includes ${prelim.length} preliminary CHIRPS v3 month${prelim.length === 1 ? '' : 's'}: provisional values may be revised.`);
      if (rain.fallback?.message) reasons.push(rain.fallback.message);
      if (!reasons.length) reasons.push(`${months} months in the series; ${rain.resolution_km ? `${rain.resolution_km} km grid.` : 'gridded product.'}`);
      const coarse = Boolean(rain.resolution_km && rain.resolution_km > 15);
      rows.push({
        label: 'Rainfall',
        grade: reasons.length > 1 || months < 10 || prelim.length || rain.fallback || coarse ? 'medium' : 'high',
        reasons,
      });
    }
  } else {
    rows.push({ label: 'Rainfall', grade: 'low', reasons: [rain?.message || rain?.reason || 'No usable rainfall result yet.'] });
  }

  const history = summary.landcover_history;
  if (history) {
    if (!isOk(history)) {
      rows.push({ label: 'Land-cover history', grade: 'low', reasons: [history.message || history.reason || history.error || 'No usable land-cover history result.'] });
    } else if (history.change?.status === 'ok') {
      const reasons = ['Annual 10 m classifications compared cell by cell; change is not a causal attribution.'];
      if (history.evidence?.note) reasons.push(String(history.evidence.note));
      rows.push({ label: 'Land-cover history', grade: 'medium', reasons });
    } else {
      rows.push({ label: 'Land-cover history', grade: 'medium', reasons: ['Annual maps are present, but the cell-by-cell change table is not in this reading.'] });
    }
  }

  const core = ['Elevation', 'Land cover', 'Vegetation', 'Rainfall'];
  const coreMissing = rows.some((row) => core.includes(row.label) && row.grade === 'low');
  if (coreMissing) return { rows, verdict: 'not_yet_defensible', label: 'Not yet defensible' };
  if (rows.some((row) => row.grade !== 'high')) return { rows, verdict: 'defensible_with_caveats', label: 'Defensible with caveats' };
  return { rows, verdict: 'defensible', label: 'Defensible' };
}

export function normalizeSummary(summary: Summary): Summary {
  const out: Summary = { ...summary };
  if (out.landcover && out.landcover.source === 'io-lulc-annual-v02') {
    out.landcover = { ...out.landcover, source: 'Esri 10 m Land Cover (Impact Observatory)' };
  }
  const rain = out.rainfall;
  const rainOk = Boolean(rain && isOk(rain) && Array.isArray(rain.series) && rain.series.length > 0);
  if (rainOk && Array.isArray(out.caveats)) {
    out.caveats = out.caveats.filter((item) => {
      const low = String(item).toLowerCase();
      return !(low.includes('rainfall') && /unavailable|not computed|no_precomputed|no usable|not yet/.test(low));
    });
  }
  const confidence = deriveConfidence(out);
  out.confidence = { rows: confidence.rows, verdict: confidence.verdict, label: confidence.label };
  return out;
}

export function buildFindings({
  summary,
  fieldCount,
  fieldFileName,
}: {
  summary: Summary;
  fieldCount: number;
  fieldFileName: string | null;
}): Array<{ n: string; title: string; body: string }> {
  const dem = summary.dem;
  const lc = summary.landcover;
  const history = summary.landcover_history;
  const ndvi = summary.ndvi;
  const rain = summary.rainfall;
  const change = history?.change;

  // 1 — what is here
  const lcEntries = lc && isOk(lc) ? landcoverEntries(lc) : [];
  const topClass = lcEntries[0];
  const topLabel = topClass ? (LANDCOVER_LABELS[topClass[0]] || topClass[0]).toLowerCase() : null;
  const classParts = lcEntries.slice(0, 3).map(([code, pct]) => `${formatNumber(pct, 1)}% ${(LANDCOVER_LABELS[code] || code).toLowerCase()}`);
  const hereParts: string[] = [];
  if (hereParts.length === 0 && topLabel && classParts.length) {
    hereParts.push(`${classParts.join(', ')}${lc?.year ? ` (${lc.year} classification)` : ''}.`);
  }
  if (dem && isOk(dem) && dem.mean != null) {
    const slope = dem.terrain?.slope_mean_deg != null ? `, mean slope ${formatNumber(dem.terrain.slope_mean_deg, 1)}°` : '';
    hereParts.push(`Mean elevation ${formatNumber(dem.mean, 0)} m${slope}${dem.terrain_type ? ` — ${dem.terrain_type.toLowerCase()}` : ''}.`);
  }
  if (rain && isOk(rain)) {
    const totals = rainfallTotals(rain);
    if (totals.months > 0) {
      const anomaly = totals.anomalyPct != null ? `, ${totals.anomalyPct > 0 ? '+' : ''}${formatNumber(totals.anomalyPct, 1)}% vs the stated normal` : '';
      hereParts.push(`Rainfall over the window totalled ${formatNumber(totals.total, 0)} mm across ${totals.months} months${anomaly}.`);
    }
  }
  const hereBody = hereParts.length
    ? hereParts.join(' ')
    : 'No usable land-cover, elevation or rainfall result is in this reading. Check the source statuses below.';

  // 2 — what changed
  let changedBody = 'Land-cover history has not been computed for this area yet. It is read by the background pipeline; re-read in a few minutes.';
  if (change && change.status === 'ok') {
    const transitions = (change.transitions ?? []).slice(0, 2);
    const transitionText = transitions.length
      ? ` The largest transition is ${transitions[0].from_label.toLowerCase()} to ${transitions[0].to_label.toLowerCase()} (${formatNumber(transitions[0].changed_pct, 0)}% of changed cells)${transitions[1] ? `; next is ${transitions[1].from_label.toLowerCase()} to ${transitions[1].to_label.toLowerCase()} (${formatNumber(transitions[1].changed_pct, 0)}%)` : ''}.`
      : '';
    changedBody = `${formatNumber(change.changed_pct, 1)}% of analysis cells changed land-cover class between ${change.from_year} and ${change.to_year} — about ${formatNumber(change.changed_area_km2, 0)} km².${transitionText} Change is not assumed to be uniform across the boundary.`;
  } else if (history?.series?.length) {
    changedBody = `${history.series.length} annual land-cover maps are available (${history.series[0].year}–${history.series.at(-1)?.year}); the cell-by-cell change table is still being computed.`;
  } else if (lc?.year) {
    changedBody = `The current land-cover map is ${lc.year}. A multi-year change table is not in this reading.`;
  }

  // 3 — how confident
  const confidenceRows = deriveConfidence(summary).rows;
  const confidentBody = confidenceRows.length
    ? `${confidenceRows
        .map((row) => {
          const reason = (row.reasons?.[0] ?? '').replace(/\.$/, '');
          return `${row.label}: ${row.grade}${reason ? ` — ${reason}` : ''}`;
        })
        .join('. ')}.`
    : 'Confidence rows were not returned; inspect the source status table.';

  // 4 — what is missing
  const missing: string[] = [];
  const sourceNames: Array<[string, { status?: string; error?: string } | null | undefined, string]> = [
    ['elevation', dem, 'Elevation'],
    ['land cover', lc, 'Land cover'],
    ['vegetation', ndvi, 'Vegetation'],
    ['rainfall', rain, 'Rainfall'],
    ['land-cover history', history, 'Land-cover history'],
  ];
  for (const [, payload, display] of sourceNames) {
    if (!payload || !isOk(payload)) missing.push(`${display} (${payload?.status ?? 'not requested'}${payload?.error ? `: ${payload.error}` : ''})`);
  }
  if (fieldCount === 0) {
    missing.push('field observations (none attached; land-cover agreement with the ground is untested)');
  } else {
    missing.push(`field data covers ${fieldCount} observation${fieldCount === 1 ? '' : 's'}${fieldFileName ? ` from ${fieldFileName}` : ''}, not the whole boundary`);
  }
  if (rain && isOk(rain) && rain.suspect_months?.length) {
    missing.push(`${rain.suspect_months.length} rainfall month${rain.suspect_months.length === 1 ? '' : 's'} flagged as suspect`);
  }
  const caveats = (summary.caveats ?? []).filter(Boolean);
  if (caveats.length) missing.push(...caveats.map((line) => line.replace(/\.$/, '')));
  const missingBody = `${missing.join('; ')}. These limits travel with the pack; they are not a reason to hide a figure.`;

  return [
    { n: '01', title: 'What is here', body: hereBody },
    { n: '02', title: 'What changed', body: changedBody },
    { n: '03', title: 'How confident we are', body: confidentBody },
    { n: '04', title: 'What is missing', body: missingBody },
  ];
}

export async function readApiJson<T = Record<string, unknown>>(response: Response): Promise<T> {
  const text = await response.text();
  if (!text) return {} as T;
  try {
    return JSON.parse(text) as T;
  } catch {
    if (response.status === 429) throw new Error('The server is receiving too many requests. Wait a moment and try again.');
    if (response.status >= 500) throw new Error('The server is busy. Try again in a moment.');
    throw new Error(`The server returned an unexpected response (${response.status}).`);
  }
}

export type StudioGeometry = FeatureCollection<Geometry> | GeoJsonObject;
export type StudioObservation = Observation;
