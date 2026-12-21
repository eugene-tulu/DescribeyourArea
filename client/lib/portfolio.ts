import { deriveConfidence, formatNumber, type Summary } from '@/lib/studio';
import { LANDCOVER_COLOURS, LANDCOVER_LABELS } from '@/lib/landcover';

export interface PortfolioFeature {
  type: 'Feature';
  properties?: Record<string, unknown>;
  geometry: unknown;
}

export interface WorkspaceProject {
  id: string; name: string; portfolio: string; status: string;
  version: number; updated_at: string; created_at: string; owner: string;
  geojson: { type?: string; geometry?: unknown; coordinates?: unknown; features?: PortfolioFeature[] };
  window_start?: string | null; window_end?: string | null;
  watch?: { enabled?: boolean; email?: string; rules?: string };
  comments?: Array<{ id: string; text: string; by: string; at: string }>;
  project_id?: string | null; cache_key?: string | null;
  versions?: Array<{ version: number; at: string; event: string; by: string }>;
  review_status?: string | null;
  exception_reason?: string | null;
  quality?: { valid?: boolean; reasons?: string[]; overlaps?: unknown[] } | null;
  refresh_status?: string | null; refresh_error?: string | null;
  last_checked_at?: string | null; next_check_at?: string | null;
  last_digest?: string[] | null;
  last_summary?: Record<string, unknown> | null;
  field_file_name?: string | null;
  field_count?: number | null;
  product?: string | null;
}

export interface SiteMetrics {
  areaKm2: number | null;
  hasReading: boolean;
  dominantClass: string | null;
  dominantPct: number | null;
  landcoverClasses: Record<string, number>;
  rainValues: number[];
  rainTotal: number;
  rainMonths: number;
  rainAnomalyPct: number | null;
  ndviMean: number | null;
  ndviAnomalyPct: number | null;
  changePct: number | null;
  fieldCount: number;
  confidenceLabel: string | null;
  confidenceRows: Array<{ label: string; grade: string; reasons?: string[] }>;
}

export interface ReadinessFactor {
  key: 'sources' | 'confidence' | 'field' | 'review';
  label: string;
  points: number;
  max: number;
  detail: string;
}

export interface ReadinessResult {
  score: number;
  grade: 'Strong' | 'Solid' | 'Thin' | 'Not ready';
  factors: ReadinessFactor[];
}

function ringAreaKm2(ring: Array<[number, number]>): number {
  if (!Array.isArray(ring) || ring.length < 3) return 0;
  let total = 0;
  for (let i = 0; i < ring.length; i += 1) {
    const [lon1, lat1] = ring[i];
    const [lon2, lat2] = ring[(i + 1) % ring.length];
    total += ((lon2 - lon1) * Math.PI / 180) * (Math.sin(lat1 * Math.PI / 180) + Math.sin(lat2 * Math.PI / 180));
  }
  return Math.abs(total * 6371.0088 * 6371.0088 / 2);
}

export function geometryAreaKm2(geometry: unknown): number | null {
  const shape = geometry as { type?: string; coordinates?: unknown } | null;
  if (!shape?.coordinates) return null;
  if (shape.type === 'Polygon') {
    const rings = shape.coordinates as Array<Array<[number, number]>>;
    if (!Array.isArray(rings) || !rings.length) return null;
    return rings.slice(1).reduce((area, hole) => area - ringAreaKm2(hole), ringAreaKm2(rings[0]));
  }
  if (shape.type === 'MultiPolygon') {
    const polygons = shape.coordinates as Array<Array<Array<[number, number]>>>;
    if (!Array.isArray(polygons)) return null;
    return polygons.reduce((total, rings) => {
      if (!Array.isArray(rings) || !rings.length) return total;
      return total + rings.slice(1).reduce((area, hole) => area - ringAreaKm2(hole), ringAreaKm2(rings[0]));
    }, 0);
  }
  return null;
}

function featureArea(feature: { geometry?: unknown }): number | null {
  return geometryAreaKm2(feature?.geometry);
}

export function areaOfProject(project: Pick<WorkspaceProject, 'geojson' | 'last_summary'>): number | null {
  const geojson = project.geojson;
  if (geojson?.type === 'FeatureCollection' && Array.isArray(geojson.features)) {
    const values = geojson.features.map(featureArea).filter((v): v is number => typeof v === 'number');
    if (values.length) return values.reduce((a, b) => a + b, 0);
  }
  if (geojson?.type === 'Feature') {
    const area = featureArea(geojson);
    if (area != null) return area;
  }
  const geometryArea = geometryAreaKm2(geojson);
  if (geometryArea != null) return geometryArea;
  const summary = project.last_summary?.analysis as { area_km2?: number; bbox_area_km2?: number } | undefined;
  if (typeof summary?.area_km2 === 'number' && Number.isFinite(summary.area_km2)) return summary.area_km2;
  if (typeof summary?.bbox_area_km2 === 'number' && Number.isFinite(summary.bbox_area_km2)) return summary.bbox_area_km2;
  return null;
}

function numeric(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function siteMetrics(project: WorkspaceProject): SiteMetrics {
  const summary = (project.last_summary ?? {}) as {
    dem?: { status?: string; mean?: number | null };
    landcover?: { status?: string; dominant_class?: string; dominant_percentage?: number; classes?: Record<string, number> };
    landcover_history?: { status?: string; change?: { status?: string; changed_pct?: number } };
    ndvi?: { status?: string; mean?: number | null; warning?: string };
    rainfall?: { status?: string; series?: Array<{ month: string; precip_mm?: number; normal_mm?: number }> };
    confidence?: { label?: string; rows?: Array<{ label: string; grade: string; reasons?: string[] }> };
  };
  const hasReading = Boolean(project.last_summary && Object.keys(project.last_summary).length > 0);
  const rainSeries = Array.isArray(summary.rainfall?.series) ? summary.rainfall?.series ?? [] : [];
  const rainValues = rainSeries.map((row) => Number(row?.precip_mm)).filter((value) => Number.isFinite(value));
  const rainTotal = rainValues.reduce((sum, value) => sum + value, 0);
  const normalTotal = rainSeries.reduce((sum, row) => sum + (Number(row?.normal_mm) || 0), 0);
  const rainAnomalyPct = normalTotal > 0 ? ((rainTotal - normalTotal) / normalTotal) * 100 : null;
  const ndviSeries = ((project.last_summary as { vegetation_series?: { series?: Array<{ anomaly_pct?: number | null; value?: number | null }> } } | undefined)?.vegetation_series?.series) ?? [];
  const ndviAnomalyValues = ndviSeries.map((row) => row?.anomaly_pct).filter((value): value is number => typeof value === 'number' && Number.isFinite(value));
  const ndviAnomalyPct = ndviAnomalyValues.length
    ? ndviAnomalyValues.reduce((a, b) => a + b, 0) / ndviAnomalyValues.length
    : null;
  const confidenceRows = summary.confidence?.rows?.length
    ? summary.confidence.rows
    : deriveConfidence(summary as unknown as Summary).rows;
  const change = summary.landcover_history?.change;
  return {
    areaKm2: areaOfProject(project),
    hasReading,
    dominantClass: summary.landcover?.dominant_class ?? null,
    dominantPct: numeric(summary.landcover?.dominant_percentage),
    landcoverClasses: summary.landcover?.classes ?? {},
    rainValues,
    rainTotal,
    rainMonths: rainSeries.length,
    rainAnomalyPct,
    ndviMean: numeric(summary.ndvi?.mean),
    ndviAnomalyPct,
    changePct: change?.status === 'ok' ? numeric(change.changed_pct) : null,
    fieldCount: project.field_count ?? 0,
    confidenceLabel: summary.confidence?.label ?? null,
    confidenceRows: confidenceRows.map((row) => ({ label: row.label, grade: row.grade, reasons: row.reasons })),
  };
}

export function readinessOf(project: WorkspaceProject, metrics?: SiteMetrics): ReadinessResult {
  const data = metrics ?? siteMetrics(project);
  const summary = (project.last_summary ?? {}) as Record<string, unknown>;
  const sourceKeys = ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'];
  const present = sourceKeys.filter((key) => {
    const payload = summary[key] as { status?: string } | undefined;
    return Boolean(payload && (payload.status === 'ok' || (payload.status == null && Object.keys(payload).length > 0)));
  });
  const sourcePoints = Math.round((present.length / sourceKeys.length) * 40);

  const grades: Record<string, number> = { high: 10, medium: 6, low: 2 };
  const core = ['Elevation', 'Land cover', 'Vegetation', 'Rainfall'];
  let confidencePoints = 0;
  const found: string[] = [];
  for (const label of core) {
    const row = data.confidenceRows.find((item) => item.label === label);
    if (row) {
      confidencePoints += grades[row.grade] ?? 0;
      found.push(`${label} ${row.grade}`);
    }
  }
  const fieldPoints = data.fieldCount >= 5 ? 10 : data.fieldCount > 0 ? 5 : 0;
  const reviewPoints = !data.hasReading ? 0 : project.review_status === 'needs_review' ? 3 : project.review_status === 'resolved' ? 8 : 10;
  const score = Math.max(0, Math.min(100, sourcePoints + confidencePoints + fieldPoints + reviewPoints));
  const grade: ReadinessResult['grade'] = score >= 80 ? 'Strong' : score >= 60 ? 'Solid' : score >= 35 ? 'Thin' : 'Not ready';
  return {
    score,
    grade,
    factors: [
      { key: 'sources', label: 'Sources read', points: sourcePoints, max: 40, detail: `${present.length} of 5 (${present.join(', ') || 'none'})` },
      { key: 'confidence', label: 'Confidence grades', points: confidencePoints, max: 40, detail: found.join(' · ') || 'No confidence rows yet' },
      { key: 'field', label: 'Field observations', points: fieldPoints, max: 10, detail: data.fieldCount ? `${data.fieldCount} observation${data.fieldCount === 1 ? '' : 's'} attached` : 'None attached' },
      { key: 'review', label: 'Review state', points: reviewPoints, max: 10, detail: !data.hasReading ? 'Not read yet' : project.review_status === 'needs_review' ? 'Changes waiting review' : project.review_status === 'resolved' ? 'Resolved' : 'Clear' },
    ],
  };
}

export type PortfolioSort = 'readiness' | 'area' | 'change' | 'rain' | 'name';

export interface RankedProject {
  project: WorkspaceProject;
  metrics: SiteMetrics;
  readiness: ReadinessResult;
  rank: number;
}

export function rankedProjects(projects: WorkspaceProject[], sort: PortfolioSort): RankedProject[] {
  const rows = projects.map((project) => {
    const metrics = siteMetrics(project);
    return { project, metrics, readiness: readinessOf(project, metrics), rank: 0 };
  });
  rows.sort((a, b) => {
    if (sort === 'area') return (b.metrics.areaKm2 ?? -1) - (a.metrics.areaKm2 ?? -1);
    if (sort === 'change') return (b.metrics.changePct ?? -1) - (a.metrics.changePct ?? -1);
    if (sort === 'rain') return Math.abs(b.metrics.rainAnomalyPct ?? 0) - Math.abs(a.metrics.rainAnomalyPct ?? 0);
    if (sort === 'name') return a.project.name.localeCompare(b.project.name);
    return b.readiness.score - a.readiness.score || (b.metrics.areaKm2 ?? 0) - (a.metrics.areaKm2 ?? 0) || a.project.name.localeCompare(b.project.name);
  });
  rows.forEach((row, index) => { row.rank = index + 1; });
  return rows;
}

export function landcoverSegments(classes: Record<string, number>) {
  const numericCodes = Object.keys(classes).some((key) => /^\d+$/.test(key));
  return Object.entries(classes)
    .filter(([, value]) => Number.isFinite(value) && value > 0.05)
    .sort(([, a], [, b]) => b - a)
    .map(([key, value]) => {
      if (numericCodes) {
        return { label: LANDCOVER_LABELS[key] || key, value, color: LANDCOVER_COLOURS[key] || '#6b7280' };
      }
      const code = Object.entries(LANDCOVER_LABELS).find(([, label]) => label.toLowerCase() === key.toLowerCase())?.[0];
      return { label: key, value, color: code ? LANDCOVER_COLOURS[code] : '#6b7280' };
    });
}

export function formatMetric(value: number | null | undefined, digits = 1): string {
  return formatNumber(value ?? null, digits);
}
