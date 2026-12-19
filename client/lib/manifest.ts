export const MANIFEST_DATASET_KEYS = [
  'dem',
  'landcover',
  'landcover_history',
  'ndvi',
  'rainfall',
  'chirps',
  'vegetation_series',
] as const;

export function canonicalStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(canonicalStringify).join(',')}]`;
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([, v]) => v !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalStringify(v)}`).join(',')}}`;
}

export async function sha256Hex(text: string): Promise<string> {
  try {
    const bytes = new TextEncoder().encode(text);
    const hash = await crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(hash)).map((b) => b.toString(16).padStart(2, '0')).join('');
  } catch {
    return 'unavailable';
  }
}

export interface ManifestInput {
  summary: Record<string, unknown> | null | undefined;
  geojson?: unknown;
  quality?: unknown;
  cacheKey?: string | null;
  windowStart?: string | null;
  windowEnd?: string | null;
  datasets?: readonly string[];
  appVersion?: string | null;
  observations?: unknown[];
  fieldFileName?: string | null;
}

export async function buildEvidenceManifest(input: ManifestInput) {
  const summary = (input.summary ?? {}) as Record<string, unknown>;
  const meta = summary as {
    analysis?: { bbox_area_km2?: number; bbox?: number[] };
    admin?: { country?: string; admin1?: string; admin2?: string };
    country?: string;
    confidence?: unknown;
  };
  const sources: Record<string, Record<string, unknown>> = {};
  for (const key of MANIFEST_DATASET_KEYS) {
    const raw = summary[key];
    if (!raw || typeof raw !== 'object' || Object.keys(raw as Record<string, unknown>).length === 0) continue;
    const payload = raw as Record<string, unknown>;
    const evidence = (payload.evidence && typeof payload.evidence === 'object'
      ? payload.evidence
      : {}) as Record<string, unknown>;
    sources[key] = {
      status: payload.status,
      source: payload.source ?? payload.source_collection ?? evidence.source,
      doi: payload.doi ?? evidence.doi,
      license: payload.license ?? evidence.license,
      resolution_m: payload.resolution_m,
      resolution_km: payload.resolution_km,
      window: payload.window ?? payload.requested_window,
      warning: payload.warning,
      caveat: payload.caveat,
    };
  }
  const analysis = meta.analysis ?? {};
  const admin = meta.admin ?? {};
  const areaKm2 = typeof analysis.bbox_area_km2 === 'number' ? analysis.bbox_area_km2 : null;
  const label = [admin.country ?? meta.country, admin.admin1, admin.admin2].filter(Boolean).join(' · ') || null;
  const observations = input.observations ?? [];
  const fieldObservations = {
    count: observations.length,
    file_name: input.fieldFileName ?? null,
    rows_sha256: await sha256Hex(canonicalStringify(observations)),
  };
  return {
    schema: 'geocontext.evidence-manifest.v1',
    generated_at: new Date().toISOString(),
    application_version: input.appVersion ?? 'unknown',
    cache_key: input.cacheKey ?? null,
    window: { start: input.windowStart ?? null, end: input.windowEnd ?? null },
    datasets: input.datasets ?? Object.keys(sources),
    boundary_sha256: await sha256Hex(canonicalStringify(input.geojson ?? {})),
    summary_sha256: await sha256Hex(canonicalStringify(summary)),
    area: {
      label,
      bbox_area_km2: areaKm2,
      bbox: analysis.bbox ?? null,
      quality: input.quality ?? null,
    },
    sources,
    field_observations: fieldObservations,
    confidence: meta.confidence ?? null,
  };
}
