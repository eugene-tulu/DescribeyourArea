/**
 * The evidence manifest, built one way on the client.
 *
 * There used to be three browser copies of this builder (app, dashboard)
 * plus two server copies, and they had drifted: different dataset lists,
 * different source subsets, and hashes computed over differently-ordered
 * JSON, so the same reading produced different manifest hashes depending
 * on which button was pressed. This module is the client mirror of the
 * server builder in main.py (`_evidence_manifest`): same schema, same
 * canonical JSON (sorted keys, compact separators), same source fields.
 * If you change one, change the other -- a test pins the canonical form.
 */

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
}

export async function buildEvidenceManifest(input: ManifestInput) {
  const summary = (input.summary ?? {}) as Record<string, any>;
  const sources: Record<string, Record<string, unknown>> = {};
  for (const key of MANIFEST_DATASET_KEYS) {
    const payload = summary[key] as Record<string, any> | undefined;
    if (!payload || typeof payload !== 'object' || Object.keys(payload).length === 0) continue;
    const evidence = (payload.evidence ?? {}) as Record<string, unknown>;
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
  return {
    schema: 'geocontext.evidence-manifest.v1',
    generated_at: new Date().toISOString(),
    application_version: input.appVersion ?? 'unknown',
    cache_key: input.cacheKey ?? null,
    window: { start: input.windowStart ?? null, end: input.windowEnd ?? null },
    datasets: input.datasets ?? Object.keys(sources),
    boundary_sha256: await sha256Hex(canonicalStringify(input.geojson ?? {})),
    summary_sha256: await sha256Hex(canonicalStringify(summary)),
    area: { geojson: input.geojson ?? null, quality: input.quality ?? null },
    sources,
    confidence: summary.confidence ?? null,
  };
}
