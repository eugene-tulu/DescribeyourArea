'use client';

import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { useToast } from '@/hooks/use-toast';

interface WorkspaceUser {
  id: string; email: string; name?: string | null; role: string;
  org: { id: string; name: string; plan: string; trial_ends?: string | null;
         limits?: { seats: number | null; sites: number | null } | null; trial_expired?: boolean };
}

interface Feature {
  type: 'Feature';
  properties?: Record<string, unknown>;
  geometry: unknown;
}

interface WorkspaceProject {
  id: string; name: string; portfolio: string; status: string;
  version: number; updated_at: string; created_at: string; owner: string;
  geojson: { type?: string; geometry?: unknown; coordinates?: unknown; features?: Feature[] };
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

interface Member { id: string; email: string; name?: string | null; role: string }
interface ApiKey { id: string; name: string; prefix: string; created_at: string; last_used_at?: string | null }


function iso(date: Date) { return date.toISOString().slice(0, 10); }

function formatNumber(value: number | null | undefined, digits = 1): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(value);
}

/** One decimal below 100 km2, whole numbers above it.
 *
 * The Galana parcels are 0.67 km2 each; rounding them all to "1 km2" made a
 * twenty-site portfolio look like twenty identical sites and hid the fact that
 * the total is 13.55 km2, not 20.
 */
function formatArea(km2: number | null | undefined): string {
  if (typeof km2 !== 'number' || !Number.isFinite(km2)) return '—';
  return `${formatNumber(km2, km2 < 100 ? 1 : 0)} km²`;
}

/** Area of a drawn or uploaded outline, in km2.
 *
 * The browser already holds the polygon and common exporters (GeoJSON.io, QGIS)
 * write an ``Area`` in square metres. Reading that keeps the portfolio total
 * honest without asking the server for another number per site. A workspace
 * row that carries a server-computed bbox area wins because it was measured on
 * the equal-area grid.
 */
const EARTH_RADIUS_KM = 6371.0088;

/** Geodesic ring area, not the bounding box and not a trusted property.
 *
 * QGIS and GeoJSON.io both write an ``Area`` that is often stale or in the
 * wrong units; a mining portfolio carried the same 670,264 m2 for every one of
 * its twenty sites. The ring itself is the source of truth. This is the
 * standard spherical-excess formula, accurate to a fraction of a percent at
 * conservancy scale.
 */
function ringAreaKm2(ring: Array<[number, number]>): number {
  if (!Array.isArray(ring) || ring.length < 3) return 0;
  let total = 0;
  for (let index = 0; index < ring.length; index += 1) {
    const [lon1, lat1] = ring[index];
    const [lon2, lat2] = ring[(index + 1) % ring.length];
    const a = (lon2 - lon1) * Math.PI / 180;
    const b = Math.sin(lat1 * Math.PI / 180) + Math.sin(lat2 * Math.PI / 180);
    total += a * b;
  }
  return Math.abs(total * EARTH_RADIUS_KM * EARTH_RADIUS_KM / 2);
}

function geometryAreaKm2(geometry: unknown): number | null {
  const shape = geometry as { type?: string; coordinates?: unknown } | null;
  if (!shape?.coordinates) return null;
  if (shape.type === "Polygon") {
    const rings = shape.coordinates as Array<Array<[number, number]>>;
    if (!Array.isArray(rings) || rings.length === 0) return null;
    return rings.slice(1).reduce((area, hole) => area - ringAreaKm2(hole), ringAreaKm2(rings[0]));
  }
  if (shape.type === "MultiPolygon") {
    const polygons = shape.coordinates as Array<Array<Array<[number, number]>>>;
    if (!Array.isArray(polygons)) return null;
    return polygons.reduce((total, rings) => {
      if (!Array.isArray(rings) || rings.length === 0) return total;
      return total + rings.slice(1).reduce((area, hole) => area - ringAreaKm2(hole), ringAreaKm2(rings[0]));
    }, 0);
  }
  return null;
}

function featureAreaKm2(feature: Feature): number | null {
  return geometryAreaKm2(feature?.geometry);
}

function projectAreaKm2(project: WorkspaceProject): number | null {
  // The polygon itself is the truth. The bounding-box area is only a fallback
  // for rows whose outline was not retained: a portfolio of scattered parcels
  // has a bbox many times its real extent, and a row of twenty mines in one
  // bbox was being counted as the full rectangle.
  const geojson = project.geojson;
  const features: Feature[] = geojson?.features?.length
    ? geojson.features
    : geojson?.geometry
      ? [geojson as Feature]
      : [];
  let total = 0;
  let known = false;
  for (const feature of features) {
    const area = featureAreaKm2(feature);
    if (area != null) { total += area; known = true; }
  }
  if (known) return total;
  const analysis = (project.last_summary?.analysis || {}) as Record<string, unknown>;
  const bboxArea = Number(analysis.bbox_area_km2);
  if (Number.isFinite(bboxArea) && bboxArea > 0) return bboxArea;
  const properties = ((project.geojson as Record<string, unknown>)?.properties || {}) as Record<string, unknown>;
  const squareMetres = Number(properties.Area ?? properties.area_m2 ?? properties.AREA);
  if (Number.isFinite(squareMetres) && squareMetres > 0) return squareMetres / 1_000_000;
  const squareKilometres = Number(properties.area_km2 ?? properties.Area_km2);
  if (Number.isFinite(squareKilometres) && squareKilometres > 0) return squareKilometres;
  return null;
}

function siteCount(project: WorkspaceProject): number {
  return project.geojson?.features?.length || 1;
}

const EVIDENCE_SOURCES = ['dem', 'landcover', 'ndvi', 'rainfall', 'landcover_history'] as const;

function evidenceReady(project: WorkspaceProject): number {
  const summary = project.last_summary as Record<string, unknown> | null | undefined;
  if (!summary) return 0;
  return EVIDENCE_SOURCES.filter((key) => {
    const product = summary[key];
    return !!(product && typeof product === 'object' && (product as Record<string, unknown>).status === 'ok');
  }).length;
}

function EvidenceBar({ project }: { project: WorkspaceProject }) {
  const ready = evidenceReady(project);
  const missing = EVIDENCE_SOURCES.length - ready;
  const tone = missing === 0 ? 'bg-signal' : ready === 0 ? 'bg-caution' : 'bg-caution/60';
  return (
    <div className="mt-2 flex items-center gap-2" title={`${ready} of ${EVIDENCE_SOURCES.length} sources have results`}>
      <span aria-hidden className="flex h-1.5 w-24 overflow-hidden rounded-full bg-rule/60">
        <span className={`h-full ${tone}`} style={{ width: `${(ready / EVIDENCE_SOURCES.length) * 100}%` }} />
      </span>
      <span className="fig text-[0.625rem] text-ink-3">{ready}/{EVIDENCE_SOURCES.length} sources</span>
    </div>
  );
}

type Ring = Array<[number, number]>;

function geometryPolygons(geometry: unknown): Ring[][] {
  const shape = geometry as { type?: string; coordinates?: unknown } | null;
  if (!shape) return [];
  if (shape.type === "FeatureCollection") {
    try {
      const features = (shape as { features?: Feature[] }).features || [];
      return features.flatMap((feature) => geometryPolygons(feature.geometry));
    } catch {
      return [];
    }
  }
  if (shape.type === "Feature") {
    return geometryPolygons((shape as { geometry?: unknown }).geometry);
  }
  if (!shape.coordinates) return [];
  if (shape.type === "Polygon") {
    const rings = shape.coordinates as Ring[];
    return Array.isArray(rings) && rings.length ? [rings] : [];
  }
  if (shape.type === "MultiPolygon") {
    const polygons = shape.coordinates as Ring[][];
    return Array.isArray(polygons) ? polygons.filter((rings) => rings?.length) : [];
  }
  return [];
}

/** A footprint of every boundary in the workspace, drawn as plain SVG.
 *
 * This is the one thing a portfolio owner wants before reading any card: where
 * the sites actually are, and which of them are waiting on them. It is an SVG
 * rather than a map so it renders in the first paint, needs no WebGL, and
 * cannot become a second place where tile URLs leak.
 */
function PortfolioFootprint({ projects, selectedId, onSelect }: {
  projects: WorkspaceProject[]; selectedId?: string | null;
  onSelect?: (id: string) => void;
}) {
  const shapes = projects.flatMap((project) => {
    const polygons = geometryPolygons(project.geojson);
    return polygons.map((rings) => ({ rings, project }));
  });
  if (shapes.length === 0) {
    return (
      <div className="flex h-[190px] items-center justify-center rounded-xl border border-dashed border-rule bg-void/40">
        <p className="max-w-[16rem] text-center text-[0.75rem] leading-relaxed text-ink-3">
          Your sites will appear here once you add a boundary. One outline is enough to start.
        </p>
      </div>
    );
  }
  let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
  for (const { rings } of shapes) {
    for (const ring of rings) {
      for (const [lon, lat] of ring) {
        if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
        minLon = Math.min(minLon, lon); maxLon = Math.max(maxLon, lon);
        minLat = Math.min(minLat, lat); maxLat = Math.max(maxLat, lat);
      }
    }
  }
  if (!Number.isFinite(minLon)) return null;
  const width = 320, height = 170, pad = 12;
  const spanLon = maxLon - minLon || 1e-6;
  const spanLat = maxLat - minLat || 1e-6;
  const scale = Math.min((width - pad * 2) / spanLon, (height - pad * 2) / spanLat);
  const offsetX = (width - spanLon * scale) / 2;
  const offsetY = (height - spanLat * scale) / 2;
  const project = ([lon, lat]: [number, number]) => [
    offsetX + (lon - minLon) * scale,
    height - (offsetY + (lat - minLat) * scale),
  ] as const;
  return (
    <div className="overflow-hidden rounded-xl border border-rule bg-void">
      <div className="flex items-center justify-between border-b border-rule/60 px-3 py-2">
        <p className="label text-ink-3">Room footprint</p>
        <span className="fig text-[0.625rem] text-ink-3">{shapes.length} site{shapes.length === 1 ? '' : 's'}</span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Map of site boundaries in this workspace" className="block h-[170px] w-full">
        <defs>
          <pattern id="portfolio-grid" width="20" height="20" patternUnits="userSpaceOnUse">
            <path d="M 20 0 L 0 0 0 20" fill="none" stroke="rgba(186,200,229,0.10)" strokeWidth="0.5" />
          </pattern>
        </defs>
        <rect width={width} height={height} fill="url(#portfolio-grid)" />
        {shapes.map(({ rings, project: row }, index) => {
          const tone = row.review_status === 'needs_review' ? 'var(--stressed)'
            : row.review_status === 'resolved' ? 'var(--vigour)' : 'var(--signal)';
          return (
            <g key={`${row.id}-${index}`}>
              <title>{row.name}</title>
              {rings.map((ring, ringIndex) => {
                const points = ring.map(project);
                if (points.length < 3) return null;
                const d = points.map(([x, y], pointIndex) => `${pointIndex === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`).join(' ') + ' Z';
                return (
                  <path
                    key={ringIndex}
                    d={d}
                    fill={ringIndex === 0 ? tone : 'var(--void)'}
                    fillOpacity={ringIndex === 0 ? 0.22 : 1}
                    stroke={tone}
                    strokeWidth={selectedId === row.id ? '2.5' : '1'}
                    strokeLinejoin="round"
                    onClick={onSelect ? () => onSelect(row.id) : undefined}
                    className={onSelect ? 'cursor-pointer' : undefined}
                  />
                );
              })}
            </g>
          );
        })}
      </svg>
      <div className="flex flex-wrap items-center gap-3 border-t border-rule/60 px-3 py-2 text-[0.625rem] text-ink-3">
        <span className="flex items-center gap-1"><span aria-hidden className="h-1.5 w-1.5 rounded-full bg-[var(--stressed)]" />needs review</span>
        <span className="flex items-center gap-1"><span aria-hidden className="h-1.5 w-1.5 rounded-full bg-[var(--vigour)]" />resolved</span>
        <span className="flex items-center gap-1"><span aria-hidden className="h-1.5 w-1.5 rounded-full bg-[var(--signal)]" />clear</span>
      </div>
    </div>
  );
}


function SiteFootprint({ project, selected, onSelect }: {
  project: WorkspaceProject; selected?: boolean;
  onSelect?: (id: string) => void;
}) {
  const polygons = geometryPolygons(project.geojson);
  const tone = project.review_status === 'needs_review' ? 'var(--stressed)'
    : project.review_status === 'resolved' ? 'var(--vigour)' : 'var(--signal)';
  if (polygons.length === 0) {
    return <div aria-hidden className="h-[68px] w-[112px] shrink-0 rounded-lg border border-dashed border-rule bg-void/40" />;
  }
  let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
  for (const rings of polygons) for (const ring of rings) for (const [lon, lat] of ring) {
    if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
    minLon = Math.min(minLon, lon); maxLon = Math.max(maxLon, lon);
    minLat = Math.min(minLat, lat); maxLat = Math.max(maxLat, lat);
  }
  if (!Number.isFinite(minLon)) return null;
  const width = 224, height = 136, pad = 10;
  const scale = Math.min(
    (width - pad * 2) / (maxLon - minLon || 1e-6),
    (height - pad * 2) / (maxLat - minLat || 1e-6));
  const offsetX = (width - (maxLon - minLon) * scale) / 2;
  const offsetY = (height - (maxLat - minLat) * scale) / 2;
  const projectPt = ([lon, lat]: [number, number]) => [
    offsetX + (lon - minLon) * scale,
    height - (offsetY + (lat - minLat) * scale),
  ] as const;
  return (
    <button type="button" onClick={() => onSelect?.(project.id)} title={`${project.name} — show on the room map`}
      aria-label={`Show ${project.name} on the room map`}
      className={`block h-[68px] w-[112px] shrink-0 overflow-hidden rounded-lg border bg-void/60 transition ${
        selected ? 'border-signal' : 'border-rule hover:border-ink-3'}`}>
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden>
        {polygons.flatMap((rings, pi) => rings.map((ring, ri) => {
          const pts = ring.map(projectPt);
          if (pts.length < 3) return null;
          const d = pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`).join(' ') + ' Z';
          return <path key={`${pi}-${ri}`} d={d} fill={tone} fillOpacity={ri === 0 ? 0.2 : 1}
            stroke={tone} strokeWidth={selected ? 2.5 : 1.5} strokeDasharray="4 2.5" strokeLinejoin="round" />;
        }))}
      </svg>
    </button>
  );
}

function RainSparkline({ project }: { project: WorkspaceProject }) {
  const summary = (project.last_summary ?? {}) as { rainfall?: { series?: Array<{ precip_mm?: number }> } };
  const series = Array.isArray(summary.rainfall?.series) ? summary.rainfall.series : [];
  const values = series
    .map((m) => Number(m?.precip_mm))
    .filter((v: number) => Number.isFinite(v));
  if (values.length < 3) return null;
  const max = Math.max(...values, 1);
  return (
    <div className="mt-1.5 flex h-7 items-end gap-px" title="Monthly rainfall in the current summary" aria-hidden>
      {values.map((v: number, i: number) => (
        <span key={i} className="min-w-[3px] flex-1 rounded-sm bg-signal/50"
          style={{ height: `${Math.max(8, (v / max) * 100)}%` }} />
      ))}
    </div>
  );
}

function reviewTone(status?: string | null): string {
  if (status === 'needs_review') return 'bg-caution/10 text-caution';
  if (status === 'resolved') return 'bg-signal/10 text-signal';
  return 'bg-surface text-ink-3';
}

function isRead(project: WorkspaceProject): boolean {
  const summary = project.last_summary;
  if (!summary) return false;
  return ['dem', 'landcover', 'ndvi', 'rainfall'].some((key) => {
    const product = (summary as Record<string, unknown>)[key];
    return !!(product && typeof product === 'object' && (product as Record<string, unknown>).status === 'ok');
  });
}

interface PortfolioGroup {
  name: string;
  rows: WorkspaceProject[];
  area: number | null;
  sites: number;
  needsReview: number;
  watching: number;
  unread: number;
  lastChecked: string | null;
}

function groupPortfolios(projects: WorkspaceProject[]): PortfolioGroup[] {
  const groups = new Map<string, WorkspaceProject[]>();
  for (const project of projects) {
    const key = project.portfolio || 'My portfolio';
    groups.set(key, [...(groups.get(key) || []), project]);
  }
  return [...groups.entries()].map(([name, rows]) => {
    const checked = rows
      .map((row) => row.last_checked_at || row.updated_at)
      .filter(Boolean)
      .sort()
      .at(-1) || null;
    return {
      name,
      rows: rows.sort((a, b) => (a.name || '').localeCompare(b.name || '')),
      area: rows.reduce((sum, row) => sum + (projectAreaKm2(row) ?? 0), 0),
      sites: rows.reduce((sum, row) => sum + siteCount(row), 0),
      needsReview: rows.filter((row) => row.review_status === 'needs_review').length,
      watching: rows.filter((row) => row.watch?.enabled).length,
      unread: rows.filter((row) => !isRead(row)).length,
      lastChecked: checked,
    };
  }).sort((a, b) => (b.lastChecked || '').localeCompare(a.lastChecked || '') || a.name.localeCompare(b.name));
}

export default function WorkspacePage() {
  const router = useRouter();
  const { toast } = useToast();
  const [token, setToken] = useState<string | null>(null);
  const [user, setUser] = useState<WorkspaceUser | null>(null);
  const [projects, setProjects] = useState<WorkspaceProject[]>([]);
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [showForgot, setShowForgot] = useState(false);
  const [resetToken, setResetToken] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [name, setName] = useState('');
  const [orgName, setOrgName] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [projectName, setProjectName] = useState('');
  const [portfolio, setPortfolio] = useState('My portfolio');
  const [site, setSite] = useState<{ features: Feature[]; label: string } | null>(null);
  const [commentDraft, setCommentDraft] = useState<Record<string, string>>({});
  const [members, setMembers] = useState<Member[]>([]);
  const [inviteEmail, setInviteEmail] = useState('');
  const [inviteRole, setInviteRole] = useState('analyst');
  const [inviteLink, setInviteLink] = useState<string | null>(null);
  const [inviteToken, setInviteToken] = useState<string | null>(null);
  const [apiKeys, setApiKeys] = useState<ApiKey[]>([]);
  const [newKeyName, setNewKeyName] = useState('R3WILD integration');
  const [filter, setFilter] = useState<'all' | 'review' | 'watching'>('all');
  const [filterTouched, setFilterTouched] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [newKey, setNewKey] = useState<string | null>(null);
  const input = useRef<HTMLInputElement | null>(null);
  const billingAttempted = useRef(false);

  // Errors are shown in place and as a toast, so a rejected action is not a
  // silent one on a long page. The toast is the durable signal; the inline line
  // keeps the message attached to the form that produced it.
  const showError = useCallback((message: string) => {
    setError(message);
    toast({ title: 'That did not go through', description: message, variant: 'destructive' });
  }, [toast]);

  const base = useMemo(() => (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, ''), []);

  const selectProject = useCallback((id: string) => {
    setSelectedId(id);
    document.getElementById(`site-card-${id}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, []);

  // Arriving from pricing with ?plan=starter|professional means: take the
  // signed-in owner/admin straight to Creem checkout. The webhook, not this
  // redirect, is what actually upgrades the plan.
  useEffect(() => {
    if (!user || billingAttempted.current) return;
    const wanted = new URLSearchParams(window.location.search).get('plan');
    if (!wanted || !['starter', 'professional'].includes(wanted)) return;
    if (user.role !== 'owner' && user.role !== 'admin') return;
    billingAttempted.current = true;
    void (async () => {
      try {
        const response = await fetch(`${base}/v1/billing/checkout`, {
          method: 'POST', credentials: 'include',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ plan: wanted }),
        });
        const body = await response.json().catch(() => null);
        if (!response.ok || !body?.checkout_url) {
          throw new Error(body?.detail || 'Checkout could not start. Try again from the pricing page.');
        }
        window.location.href = body.checkout_url;
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : 'Checkout could not start. Try again from the pricing page.');
      }
    })();
  }, [user, base]);

  // A returning user with changes waiting should land on the review queue,
  // not on the full list they have to filter themselves.
  useEffect(() => {
    if (!filterTouched && projects.length > 0
        && projects.some((p) => p.review_status === 'needs_review')) {
      setFilter('review');
    }
  }, [projects, filterTouched]);

  useEffect(() => {
    // Clear the token old builds left behind. It is no longer read anywhere, so
    // this is hygiene rather than a fix -- but a stale credential on disk is
    // still a credential.
    localStorage.removeItem('geocontext_workspace_token');
    // The session is an HttpOnly cookie now. This call asks the server who we
    // are instead of trusting a token any script on the page could read.
    let cancelled = false;
    (async () => {
      try {
        const me = await fetch(`${base}/v1/auth/me`, { credentials: 'include' });
        if (!me.ok) return;
        const body = await me.json();
        if (!cancelled && body.user) { setUser(body.user); setToken('cookie'); }
      } catch { /* signed out */ }
    })();
    const params = new URLSearchParams(window.location.search);
    const invite = params.get('invite');
    if (invite) setInviteToken(invite);
    const reset = params.get('reset');
    if (reset) setResetToken(reset);
    return () => { cancelled = true; };
  }, [base]);

  useEffect(() => {
    if (!token) { setUser(null); setProjects([]); return; }
    let cancelled = false;
    (async () => {
      try {
        const me = await fetch(`${base}/v1/auth/me`, { credentials: 'include' });
        if (!me.ok) throw new Error('Session expired. Sign in again.');
        const meBody = await me.json();
        if (cancelled) return;
        setUser(meBody.user);
        const list = await fetch(`${base}/v1/workspace/projects`, { credentials: 'include' });
        const listBody = await list.json();
        if (!cancelled) setProjects(listBody.projects ?? []);
        const membersResponse = await fetch(`${base}/v1/workspace/members`, { credentials: 'include' });
        const membersBody = await membersResponse.json().catch(() => ({}));
        if (!cancelled) setMembers(membersBody.members ?? []);
        const keysResponse = await fetch(`${base}/v1/workspace/api-keys`, { credentials: 'include' });
        const keysBody = await keysResponse.json().catch(() => ({}));
        if (!cancelled) setApiKeys(keysBody.keys ?? []);
      } catch (err) {
        if (!cancelled) {
          showError(err instanceof Error ? err.message : 'Could not load the workspace.');
          setToken(null);
        }
      }
    })();
    return () => { cancelled = true; };
  }, [token, base, showError]);

  async function authenticate(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true); setError(null);
    try {
      const response = await fetch(`${base}/v1/auth/${mode}`, {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(mode === 'login'
          ? { email, password }
          : { email, password, name, org_name: orgName }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not sign in.');
      setToken('cookie');
      setUser(body.user);
      setPassword('');
    } catch (err) {
      showError(err instanceof Error ? err.message : 'Could not sign in.');
    } finally { setBusy(false); }
  }

  async function requestPasswordReset(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true); setError(null); setNotice(null);
    try {
      await fetch(`${base}/v1/auth/forgot`, {
        method: 'POST', credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email }),
      });
      setNotice('If that email has an account, a reset link is on its way. It expires in one hour.');
    } catch {
      setNotice('If that email has an account, a reset link is on its way. It expires in one hour.');
    } finally { setBusy(false); }
  }

  async function submitPasswordReset(event: React.FormEvent) {
    event.preventDefault();
    if (!resetToken) return;
    setBusy(true); setError(null);
    try {
      const response = await fetch(`${base}/v1/auth/reset`, {
        method: 'POST', credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token: resetToken, password }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not reset the password.');
      setResetToken(null); setMode('login'); setPassword('');
      setNotice('Password updated. Sign in with your new password.');
      window.history.replaceState({}, '', '/workspace');
    } catch (err) { showError(err instanceof Error ? err.message : 'Could not reset the password.'); }
    finally { setBusy(false); }
  }

  async function acceptInvite(event: React.FormEvent) {
    event.preventDefault();
    if (!inviteToken) return;
    setBusy(true); setError(null);
    try {
      const response = await fetch(`${base}/v1/auth/accept-invite`, {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token: inviteToken, password, name }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not accept the invitation.');
      setToken('cookie'); setUser(body.user); setPassword(''); setInviteToken(null);
      window.history.replaceState({}, '', '/workspace');
    } catch (err) { showError(err instanceof Error ? err.message : 'Could not accept the invitation.'); }
    finally { setBusy(false); }
  }

  async function sendInvite() {
    setError(null); setInviteLink(null);
    try {
      const response = await fetch(`${base}/v1/workspace/invites`, {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: inviteEmail, role: inviteRole }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not create the invitation.');
      setInviteLink(window.location.origin + body.invite.invite_url);
      setInviteEmail('');
      toast({ title: 'Invite link ready', description: 'Copy it now and send it to your colleague.' });
    } catch (err) { showError(err instanceof Error ? err.message : 'Could not create the invitation.'); }
  }

  async function signOut() {
    await fetch(`${base}/v1/auth/logout`, { method: 'POST', credentials: 'include' }).catch(() => undefined);
    setToken(null);
  }

  async function onSite(file: File) {
    setError(null);
    try {
      const parsed = JSON.parse(await file.text());
      const features: Feature[] = parsed?.type === 'FeatureCollection'
        ? (parsed.features ?? [])
        : parsed?.type === 'Feature'
          ? [parsed]
          : parsed?.type ? [{ type: 'Feature', properties: {}, geometry: parsed }] : [];
      if (!features.length || features.some((feature) => !feature.geometry)) {
        throw new Error('Upload a GeoJSON polygon or a FeatureCollection of polygons.');
      }
      setSite({ features, label: file.name });
      if (!projectName) setProjectName(file.name.replace(/\.(geojson|json)$/i, ''));
    } catch (err) { showError(err instanceof Error ? err.message : 'Could not read that file.'); }
  }

  async function createProject(event: React.FormEvent) {
    event.preventDefault();
    if (!site) { showError('Choose a site polygon first.'); return; }
    setBusy(true); setError(null);
    const end = new Date();
    const start = new Date(end); start.setFullYear(start.getFullYear() - 1);
    try {
      const response = await fetch(`${base}/v1/workspace/portfolios/import`, {
        credentials: 'include',
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          portfolio: portfolio || 'My portfolio',
          geojson: { type: 'FeatureCollection', features: site.features },
          window_start: iso(start), window_end: iso(end),
          datasets: ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'],
        }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not create the portfolio.');
      setProjects((current) => [...(body.created ?? []), ...current]);
      if ((body.rejected ?? []).length) {
        showError(`${body.rejected.length} site(s) were rejected: ${body.rejected[0].reasons?.join(' ')}`);
      } else {
        toast({ title: 'Portfolio added', description: 'Open the map to attach a reading.' });
      }
      setProjectName(''); setSite(null);
    } catch (err) { showError(err instanceof Error ? err.message : 'Could not create the site.'); }
    finally { setBusy(false); }
  }

  async function patchProject(id: string, patch: Record<string, unknown>) {
    const response = await fetch(`${base}/v1/workspace/projects/${id}`, {
      credentials: 'include',
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    const body = await response.json().catch(() => null);
    if (!response.ok) { showError(body?.detail || 'Could not update the site.'); return; }
    setProjects((current) => current.map((row) => row.id === id ? body.project : row));
  }

  async function reloadProjects() {
    const response = await fetch(`${base}/v1/workspace/projects`, { credentials: 'include' });
    const body = await response.json().catch(() => ({}));
    if (response.ok) setProjects(body.projects ?? []);
  }

  async function createApiKey() {
    setError(null); setNewKey(null);
    const response = await fetch(`${base}/v1/workspace/api-keys`, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: newKeyName }),
    });
    const body = await response.json().catch(() => null);
    if (!response.ok) { showError(body?.detail || 'Could not create the API key.'); return; }
    setNewKey(body.key.key);
    toast({ title: 'API key created', description: 'Copy it now; it is not shown again.' });
    setApiKeys((current) => [...current, body.key]);
  }

  async function revokeApiKey(id: string) {
    const response = await fetch(`${base}/v1/workspace/api-keys/${id}`, { method: 'DELETE', credentials: 'include' });
    if (response.ok) setApiKeys((current) => current.filter((key) => key.id !== id));
  }

  async function downloadManifest(id: string) {
    const response = await fetch(`${base}/v1/workspace/projects/${id}/manifest`, { credentials: 'include' });
    const body = await response.json().catch(() => null);
    if (!response.ok) { showError(body?.detail || 'Could not build the manifest.'); return; }
    const blob = new Blob([JSON.stringify(body.manifest, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url; anchor.download = `evidence-manifest-${id}.json`; anchor.click();
    URL.revokeObjectURL(url);
  }

  async function refreshProject(id: string) {
    setError(null);
    const response = await fetch(`${base}/v1/workspace/projects/${id}/refresh`, { method: 'POST', credentials: 'include' });
    const body = await response.json().catch(() => null);
    if (!response.ok) { showError(body?.detail || 'Could not start the refresh.'); return; }
    setProjects((current) => current.map((row) => row.id === id ? { ...row, refresh_status: 'queued' } : row));
    for (let attempt = 0; attempt < 20; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 5000));
      await reloadProjects();
      const current = await fetch(`${base}/v1/workspace/projects/${id}`, { credentials: 'include' }).then((r) => r.json()).catch(() => null);
      const state = current?.project?.refresh_status;
      if (state === 'ready' || state === 'failed') break;
    }
  }

  function areaHref(project: WorkspaceProject) {
    const geometry = (project.geojson as { geometry?: unknown; coordinates?: unknown })?.geometry
      ?? project.geojson;
    const params = new URLSearchParams({
      area: JSON.stringify(geometry),
      workspace_project: project.id,
      name: project.name,
    });
    if (project.window_start) params.set('window_start', project.window_start.slice(0, 10));
    if (project.window_end) params.set('window_end', project.window_end.slice(0, 10));
    return `/app?${params.toString()}`;
  }

  async function removeProject(project: WorkspaceProject) {
    if (!window.confirm(`Remove ${project.name} and its reviewer link? This cannot be undone.`)) return;
    const response = await fetch(`${base}/v1/workspace/projects/${project.id}`, {
      method: 'DELETE', credentials: 'include',
    });
    if (!response.ok) { showError('Could not remove the site.'); return; }
    setProjects((current) => current.filter((row) => row.id !== project.id));
    toast({ title: 'Site removed', description: `${project.name} was removed from the room.` });
  }

  async function copyReviewerLink(project: WorkspaceProject) {
    let projectRef = project.project_id;
    if (!projectRef) {
      const response = await fetch(`${base}/v1/workspace/projects/${project.id}/open-dashboard`, {
        method: 'POST', credentials: 'include',
      });
      const body = await response.json().catch(() => null);
      if (!response.ok || !body?.dashboard_url) { showError('Could not create the reviewer link.'); return; }
      projectRef = String(body.dashboard_url).replace(/^\/d\//, '');
      setProjects((current) => current.map((row) => row.id === project.id ? { ...row, project_id: projectRef } : row));
    }
    const url = `${window.location.origin}/d/${projectRef}`;
    try {
      await navigator.clipboard.writeText(url);
      toast({ title: 'Reviewer link copied', description: url });
    } catch {
      toast({ title: 'Copy this reviewer link', description: url });
    }
  }

  function downloadPortfolioCsv() {
    const header = ['site', 'portfolio', 'area_km2', 'land_cover', 'rainfall_mm', 'ndvi', 'status', 'review_status', 'last_checked', 'reviewer_url'];
    const lines = [header.join(',')];
    for (const row of projects) {
      const summary = (row.last_summary ?? {}) as {
        landcover?: { dominant_class?: string };
        rainfall?: { series?: Array<{ precip_mm?: number }> };
        ndvi?: { mean?: number };
      };
      const rain = (summary.rainfall?.series ?? []).reduce((sum, m) => sum + (Number(m?.precip_mm) || 0), 0);
      const values = [
        row.name, row.portfolio, projectAreaKm2(row) ?? '',
        summary.landcover?.dominant_class ?? '',
        summary.rainfall?.series?.length ? Math.round(rain) : '',
        summary.ndvi?.mean ?? '',
        row.last_summary ? 'read' : 'draft', row.review_status ?? 'clear',
        (row.last_checked_at ?? '').slice(0, 10),
        row.project_id ? `${window.location.origin}/d/${row.project_id}` : '',
      ].map((v) => {
        const text = v == null ? '' : String(v);
        return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
      });
      lines.push(values.join(','));
    }
    const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url; anchor.download = 'geocontextualize-portfolio.csv'; anchor.click();
    URL.revokeObjectURL(url);
  }

  if (!user) {
    return (
      <div className="min-h-screen overflow-x-clip bg-void text-ink">
        <SiteHeader />
        <div className="flex min-h-[calc(100vh-4rem)] items-center justify-center px-5 py-12">
        <div className="grid w-full max-w-[980px] gap-4 lg:grid-cols-[460px_1fr]">
        <div className="rounded-2xl border border-rule bg-surface p-6">
          <p className="label text-signal">Evidence Room</p>
          <h1 className="serif mt-2 text-[2rem] leading-[1.05] tracking-[-0.02em]">
            {resetToken ? 'Set a new password' : inviteToken ? 'Accept the invitation' : showForgot ? 'Reset your password' : mode === 'login' ? 'Sign in to the room' : 'Create your organisation'}
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-ink-3">
            {resetToken ? 'Choose a password of at least eight characters.' : inviteToken ? 'Set a password to join your team.' : showForgot ? 'We will send a one-hour reset link if that address has an account.' : 'Named sites, versions, notes and change digests. The pack answered the first question; the room keeps answering.'}
          </p>
          {resetToken ? (
            <form onSubmit={submitPasswordReset} className="mt-6 space-y-3">
              <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={8} placeholder="New password" className="h-10 w-full rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
              {error && <p className="text-[0.8125rem] text-bare">{error}</p>}
              <button type="submit" disabled={busy} className="btn btn-primary h-10 w-full">{busy ? 'Saving…' : 'Set new password'}</button>
            </form>
          ) : showForgot ? (
            <form onSubmit={requestPasswordReset} className="mt-6 space-y-3">
              <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required placeholder="Work email" className="h-10 w-full rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
              {notice && <p className="text-[0.8125rem] leading-relaxed text-ink-2">{notice}</p>}
              <button type="submit" disabled={busy} className="btn btn-primary h-10 w-full">{busy ? 'Sending…' : 'Send reset link'}</button>
              <button type="button" onClick={() => { setShowForgot(false); setNotice(null); }} className="text-[0.8125rem] text-ink-3 underline">Back to sign in</button>
            </form>
          ) : inviteToken ? (
            <form onSubmit={acceptInvite} className="mt-6 space-y-3">
              <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Your name" className="h-10 w-full rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
              <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={8} placeholder="Choose a password" className="h-10 w-full rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
              {error && <p className="text-[0.8125rem] text-bare">{error}</p>}
              <button type="submit" disabled={busy} className="btn btn-primary h-10 w-full">{busy ? 'Joining…' : 'Join workspace'}</button>
            </form>
          ) : (
          <>
          <form onSubmit={authenticate} className="mt-6 space-y-3">
            {mode === 'register' && (
              <>
                <input value={orgName} onChange={(e) => setOrgName(e.target.value)} required placeholder="Organisation" className="h-10 w-full rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
                <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Your name" className="h-10 w-full rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
              </>
            )}
            <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required placeholder="Work email" className="h-10 w-full rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={8} placeholder="Password" className="h-10 w-full rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
            {notice && <p className="text-[0.8125rem] leading-relaxed text-ink-2">{notice}</p>}
            {error && <p className="text-[0.8125rem] text-bare">{error}</p>}
            <button type="submit" disabled={busy} className="btn btn-primary h-10 w-full">
              {busy ? 'Working…' : mode === 'login' ? 'Sign in' : 'Create workspace'}
            </button>
          </form>
          <div className="mt-4 flex flex-wrap items-center gap-4">
            <button type="button" onClick={() => { setMode(mode === 'login' ? 'register' : 'login'); setNotice(null); }} className="text-[0.8125rem] text-ink-3 underline">
              {mode === 'login' ? 'Create an organisation' : 'I already have an account'}
            </button>
            {mode === 'login' && (
              <button type="button" onClick={() => { setShowForgot(true); setNotice(null); setError(null); }} className="text-[0.8125rem] text-ink-3 underline">
                Forgot password?
              </button>
            )}
          </div>
          </>
          )}
        </div>
        <div className="hidden overflow-hidden rounded-2xl border border-rule bg-surface lg:block">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/images/mara-terrain.jpg" alt="Satellite view of the Greater Mara sample" className="h-48 w-full object-cover object-center" />
          <div className="p-6">
            <p className="label text-signal">Inside the Evidence Room</p>
            <h2 className="serif mt-2 text-[1.7rem] leading-[1.05] tracking-[-0.015em]">The pack answered the first question. The room keeps answering.</h2>
            <ul className="mt-3 space-y-2 text-sm leading-relaxed text-ink-2">
              <li>Named sites with versions, sources and caveats on every figure.</li>
              <li>Re-reads and a what-changed digest — plus all-clears that arrive by email.</li>
              <li>A reviewer link, notes and a manifest that trace every figure to public data.</li>
            </ul>
            <Link href="/sample" className="btn btn-ghost mt-5 h-9 px-3.5 text-[0.8125rem]">Open the Greater Mara sample</Link>
          </div>
        </div>
        </div>
      </div>
      </div>
    );
  }

  const totalArea = projects.reduce((sum, project) => sum + (projectAreaKm2(project) ?? 0), 0);
  const totalSites = projects.reduce((sum, project) => sum + siteCount(project), 0);
  const portfolioCount = new Set(projects.map((project) => project.portfolio)).size;
  const needsReview = projects.filter((project) => project.review_status === 'needs_review').length;
  const watching = projects.filter((project) => project.watch?.enabled).length;
  const groups = groupPortfolios(projects);
  async function openDashboard(project: WorkspaceProject) {
    if (project.project_id) {
      router.push(`/d/${project.project_id}`);
      return;
    }
    try {
      const response = await fetch(`${base}/v1/workspace/projects/${project.id}/open-dashboard`, {
        method: 'POST', credentials: 'include',
      });
      const body = await response.json().catch(() => null);
      if (!response.ok || !body?.dashboard_url) {
        throw new Error(body?.detail || 'Could not open the dashboard.');
      }
      router.push(body.dashboard_url as string);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not open the dashboard.');
    }
  }

  const visibleGroups = groups
    .map((group) => ({
      ...group,
      rows: group.rows.filter((project) => {
        if (filter === 'review') return project.review_status === 'needs_review';
        if (filter === 'watching') return !!project.watch?.enabled;
        return true;
      }),
    }))
    .filter((group) => group.rows.length > 0);

  return (
    <div className="min-h-screen bg-void text-ink">
      <SiteHeader plan={user.org.plan} signedIn onSignOut={() => void signOut()} />
      <main className="mx-auto max-w-[1300px] px-5 py-9 sm:px-8">
        <section className="relative overflow-hidden rounded-2xl border border-rule bg-surface px-5 py-6 sm:px-7 sm:py-7">
              <div aria-hidden className="pointer-events-none absolute -right-24 -top-32 h-72 w-72 rounded-full bg-signal/10 blur-3xl" />
              <div className="relative flex flex-wrap items-start justify-between gap-6">
                <div className="max-w-xl">
                  <p className="label text-signal">{user.org.name} · Evidence Room</p>
                  <h1 className="display display-md mt-1">
                    {projects.length > 0 ? 'Your evidence, ready before the meeting.' : 'Start with one boundary.'}
                  </h1>
                  <p className="mt-2 text-sm leading-relaxed text-ink-3">
                    {projects.length > 0
                      ? `${totalSites} site${totalSites === 1 ? '' : 's'} across ${portfolioCount} group${portfolioCount === 1 ? '' : 's'}. Every reading carries its source, method and version so a reviewer can follow the number back.`
                      : 'Add a site boundary. You get a named, versioned baseline — land cover, rainfall, terrain and NDVI — that holds up when a reviewer asks how you know.'}
                  </p>
                  <div className="mt-4 flex flex-wrap gap-2">
                    <Link href="/app" className="btn btn-primary h-9 px-3.5 text-[0.8125rem]">Read a new area</Link>
                    <Link href="/sample" className="btn btn-ghost h-9 px-3.5 text-[0.8125rem]">See sample packs</Link>
                    {projects.length > 0 && (
                      <button type="button" onClick={downloadPortfolioCsv} className="btn btn-ghost h-9 px-3.5 text-[0.8125rem]">Export portfolio CSV</button>
                    )}
                  </div>
                </div>
                <div className="w-full max-w-md space-y-2">
                  <PortfolioFootprint projects={projects} selectedId={selectedId} onSelect={selectProject} />
                  <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-rule bg-rule sm:grid-cols-4">
                    <div className="bg-raised px-3 py-2.5">
                      <dt className="label text-ink-3">Area</dt>
                      <dd className="fig mt-0.5 text-lg text-ink">{projects.length ? `${formatNumber(totalArea, 0)} km²` : '—'}</dd>
                    </div>
                    <div className="bg-raised px-3 py-2.5">
                      <dt className="label text-ink-3">Sites</dt>
                      <dd className="fig mt-0.5 text-lg text-ink">{totalSites}</dd>
                    </div>
                    <div className="bg-raised px-3 py-2.5">
                      <dt className="label text-ink-3">Review</dt>
                      <dd className={`fig mt-0.5 text-lg ${needsReview ? 'text-caution' : 'text-ink'}`}>{needsReview}</dd>
                    </div>
                    <div className="bg-raised px-3 py-2.5">
                      <dt className="label text-ink-3">Watching</dt>
                      <dd className={`fig mt-0.5 text-lg ${watching ? 'text-signal' : 'text-ink'}`}>{watching}</dd>
                    </div>
                  </dl>
                  {user.org.limits && (
                    <div className="rounded-xl border border-rule bg-raised px-3 py-2.5">
                      <div className="flex items-baseline justify-between gap-3 text-[0.75rem]">
                        <span className="label text-ink-3">Plan use</span>
                        <span className="fig text-ink-2">
                          {projects.length} site{projects.length === 1 ? '' : 's'}
                          {user.org.limits.sites != null ? ` of ${user.org.limits.sites}` : ''} · {user.org.plan}
                          {user.org.trial_expired ? ' · trial ended' : ''}
                        </span>
                      </div>
                      {user.org.limits.sites != null && (
                        <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-void" aria-hidden>
                          <div className={`h-full rounded-full ${user.org.trial_expired ? 'bg-stressed' : 'bg-signal'}`}
                            style={{ width: `${Math.min(100, (projects.length / Math.max(1, user.org.limits.sites)) * 100)}%` }} />
                        </div>
                      )}
                      <p className="mt-1.5 flex flex-wrap items-center gap-2 text-[0.6875rem] text-ink-3">
                        <span>
                          {members.length} seat{members.length === 1 ? '' : 's'} used
                          {user.org.limits.seats != null ? ` of ${user.org.limits.seats}` : ''}
                        </span>
                        <Link href="/pricing" className="link">See plans</Link>
                      </p>
                    </div>
                  )}
                </div>
              </div>
            </section>

        {needsReview > 0 && (
          <section aria-label="Needs review" className="mt-6 rounded-xl border border-caution/40 bg-caution/5 p-4">
            <div className="flex flex-wrap items-center gap-3">
              <p className="label text-caution">On watch — {needsReview} changed</p>
              <button type="button"
                onClick={() => { setFilterTouched(true); setFilter('review'); }}
                className="btn btn-ghost h-8 px-3 text-[0.75rem]">Review queue</button>
            </div>
            <ul className="mt-3 space-y-2">
              {projects.filter((p) => p.review_status === 'needs_review').slice(0, 4).map((p) => (
                <li key={p.id} className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-sm">
                  <button type="button" onClick={() => selectProject(p.id)}
                    className="font-medium text-ink underline decoration-dotted underline-offset-4">{p.name}</button>
                  <span className="text-ink-2">{(p.last_digest ?? []).slice(0, 2).join(' · ') || 'Changed since the last check.'}</span>
                </li>
              ))}
            </ul>
          </section>
        )}

        {error && <p className="mt-4 rounded-lg border border-stressed/40 bg-stressed/10 p-3 text-sm text-stressed">{error}</p>}

        <details className="mt-8 rounded-xl border border-rule bg-surface">
          <summary className="flex cursor-pointer flex-wrap items-center justify-between gap-2 px-4 py-3 text-left">
            <span className="label text-ink-3">Organisation</span>
            <span className="fig text-[0.75rem] text-ink-3">
              {members.length} member{members.length === 1 ? '' : 's'} · {apiKeys.length} API key{apiKeys.length === 1 ? '' : 's'}
            </span>
            <ChevronDown aria-hidden className="h-4 w-4 text-ink-3" />
          </summary>
          <div className="border-t border-rule px-4 py-4">
            <p className="label text-ink-3">Team</p>
            <div className="mt-2 flex flex-wrap gap-2">
              {members.map((member) => (
                <span key={member.id} className="rounded-full border border-rule px-2.5 py-1 text-[0.75rem] text-ink-2">
                  {member.name || member.email} · {member.role}
                </span>
              ))}
            </div>
            {(user.role === 'owner' || user.role === 'admin') && (
              <div className="mt-3 flex flex-wrap gap-2">
                <input value={inviteEmail} onChange={(e) => setInviteEmail(e.target.value)} placeholder="colleague@example.com" className="h-9 min-w-[220px] flex-1 rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
                <select value={inviteRole} onChange={(e) => setInviteRole(e.target.value)} className="h-9 rounded-lg border border-rule bg-raised px-2 text-sm text-ink-2">
                  <option value="analyst">Analyst</option>
                  <option value="viewer">Viewer</option>
                  <option value="admin">Admin</option>
                </select>
                <button type="button" onClick={() => void sendInvite()} className="btn btn-ghost h-9 px-3 text-[0.8125rem]">Create invite link</button>
              </div>
            )}
            {inviteLink && (
              <div className="mt-2 flex flex-wrap items-center gap-2 rounded-lg border border-signal/30 bg-signal/5 p-2">
                <code className="min-w-0 flex-1 truncate text-[0.75rem] text-ink-2">{inviteLink}</code>
                <button type="button" onClick={() => navigator.clipboard?.writeText(inviteLink)} className="btn btn-ghost h-7 px-2 text-[0.6875rem]">Copy</button>
              </div>
            )}

            <div className="mt-6 flex flex-wrap items-center justify-between gap-2 border-t border-rule pt-4">
              <p className="label text-ink-3">API access</p>
              <a href="/api/docs" target="_blank" rel="noreferrer" className="text-[0.75rem] text-ink-3 underline">OpenAPI</a>
            </div>
            <div className="mt-2 flex flex-wrap gap-2">
              {apiKeys.map((key) => (
                <span key={key.id} className="flex items-center gap-2 rounded-full border border-rule px-2.5 py-1 text-[0.75rem] text-ink-2">
                  {key.name} · {key.prefix}…
                  <button type="button" onClick={() => void revokeApiKey(key.id)} className="text-bare/80 hover:text-bare">revoke</button>
                </span>
              ))}
              {apiKeys.length === 0 && <span className="text-[0.75rem] text-ink-3">No partner keys yet.</span>}
            </div>
            {(user.role === 'owner' || user.role === 'admin' || user.role === 'analyst') && (
              <div className="mt-3 flex flex-wrap gap-2">
                <input value={newKeyName} onChange={(e) => setNewKeyName(e.target.value)} placeholder="Key name" className="h-9 min-w-[220px] flex-1 rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
                <button type="button" onClick={() => void createApiKey()} className="btn btn-ghost h-9 px-3 text-[0.8125rem]">Create API key</button>
              </div>
            )}
            {newKey && (
              <div className="mt-2 rounded-lg border border-signal/30 bg-signal/5 p-2">
                <p className="text-[0.6875rem] text-ink-3">Copy this key now; it is not shown again.</p>
                <div className="mt-1 flex gap-2">
                  <code className="min-w-0 flex-1 truncate text-[0.75rem] text-ink-2">{newKey}</code>
                  <button type="button" onClick={() => navigator.clipboard?.writeText(newKey)} className="btn btn-ghost h-7 px-2 text-[0.6875rem]">Copy</button>
                </div>
              </div>
            )}
          </div>
        </details>

        <section className="mt-4 rounded-xl border border-rule bg-surface p-4">
          <p className="label text-ink-3">Add sites</p>
          <form onSubmit={createProject} className="mt-3 grid gap-2 md:grid-cols-[1.1fr_1fr_auto_auto]">
            <input value={projectName} onChange={(e) => setProjectName(e.target.value)} placeholder="Site name" className="h-9 rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
            <input value={portfolio} onChange={(e) => setPortfolio(e.target.value)} placeholder="Portfolio" className="h-9 rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
            <input ref={input} type="file" accept=".geojson,.json" className="hidden" onChange={(event) => { const file = event.target.files?.[0]; if (file) void onSite(file); }} />
            <button type="button" onClick={() => input.current?.click()} className="btn btn-ghost h-9 px-3 text-[0.8125rem]">{site ? `${site.features.length} site${site.features.length === 1 ? '' : 's'} · ${site.label}` : 'Choose portfolio'}</button>
            <button type="submit" disabled={busy || !site} className="btn btn-primary h-9 px-4 text-[0.8125rem]">Add portfolio</button>
          </form>
        </section>

        <section className="mt-6 flex flex-wrap items-center gap-2" aria-label="Filter sites">
          {([
            ['all', `All sites (${projects.length})`],
            ['review', `Needs review (${needsReview})`],
            ['watching', `Watching (${watching})`],
          ] as const).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-pressed={filter === id}
              onClick={() => { setFilterTouched(true); setFilter(id); }}
              className={`rounded-full border px-3 py-1.5 text-[0.75rem] transition ${
                filter === id
                  ? 'border-signal bg-signal/15 text-signal'
                  : 'border-rule bg-surface text-ink-2 hover:border-ink-3'
              }`}
            >
              {label}
            </button>
          ))}
        </section>

        {projects.length > 0 && (
          <section aria-label="Portfolio comparison" className="mt-8 overflow-hidden rounded-2xl border border-rule bg-surface">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule px-4 py-3 sm:px-5">
              <div>
                <p className="label text-ink-3">Portfolio view</p>
                <p className="mt-0.5 text-[0.8125rem] text-ink-2">Every site on one page; the same numbers the reviewer sees.</p>
              </div>
              <button type="button" onClick={downloadPortfolioCsv} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Export CSV</button>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] border-collapse text-left">
                <thead>
                  <tr>
                    {['Site', 'Group', 'Area', 'Land cover', 'Rainfall', 'NDVI', 'Status', 'Reviewer'].map((heading) => (
                      <th key={heading} scope="col" className="label border-b border-rule px-4 py-2.5">{heading}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {projects.map((row) => {
                    const summary = (row.last_summary ?? {}) as {
                      landcover?: { dominant_class?: string; dominant_percentage?: number };
                      rainfall?: { series?: Array<{ precip_mm?: number }> };
                      ndvi?: { mean?: number };
                    };
                    const rain = (summary.rainfall?.series ?? []).reduce((sum, m) => sum + (Number(m?.precip_mm) || 0), 0);
                    return (
                      <tr key={row.id} className="border-b border-rule/60 last:border-b-0">
                        <th scope="row" className="px-4 py-2.5 text-left text-[0.8125rem] font-medium text-ink">{row.name}</th>
                        <td className="px-4 py-2.5 text-[0.8125rem] text-ink-2">{row.portfolio}</td>
                        <td className="fig px-4 py-2.5 text-[0.75rem] text-ink-2">{formatArea(projectAreaKm2(row))}</td>
                        <td className="px-4 py-2.5 text-[0.8125rem] text-ink-2">{summary.landcover?.dominant_class ? `${summary.landcover.dominant_class}${summary.landcover.dominant_percentage != null ? ` · ${formatNumber(summary.landcover.dominant_percentage, 0)}%` : ''}` : '—'}</td>
                        <td className="fig px-4 py-2.5 text-[0.75rem] text-ink-2">{summary.rainfall?.series?.length ? `${formatNumber(rain, 0)} mm · ${summary.rainfall.series.length} mo` : '—'}</td>
                        <td className="fig px-4 py-2.5 text-[0.75rem] text-ink-2">{summary.ndvi?.mean != null ? formatNumber(summary.ndvi.mean, 2) : '—'}</td>
                        <td className="px-4 py-2.5 text-[0.8125rem] text-ink-2">{row.last_summary ? 'Read' : 'Draft'}</td>
                        <td className="px-4 py-2.5 text-[0.8125rem]">
                          {row.project_id ? <Link href={`/d/${row.project_id}`} className="link">Open</Link> : <span className="text-ink-3">—</span>}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}

        <div className="mt-4 space-y-7">
          {visibleGroups.map((group) => (
          <div key={group.name} className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-rule/70 pb-2">
              <div className="flex flex-wrap items-baseline gap-2">
                <h2 className="text-lg font-semibold tracking-tight text-ink">{group.name}</h2>
                <span className="text-[0.75rem] text-ink-3">{group.sites} site{group.sites === 1 ? '' : 's'}{group.area != null ? ` · ${formatArea(group.area)}` : ''}</span>
              </div>
              {group.needsReview > 0 && <span className="rounded-full bg-caution/10 px-2 py-0.5 text-[0.625rem] text-caution">{group.needsReview} need review</span>}
            </div>
          {group.rows.map((project: WorkspaceProject) => {
            const area = projectAreaKm2(project);
            const sites = siteCount(project);
            const hasReading = Boolean(project.last_summary && Object.keys(project.last_summary).length > 0);
            const checked = project.last_checked_at || project.updated_at;
            const summary = (project.last_summary ?? {}) as {
              landcover?: { dominant_class?: string; dominant_percentage?: number };
              rainfall?: { series?: Array<{ precip_mm?: number }> };
            };
            const dominantClass = summary.landcover?.dominant_class;
            const dominantPct = summary.landcover?.dominant_percentage;
            const rainSeries = Array.isArray(summary.rainfall?.series) ? summary.rainfall.series ?? [] : [];
            const rainTotal = rainSeries.reduce((acc, m) => acc + (Number(m?.precip_mm) || 0), 0);
            const digest = project.last_digest ?? [];
            const comments = project.comments ?? [];
            const lifecycle = project.review_status === 'needs_review'
              ? { text: 'On watch · needs review', cls: 'bg-caution/10 text-caution' }
              : !hasReading
                ? { text: 'Not read yet', cls: 'bg-void/60 text-ink-3' }
                : project.watch?.enabled
                  ? { text: `Live · checked ${checked.slice(0, 10)}`, cls: 'bg-signal/10 text-signal' }
                  : { text: `Checked ${checked.slice(0, 10)}`, cls: 'bg-void/60 text-ink-3' };
            return (
            <section key={project.id} id={`site-card-${project.id}`} className={`group overflow-hidden rounded-xl border border-rule bg-surface transition hover:border-line-2 ${selectedId === project.id ? 'ring-1 ring-signal' : ''}`}>
              <div className="flex flex-wrap items-start justify-between gap-3 px-4 py-4 sm:px-5">
                <div className="flex min-w-0 items-start gap-3">
                  <SiteFootprint project={project} selected={selectedId === project.id} onSelect={selectProject} />
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="truncate font-semibold text-ink">{project.name}</h2>
                      <span className="rounded-full border border-rule px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">{hasReading ? 'read' : 'draft'}</span>
                      {(project.review_status === 'needs_review' || project.review_status === 'resolved') && (
                        <span className={`rounded-full px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] ${reviewTone(project.review_status)}`}>{project.review_status.replace('_', ' ')}</span>
                      )}
                      <span className={`rounded-full px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] ${lifecycle.cls}`}>{lifecycle.text}</span>
                      {project.quality?.reasons?.length ? (
                        <span title={project.quality?.reasons?.join(' ')} className="rounded-full bg-caution/10 px-2 py-0.5 text-[0.625rem] text-caution">QC</span>
                      ) : null}
                    </div>
                    <p className="mt-1 truncate text-[0.75rem] text-ink-3">
                      {project.portfolio} · v{project.version} · {hasReading ? `updated ${project.updated_at.slice(0, 10)}` : 'boundary saved'} · {project.owner}
                      {project.refresh_status && project.refresh_status !== 'ready' ? ` · ${project.refresh_status}` : ''}
                    </p>
                    <EvidenceBar project={project} />
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Link href={areaHref(project)} className="btn btn-primary h-8 px-3 text-[0.75rem]">
                    {project.review_status === 'needs_review' ? 'Review changes'
                      : !project.last_checked_at ? 'Read now' : 'Open reading'}
                  </Link>
                  <button type="button" onClick={() => void openDashboard(project)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Reviewer page</button>
                  <button type="button" onClick={() => void downloadManifest(project.id)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Manifest</button>
                </div>
              </div>

              <dl className="grid grid-cols-2 gap-px border-y border-rule/70 bg-rule/50 sm:grid-cols-6">
                <div className="bg-surface px-4 py-2.5">
                  <dt className="label text-ink-3">Area</dt>
                  <dd className="fig mt-0.5 text-[0.8125rem] text-ink">{formatArea(area)}</dd>
                </div>
                <div className="bg-surface px-4 py-2.5">
                  <dt className="label text-ink-3">Sites</dt>
                  <dd className="fig mt-0.5 text-[0.8125rem] text-ink">{sites}</dd>
                </div>
                <div className="bg-surface px-4 py-2.5">
                  <dt className="label text-ink-3">Last checked</dt>
                  <dd className="fig mt-0.5 text-[0.8125rem] text-ink">{hasReading ? checked.slice(0, 10) : '—'}</dd>
                </div>
                <div className="bg-surface px-4 py-2.5">
                  <dt className="label text-ink-3">Next check</dt>
                  <dd className="fig mt-0.5 text-[0.8125rem] text-ink">{project.next_check_at ? project.next_check_at.slice(0, 10) : 'on demand'}</dd>
                </div>
                <div className="bg-surface px-4 py-2.5">
                  <dt className="label text-ink-3">Land cover</dt>
                  <dd className="fig mt-0.5 text-[0.8125rem] text-ink">{dominantClass ? `${dominantClass}${dominantPct != null ? ` · ${formatNumber(dominantPct, 0)}%` : ''}` : '—'}</dd>
                </div>
                <div className="bg-surface px-4 py-2.5">
                  <dt className="label text-ink-3">Rainfall</dt>
                  <dd className="fig mt-0.5 text-[0.8125rem] text-ink">{rainSeries.length ? `${formatNumber(rainTotal, 0)} mm · ${rainSeries.length} mo` : '—'}</dd>
                  <RainSparkline project={project} />
                </div>
              </dl>

              <details className="border-t border-rule/60 px-4 sm:px-5">
                <summary className="flex cursor-pointer flex-wrap items-center justify-between gap-2 py-3">
                  <span className="label text-ink-3">Review, watch and notes</span>
                  <span className="fig text-[0.6875rem] text-ink-3">
                    {comments.length} note{comments.length === 1 ? '' : 's'}
                    {digest.length > 0 ? ` · ${digest.length} change${digest.length === 1 ? '' : 's'}` : ''}
                  </span>
                </summary>
                <div className="pb-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <button type="button" onClick={() => void patchProject(project.id, { watch: { enabled: !project.watch?.enabled } })} className="btn btn-ghost h-8 px-3 text-[0.75rem]">
                      {project.watch?.enabled ? 'Stop watching' : 'Watch'}
                    </button>
                    <button type="button" onClick={() => void patchProject(project.id, { review_status: project.review_status === 'resolved' ? 'clear' : 'resolved' })} className="btn btn-ghost h-8 px-3 text-[0.75rem]">
                      {project.review_status === 'resolved' ? 'Reopen' : 'Mark resolved'}
                    </button>
                    <button type="button" onClick={() => void refreshProject(project.id)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">
                      {project.refresh_status === 'running' || project.refresh_status === 'queued' ? 'Checking…' : 'Check now'}
                    </button>
                    <button type="button" onClick={() => void copyReviewerLink(project)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Copy reviewer link</button>
                    <button type="button" onClick={() => void removeProject(project)} className="btn btn-quiet h-8 px-2 text-[0.75rem] text-caution">Remove site</button>
                    <span className="ml-auto text-[0.6875rem] text-ink-3">{project.watch?.email ?? user.email}</span>
                  </div>

                  {digest.length > 0 && (
                    <div className="mt-3 rounded-lg border border-caution/30 bg-caution/5 px-3 py-2.5">
                      <p className="label text-caution">What changed</p>
                      <ul className="mt-1 space-y-1 text-[0.75rem] leading-relaxed text-ink-2">
                        {digest.slice(0, 4).map((line) => <li key={line}>{line}</li>)}
                      </ul>
                    </div>
                  )}

                  <div className="mt-3 grid gap-2 sm:grid-cols-[1fr_auto]">
                    <input
                      value={commentDraft[project.id] ?? ''}
                      onChange={(e) => setCommentDraft((current) => ({ ...current, [project.id]: e.target.value }))}
                      placeholder="Add a note for the review…"
                      className="h-9 rounded-lg border border-rule bg-void/50 px-3 text-sm outline-none focus:border-signal"
                    />
                    <button
                      type="button"
                      className="btn btn-ghost h-9 px-3 text-[0.75rem]"
                      onClick={() => {
                        const comment = commentDraft[project.id]?.trim();
                        if (!comment) return;
                        void patchProject(project.id, { comment });
                        setCommentDraft((current) => ({ ...current, [project.id]: '' }));
                      }}
                    >
                      Add note
                    </button>
                  </div>

                  {comments.length > 0 && (
                    <ul className="mt-3 space-y-2 border-t border-rule/70 pt-3">
                      {comments.slice(-3).map((comment) => (
                        <li key={comment.id} className="border-l-2 border-rule pl-3 text-[0.8125rem] leading-relaxed text-ink-2">
                          <span className="block text-[0.6875rem] text-ink-3">{comment.by} · {comment.at.slice(0, 10)}</span>
                          {comment.text}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </details>
            </section>
            );
          })}
          </div>
          ))}
          {visibleGroups.length === 0 && (
            <p className="rounded-xl border border-dashed border-rule p-8 text-center text-sm text-ink-3">
              {projects.length === 0
                ? 'No sites yet. Upload a polygon above, then open it on the map to attach a reading.'
                : 'Nothing in this filter. Switch back to all sites.'}
            </p>
          )}
        </div>
      </main>
    </div>
  );
}
