'use client';

import dynamic from 'next/dynamic';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, ChevronDown, Download, Leaf, MapPin, ShieldAlert, Upload, Users } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { SparkBars, StackedBar } from '@/components/MiniCharts';
import { useToast } from '@/hooks/use-toast';
import {
  areaOfProject, landcoverSegments, readinessOf, siteMetrics,
  type PortfolioFeature as Feature, type WorkspaceProject,
} from '@/lib/portfolio';

const PortfolioMap = dynamic(() => import('@/components/PortfolioMap'), {
  ssr: false,
  loading: () => <div className="h-full min-h-[380px] w-full animate-pulse bg-surface" />,
});

interface WorkspaceUser {
  id: string; email: string; name?: string | null; role: string;
  org: { id: string; name: string; plan: string; trial_ends?: string | null;
         limits?: { seats: number | null; sites: number | null } | null; trial_expired?: boolean };
}

interface Member { id: string; email: string; name?: string | null; role: string }
interface ApiKey { id: string; name: string; prefix: string; created_at: string; last_used_at?: string | null }
interface PlaceContextGroup {
  label: string;
  count: number;
  within_boundary: number;
  bands: Record<string, number>;
  nearest: Array<{ name?: string | null; distance_km: number }>;
}
interface PlaceContext {
  status: string;
  available: boolean;
  bands_km: number[];
  summary: {
    groups: Record<string, PlaceContextGroup>;
    access: { nearest_major_road?: { class?: string; distance_km?: number } | null; major_road_km_within_5km?: number; major_road_km_within_10km?: number };
  };
  limits?: string[];
  error?: string | null;
}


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
function projectAreaKm2(project: WorkspaceProject): number | null {
  return areaOfProject(project);
}

function siteCount(project: WorkspaceProject): number {
  return project.geojson?.features?.length || 1;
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
  const [placeContexts, setPlaceContexts] = useState<Record<string, PlaceContext>>({});
  const [placeBusy, setPlaceBusy] = useState<string | null>(null);
  const [showCompare, setShowCompare] = useState(false);
  const [newKey, setNewKey] = useState<string | null>(null);
  const [pendingRemove, setPendingRemove] = useState<WorkspaceProject | null>(null);
  const [removeBusy, setRemoveBusy] = useState(false);
  const input = useRef<HTMLInputElement | null>(null);
  const billingAttempted = useRef(false);

  // Errors are shown in place and as a toast, so a rejected action is not a
  // silent one on a long page. The toast is the durable signal; the inline line
  // keeps the message attached to the form that produced it.
  const showError = useCallback((message: string) => {
    setError(message);
    const upgradePath = /upgrade|limit|api keys are available|professional and enterprise/i.test(message);
    toast({
      title: 'That did not go through',
      description: upgradePath ? `${message} See /pricing for plans or /contact to reach us.` : message,
      variant: 'destructive',
    });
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
    if (!selectedId && projects.length > 0) setSelectedId(projects[0].id);
  }, [projects, selectedId]);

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

  async function loadPlaceContext(project: WorkspaceProject) {
    setPlaceBusy(project.id);
    setError(null);
    try {
      const response = await fetch(`${base}/v1/place-context`, {
        method: 'POST', credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ geojson: project.geojson }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not load place context.');
      setPlaceContexts((current) => ({ ...current, [project.id]: body.place_context as PlaceContext }));
    } catch (caught) {
      showError(caught instanceof Error ? caught.message : 'Could not load place context.');
    } finally {
      setPlaceBusy(null);
    }
  }

  async function downloadLocationBrief(project: WorkspaceProject) {
    const context = placeContexts[project.id];
    if (!context || !user) return;
    const response = await fetch(`${base}/v1/reports/brief`, {
      method: 'POST', credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        kind: 'location',
        payload: context,
        brand: { name: user.org.name },
        meta: { prepared_for: user.org.name, title: project.name },
      }),
    });
    if (!response.ok) {
      showError('Could not build the location brief.');
      return;
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const anchorElement = document.createElement('a');
    anchorElement.href = url;
    anchorElement.download = `location-brief-${project.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.pdf`;
    anchorElement.click();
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
    // A short id, not the full GeoJSON: Studio fetches the saved boundary,
    // window, product and reading from the authenticated workspace record.
    const product = project.product
      ?? ((project.last_summary?.rainfall as { product?: string } | undefined)?.product)
      ?? 'chirps';
    const params = new URLSearchParams({ workspace_project: project.id });
    params.set('product', product === 'rainfall' || product === 'chirps' ? product : 'chirps');
    if (project.window_start) params.set('window_start', project.window_start.slice(0, 10));
    if (project.window_end) params.set('window_end', project.window_end.slice(0, 10));
    return `/app?${params.toString()}`;
  }

  async function confirmRemoveProject() {
    const project = pendingRemove;
    if (!project) return;
    setRemoveBusy(true);
    try {
      const response = await fetch(`${base}/v1/workspace/projects/${project.id}`, {
        method: 'DELETE', credentials: 'include',
      });
      if (!response.ok) { showError('Could not remove the site.'); return; }
      setProjects((current) => current.filter((row) => row.id !== project.id));
      setPendingRemove(null);
      toast({ title: 'Site removed', description: `${project.name} was removed from the room.` });
    } finally {
      setRemoveBusy(false);
    }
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
      const area = projectAreaKm2(row);
      const values = [
        row.name, row.portfolio,
        typeof area === 'number' && Number.isFinite(area) ? Math.round(area * 100) / 100 : '',
        summary.landcover?.dominant_class ?? '',
        summary.rainfall?.series?.length ? Math.round(rain) : '',
        summary.ndvi?.mean ?? '',
        isRead(row) ? 'read' : 'draft', row.review_status ?? 'clear',
        (row.last_checked_at ?? (isRead(row) ? row.updated_at : '')).slice(0, 10),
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
        <div className="mx-auto w-full max-w-[1180px] px-5 pb-16 pt-10 sm:px-8 lg:pt-14">
          <header className="mb-8 flex flex-wrap items-end justify-between gap-4 border-b border-rule pb-5">
            <div>
              <p className="label text-signal">The Evidence Room</p>
              <h1 className="display mt-2 max-w-[15ch] text-[2.35rem] leading-[1.04] tracking-[-0.03em] sm:text-[3rem]">
                A baseline that keeps answering.
              </h1>
            </div>
            <p className="max-w-[34ch] text-sm leading-relaxed text-ink-3">
              Named sites, versions, notes and change digests in one shared place your reviewer can follow.
            </p>
          </header>
        <div className="grid w-full gap-6 lg:grid-cols-[420px_minmax(0,1fr)] lg:items-start">
        <div className="rounded-2xl border border-rule bg-surface p-5 sm:p-6">
          <p className="label text-signal">Evidence Room</p>
          <h2 className="serif mt-2 text-[2rem] leading-[1.05] tracking-[-0.02em]">
            {resetToken ? 'Set a new password' : inviteToken ? 'Accept the invitation' : showForgot ? 'Reset your password' : mode === 'login' ? 'Sign in to the room' : 'Create your organisation'}
          </h2>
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
          <div className="flex items-center justify-between border-b border-rule px-5 py-3">
            <span className="label">Room preview</span>
            <span className="fig text-[0.6875rem] text-ink-3">Sample · not live</span>
          </div>
          <div className="p-5 sm:p-6">
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="label">Kenya · Greater Mara</p>
                <h2 className="mt-1 font-display text-[1.8rem] leading-none tracking-[-0.02em] text-ink">Greater Mara</h2>
              </div>
              <span className="fig rounded-full border border-signal/30 bg-signal/[0.06] px-3 py-1 text-[0.6875rem] text-signal">v3</span>
            </div>
            <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1 text-[0.75rem] text-ink-2">
              <span>8,076 km²</span><span>80.3% rangeland</span><span>10.1% land-cover change</span><span>1,003 mm</span>
            </div>

            <div className="mt-6 border-t border-rule pt-4">
              <p className="label">Versions</p>
              <ol className="mt-3 space-y-3">
                <li className="grid grid-cols-[3.5rem_1fr] gap-3 text-sm">
                  <span className="fig text-signal">v3</span>
                  <div><p className="font-medium text-ink">Re-read after boundary clarification</p><p className="text-[0.75rem] text-ink-3">2 fields changed · digest ready</p></div>
                </li>
                <li className="grid grid-cols-[3.5rem_1fr] gap-3 text-sm">
                  <span className="fig text-ink-3">v2</span>
                  <div><p className="text-ink-2">First re-read</p><p className="text-[0.75rem] text-ink-3">Land-cover history updated to 2025</p></div>
                </li>
                <li className="grid grid-cols-[3.5rem_1fr] gap-3 text-sm">
                  <span className="fig text-ink-3">v1</span>
                  <div><p className="text-ink-2">Baseline accepted</p><p className="text-[0.75rem] text-ink-3">Reviewer link shared</p></div>
                </li>
              </ol>
            </div>

            <div className="mt-5 rounded-xl border border-rule bg-void px-4 py-3">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="label">Reviewer link</p>
                  <p className="fig mt-0.5 truncate text-[0.75rem] text-ink-2">geocontextualize.tech/d/greater-mara</p>
                </div>
                <Link href="/sample" className="inline-flex shrink-0 items-center gap-1 text-[0.75rem] font-semibold text-signal underline decoration-signal/30 underline-offset-4 hover:decoration-signal">
                  Open sample
                </Link>
              </div>
            </div>
            <p className="mt-3 text-[0.75rem] leading-relaxed text-ink-3">
              Every version keeps its sources, caveats, reviewer notes and manifest beside it.
            </p>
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

  const selectedProject = projects.find((project) => project.id === selectedId) ?? null;
  const selectedMetrics = selectedProject ? siteMetrics(selectedProject) : null;
  const roomReadiness = projects.length
    ? Math.round(projects.reduce((sum, project) => sum + readinessOf(project).score, 0) / projects.length)
    : null;

  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader plan={user.org.plan} signedIn onSignOut={() => void signOut()} />
      <main className="mx-auto max-w-[1300px] px-5 py-7 sm:px-8">
        <header className="flex flex-col gap-5 border-b border-rule pb-6 lg:flex-row lg:items-end lg:justify-between">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <p className="label text-signal">{user.org.name} · Evidence Room</p>
              <span className="rounded-full border border-rule px-2 py-0.5 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">{user.org.plan}</span>
            </div>
            <h1 className="display mt-2 text-[2.2rem] leading-[1.04] tracking-[-0.03em] text-ink sm:text-[2.75rem]">
              {projects.length > 0 ? 'Your sites' : 'Start with one boundary.'}
            </h1>
            <p className="mt-2 max-w-[62ch] text-sm leading-relaxed text-ink-2">
              {projects.length > 0
                ? `${totalSites} site${totalSites === 1 ? '' : 's'} across ${portfolioCount} group${portfolioCount === 1 ? '' : 's'}. Open a site to see its reading, change digest and reviewer link.`
                : 'Add a boundary and this page becomes your evidence index: baselines, sources, changes and field data.'}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <Link href="/app" className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
              Read a new area <ArrowUpRight className="h-4 w-4" />
            </Link>
            {projects.length > 0 && (
              <button type="button" onClick={() => setShowCompare(true)} className="inline-flex items-center gap-1 text-sm font-semibold text-signal underline decoration-signal/30 underline-offset-4 hover:decoration-signal">
                Compare sites
              </button>
            )}
          </div>
        </header>

        {projects.length > 0 && (
          <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-1 text-[0.75rem] text-ink-3">
            <span><strong className="fig font-medium text-ink">{formatNumber(totalArea, 0)} km²</strong> total area</span>
            <span><strong className="fig font-medium text-ink">{totalSites}</strong> site{totalSites === 1 ? '' : 's'}</span>
            <span><strong className={`fig font-medium ${needsReview ? 'text-caution' : 'text-ink'}`}>{needsReview}</strong> need review</span>
            <span><strong className="fig font-medium text-ink">{watching}</strong> watching</span>
            {user.org.limits && (
              <span className="ml-auto">
                {projects.length} site{projects.length === 1 ? '' : 's'} used{user.org.limits.sites != null ? ` of ${user.org.limits.sites}` : ''}
                {user.org.trial_expired ? ' · trial ended' : ''} · {members.length} seat{members.length === 1 ? '' : 's'} used{user.org.limits.seats != null ? ` of ${user.org.limits.seats}` : ''}
              </span>
            )}
            <button type="button" onClick={downloadPortfolioCsv} className="text-[0.75rem] text-ink-3 underline decoration-rule underline-offset-4 hover:text-ink">
              Export CSV
            </button>
          </div>
        )}

        <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(420px,0.9fr)] lg:items-start">
          {projects.length > 0 ? (
            <div className="min-w-0 lg:sticky lg:top-24">
              <div className="overflow-hidden rounded-2xl border border-rule bg-surface">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule px-4 py-2.5">
                  <p className="label text-ink-3">Portfolio map</p>
                  <p className="text-[0.75rem] text-ink-3">Select a boundary. The matching site opens beside it.</p>
                </div>
                <div className="h-[440px] bg-[#E8E2D3] lg:h-[calc(100vh-11rem)] lg:min-h-[480px]">
                  <PortfolioMap projects={projects} selectedId={selectedId} onSelect={setSelectedId} />
                </div>
              </div>
            </div>
          ) : (
            <div className="min-w-0 rounded-2xl border border-dashed border-rule bg-surface p-8 text-center text-sm text-ink-3">
              Your portfolio map appears here when the first site is added.
            </div>
          )}
          <div className="min-w-0 space-y-5">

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

        <div className="mt-4 space-y-7">
          {visibleGroups.map((group) => (
          <div key={group.name} className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-rule/70 pb-2">
              <div className="flex flex-wrap items-baseline gap-2">
                <h2 className="serif text-[1.55rem] leading-none tracking-[-0.015em] text-ink">{group.name}</h2>
                <span className="text-[0.75rem] text-ink-3">{group.sites} site{group.sites === 1 ? '' : 's'}{group.area != null ? ` · ${formatArea(group.area)}` : ''}</span>
              </div>
              {group.needsReview > 0 && <span className="rounded-full bg-caution/10 px-2 py-0.5 text-[0.625rem] text-caution">{group.needsReview} need review</span>}
            </div>
          {group.rows.map((project: WorkspaceProject) => {
            const area = projectAreaKm2(project);
            const hasReading = Boolean(project.last_summary && Object.keys(project.last_summary).length > 0);
            const checked = project.last_checked_at || project.updated_at;
            const cardMetrics = siteMetrics(project);
            const cardReadiness = readinessOf(project, cardMetrics);
            const cardSegments = landcoverSegments(cardMetrics.landcoverClasses);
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
            <section key={project.id} id={`site-card-${project.id}`} className={`group overflow-hidden rounded-[22px] border border-rule bg-surface transition duration-300 hover:-translate-y-0.5 hover:border-line-2 hover:shadow-[0_28px_50px_-42px_rgba(26,33,29,0.5)] ${selectedId === project.id ? 'ring-1 ring-signal' : ''}`}>
              <div>
                <div className="min-w-0 p-4 sm:p-5">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={() => selectProject(project.id)}
                          aria-pressed={selectedId === project.id}
                          className={`truncate text-left text-[1.05rem] font-semibold tracking-[-0.01em] transition hover:text-signal ${selectedId === project.id ? 'text-signal' : 'text-ink'}`}
                          title="Show this site on the map"
                        >
                          {project.name}
                        </button>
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
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <Link href={areaHref(project)} className="btn btn-primary h-8 px-3 text-[0.75rem]">
                        {project.review_status === 'needs_review' ? 'Review changes'
                          : hasReading ? 'Open reading' : 'Read now'}
                      </Link>
                      <button type="button" onClick={() => void openDashboard(project)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Reviewer page</button>
                      <button type="button" onClick={() => void downloadManifest(project.id)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Manifest</button>
                      <button type="button" onClick={() => void loadPlaceContext(project)} disabled={placeBusy === project.id} className="btn btn-ghost h-8 px-3 text-[0.75rem]">
                        {placeBusy === project.id ? 'Loading places…' : placeContexts[project.id] ? 'Refresh places' : 'Places'}
                      </button>
                    </div>
                  </div>

                  {hasReading ? (
                    <div className="mt-4 grid grid-cols-2 gap-2 xl:grid-cols-4">
                      <div className="rounded-xl border border-rule/80 bg-void/45 px-3 py-2.5">
                        <p className="label text-ink-3">Land cover</p>
                        <p className="mt-1 truncate text-[0.8125rem] font-medium text-ink">
                          {cardMetrics.dominantClass ? `${cardMetrics.dominantClass}${cardMetrics.dominantPct != null ? ` · ${formatNumber(cardMetrics.dominantPct, 0)}%` : ''}` : '—'}
                        </p>
                        <StackedBar segments={cardSegments} height={6} className="mt-2" />
                      </div>
                      <div className="rounded-xl border border-rule/80 bg-void/45 px-3 py-2.5">
                        <p className="label text-ink-3">Rainfall</p>
                        <p className="fig mt-1 text-[0.8125rem] font-medium text-ink">
                          {cardMetrics.rainMonths ? `${formatNumber(cardMetrics.rainTotal, 0)} mm` : '—'}
                          {cardMetrics.rainAnomalyPct != null && (
                            <span className={`ml-1.5 font-sans text-[0.6875rem] font-normal ${Math.abs(cardMetrics.rainAnomalyPct) > 20 ? 'text-caution' : 'text-ink-3'}`}>
                              {cardMetrics.rainAnomalyPct > 0 ? '+' : ''}{formatNumber(cardMetrics.rainAnomalyPct, 1)}%
                            </span>
                          )}
                        </p>
                        <div className="mt-1.5 h-[26px] w-full"><SparkBars values={cardMetrics.rainValues} height={26} width={96} /></div>
                      </div>
                      <div className="rounded-xl border border-rule/80 bg-void/45 px-3 py-2.5">
                        <p className="label text-ink-3">Change · NDVI</p>
                        <p className="fig mt-1 text-[0.8125rem] font-medium text-ink">
                          {cardMetrics.changePct != null ? `${formatNumber(cardMetrics.changePct, 1)}%` : '—'}
                          <span className="ml-1.5 font-sans text-[0.6875rem] font-normal text-ink-3">changed</span>
                        </p>
                        <p className="fig mt-1.5 text-[0.6875rem] text-ink-3">
                          NDVI {cardMetrics.ndviMean != null ? formatNumber(cardMetrics.ndviMean, 2) : '—'}
                          {cardMetrics.ndviAnomalyPct != null ? ` · ${cardMetrics.ndviAnomalyPct > 0 ? '+' : ''}${formatNumber(cardMetrics.ndviAnomalyPct, 1)}%` : ''}
                        </p>
                      </div>
                      <div className="rounded-xl border border-rule/80 bg-void/45 px-3 py-2.5">
                        <p className="label text-ink-3">Observations</p>
                        <p className="fig mt-1 text-[0.8125rem] font-medium text-ink">
                          {cardMetrics.fieldCount} <span className="font-sans text-[0.6875rem] font-normal text-ink-3">field point{cardMetrics.fieldCount === 1 ? '' : 's'}</span>
                        </p>
                        <p className="mt-1.5 truncate text-[0.6875rem] text-ink-3" title={project.field_file_name ?? undefined}>
                          {project.field_file_name || (cardMetrics.fieldCount ? 'attached' : 'none attached')}
                        </p>
                      </div>
                    </div>
                  ) : (
                    <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-dashed border-line-2 bg-void/40 px-4 py-3">
                      <p className="text-[0.8125rem] leading-relaxed text-ink-2">
                        No reading attached yet. Open the boundary to attach a baseline, evidence register and reviewer link.
                      </p>
                      <Link href={areaHref(project)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Read this boundary</Link>
                    </div>
                  )}

                  {placeContexts[project.id] && (
                    <div className="mt-4 rounded-2xl border border-rule bg-void/35 p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <p className="label text-signal">Place context</p>
                          <p className="mt-0.5 text-[0.75rem] text-ink-3">Mapped amenities from Overture Places, release {placeContexts[project.id].available ? 'pinned' : 'unavailable'}; straight-line distances.</p>
                        </div>
                        <div className="flex items-center gap-3">
                          <button type="button" onClick={() => void downloadLocationBrief(project)} disabled={!placeContexts[project.id].available} className="text-[0.75rem] font-semibold text-signal underline decoration-signal/30 underline-offset-4 hover:decoration-signal disabled:opacity-40">
                            Download location brief
                          </button>
                          <button type="button" onClick={() => setPlaceContexts((current) => { const next = { ...current }; delete next[project.id]; return next; })} className="text-[0.75rem] text-ink-3 underline">Hide</button>
                        </div>
                      </div>
                      {placeContexts[project.id].available ? (
                        <>
                          <div className="mt-4 grid gap-x-5 gap-y-3 sm:grid-cols-3 lg:grid-cols-4">
                            {Object.values(placeContexts[project.id].summary.groups).map((group) => (
                              <div key={group.label} className="min-w-0">
                                <p className="label text-ink-3">{group.label}</p>
                                <p className="fig mt-1 text-[1rem] text-ink">
                                  {group.count} <span className="font-sans text-[0.75rem] text-ink-3">mapped · {group.bands?.['5'] ?? 0} within 5 km</span>
                                </p>
                                <p className="mt-0.5 truncate text-[0.75rem] text-ink-3">
                                  {group.nearest?.[0]?.name ? `${group.nearest[0].name} · ${group.nearest[0].distance_km} km` : 'none in window'}
                                </p>
                              </div>
                            ))}
                          </div>
                          <p className="mt-3 border-t border-rule pt-3 text-[0.75rem] text-ink-3">
                            Nearest major road: {placeContexts[project.id]?.summary.access.nearest_major_road
                              ? `${placeContexts[project.id]!.summary.access.nearest_major_road!.distance_km} km (${placeContexts[project.id]!.summary.access.nearest_major_road!.class})`
                              : 'none in window'}.
                            {' '}Mapped places are not every real amenity; coverage varies by category.
                          </p>
                        </>
                      ) : (
                        <p className="mt-3 text-[0.8125rem] text-ink-2">Overture places could not be loaded for this run. The rest of the reading is unaffected.</p>
                      )}
                    </div>
                  )}

                  <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[0.6875rem] text-ink-3">
                    <span>Area <span className="fig text-ink-2">{formatArea(area)}</span></span>
                    <span>Last checked <span className="fig text-ink-2">{hasReading ? checked.slice(0, 10) : '—'}</span></span>
                    <span>Next check <span className="fig text-ink-2">{project.next_check_at ? project.next_check_at.slice(0, 10) : 'on demand'}</span></span>
                    <span>{cardMetrics.fieldCount} observation{cardMetrics.fieldCount === 1 ? '' : 's'} attached</span>
                  </div>
                </div>
              </div>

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
                    <button type="button" onClick={() => setPendingRemove(project)} className="btn btn-quiet h-8 px-2 text-[0.75rem] text-caution">Remove site</button>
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
                ? 'No sites yet. Add a site below or read a boundary in the Studio.'
                : 'Nothing in this filter. Switch back to all sites.'}
            </p>
          )}
        </div>
          </div>
        </div>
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

        <section className="mt-4 rounded-[22px] border border-rule bg-surface p-4 sm:p-5">
          <div className="flex flex-wrap items-end justify-between gap-2">
            <div>
              <p className="label text-signal">Add sites</p>
              <p className="mt-1 text-[0.8125rem] text-ink-2">Upload a GeoJSON file with one or more boundaries. The room turns them into sites you can read, rank and share.</p>
            </div>
            <span className="rounded-full border border-rule px-2.5 py-1 font-mono text-[0.625rem] uppercase tracking-[0.08em] text-ink-3">GeoJSON · .json</span>
          </div>
          <form onSubmit={createProject} className="mt-4 grid gap-2 md:grid-cols-[1.1fr_1fr_auto_auto]">
            <input value={projectName} onChange={(e) => setProjectName(e.target.value)} placeholder="Site name" className="h-10 rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none placeholder:text-ink-3 focus:border-signal" />
            <input value={portfolio} onChange={(e) => setPortfolio(e.target.value)} placeholder="Portfolio" className="h-10 rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none placeholder:text-ink-3 focus:border-signal" />
            <input ref={input} type="file" accept=".geojson,.json" className="hidden" onChange={(event) => { const file = event.target.files?.[0]; if (file) void onSite(file); }} />
            <button type="button" onClick={() => input.current?.click()} className="btn btn-ghost h-10 px-3 text-[0.8125rem]">
              <Upload className="h-3.5 w-3.5" />
              {site ? `${site.features.length} site${site.features.length === 1 ? '' : 's'} · ${site.label}` : 'Choose portfolio'}
            </button>
            <button type="submit" disabled={busy || !site} className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">Add portfolio</button>
          </form>
        </section>

      </main>
      {showCompare && (
        <div className="fixed inset-0 z-[950] flex items-end justify-center bg-ink/45 p-4 backdrop-blur-sm sm:items-center" role="presentation" onClick={() => setShowCompare(false)}>
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="compare-sites-title"
            className="max-h-[86vh] w-full max-w-5xl overflow-auto rounded-2xl border border-rule bg-surface shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4 border-b border-rule px-5 py-4">
              <div>
                <p className="label text-signal">Investment committee file</p>
                <h2 id="compare-sites-title" className="display mt-1 text-[1.8rem] leading-none tracking-[-0.03em] text-ink">Compare sites</h2>
                <p className="mt-1 text-[0.8125rem] text-ink-2">Same evidence standard across the portfolio — no score.</p>
              </div>
              <button type="button" onClick={() => setShowCompare(false)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Close</button>
            </div>
            <div className="overflow-x-auto p-5">
              <table className="w-full min-w-[860px] text-left text-sm">
                <thead>
                  <tr className="border-b border-rule text-ink-3">
                    <th className="px-3 py-2 font-medium">Site</th>
                    <th className="px-3 py-2 font-medium">Portfolio</th>
                    <th className="px-3 py-2 text-right font-medium">Area (ha)</th>
                    <th className="px-3 py-2 font-medium">Dominant cover</th>
                    <th className="px-3 py-2 text-right font-medium">NDVI</th>
                    <th className="px-3 py-2 text-right font-medium">Rainfall (mm)</th>
                    <th className="px-3 py-2 font-medium">Review</th>
                    <th className="px-3 py-2 text-right font-medium">Version</th>
                  </tr>
                </thead>
                <tbody>
                  {projects.map((project) => {
                    const metrics = siteMetrics(project);
                    return (
                      <tr key={project.id} className="border-b border-rule/60 last:border-0">
                        <td className="px-3 py-2.5 font-medium text-ink">{project.name}</td>
                        <td className="px-3 py-2.5 text-ink-2">{project.portfolio || '—'}</td>
                        <td className="px-3 py-2.5 text-right tabular-nums">{metrics.areaKm2 != null ? formatNumber(metrics.areaKm2 * 100, 0) : '—'}</td>
                        <td className="px-3 py-2.5">{metrics.dominantClass ? `${metrics.dominantClass} (${metrics.dominantPct ?? '—'}%)` : '—'}</td>
                        <td className="px-3 py-2.5 text-right tabular-nums">{metrics.ndviMean != null ? metrics.ndviMean.toFixed(2) : '—'}</td>
                        <td className="px-3 py-2.5 text-right tabular-nums">{metrics.rainMonths ? formatNumber(metrics.rainTotal, 0) : '—'}</td>
                        <td className="px-3 py-2.5">{project.review_status || (metrics.hasReading ? 'read' : 'not read')}</td>
                        <td className="px-3 py-2.5 text-right tabular-nums">{project.version ?? '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
      {pendingRemove && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink/45 px-4" role="presentation" onClick={() => { if (!removeBusy) setPendingRemove(null); }}>
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="remove-site-title"
            className="w-full max-w-[440px] rounded-2xl border border-rule bg-surface p-6 shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <p className="label text-caution">Remove site</p>
            <h2 id="remove-site-title" className="serif mt-2 text-[1.6rem] leading-[1.08] tracking-[-0.02em] text-ink">
              Remove {pendingRemove.name}?
            </h2>
            <p className="mt-2 text-[0.8125rem] leading-relaxed text-ink-2">
              This removes the site from the Evidence Room and disables its reviewer link. The saved reading and versions cannot be recovered here.
            </p>
            <div className="mt-5 flex flex-wrap justify-end gap-2">
              <button type="button" onClick={() => setPendingRemove(null)} disabled={removeBusy} className="btn btn-ghost h-9 px-4 text-[0.8125rem]">
                Keep site
              </button>
              <button type="button" onClick={() => void confirmRemoveProject()} disabled={removeBusy} className="btn h-9 px-4 text-[0.8125rem] font-semibold text-[#FFFFFF]" style={{ backgroundColor: 'var(--bare)' }}>
                {removeBusy ? 'Removing…' : 'Remove site'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
