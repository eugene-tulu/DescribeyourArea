'use client';

import Link from 'next/link';
import { useEffect, useMemo, useRef, useState } from 'react';

interface WorkspaceUser {
  id: string; email: string; name?: string | null; role: string;
  org: { id: string; name: string; plan: string; trial_ends?: string | null };
}

interface Feature {
  type: 'Feature';
  properties?: Record<string, unknown>;
  geometry: unknown;
}

interface WorkspaceProject {
  id: string; name: string; portfolio: string; status: string;
  version: number; updated_at: string; created_at: string; owner: string;
  geojson: { type?: string; geometry?: unknown; coordinates?: unknown };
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
}

interface Member { id: string; email: string; name?: string | null; role: string }
interface ApiKey { id: string; name: string; prefix: string; created_at: string; last_used_at?: string | null }


function iso(date: Date) { return date.toISOString().slice(0, 10); }

export default function WorkspacePage() {
  const [token, setToken] = useState<string | null>(null);
  const [user, setUser] = useState<WorkspaceUser | null>(null);
  const [projects, setProjects] = useState<WorkspaceProject[]>([]);
  const [mode, setMode] = useState<'login' | 'register'>('login');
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
  const [newKey, setNewKey] = useState<string | null>(null);
  const input = useRef<HTMLInputElement | null>(null);

  const base = useMemo(() => (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, ''), []);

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
    const invite = new URLSearchParams(window.location.search).get('invite');
    if (invite) setInviteToken(invite);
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
          setError(err instanceof Error ? err.message : 'Could not load the workspace.');
          setToken(null);
        }
      }
    })();
    return () => { cancelled = true; };
  }, [token, base]);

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
      setError(err instanceof Error ? err.message : 'Could not sign in.');
    } finally { setBusy(false); }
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
    } catch (err) { setError(err instanceof Error ? err.message : 'Could not accept the invitation.'); }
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
    } catch (err) { setError(err instanceof Error ? err.message : 'Could not create the invitation.'); }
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
    } catch (err) { setError(err instanceof Error ? err.message : 'Could not read that file.'); }
  }

  async function createProject(event: React.FormEvent) {
    event.preventDefault();
    if (!site) { setError('Choose a site polygon first.'); return; }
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
        setError(`${body.rejected.length} site(s) were rejected: ${body.rejected[0].reasons?.join(' ')}`);
      }
      setProjectName(''); setSite(null);
    } catch (err) { setError(err instanceof Error ? err.message : 'Could not create the site.'); }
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
    if (!response.ok) { setError(body?.detail || 'Could not update the site.'); return; }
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
    if (!response.ok) { setError(body?.detail || 'Could not create the API key.'); return; }
    setNewKey(body.key.key);
    setApiKeys((current) => [...current, body.key]);
  }

  async function revokeApiKey(id: string) {
    const response = await fetch(`${base}/v1/workspace/api-keys/${id}`, { method: 'DELETE', credentials: 'include' });
    if (response.ok) setApiKeys((current) => current.filter((key) => key.id !== id));
  }

  async function downloadManifest(id: string) {
    const response = await fetch(`${base}/v1/workspace/projects/${id}/manifest`, { credentials: 'include' });
    const body = await response.json().catch(() => null);
    if (!response.ok) { setError(body?.detail || 'Could not build the manifest.'); return; }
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
    if (!response.ok) { setError(body?.detail || 'Could not start the refresh.'); return; }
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
    return `/app?area=${encodeURIComponent(JSON.stringify(geometry))}&workspace_project=${project.id}`;
  }

  if (!user) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-void px-5 py-12 text-ink">
        <div className="w-full max-w-[460px] rounded-2xl border border-rule bg-surface p-6">
          <Link href="/" className="text-sm font-semibold">GeoContextualize</Link>
          <p className="label mt-8 text-signal">Workspace</p>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight">
            {inviteToken ? 'Accept the invitation' : mode === 'login' ? 'Sign in to your workspace' : 'Create your organisation'}
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-ink-3">
            {inviteToken ? 'Set a password to join your team.' : 'Named sites, versions, notes and watches. Reading the map stays free.'}
          </p>
          {inviteToken ? (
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
            {error && <p className="text-[0.8125rem] text-bare">{error}</p>}
            <button type="submit" disabled={busy} className="btn btn-primary h-10 w-full">
              {busy ? 'Working…' : mode === 'login' ? 'Sign in' : 'Create workspace'}
            </button>
          </form>
          <button type="button" onClick={() => setMode(mode === 'login' ? 'register' : 'login')} className="mt-4 text-[0.8125rem] text-ink-3 underline">
            {mode === 'login' ? 'Create an organisation' : 'I already have an account'}
          </button>
          </>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-void text-ink">
      <header className="sticky top-0 z-50 border-b border-rule/60 bg-void/90 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1300px] flex-wrap items-center gap-3 px-5 py-3 sm:px-8">
          <Link href="/" className="text-sm font-semibold">GeoContextualize</Link>
          <span className="rounded-full border border-rule px-2 py-0.5 text-[0.6875rem] text-ink-3">{user.org.plan}</span>
          <a href="/api/docs" target="_blank" rel="noreferrer" className="btn btn-ghost ml-auto h-8 px-3 text-[0.8125rem]">API</a>
          <Link href="/portfolio" className="btn btn-ghost h-8 px-3 text-[0.8125rem]">Portfolio</Link>
          <Link href="/app" className="btn btn-primary h-8 px-3 text-[0.8125rem]">Open the map</Link>
          <button type="button" onClick={() => void signOut()} className="text-[0.75rem] text-ink-3 underline">Sign out</button>
        </div>
      </header>
      <main className="mx-auto max-w-[1300px] px-5 py-9 sm:px-8">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="label text-signal">{user.org.name}</p>
            <h1 className="display display-md mt-1">Workspace</h1>
            <p className="mt-2 text-sm text-ink-3">{projects.length} sites · {user.role} · {user.email}</p>
          </div>
        </div>

        {error && <p className="mt-4 rounded-lg border border-stressed/40 bg-stressed/10 p-3 text-sm text-stressed">{error}</p>}

        <section className="mt-8 rounded-xl border border-rule bg-surface p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="label text-ink-3">Team</p>
            <span className="text-[0.75rem] text-ink-3">{members.length} member{members.length === 1 ? '' : 's'}</span>
          </div>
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
        </section>

        <section className="mt-4 rounded-xl border border-rule bg-surface p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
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
        </section>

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

        <div className="mt-6 space-y-3">
          {projects.map((project) => (
            <section key={project.id} className="rounded-xl border border-rule bg-surface p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-semibold text-ink">{project.name}</h2>
                    <span className="rounded-full border border-rule px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">{project.status}</span>
                    <span className={`rounded-full px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.1em] ${
                      project.review_status === 'needs_review' ? 'bg-caution/10 text-caution'
                        : project.review_status === 'resolved' ? 'bg-signal/10 text-signal' : 'bg-surface text-ink-3'
                    }`}>{project.review_status ?? 'clear'}</span>
                    {project.watch?.enabled && <span className="rounded-full bg-signal/10 px-2 py-0.5 text-[0.625rem] text-signal">watching</span>}
                    {project.quality?.reasons?.length ? (
                      <span title={project.quality?.reasons?.join(' ')} className="rounded-full bg-caution/10 px-2 py-0.5 text-[0.625rem] text-caution">QC</span>
                    ) : null}
                  </div>
                  <p className="mt-1 text-[0.75rem] text-ink-3">
                    {project.portfolio} · v{project.version} · updated {project.updated_at.slice(0, 10)} · {project.owner}
                    {project.last_checked_at ? ` · checked ${project.last_checked_at.slice(0, 10)}` : ''}
                    {project.refresh_status && project.refresh_status !== 'ready' ? ` · ${project.refresh_status}` : ''}
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Link href={areaHref(project)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Open in map</Link>
                  {project.project_id && <Link href={`/d/${project.project_id}`} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Open dashboard</Link>}
                  <button type="button" onClick={() => void patchProject(project.id, { watch: { enabled: !project.watch?.enabled } })} className="btn btn-ghost h-8 px-3 text-[0.75rem]">
                    {project.watch?.enabled ? 'Stop watching' : 'Watch'}
                  </button>
                  <button type="button" onClick={() => void patchProject(project.id, { review_status: project.review_status === 'resolved' ? 'clear' : 'resolved' })} className="btn btn-ghost h-8 px-3 text-[0.75rem]">
                    {project.review_status === 'resolved' ? 'Reopen' : 'Resolve'}
                  </button>
                  <button type="button" onClick={() => void refreshProject(project.id)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">
                    {project.refresh_status === 'running' || project.refresh_status === 'queued' ? 'Checking…' : 'Check now'}
                  </button>
                  <button type="button" onClick={() => void downloadManifest(project.id)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Manifest</button>
                </div>
              </div>
              <div className="mt-3 grid gap-2 md:grid-cols-[1fr_auto]">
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
              {(project.last_digest?.length ?? 0) > 0 && (
                <ul className="mt-3 space-y-1 border-t border-rule/70 pt-3 text-[0.75rem] text-caution">
                  {project.last_digest?.slice(0, 4).map((line) => <li key={line}>· {line}</li>)}
                </ul>
              )}
              {(project.comments?.length ?? 0) > 0 && (
                <ul className="mt-3 space-y-1.5 border-t border-rule/70 pt-3 text-[0.8125rem] text-ink-2">
                  {project.comments?.slice(-3).map((comment) => (
                    <li key={comment.id}><span className="text-ink-3">{comment.by} · {comment.at.slice(0, 10)}</span> — {comment.text}</li>
                  ))}
                </ul>
              )}
            </section>
          ))}
          {projects.length === 0 && (
            <p className="rounded-xl border border-dashed border-rule p-8 text-center text-sm text-ink-3">
              No sites yet. Upload a polygon above, then open it on the map to attach a reading.
            </p>
          )}
        </div>
      </main>
    </div>
  );
}
