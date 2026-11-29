'use client';

import Link from 'next/link';
import { useEffect, useMemo, useRef, useState } from 'react';

interface WorkspaceUser {
  id: string; email: string; name?: string | null; role: string;
  org: { id: string; name: string; plan: string; trial_ends?: string | null };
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
}

const TOKEN_KEY = 'geocontext_workspace_token';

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
  const [site, setSite] = useState<{ geojson: unknown; label: string } | null>(null);
  const [commentDraft, setCommentDraft] = useState<Record<string, string>>({});
  const input = useRef<HTMLInputElement | null>(null);

  const base = useMemo(() => (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, ''), []);
  const authHeaders = useMemo<Record<string, string>>(() => token ? { Authorization: `Bearer ${token}` } : ({} as Record<string, string>), [token]);

  useEffect(() => {
    const stored = localStorage.getItem(TOKEN_KEY);
    if (stored) setToken(stored);
  }, []);

  useEffect(() => {
    if (!token) { setUser(null); setProjects([]); return; }
    let cancelled = false;
    (async () => {
      try {
        const me = await fetch(`${base}/v1/auth/me`, { headers: { Authorization: `Bearer ${token}` } });
        if (!me.ok) throw new Error('Session expired. Sign in again.');
        const meBody = await me.json();
        if (cancelled) return;
        setUser(meBody.user);
        const list = await fetch(`${base}/v1/workspace/projects`, { headers: { Authorization: `Bearer ${token}` } });
        const listBody = await list.json();
        if (!cancelled) setProjects(listBody.projects ?? []);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Could not load the workspace.');
          localStorage.removeItem(TOKEN_KEY);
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
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(mode === 'login'
          ? { email, password }
          : { email, password, name, org_name: orgName }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not sign in.');
      localStorage.setItem(TOKEN_KEY, body.token);
      setToken(body.token);
      setUser(body.user);
      setPassword('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not sign in.');
    } finally { setBusy(false); }
  }

  async function onSite(file: File) {
    setError(null);
    try {
      const parsed = JSON.parse(await file.text());
      const geometry = parsed?.type === 'Feature' ? parsed.geometry
        : parsed?.type === 'FeatureCollection' ? parsed.features?.[0]?.geometry
          : parsed?.type ? parsed : null;
      if (!geometry) throw new Error('Upload a GeoJSON polygon or a feature with a polygon.');
      setSite({ geojson: { type: 'Feature', properties: {}, geometry }, label: file.name });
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
      const response = await fetch(`${base}/v1/workspace/projects`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify({
          name: projectName || 'Untitled site', portfolio,
          geojson: site.geojson,
          window_start: iso(start), window_end: iso(end),
          datasets: ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'],
        }),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(body?.detail || 'Could not create the site.');
      setProjects((current) => [body.project, ...current]);
      setProjectName(''); setSite(null);
    } catch (err) { setError(err instanceof Error ? err.message : 'Could not create the site.'); }
    finally { setBusy(false); }
  }

  async function patchProject(id: string, patch: Record<string, unknown>) {
    const response = await fetch(`${base}/v1/workspace/projects/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json', ...authHeaders },
      body: JSON.stringify(patch),
    });
    const body = await response.json().catch(() => null);
    if (!response.ok) { setError(body?.detail || 'Could not update the site.'); return; }
    setProjects((current) => current.map((row) => row.id === id ? body.project : row));
  }

  function areaHref(project: WorkspaceProject) {
    const geometry = (project.geojson as { geometry?: unknown; coordinates?: unknown })?.geometry
      ?? project.geojson;
    return `/?area=${encodeURIComponent(JSON.stringify(geometry))}&workspace_project=${project.id}`;
  }

  if (!user) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-void px-5 py-12 text-ink">
        <div className="w-full max-w-[460px] rounded-2xl border border-rule bg-surface p-6">
          <Link href="/" className="text-sm font-semibold">GeoContextualize</Link>
          <p className="label mt-8 text-signal">Workspace</p>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight">
            {mode === 'login' ? 'Sign in to your workspace' : 'Create your organisation'}
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-ink-3">
            Named sites, versions, notes and watches. Reading the map stays free.
          </p>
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
          <Link href="/" className="btn btn-primary h-8 px-3 text-[0.8125rem]">Open the map</Link>
          <button type="button" onClick={() => { localStorage.removeItem(TOKEN_KEY); setToken(null); }} className="text-[0.75rem] text-ink-3 underline">Sign out</button>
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
          <p className="label text-ink-3">Add a site</p>
          <form onSubmit={createProject} className="mt-3 grid gap-2 md:grid-cols-[1.1fr_1fr_auto_auto]">
            <input value={projectName} onChange={(e) => setProjectName(e.target.value)} placeholder="Site name" className="h-9 rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
            <input value={portfolio} onChange={(e) => setPortfolio(e.target.value)} placeholder="Portfolio" className="h-9 rounded-lg border border-rule bg-void/60 px-3 text-sm outline-none focus:border-signal" />
            <input ref={input} type="file" accept=".geojson,.json" className="hidden" onChange={(event) => { const file = event.target.files?.[0]; if (file) void onSite(file); }} />
            <button type="button" onClick={() => input.current?.click()} className="btn btn-ghost h-9 px-3 text-[0.8125rem]">{site?.label ?? 'Choose polygon'}</button>
            <button type="submit" disabled={busy || !site} className="btn btn-primary h-9 px-4 text-[0.8125rem]">Add site</button>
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
                    {project.watch?.enabled && <span className="rounded-full bg-signal/10 px-2 py-0.5 text-[0.625rem] text-signal">watching</span>}
                  </div>
                  <p className="mt-1 text-[0.75rem] text-ink-3">
                    {project.portfolio} · v{project.version} · updated {project.updated_at.slice(0, 10)} · {project.owner}
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Link href={areaHref(project)} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Open in map</Link>
                  {project.project_id && <Link href={`/d/${project.project_id}`} className="btn btn-ghost h-8 px-3 text-[0.75rem]">Open dashboard</Link>}
                  <button type="button" onClick={() => void patchProject(project.id, { watch: { enabled: !project.watch?.enabled } })} className="btn btn-ghost h-8 px-3 text-[0.75rem]">
                    {project.watch?.enabled ? 'Stop watching' : 'Watch'}
                  </button>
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
