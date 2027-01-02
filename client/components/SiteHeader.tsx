'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Menu, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Mark } from '@/components/Mark';

interface SiteHeaderProps {
  /** The organisation plan, when the reader is signed in. */
  plan?: string | null;
  /** Render the sign-out affordance. */
  signedIn?: boolean;
  onSignOut?: () => void;
}

const NAV = [
  { href: '/sample', label: 'Sample packs' },
  { href: '/pricing', label: 'Pricing' },
  { href: '/library', label: 'Library' },
  { href: '/workspace', label: 'Evidence Room' },
];

export function SiteHeader({ plan, signedIn, onSignOut }: SiteHeaderProps) {
  const [open, setOpen] = useState(false);
  const [auto, setAuto] = useState<{ signedIn: boolean; plan: string | null } | null>(null);
  const pathname = usePathname();
  const inWorkspace = Boolean(pathname?.startsWith('/workspace'));

  useEffect(() => setOpen(false), [pathname]);

  useEffect(() => {
    if (signedIn !== undefined) return;
    let active = true;
    const base = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    fetch(`${base}/v1/auth/me`, { credentials: 'include' })
      .then((response) => (response.ok ? response.json() : null))
      .then((data: { user?: { org?: { plan?: string } } } | null) => {
        if (active) setAuto({ signedIn: Boolean(data?.user), plan: data?.user?.org?.plan ?? null });
      })
      .catch(() => { if (active) setAuto({ signedIn: false, plan: null }); });
    return () => { active = false; };
  }, [signedIn, pathname]);

  const effectiveSignedIn = signedIn ?? auto?.signedIn ?? false;
  const effectivePlan = plan ?? auto?.plan ?? null;

  async function handleSignOut() {
    if (onSignOut) { onSignOut(); return; }
    const base = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
    await fetch(`${base}/v1/auth/logout`, { method: 'POST', credentials: 'include' }).catch(() => undefined);
    window.location.reload();
  }

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  const mobileItem = 'hoverline block rounded-lg px-3 py-2.5 text-[0.9375rem] text-ink-2 hover:text-ink';

  return (
    <header
      data-print-hide
      className="site-header sticky top-0 z-[900]"
    >
      <div className="mx-auto flex max-w-[1360px] items-center gap-4 px-5 py-3.5 sm:px-8">
        <Link href={inWorkspace ? '/workspace' : '/'} className="group flex items-baseline gap-2.5" aria-label={inWorkspace ? 'GeoContextualize Evidence Room' : 'GeoContextualize home'}>
          <Mark size={17} className="translate-y-[2px]" />
          <span className="serif text-[1.3rem] leading-none tracking-[-0.02em] text-ink">
            GeoContextualize
          </span>
        </Link>
        {effectivePlan && (
          <span className="hidden rounded-full border border-rule px-2.5 py-0.5 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3 sm:inline">
            {effectivePlan}
          </span>
        )}

        {inWorkspace ? (
          <div className="ml-auto flex items-center gap-1.5">
            {effectivePlan && (
              <span className="hidden rounded-full border border-rule px-2.5 py-0.5 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3 sm:inline">
                {effectivePlan}
              </span>
            )}
            {effectiveSignedIn ? (
              <>
                <Link href="/pricing" className="rounded-full px-3.5 py-2 text-[0.8125rem] text-ink-2 transition hover:bg-raised hover:text-ink">
                  Billing
                </Link>
                <button type="button" onClick={() => void handleSignOut()} className="btn btn-quiet h-9 px-3 text-[0.8125rem]">
                  Sign out
                </button>
              </>
            ) : null}
          </div>
        ) : (
        <nav className="ml-auto hidden items-center gap-0.5 md:flex" aria-label="Main">
          {NAV.map((entry) => (
            <Link
              key={entry.href}
              href={entry.href}
              className={`rounded-full px-3.5 py-2 text-[0.8125rem] transition-colors hover:bg-raised hover:text-ink ${pathname === entry.href ? 'bg-raised text-ink' : 'text-ink-2'}`}
              aria-current={pathname === entry.href ? 'page' : undefined}
            >
              {entry.label}
            </Link>
          ))}
          {effectiveSignedIn ? (
            <button type="button" onClick={() => void handleSignOut()} className="btn btn-quiet h-9 px-3 text-[0.8125rem]">
              Sign out
            </button>
          ) : (
            <Link href="/workspace" className="px-3 py-2 text-[0.8125rem] text-ink-2 transition hover:text-ink">
              Sign in
            </Link>
          )}
          <Button asChild size="sm" className="ml-2 h-9 px-4 text-[0.8125rem]">
            <Link href="/app">Read a boundary</Link>
          </Button>
        </nav>
        )}

        {!inWorkspace && (
          <button
            type="button"
            onClick={() => setOpen((value) => !value)}
            aria-expanded={open}
            aria-controls="site-menu"
            aria-label={open ? 'Close menu' : 'Open menu'}
            className="btn btn-ghost nav-toggle ml-auto h-9 w-9 px-0"
          >
            {open ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        )}
      </div>

      {!inWorkspace && open && (
        <nav id="site-menu" aria-label="Main" className="border-t border-rule bg-void px-4 pb-4 md:hidden">
          {NAV.map((entry) => (
            <Link key={entry.href} href={entry.href} className={mobileItem}>
              {entry.label}
            </Link>
          ))}
          {effectiveSignedIn ? (
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                void handleSignOut();
              }}
              className={`${mobileItem} w-full text-left`}
            >
              Sign out
            </button>
          ) : (
            <Link href="/workspace" className={mobileItem}>
              Sign in
            </Link>
          )}
          <div className="px-1 pt-3">
            <Button asChild size="sm" className="h-10 w-full text-sm">
              <Link href="/app">Read a boundary</Link>
            </Button>
          </div>
        </nav>
      )}
    </header>
  );
}
