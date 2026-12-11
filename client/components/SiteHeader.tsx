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
  { href: '/app', label: 'Product' },
  { href: '/sample', label: 'Sample' },
  { href: '/pricing', label: 'Pricing' },
  { href: '/workspace', label: 'Workspace' },
  { href: '/api/docs', label: 'API', external: true },
];

export function SiteHeader({ plan, signedIn = false, onSignOut }: SiteHeaderProps) {
  const [open, setOpen] = useState(false);
  const pathname = usePathname();

  useEffect(() => setOpen(false), [pathname]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  const item = 'hoverline block rounded-lg px-3 py-2 text-[0.875rem] text-ink-2 hover:text-ink';

  return (
    <header
      data-print-hide
      className="sticky top-0 z-[900] border-b border-rule/60 bg-void/85 backdrop-blur-xl"
    >
      <div className="mx-auto flex max-w-[1440px] items-center gap-3 px-5 py-3 sm:px-8">
        <Link href="/" className="flex items-center gap-2.5" aria-label="GeoContextualize home">
          <Mark size={18} />
          <span className="text-sm font-semibold tracking-tight text-ink">GeoContextualize</span>
        </Link>
        {plan && (
          <span className="hidden rounded-full border border-rule px-2 py-0.5 text-[0.6875rem] text-ink-3 sm:inline">
            {plan}
          </span>
        )}

        <nav className="ml-auto hidden items-center gap-1 md:flex" aria-label="Main">
          {NAV.map((entry) =>
            entry.external ? (
              <a
                key={entry.href}
                href={entry.href}
                target="_blank"
                rel="noreferrer"
                className="px-3 py-2 text-[0.8125rem] text-ink-2 transition hover:text-ink"
              >
                {entry.label}
              </a>
            ) : (
              <Link
                key={entry.href}
                href={entry.href}
                className="px-3 py-2 text-[0.8125rem] text-ink-2 transition hover:text-ink"
                aria-current={pathname === entry.href ? 'page' : undefined}
              >
                {entry.label}
              </Link>
            ),
          )}
          {signedIn && onSignOut ? (
            <button type="button" onClick={onSignOut} className="btn btn-quiet h-8 px-3 text-[0.8125rem]">
              Sign out
            </button>
          ) : null}
          {!signedIn && (
            <Link href="/workspace" className="hidden px-2 py-2 text-[0.8125rem] text-ink-2 transition hover:text-ink sm:block">Sign in</Link>
          )}
          <Button asChild size="sm" className="ml-1">
            <Link href="/app">Read an area</Link>
          </Button>
        </nav>

        <button
          type="button"
          onClick={() => setOpen((value) => !value)}
          aria-expanded={open}
          aria-controls="site-menu"
          aria-label={open ? 'Close menu' : 'Open menu'}
          className="btn btn-ghost nav-toggle ml-auto h-9 w-9 px-0 md:hidden"
        >
          {open ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
        </button>
      </div>

      {open && (
        <nav id="site-menu" aria-label="Main" className="border-t border-rule px-3 pb-3 md:hidden">
          {NAV.map((entry) =>
            entry.external ? (
              <a
                key={entry.href}
                href={entry.href}
                target="_blank"
                rel="noreferrer"
                className={item}
              >
                {entry.label}
              </a>
            ) : (
              <Link key={entry.href} href={entry.href} className={item}>
                {entry.label}
              </Link>
            ),
          )}
          {signedIn && onSignOut ? (
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onSignOut();
              }}
              className={`${item} w-full text-left`}
            >
              Sign out
            </button>
          ) : null}
          <div className="px-1 pt-2">
            <Button asChild size="sm" className="w-full">
              <Link href="/app">Read an area</Link>
            </Button>
          </div>
        </nav>
      )}
    </header>
  );
}
