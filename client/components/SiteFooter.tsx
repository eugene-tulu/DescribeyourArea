import Link from 'next/link';
import { Mark } from '@/components/Mark';

const COLUMNS = [
  {
    heading: 'The product',
    links: [
      { href: '/app', label: 'Read a boundary' },
      { href: '/sample', label: 'Sample packs' },
      { href: '/pricing', label: 'Pricing' },
      { href: '/pitch', label: 'Pitch it without us' },
    ],
  },
  {
    heading: 'Learn',
    links: [
      { href: '/library', label: 'Library' },
      { href: '/lead-magnet/reviewer-baseline-checklist.pdf', label: "Reviewer's checklist (PDF)", external: true },
      { href: '/methodology', label: 'Methodology & limits' },
      { href: '/sources', label: 'Sources & licences' },
      { href: '/glossary', label: 'Glossary' },
      { href: '/faq', label: 'FAQ' },
    ],
  },
  {
    heading: 'The room',
    links: [
      { href: '/workspace', label: 'Evidence Room' },
      { href: '/about', label: 'About' },
      { href: '/contact', label: 'Contact' },
    ],
  },
];

export function SiteFooter() {
  return (
    <footer className="border-t border-rule bg-void">
      <div className="mx-auto max-w-[1360px] px-5 py-12 sm:px-8">
        <div className="grid gap-10 md:grid-cols-[1.2fr_0.7fr_0.8fr_0.6fr]">
          <div>
            <Link href="/" className="inline-flex items-baseline gap-2.5" aria-label="GeoContextualize home">
              <Mark size={16} />
              <span className="serif text-[1.35rem] leading-none tracking-[-0.02em] text-ink">GeoContextualize</span>
            </Link>
            <p className="mt-4 max-w-[38ch] text-sm leading-relaxed text-ink-2">
              Reviewer-ready baseline evidence, and a room that keeps it answerable.
            </p>
            <p className="mt-5 font-mono text-[0.6875rem] uppercase tracking-[0.1em] text-ink-3">
              Evidence, not a verdict.
            </p>
          </div>
          {COLUMNS.map((column) => (
            <div key={column.heading}>
              <p className="label">{column.heading}</p>
              <ul className="mt-4 space-y-2.5">
                {column.links.map((entry) => (
                  <li key={entry.href}>
                    {'external' in entry && entry.external ? (
                      <a
                        href={entry.href}
                        target="_blank"
                        rel="noreferrer"
                        className="text-sm text-ink-2 transition hover:text-ink"
                      >
                        {entry.label}
                      </a>
                    ) : (
                      <Link href={entry.href} className="text-sm text-ink-2 transition hover:text-ink">
                        {entry.label}
                      </Link>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <div className="mt-10 flex flex-wrap items-center justify-between gap-3 border-t border-rule pt-5 font-mono text-[0.6875rem] leading-relaxed text-ink-3">
          <span>Public data: Copernicus DEM GLO-30 · Esri 10 m Land Cover · MODIS / Landsat / Sentinel-2 · CHIRPS v3.0 / ERA5 (CC-BY-4.0) · <Link href="/sources" className="underline underline-offset-2 hover:text-ink">Sources &amp; licences</Link></span>
          <span className="flex flex-wrap items-center gap-3">
            <Link href="/privacy" className="hover:text-ink">Privacy</Link>
            <Link href="/terms" className="hover:text-ink">Terms</Link>
            <span>© {new Date().getFullYear()} GeoContextualize</span>
          </span>
        </div>
      </div>
    </footer>
  );
}
