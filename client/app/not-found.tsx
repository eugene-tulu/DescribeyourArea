import Link from 'next/link';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';

export const metadata = {
  title: 'Page not found',
  robots: { index: false, follow: false },
};

export default function NotFound() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader />
      <main className="relative z-10 mx-auto max-w-[900px] px-5 py-20 sm:px-8 sm:py-28">
        <p className="label text-signal">404 · Not found</p>
        <h1 className="display display-lg mt-5 max-w-[12ch] text-ink">
          That page is not <span className="mark">here.</span>
        </h1>
        <p className="lede mt-5 max-w-[58ch]">
          The link may be old or mistyped. These are the pages people usually want:
        </p>
        <ul className="mt-8 grid gap-3 sm:grid-cols-2">
          {[
            ['/', 'Home'],
            ['/sample', 'Sample packs — three real readings'],
            ['/library', 'Library — free field guides'],
            ['/pricing', 'Pricing'],
            ['/methodology', 'Methodology & limits'],
            ['/sources', 'Sources & licences'],
            ['/faq', 'FAQ'],
            ['/contact', 'Contact'],
          ].map(([href, label]) => (
            <li key={href}>
              <Link href={href} className="block rounded-2xl border border-rule bg-surface p-4 text-[0.9375rem] font-medium text-ink transition hover:border-line-2">
                {label}
              </Link>
            </li>
          ))}
        </ul>
      </main>
      <SiteFooter />
    </div>
  );
}
