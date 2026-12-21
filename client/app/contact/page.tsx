import Link from 'next/link';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { ContactForm } from '@/components/ContactForm';
import { pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Contact',
  description: 'Tell us the boundary, window, deadline and who will read the evidence. We reply with scope, a sample pack and whether a Baseline Pack can answer it.',
  path: '/contact',
  ogTitle: 'Contact GeoContextualize',
  ogDescription: 'Boundary, window, deadline and reviewer. We reply with scope and whether a Baseline Pack fits.',
  ogKicker: 'Contact',
});

export default function ContactPage() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader />
      <main className="mx-auto grid max-w-[1100px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[0.85fr_1.15fr]">
        <div>
          <p className="label text-signal">Contact</p>
          <h1 className="display display-lg mt-4 text-ink">Tell us what the <span className="mark">reviewer</span> needs.</h1>
          <p className="lede mt-5">
            The boundary, the window, the deadline and who will read it. We will reply with scope,
            a sample pack and whether a Baseline Pack can answer it.
          </p>
          <p className="mt-6 text-[0.875rem] leading-relaxed text-ink-2">
            For enterprise portfolios, consultancies and multi-site programmes, use the same form and
            mention the number of sites. See <Link href="/pricing" className="link">pricing</Link> for
            the current offer.
          </p>
        </div>
        <ContactForm />
      </main>
      <SiteFooter />
    </div>
  );
}
