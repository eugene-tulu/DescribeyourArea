import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Terms of use',
  description: 'Terms of use for GeoContextualize: source-traced baseline and change evidence, decision-support only, not certification, legal advice or independent assurance.',
  path: '/terms',
  ogTitle: 'Terms of use · GeoContextualize',
  ogDescription: 'Terms of use for GeoContextualize: source-traced baseline and change evidence, decision-support only, not certification, legal advice or independent assurance.',
  ogKicker: 'Terms of use',
});

export default function TermsPage() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader />
      <main className="mx-auto max-w-[860px] px-5 py-14 sm:px-8 sm:py-20">
        <p className="label text-signal">Terms of use</p>
        <h1 className="display display-lg mt-4 text-ink">Evidence, not a verdict.</h1>
        <div className="prose-measure mt-8 space-y-5 text-[0.9375rem] leading-relaxed text-ink-2">
          <p>
            GeoContextualize produces source-traced baseline and change evidence from public
            geospatial datasets and the field observations you attach. It is a decision-support file.
            It is not a certification, a compliance verdict, a legal opinion, a valuation, a substitute
            for field verification, or independent assurance.
          </p>
          <p>
            <strong>Your responsibility.</strong> Check the boundary, window and field data you submit;
            read the limits and caveats in the pack; and confirm that the sources fit your reviewer&apos;s
            requirements. Confidence grades describe fit for the stated sources and window — not a
            guarantee that a verifier, lender or regulator will accept the evidence.
          </p>
          <p>
            <strong>Public data and availability.</strong> Upstream datasets can change, lag, or be
            unavailable. A reading records the source, date and limits it used, and says what is
            missing. We work to keep readings reproducible through the manifest and the stored
            snapshot, but we do not warrant uninterrupted availability of third-party data services.
          </p>
          <p>
            <strong>Accounts and fair use.</strong> Keep your sign-in details private. Do not attempt
            to disrupt the service, exceed plan limits, or use the public report route at abusive
            volume. Evidence and field data remain yours; you grant us the limited processing needed
            to run the service.
          </p>
          <p>
            <strong>Billing.</strong> Paid packs and Evidence Room plans are confirmed in writing
            before work starts. Annual billing is ten times the monthly price (two months free).
            Questions about scope, invoices or cancellation: use the contact form.
          </p>
          <p>
            Questions about these terms, scope or invoices: use the contact form. If any provision is
            unenforceable, the rest continues to apply.
          </p>
        </div>
      </main>
      <SiteFooter />
    </div>
  );
}
