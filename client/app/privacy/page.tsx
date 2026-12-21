import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Privacy',
  description: 'How GeoContextualize stores account details, site boundaries, readings, versions, notes and field observations, and how to remove cached series and sites.',
  path: '/privacy',
  ogTitle: 'Privacy · GeoContextualize',
  ogDescription: 'How GeoContextualize stores account details, site boundaries, readings, versions, notes and field observations, and how to remove cached series and sites.',
  ogKicker: 'Privacy',
});

export default function PrivacyPage() {
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <SiteHeader />
      <main className="mx-auto max-w-[860px] px-5 py-14 sm:px-8 sm:py-20">
        <p className="label text-signal">Privacy</p>
        <h1 className="display display-lg mt-4 text-ink">Your sites, your evidence.</h1>
        <div className="prose-measure mt-8 space-y-5 text-[0.9375rem] leading-relaxed text-ink-2">
          <p>
            GeoContextualize processes the boundaries, time windows, field observations and notes you
            submit so it can produce and store the reading you asked for. We do not sell site data and
            we do not use submitted geometry for advertising.
          </p>
          <p>
            <strong>What we store.</strong> Email and organisation details for your account; site
            boundaries, window, readings, versions, notes and field observations in your Evidence Room;
            a cached rainfall/vegetation series keyed to the outline so the same reading can be
            repeated quickly. You can remove cached series from the studio and remove a site from the
            room.
          </p>
          <p>
            <strong>Public sources.</strong> Baselines use public datasets (including Copernicus DEM,
            Esri 10 m Land Cover, NASA/USGS vegetation products and CHIRPS/ERA5 rainfall). Their
            licences and citations travel with the evidence. Field data you attach stays in your
            account; a reviewer link makes the saved reading readable to anyone who has that link.
          </p>
          <p>
            <strong>Analytics.</strong> Optional analytics is off until you accept it. We record coarse
            usage events (module, duration, area band), never raw geometry, exact area, IP or free
            text.
          </p>
          <p>
            <strong>Retention and removal.</strong> Evidence stays in your room until you remove it or
            close your organisation. To request access, correction or deletion, use the contact form.
          </p>
          <p>
            <strong>Not legal or compliance advice.</strong> A reading is evidence with stated limits,
            not a certification, a compliance verdict, legal advice or independent assurance. See the{' '}
            <a href="/terms" className="link">terms</a>.
          </p>
        </div>
      </main>
      <SiteFooter />
    </div>
  );
}
