import Link from 'next/link';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { SITE_URL, breadcrumbJsonLd, pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Methodology — how a reading is built and where it stops',
  description:
    'How GeoContextualize defines area, aggregates CHIRPS v3.0 rainfall, grades confidence, handles final vs preliminary months, joins field data and marks DRAFT readings versus the paid Baseline Pack.',
  path: '/methodology',
  ogTitle: 'Methodology and limits',
  ogDescription: 'Area, rainfall aggregation, reference periods, confidence grades and the limits of a reading.',
  ogKicker: 'Methodology',
});

const SECTIONS = [
  {
    id: 'area',
    title: 'One area definition: true polygon area',
    body: [
      'Every displayed area and every evidence file uses the true polygon geodesic area of the supplied outline (spherical excess, R = 6371.0088 km), with holes subtracted. The same figure appears in the Studio, the workspace, the reviewer dashboard, the PDF, JSON, CSV and manifest.',
      'The axis-aligned bounding box is stored separately as bbox_area_km2 and is used only for live-read limits; wherever it appears it is labelled “bounding-box area”. A fragmented or diagonal boundary can have a bounding box several times larger than its polygon, so the two figures are never conflated.',
    ],
  },
  {
    id: 'window',
    title: 'One window, complete months only',
    body: [
      'A reading covers exact start and end dates. Monthly series keep a month only when every calendar day of that month is present and at least one study-area cell is finite. A partial current month is not summed into a monthly total; missing months are listed as unreadable or incomplete rather than filled or interpolated.',
    ],
  },
  {
    id: 'rainfall',
    title: 'Rainfall: CHIRPS v3.0 by default, ERA5 as fallback',
    body: [
      'The default rainfall product is CHIRPS v3.0: a daily 0.05° (~5.6 km) satellite-and-gauge blend from the UCSB Climate Hazards Center, read from the public dynamical.org Icechunk catalog. Daily rates (kg m⁻² s⁻¹) are converted to mm/day and summed to monthly totals.',
      'Each month is read from the final product where available. Months after the latest complete final month are read from the preliminary product only when the preliminary product also has a complete month, and every such month is listed in preliminary_months in the payload, manifest, PDF and interface. Preliminary months lower the rainfall confidence grade and carry a caveat.',
      'The reference normal is the WMO 1991–2020 normal, computed from CHIRPS v3.0 final data only, by calendar month. Where the boundary extends outside CHIRPS v3.0’s 60°N–60°S land domain, intersects no land cells, has no complete month in the window or the store is unavailable, the reading falls back to ERA5 (0.25°, ~27.8 km) and states the reason in product/requested_product/fallback fields and caveats. A fallback never returns an empty series silently.',
      'The processing version is part of the cache key, so an older CHIRPS v2.0 or pre-migration series can never be served as v3.0.',
    ],
  },
  {
    id: 'surface',
    title: 'Elevation, land cover and vegetation',
    body: [
      'Elevation and terrain use Copernicus DEM GLO-30 (30 m). Zero-metre void/water pixels are excluded and the excluded share is reported; slope, aspect and ruggedness are derived from the DEM and are screening descriptors, not site stability certification.',
      'Land cover uses annual 10 m classifications (Esri / Impact Observatory). Change is a cell-by-cell comparison between named years with a transition table; it describes map differences, not degradation or causal impact, and classifier drift is stated as a limit.',
      'Vegetation uses MODIS / Landsat / Sentinel-2 NDVI, chosen per area and stated with resolution and sensor. Anomalies compare the window with the sensor’s own stated normal.',
    ],
  },
  {
    id: 'confidence',
    title: 'Confidence grades with reasons',
    body: [
      'Confidence is reported per source as high, medium or low with a written reason. It describes how well the source fits the boundary, window and completeness — resolution, missing months, preliminary data, fallbacks or caveats. It is not a probability of approval, a compliance score or a judgement on the project.',
    ],
  },
  {
    id: 'field',
    title: 'Field observations join the same record',
    body: [
      'CSV or GeoJSON observations are joined to the reading when they have a location and a date, and are counted and hashed in the manifest. Points are flagged where their class disagrees with the mapped class. Field points sample the boundary; they never prove it in full.',
    ],
  },
  {
    id: 'delivery',
    title: 'DRAFT reading versus the paid Baseline Pack',
    body: [
      'A free self-serve Studio read produces a DRAFT reading: the PDF is stamped “DRAFT READING — not a reviewed Baseline Pack” on every page; JSON and manifest carry status “draft”; no reviewer link is issued. It is useful for scoping a boundary and window.',
      'The $2,500 Baseline Pack is a human-checked, fixed-scope final pack: final manifest with status “final”, final PDF, one revision round, a reviewer link and Evidence Room onboarding. What is described on the pricing page is exactly what is delivered.',
    ],
  },
  {
    id: 'limits',
    title: 'What this evidence cannot prove',
    body: [
      'A baseline pack does not prove impact, additionality or carbon/biodiversity value. It is not a VVB, certification body or legal opinion. It does not measure soil carbon, species richness or biodiversity value, does not determine legal title and cannot provide site-level microclimate from a 20–28 km grid.',
    ],
  },
];

export default function MethodologyPage() {
  const data = [
    breadcrumbJsonLd([
      { name: 'Home', path: '/' },
      { name: 'Methodology', path: '/methodology' },
    ]),
    {
      '@context': 'https://schema.org',
      '@type': 'TechArticle',
      headline: 'GeoContextualize methodology and limits',
      description: 'How a reading is built: area, rainfall aggregation, reference periods, confidence grades and limits.',
      datePublished: '2026-10-01',
      dateModified: '2026-12-21',
      author: { '@type': 'Organization', name: 'GeoContextualize', url: SITE_URL },
      publisher: { '@id': `${SITE_URL}/#organization` },
      mainEntityOfPage: { '@type': 'WebPage', '@id': `${SITE_URL}/methodology` },
    },
  ];
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd data={data} id="methodology-jsonld" />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1000px] px-5 pb-10 pt-12 sm:px-8 sm:pb-12 sm:pt-16">
            <p className="label text-signal">Methodology</p>
            <h1 className="display display-lg mt-5 max-w-[14ch] text-ink">
              How a reading is built, <span className="mark">and where it stops.</span>
            </h1>
            <p className="lede mt-5 max-w-[62ch]">
              Every source, version, resolution, reference period and limit is meant to be checkable
              without a call. Dataset terms and attribution are on the{' '}
              <Link href="/sources" className="link">sources and licences</Link> page.
            </p>
          </div>
        </section>
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1000px] px-5 py-10 sm:px-8 sm:py-14">
            {SECTIONS.map((section) => (
              <section key={section.id} id={section.id} className="mb-10 border-b border-rule pb-8 last:border-b-0">
                <h2 className="serif text-[1.9rem] leading-[1.05] tracking-[-0.015em] text-ink">{section.title}</h2>
                {section.body.map((paragraph) => (
                  <p key={paragraph} className="mt-4 text-[0.9375rem] leading-relaxed text-ink-2">{paragraph}</p>
                ))}
              </section>
            ))}
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
