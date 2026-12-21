import Link from 'next/link';
import { SiteHeader } from '@/components/SiteHeader';
import { SiteFooter } from '@/components/SiteFooter';
import { JsonLd } from '@/components/JsonLd';
import { SITE_URL, breadcrumbJsonLd, pageMetadata } from '@/lib/seo';

export const metadata = pageMetadata({
  title: 'Sources & licences',
  description:
    'Public datasets used by GeoContextualize: CHIRPS v3.0, ERA5, Copernicus DEM GLO-30, Esri 10 m Land Cover, MODIS/Landsat/Sentinel-2 — with versions, DOIs, CC-BY-4.0 attribution, reference periods and limits.',
  path: '/sources',
  ogTitle: 'Sources & licences',
  ogDescription: 'Every public dataset, version, DOI, licence, attribution and modification used in a reading.',
  ogKicker: 'Sources',
});

const CHIRPS_ATTRIBUTION =
  'UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org from the Climate Hazards Center data archive. Funk, C., Peterson, P., Harrison, L. et al. The Climate Hazards Center Infrared Precipitation with Stations, Version 3. Sci Data 13, 718 (2026), data https://doi.org/10.15780/G2JQ0P.';

const SOURCES = [
  {
    name: 'CHIRPS v3.0 (default rainfall)',
    provider: 'UCSB Climate Hazards Center; analysis-ready Icechunk catalog by dynamical.org',
    version: '3.0 — final 1981–present; preliminary 2025–present',
    resolution: '0.05° daily (~5.6 km) aggregated to monthly totals',
    reference: 'WMO 1991–2020 normal computed from final data only',
    licence: 'CC-BY-4.0',
    licenceUrl: 'https://creativecommons.org/licenses/by/4.0/',
    doi: '10.15780/G2JQ0P',
    attribution: CHIRPS_ATTRIBUTION,
    modifications:
      'Daily precipitation rate (kg m⁻² s⁻¹) × 86,400 to mm/day; area-weighted mean over CHIRPS 0.05° cells intersecting the study polygon (cos-latitude weights, NaN cells skipped); sum to complete-month totals only when every calendar day is present; preliminary months used only after the latest complete final month and flagged.',
    limits:
      'Land between 60°N and 60°S only; satellite-gauge estimate, not a site gauge; monthly values are a grid-cell mean over the boundary, not a point measurement. Preliminary values may be revised.',
  },
  {
    name: 'ERA5 (explicit alternative and automatic fallback)',
    provider: 'Copernicus Climate Change Service (C3S) / ECMWF; Earthmover Icechunk edition',
    version: 'ERA5 hourly single levels, 0.25°, 1940–present; Earthmover edition',
    resolution: '0.25° (~27.8 km) monthly totals',
    reference: 'WMO 1991–2020 normal computed from ERA5',
    licence: 'CC-BY-4.0 (Earthmover Icechunk edition); underlying ERA5 Copernicus licence terms apply',
    licenceUrl: 'https://creativecommons.org/licenses/by/4.0/',
    doi: '10.24381/cds.adbb2d47',
    attribution:
      'ERA5 hourly data on single levels from 1940 to present, Copernicus Climate Change Service Climate Data Store, https://doi.org/10.24381/cds.adbb2d47. Analysis-ready edition: Earthmover Icechunk ERA5, CC-BY-4.0. Neither the European Commission nor ECMWF is responsible for any use of this data.',
    modifications:
      'Monthly precipitation totals read per ERA5 cell intersecting the study bbox and averaged with cos-latitude weights; nearest-cell assignment; used when CHIRPS v3.0 is outside its domain, intersects no land cells, has no complete month or is unavailable.',
    limits:
      'Modelled reanalysis, not an observation; 0.25° cell (~774 km²) is coarser than many sites; regional signal, not a site gauge.',
  },
  {
    name: 'Copernicus DEM GLO-30',
    provider: 'European Space Agency / Copernicus Programme (DLR, Airbus)',
    version: 'GLO-30, 30 m',
    resolution: '30 m',
    reference: 'Static elevation release',
    licence: 'Copernicus DEM free and open licence (see provider terms)',
    licenceUrl: 'https://doi.org/10.5270/ESA-copdem-glo',
    doi: '10.5270/ESA-copdem-glo',
    attribution:
      '© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.',
    modifications:
      'Zero-metre void/water pixels excluded with the excluded share reported; mean/min/max elevation; slope, aspect and ruggedness derived from the DEM (Horn gradient / Riley TRI) — screening descriptors only.',
    limits:
      'Cannot resolve a gully, cut slope or stockpile edge; about 4 m vertical accuracy; not a ground survey or site-stability certification.',
  },
  {
    name: 'Esri 10 m Annual Land Use Land Cover',
    provider: 'Esri, Impact Observatory and Microsoft (Sentinel-2)',
    version: 'Annual 9-class series',
    resolution: '10 m source (may be aggregated in a reading; the reading states the resolution used)',
    reference: 'Named comparison years appear in every change table',
    licence: 'CC-BY-4.0 (Esri 10m Annual Land Use Land Cover, via Microsoft Planetary Computer)',
    licenceUrl: 'https://creativecommons.org/licenses/by/4.0/',
    doi: '10.5061/DZYR-JMP',
    attribution: 'Esri 10m Annual Land Use Land Cover (9-class) · Impact Observatory, Microsoft, and Esri.',
    modifications:
      'Cell-by-cell class comparison between two named years; changed and stable shares; transition table; area-weighted aggregation where a reading uses a coarser grid.',
    limits:
      'Annual classification, not continuous monitoring; dry-season rangeland and shrub can be confused; classifier drift between years can appear as change; change is not degradation or causal impact.',
  },
  {
    name: 'MODIS MOD13Q1 / Landsat / Sentinel-2 NDVI',
    provider: 'NASA LP DAAC, USGS, ESA Copernicus (via public archives such as Microsoft Planetary Computer)',
    version: 'MODIS MOD13Q1 v061 (250 m, 16-day); Landsat Collection 2; Sentinel-2 L2A depending on area and date',
    resolution: '250 m (MODIS), 30 m (Landsat), 10 m (Sentinel-2) — stated in each reading',
    reference: 'The sensor’s own stated normal for the window',
    licence: 'Public open data (NASA/USGS/ESA terms; attribution required)',
    licenceUrl: 'https://doi.org/10.5067/MODIS/MOD13Q1.061',
    doi: '10.5067/MODIS/MOD13Q1.061',
    attribution:
      'MODIS/Terra Vegetation Indices 16-Day L3 Global 250m SIN Grid V061, NASA LP DAAC. Landsat Collection 2, USGS. Sentinel-2 L2A, ESA Copernicus.',
    modifications:
      'NDVI scaled from the source product, cloud/composite gaps flagged, mean and anomaly calculated for the requested window against the stated normal.',
    limits:
      'Cloud and composite gaps are flagged; coarse pixels may not represent small parcels; vegetation index is not a biodiversity or carbon measurement.',
  },
  {
    name: 'Basemaps (Studio and reviewer map display)',
    provider: 'Esri ArcGIS Online basemaps; OpenStreetMap',
    version: 'Tiles as displayed',
    resolution: 'Display tiles',
    reference: 'Current display',
    licence: 'Esri basemap terms; OpenStreetMap ODbL',
    licenceUrl: 'https://www.openstreetmap.org/copyright',
    doi: null,
    attribution: 'Basemap imagery and labels © Esri and contributors; OpenStreetMap © OpenStreetMap contributors (ODbL).',
    modifications: 'Shown for orientation only; not used to compute evidence figures.',
    limits: 'Display only. Basemap labels and imagery are not evidence layers.',
  },
];

export default function SourcesPage() {
  const data = [
    breadcrumbJsonLd([
      { name: 'Home', path: '/' },
      { name: 'Sources & licences', path: '/sources' },
    ]),
    {
      '@context': 'https://schema.org',
      '@type': 'WebPage',
      name: 'Sources & licences',
      url: `${SITE_URL}/sources`,
      description:
        'Public datasets, versions, DOIs, licences, attribution, modifications and limits used by GeoContextualize.',
      about: { '@id': `${SITE_URL}/#software` },
    },
  ];
  return (
    <div className="min-h-screen overflow-x-clip bg-void text-ink">
      <JsonLd data={data} id="sources-jsonld" />
      <SiteHeader />
      <main className="relative z-10">
        <section className="border-b border-rule">
          <div className="mx-auto max-w-[1080px] px-5 pb-10 pt-12 sm:px-8 sm:pb-12 sm:pt-16">
            <p className="label text-signal">Sources &amp; licences</p>
            <h1 className="display display-lg mt-5 max-w-[14ch] text-ink">
              Public data, named <span className="mark">exactly.</span>
            </h1>
            <p className="lede mt-5 max-w-[64ch]">
              Every layer in a reading comes from a named public dataset with a version, resolution,
              licence and attribution. This page lists them, what we change, and where each one stops.
              It is also in every manifest, evidence register and PDF.
            </p>
          </div>
        </section>
        <section className="border-b border-rule bg-surface">
          <div className="mx-auto max-w-[1080px] px-5 py-10 sm:px-8 sm:py-14">
            <div className="space-y-6">
              {SOURCES.map((source) => (
                <article key={source.name} id={source.name.split(' ')[0].toLowerCase()} className="rounded-2xl border border-rule bg-void p-5 sm:p-6">
                  <h2 className="serif text-[1.7rem] leading-tight text-ink">{source.name}</h2>
                  <dl className="mt-4 grid gap-x-8 gap-y-3 text-[0.875rem] leading-relaxed sm:grid-cols-[180px_1fr]">
                    <dt className="label normal-case tracking-[0.04em] text-ink-3">Provider</dt><dd className="text-ink-2">{source.provider}</dd>
                    <dt className="label normal-case tracking-[0.04em] text-ink-3">Version</dt><dd className="text-ink-2">{source.version}</dd>
                    <dt className="label normal-case tracking-[0.04em] text-ink-3">Resolution</dt><dd className="text-ink-2">{source.resolution}</dd>
                    <dt className="label normal-case tracking-[0.04em] text-ink-3">Reference</dt><dd className="text-ink-2">{source.reference}</dd>
                    <dt className="label normal-case tracking-[0.04em] text-ink-3">Licence</dt>
                    <dd className="text-ink-2">
                      <a href={source.licenceUrl} target="_blank" rel="noreferrer" className="underline decoration-line-2 underline-offset-2 hover:text-ink">{source.licence}</a>
                      {source.doi && <> · DOI <span className="font-mono text-[0.8125rem]">{source.doi}</span></>}
                    </dd>
                    <dt className="label normal-case tracking-[0.04em] text-ink-3">Attribution</dt>
                    <dd className="text-ink-2">{source.attribution}</dd>
                    <dt className="label normal-case tracking-[0.04em] text-ink-3">Our modifications</dt><dd className="text-ink-2">{source.modifications}</dd>
                    <dt className="label normal-case tracking-[0.04em] text-ink-3">Limits</dt><dd className="text-ink-2">{source.limits}</dd>
                  </dl>
                </article>
              ))}
            </div>

            <div className="mt-8 rounded-2xl border border-rule bg-void p-5 text-[0.875rem] leading-relaxed text-ink-2">
              <h2 className="serif text-[1.5rem] text-ink">No endorsement</h2>
              <p className="mt-2">
                GeoContextualize is independent. Reference to UCSB, the Climate Hazards Center,
                dynamical.org, Copernicus, ECMWF, ESA, NASA, USGS, Esri, Impact Observatory, Microsoft
                or OpenStreetMap does not imply their endorsement of this product or of any reading.
                Provider names are used only to identify the data and the required attribution. No
                website text from dynamical.org is reproduced here; the CHIRPS v3.0 attribution above
                is the citation supplied with the data.
              </p>
              <p className="mt-3">
                Read the <Link href="/methodology" className="link">methodology</Link> or check the
                terms in any <Link href="/sample" className="link">sample manifest</Link>.
              </p>
            </div>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
