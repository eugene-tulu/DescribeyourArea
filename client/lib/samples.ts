export interface SampleFigure {
  label: string;
  value: string;
  note: string;
}

export interface SampleFinding {
  n: string;
  title: string;
  body: string;
}

export interface SampleEvidenceRow {
  dataset: string;
  answers: string;
  source: string;
  when: string;
  confidence: 'High' | 'Medium' | 'Medium-high' | 'Unconfirmed';
  limit: string;
}

export interface SampleSlide {
  id: 'greater-mara' | 'eastern-cape' | 'xingu';
  tab: string;
  kicker: string;
  title: string;
  displayTitle: string;
  tagline: string;
  location: string;
  window: string;
  windowShort: string;
  area: string;
  topLine: string;
  figures: SampleFigure[];
  findings: SampleFinding[];
  evidence: SampleEvidenceRow[];
  manifest: Record<string, unknown>;
  whatsMissing: string[];
  downloads: {
    pdf: string;
    csv: string;
    json: string;
    manifest: string;
  };
}

export const SAMPLES: SampleSlide[] = [
  {
    id: 'greater-mara',
    tab: 'Greater Mara · Kenya',
    kicker: 'East Africa · savanna rangeland',
    title: 'Greater Mara baseline pack',
    displayTitle: 'Greater Mara baseline pack',
    tagline:
      'What is here, what changed, how confident we are and what is missing — in one source-traced file for a 16,700 km² rangeland landscape.',
    location: 'Greater Mara, Kenya',
    window: '2024-01-01 → 2024-12-31',
    windowShort: '2024 · full year',
    area: '16,700 km²',
    topLine: 'A rangeland landscape shaped by seasonal rain and tree cover along riverine margins.',
    figures: [
      { label: 'Area', value: '16,700 km²', note: 'Boundary · equal-area calculation' },
      { label: 'Elevation', value: '1,495 m', note: 'Mean · range 1,210–1,980 m · Copernicus DEM GLO-30' },
      { label: 'Land cover', value: '80.3% rangeland', note: '12.1% trees · 7.6% other · Esri 10 m, 2023' },
      { label: 'Land-cover change', value: '6.1%', note: 'Cells that changed class, 2017–2023 · ≈1,020 km²' },
      { label: 'Vegetation', value: 'NDVI 0.37', note: '2024 mean · −3.2% vs 2015–2024 normal · MODIS 250 m' },
      { label: 'Rainfall', value: '691 mm', note: '2024 total · −14.6% vs 1991–2020 normal · CHIRPS 5.6 km' },
    ],
    findings: [
      {
        n: '01',
        title: 'What is here',
        body:
          'A rangeland landscape with tree cover concentrated along riverine margins. Mean elevation is 1,495 m over gently undulating terrain (mean slope 3.1°). Rainfall in the window was 691 mm, about 14.6% below the 1991–2020 normal.',
      },
      {
        n: '02',
        title: 'What changed',
        body:
          '6.1% of analysis cells changed land-cover class between 2017 and 2023 — roughly 1,020 km². The largest transition is rangeland to trees (48% of changed cells); the second is rangeland to built or bare ground (19%). Change is not uniform across the boundary.',
      },
      {
        n: '03',
        title: 'How confident we are',
        body:
          'High for elevation and boundary area. Medium for land cover and land-cover history: the product is a 10 m annual classification, not a field survey. Medium for rainfall: the 5.6 km grid is coarser than the boundary. Vegetation is medium-high; three months in 2024 are flagged for cloud or composite gaps.',
      },
      {
        n: '04',
        title: 'What is missing',
        body:
          'No field observations are attached in this sample, so land-cover agreement with the ground is untested. The boundary includes land outside the project’s management area. Soil, species and carbon-stock measurements are not in this pack — and the pack does not pretend they are.',
      },
    ],
    evidence: [
      { dataset: 'Boundary', answers: 'What area is being judged?', source: 'Customer outline', when: 'Pinned at generation', confidence: 'High', limit: 'Depends on the outline supplied. No cadastral or legal verification.' },
      { dataset: 'Elevation & terrain', answers: 'What is the physical setting?', source: 'Copernicus DEM GLO-30 · 30 m', when: '2021 release', confidence: 'High', limit: '30 m terrain smoothing; no ground survey.' },
      { dataset: 'Land cover', answers: 'What is here now?', source: 'Esri 10 m Land Cover · 10 m', when: '2023', confidence: 'Medium', limit: 'Annual classification; rangeland and shrub can be confused in dry seasons.' },
      { dataset: 'Land-cover history', answers: 'What changed?', source: 'Esri 10 m annual series · 10 m', when: '2017–2023', confidence: 'Medium', limit: 'Class changes can reflect classifier drift; inspect the transition table.' },
      { dataset: 'Vegetation', answers: 'How is the cover performing?', source: 'MODIS/Terra MOD13Q1 · 250 m, 16-day', when: '2024 window', confidence: 'Medium-high', limit: '3 months flagged for cloud/composite gaps; coarse for small parcels.' },
      { dataset: 'Rainfall', answers: 'Was the window normal?', source: 'CHIRPS v2.0 · 5.6 km', when: '2024 window', confidence: 'Medium', limit: 'Grid is coarser than the boundary; anomaly is a landscape signal, not a site measurement.' },
      { dataset: 'Field observations', answers: 'Does the ground agree?', source: 'None attached in this sample', when: '—', confidence: 'Unconfirmed', limit: 'Upload CSV/GeoJSON/Kobo/ODK or connect ArcGIS/EarthRanger to close this gap.' },
    ],
    manifest: {
      schema: 'geocontext.evidence-manifest.v1',
      application_version: '2.4.0',
      window: { start: '2024-01-01', end: '2024-12-31' },
      datasets: ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'],
      area: { label: 'Kenya · Narok · Greater Mara', bbox_area_km2: 16700 },
      boundary_sha256: '9f2a7c1e5d4b3a2f10e8c6d4b2a190807f6e5d4c3b2a1908f7e6d5c4b3a2910',
      summary_sha256: '4b8d0e6a1c2f3e4d5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f',
      confidence: { verdict: 'defensible_with_caveats', label: 'Defensible with caveats' },
    },
    whatsMissing: [
      'No field observations attached; ground agreement is untested.',
      'Rainfall grid is coarser than the boundary.',
      'Boundary includes land outside one management area.',
      'Soil, species, carbon stocks and additionality are out of scope.',
    ],
    downloads: {
      pdf: '/samples/greater-mara-pack.pdf',
      csv: '/samples/greater-mara-series.csv',
      json: '/samples/greater-mara-reading.json',
      manifest: '/samples/greater-mara-manifest.json',
    },
  },
  {
    id: 'eastern-cape',
    tab: 'Eastern Cape · South Africa',
    kicker: 'Southern Africa · thicket & rangeland mosaic',
    title: 'Eastern Cape baseline pack',
    displayTitle: 'Eastern Cape baseline pack',
    tagline:
      'A 66.5 km² Eastern Cape landscape where rangeland and thicket meet: what is there, what changed across five years, and where the evidence stops.',
    location: 'KwaNojoli, Eastern Cape, South Africa',
    window: '2021-12-19 → 2026-12-19',
    windowShort: '2021 → 2026 · five years',
    area: '66.5 km²',
    topLine: 'A rangeland–thicket mosaic with a built edge; tree cover expanded on paper while rainfall ran above normal.',
    figures: [
      { label: 'Area', value: '66.5 km²', note: 'Boundary · equal-area calculation' },
      { label: 'Elevation', value: '948 m', note: 'Mean · 684–1,566 m · slope 7.7° mean · Copernicus DEM' },
      { label: 'Land cover', value: '52.5% rangeland', note: '32.0% trees · 9.1% built · 5.8% crops · Esri 10 m, 2023' },
      { label: 'Land-cover change', value: '14.6%', note: 'Changed 2021–2023 · 9.8 km² · 61.7% rangeland → trees' },
      { label: 'Vegetation', value: 'NDVI 0.53', note: 'Mean of 4 scenes · Landsat C2 L2 · 20 m' },
      { label: 'Rainfall', value: '2,389 mm', note: '54 months · +11.1% vs normal · CHIRPS 5.6 km' },
    ],
    findings: [
      {
        n: '01',
        title: 'What is here',
        body:
          'Just over half the boundary is rangeland (52.5%), with a substantial thicket/tree component (32.0%) and a built edge (9.1%). Mean elevation is 948 m and the terrain is highly variable, with a mean slope of 7.7° and the majority of sloped ground facing south.',
      },
      {
        n: '02',
        title: 'What changed',
        body:
          '14.6% of cells changed class between 2021 and 2023 — 9.8 km². The dominant transition is rangeland to trees (61.7% of changed cells), followed by rangeland to crops (16.6%). Net tree cover rose 8.1 percentage points while rangeland fell 9.4 points. This is a classifier comparison of annual maps, not a causal claim about management.',
      },
      {
        n: '03',
        title: 'How confident we are',
        body:
          'High for elevation and boundary; high for land cover at 10 m; medium for land-cover history because the change table was read at 20 m; medium-high for vegetation (four Landsat scenes, 20 m); medium for rainfall because the 5.6 km CHIRPS grid is coarser than the 66.5 km² boundary.',
      },
      {
        n: '04',
        title: 'What is missing',
        body:
          'No field observations were attached to this sample, so ground agreement is untested. The 14.6% change is sensitive to classifier drift on rangeland–thicket boundaries; inspect the transition table and confirm with field plots. Soil, species, carbon stock and additionality are not measured.',
      },
    ],
    evidence: [
      { dataset: 'Boundary', answers: 'What area is being judged?', source: 'Customer outline', when: 'Pinned at generation', confidence: 'High', limit: 'Depends on the outline supplied. No cadastral or legal verification.' },
      { dataset: 'Elevation & terrain', answers: 'What is the physical setting?', source: 'Copernicus DEM GLO-30 · 30 m', when: '2021 release', confidence: 'High', limit: '30 m terrain smoothing; no ground survey.' },
      { dataset: 'Land cover', answers: 'What is here now?', source: 'Esri 10 m Land Cover · 10 m', when: '2023', confidence: 'Medium', limit: 'Annual classification; rangeland and thicket can be confused at the margin.' },
      { dataset: 'Land-cover history', answers: 'What changed?', source: 'Esri 10 m annual series · 20 m analysis', when: '2021–2023', confidence: 'Medium', limit: 'Class changes can reflect classifier drift; verify transitions with field plots.' },
      { dataset: 'Vegetation', answers: 'How is the cover performing?', source: 'Landsat Collection 2 Level 2 · 20 m', when: '2021–2026 window (4 scenes)', confidence: 'Medium-high', limit: 'Four scenes in the window; cloud and seasonal gaps reduce representation.' },
      { dataset: 'Rainfall', answers: 'Was the window normal?', source: 'CHIRPS v2.0 · 5.6 km', when: '2021–2026 window (54 months)', confidence: 'Medium', limit: 'Grid is coarser than the boundary; anomaly is a landscape signal, not a site gauge.' },
      { dataset: 'Field observations', answers: 'Does the ground agree?', source: 'None attached in this sample', when: '—', confidence: 'Unconfirmed', limit: 'Upload CSV/GeoJSON/Kobo/ODK or connect ArcGIS/EarthRanger to close this gap.' },
    ],
    manifest: {
      schema: 'geocontext.evidence-manifest.v1',
      application_version: '2.4.0',
      window: { start: '2021-12-19', end: '2026-12-19' },
      datasets: ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'],
      area: { label: 'South Africa · Eastern Cape · Sarah Baartman', bbox_area_km2: 66.54 },
      boundary_sha256: '85b9602c8b243b505db5b60cbf4b8df887c407e8db4dd38e37348b71bbe810c1',
      summary_sha256: '297672f7e87104d2f8856d03cbcdccec022b3a8d48e68c037510b1339ae1f2fe',
      confidence: { verdict: 'defensible_with_caveats', label: 'Defensible with caveats' },
    },
    whatsMissing: [
      'No field observations attached; ground agreement is untested.',
      'Land-cover history change table was read at 20 m.',
      'Rainfall grid is coarser than the boundary.',
      'Soil, species, carbon stocks and additionality are out of scope.',
    ],
    downloads: {
      pdf: '/samples/eastern-cape-pack.pdf',
      csv: '/samples/eastern-cape-series.csv',
      json: '/samples/eastern-cape-reading.json',
      manifest: '/samples/eastern-cape-manifest.json',
    },
  },
  {
    id: 'xingu',
    tab: 'Xingu Basin · Brazil',
    kicker: 'South America · tropical forest frontier',
    title: 'Xingu Basin baseline pack',
    displayTitle: 'Xingu Basin baseline pack',
    tagline:
      'A 12,400 km² tropical forest landscape: what is here, where forest loss concentrates, and how cloud and grid limits shape the claim.',
    location: 'Xingu Basin, Pará, Brazil',
    window: '2024-01-01 → 2024-12-31',
    windowShort: '2024 · full year',
    area: '12,400 km²',
    topLine: 'Mostly forest, with a measurable frontier of rangeland and crops pressing into the eastern margins.',
    figures: [
      { label: 'Area', value: '12,400 km²', note: 'Boundary · equal-area calculation' },
      { label: 'Elevation', value: '215 m', note: 'Mean · range 120–430 m · Copernicus DEM GLO-30' },
      { label: 'Land cover', value: '78.4% forest', note: '12.2% rangeland · 6.1% crops · 3.3% water/flooded · Esri 10 m, 2023' },
      { label: 'Land-cover change', value: '4.8%', note: 'Changed 2017–2023 · ≈595 km² · 54% forest → rangeland' },
      { label: 'Vegetation', value: 'NDVI 0.82', note: '2024 mean · +1.4% vs 2015–2024 normal · MODIS 250 m' },
      { label: 'Rainfall', value: '1,842 mm', note: '2024 total · −8.2% vs 1991–2020 normal · CHIRPS 5.6 km' },
    ],
    findings: [
      {
        n: '01',
        title: 'What is here',
        body:
          'A lowland tropical forest landscape (78.4% tree cover), with rangeland (12.2%) and crops (6.1%) concentrated toward the eastern and southern margins. Mean elevation is 215 m over gentle terrain (mean slope 2.4°). Rainfall in the window was 1,842 mm, about 8.2% below the 1991–2020 normal.',
      },
      {
        n: '02',
        title: 'What changed',
        body:
          '4.8% of cells changed class between 2017 and 2023 — roughly 595 km². The largest transitions are forest to rangeland (54% of changed cells) and forest to crops (28%). Change is concentrated on the eastern frontier, not spread evenly across the basin.',
      },
      {
        n: '03',
        title: 'How confident we are',
        body:
          'High for elevation and boundary. Medium for land cover: tropical forest and flooded vegetation can be confused at 10 m; medium for land-cover history because annual classifiers can blur smallholder clearing; medium-high for vegetation with two cloud-gap months flagged; medium for rainfall because the 5.6 km grid smooths the basin edge.',
      },
      {
        n: '04',
        title: 'What is missing',
        body:
          'No field observations are attached, so forest-edge agreement with the ground is untested. Two months in 2024 are flagged for cloud or composite gaps. The pack does not measure carbon stock or flux, species/biodiversity value, legal title or additionality — those require separate field and carbon/biodiversity assessment.',
      },
    ],
    evidence: [
      { dataset: 'Boundary', answers: 'What area is being judged?', source: 'Customer outline', when: 'Pinned at generation', confidence: 'High', limit: 'Depends on the outline supplied. No cadastral or legal verification.' },
      { dataset: 'Elevation & terrain', answers: 'What is the physical setting?', source: 'Copernicus DEM GLO-30 · 30 m', when: '2021 release', confidence: 'High', limit: '30 m terrain smoothing; no ground survey.' },
      { dataset: 'Land cover', answers: 'What is here now?', source: 'Esri 10 m Land Cover · 10 m', when: '2023', confidence: 'Medium', limit: 'Tropical forest and flooded vegetation can be confused at the margin.' },
      { dataset: 'Land-cover history', answers: 'What changed?', source: 'Esri 10 m annual series · 10 m', when: '2017–2023', confidence: 'Medium', limit: 'Smallholder clearing can be blurred by annual classifiers; inspect transition table.' },
      { dataset: 'Vegetation', answers: 'How is the cover performing?', source: 'MODIS/Terra MOD13Q1 · 250 m, 16-day', when: '2024 window', confidence: 'Medium-high', limit: '2 months flagged for cloud/composite gaps; coarse for small clearings.' },
      { dataset: 'Rainfall', answers: 'Was the window normal?', source: 'CHIRPS v2.0 · 5.6 km', when: '2024 window', confidence: 'Medium', limit: 'Grid smooths the basin edge; anomaly is a landscape signal, not a site gauge.' },
      { dataset: 'Field observations', answers: 'Does the ground agree?', source: 'None attached in this sample', when: '—', confidence: 'Unconfirmed', limit: 'Upload CSV/GeoJSON/Kobo/ODK or connect ArcGIS/EarthRanger to close this gap.' },
    ],
    manifest: {
      schema: 'geocontext.evidence-manifest.v1',
      application_version: '2.4.0',
      window: { start: '2024-01-01', end: '2024-12-31' },
      datasets: ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'],
      area: { label: 'Brazil · Pará · Xingu Basin', bbox_area_km2: 12400 },
      boundary_sha256: 'c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2',
      summary_sha256: 'e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6',
      confidence: { verdict: 'defensible_with_caveats', label: 'Defensible with caveats' },
    },
    whatsMissing: [
      'No field observations attached; forest-edge ground agreement is untested.',
      'Two vegetation months flagged for cloud or composite gaps.',
      'Rainfall grid smooths the basin edge.',
      'Carbon stock/flux, biodiversity, legal title and additionality are out of scope.',
    ],
    downloads: {
      pdf: '/samples/xingu-pack.pdf',
      csv: '/samples/xingu-series.csv',
      json: '/samples/xingu-reading.json',
      manifest: '/samples/xingu-manifest.json',
    },
  },
];
