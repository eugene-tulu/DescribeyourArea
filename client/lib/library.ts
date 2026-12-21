export interface GuideSource {
  label: string;
  url: string;
}

export interface GuideTable {
  headers: string[];
  rows: string[][];
}

export interface GuideSection {
  heading: string;
  paragraphs?: string[];
  bullets?: string[];
  steps?: string[];
  table?: GuideTable;
  note?: string;
}

export interface LibraryGuide {
  slug: string;
  title: string;
  description: string;
  category: 'Review & verification' | 'Data & methods' | 'Field evidence' | 'After acceptance' | 'Buying & scoping';
  datePublished: string;
  dateModified: string;
  readingTime: string;
  answer: string;
  sections: GuideSection[];
  reviewerTakeaway: string;
  sources?: GuideSource[];
  related: string[];
  cta: { href: string; label: string };
  pdf?: string;
  faqs?: Array<{ q: string; a: string }>;
  howToSteps?: string[];
}

export const LIBRARY_DATE_PUBLISHED = '2026-10-01';
export const LIBRARY_DATE_MODIFIED = '2026-12-21';

export const GUIDES: LibraryGuide[] = [
  {
    slug: 'reviewers-baseline-checklist',
    title: "The Reviewer's Baseline Checklist",
    description:
      'Twelve questions and evidence checks a lender, fund or verifier should ask of any conservation baseline pack — plus the red flags that usually mean the evidence is thinner than it looks.',
    category: 'Review & verification',
    datePublished: LIBRARY_DATE_PUBLISHED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '8 min read',
    answer:
      'A reviewer-ready baseline pack should let you answer four questions without a call: what is here, what changed, how confident the evidence is, and what is missing. This checklist turns those four questions into twelve specific checks on the boundary, the data sources, the comparison period, the confidence reasons, the field evidence and the manifest.',
    sections: [
      {
        heading: 'What to check before you rely on any baseline',
        paragraphs: [
          'Most baseline packs are not wrong so much as incomplete. The numbers can be accurate and still not support the decision in front of you, because the boundary was not pinned, the normal was never stated, or the field evidence was collected somewhere else. The checklist below is written for the person who has to sign off on the evidence — a lender, an investment committee, a VVB, or a technical reviewer advising them.',
        ],
        bullets: [
          'Ask for one boundary, one window and one pinned reading before accepting any trend claim.',
          'Separate what the evidence observed from what it modelled and what it did not measure.',
          'Require the limitations in writing, in the same document as the numbers — not in a call.',
          'Treat a confidence grade as a statement about source fit, never as a probability of approval.',
        ],
      },
      {
        heading: 'The twelve questions',
        steps: [
          'Is the boundary a single, pinned geometry? Check the area, the vertex count and whether the outline is a legal boundary or an operational one.',
          'Is the time window stated with exact start and end dates, and does it match the period the decision is about?',
          'What is the reference period for rainfall and vegetation anomalies, and was the normal computed from the same source as the reading?',
          'Is every layer dated? Elevation, land cover, vegetation and rainfall have different release cadences; a 2023 land-cover map cannot describe a 2025 clearing.',
          'What is each source’s native resolution, and is the study area larger than a handful of pixels? A 20–28 km weather grid is a landscape signal, not a site gauge.',
          'Are missing months or failed layers listed explicitly, or silently omitted?',
          'Can you see the transition table behind a land-cover change figure, not just a single percentage?',
          'Is “change” described as a cell-by-cell comparison rather than degradation, impact or additionality?',
          'Does each confidence row carry a reason, and does that reason match the caveats elsewhere in the pack?',
          'If field observations are attached, do they fall inside the boundary and window, and are disagreements flagged?',
          'Is the manifest reproducible — boundary hash, summary hash, source versions, licences and attribution?',
          'Does the pack say plainly what it cannot prove: carbon, biodiversity value, legal title, additionality or compliance?',
        ],
      },
      {
        heading: 'Red flags that usually mean the evidence is thinner than it looks',
        bullets: [
          'A single “confidence score” with no component rows or reasons.',
          'An “outline area” that is actually the bounding-box area of a diagonal or fragmented polygon.',
          'Rainfall anomalies with no reference period stated, or a normal mixed from two different products.',
          'Land-cover change reported without the years compared or the transition table.',
          'Preliminary or modelled data presented with the same certainty as final observations.',
          'A PDF with no manifest, no source versions and no licence or attribution for public datasets.',
          'Claims about additionality, carbon stock, species richness or legal title sitting beside remote-sensing figures.',
        ],
      },
    ],
    reviewerTakeaway:
      'A pack that answers these twelve questions in writing is cheaper to review than one that answers them only in a call. If a supplier cannot answer three or more, the missing evidence is the finding.',
    sources: [
      { label: 'CHIRPS v3.0 data archive (doi:10.15780/G2JQ0P)', url: 'https://doi.org/10.15780/G2JQ0P' },
      { label: 'TNFD — Nature-related Risk & Opportunity Management and Disclosure Framework', url: 'https://tnfd.global/' },
      { label: 'IFC Performance Standard 6 — Biodiversity Conservation', url: 'https://www.ifc.org/' },
      { label: 'Verra — VCS Standard and AFOLU requirements', url: 'https://verra.org/' },
    ],
    related: ['how-to-review-a-baseline-pack', 'what-a-baseline-can-and-cannot-prove', 'how-to-read-a-land-cover-change-table'],
    cta: { href: '/sample', label: 'Take a real reading apart' },
    pdf: '/lead-magnet/reviewer-baseline-checklist.pdf',
    faqs: [
      {
        q: 'Who is the Reviewer’s Baseline Checklist for?',
        a: 'It is for lenders, funds, VVBs and technical advisers reviewing a conservation or nature-finance baseline, and for project teams who want to see what a reviewer will ask before they submit.',
      },
      {
        q: 'Does the checklist require an email address?',
        a: 'No. The PDF is a direct download and the checklist is readable on this page. Email is optional and only used for occasional new guides.',
      },
    ],
  },
  {
    slug: 'how-to-review-a-baseline-pack',
    title: 'How to review a baseline pack',
    description:
      'A practical review sequence for lenders, funds and verifiers: what to read first, how to test the boundary, the sources, the comparison and the limits, and what to write back.',
    category: 'Review & verification',
    datePublished: LIBRARY_DATE_PUBLISHED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '9 min read',
    answer:
      'Review a baseline pack in four passes: confirm the decision and the scope, test the boundary and time window, verify each source row against its method and limit, then test whether the confidence rows and missing-evidence list match what you saw. Finish with a short written request that names the exact row or question you need answered.',
    sections: [
      {
        heading: 'Start with the decision, not the map',
        paragraphs: [
          'A baseline pack is evidence for a decision: a loan, an investment, a credit issuance, a verification or a disclosure. Before reading any figure, write one sentence naming the decision, the date the evidence is needed and the standard the reviewer applies. That sentence determines whether a 10 m land-cover product is fit for purpose and whether a 0.25° rainfall grid is too coarse to support the claim.',
          'If the pack does not state its scope — one boundary, one time window, listed datasets — stop there. Everything downstream inherits an undefined scope.',
        ],
      },
      {
        heading: 'Pass 1 — Boundary and window',
        bullets: [
          'Check the polygon area against the area you expect. A fragmented or diagonal boundary can have a bounding-box area many times larger than its true polygon area.',
          'Confirm the window dates and whether the reading covers complete months or clipped months.',
          'Look for a pinned geometry hash or manifest hash so you know which outline the figures belong to.',
          'Check that field observations, if any, fall inside the same boundary and window.',
        ],
      },
      {
        heading: 'Pass 2 — Source rows and resolution',
        paragraphs: [
          'Read the evidence register before the headline findings. Each row should name the dataset, version or collection, native resolution, date or window, status, confidence grade and the limit that applies.',
        ],
        table: {
          headers: ['Review question', 'What good evidence looks like', 'What to challenge'],
          rows: [
            ['Is this observed or modelled?', 'A clear class and source: satellite-gauge blend, reanalysis, annual classification, DEM.', 'A modelled product described as a measurement of the site.'],
            ['Does the resolution fit the site?', 'Resolution stated and a note on how many cells or pixels describe the boundary.', 'A 20–28 km grid used to claim site-level rainfall.'],
            ['Is the date honest?', 'Release year and window stated; preliminary months flagged.', 'A 2023 land-cover layer presented as 2025 condition.'],
            ['Is the source traceable?', 'Dataset name, version, DOI or archive, licence and attribution.', '“Satellite data” with no collection or date.'],
          ],
        },
      },
      {
        heading: 'Pass 3 — Findings, change and confidence',
        paragraphs: [
          'Read “what changed” as a description of map-to-map or period-to-period difference, not as a causal claim. A change percentage needs the years compared, the transition table and a note on classifier drift. A rainfall anomaly needs the normal period, the product used for the normal and the number of months in the series.',
          'Check that each confidence row has a reason and that the reasons are consistent with the caveats. If the rainfall row says high confidence while a caveat says months are preliminary or the product fell back to a coarser grid, ask which one is correct.',
        ],
      },
      {
        heading: 'Pass 4 — Missing evidence and what it cannot prove',
        bullets: [
          'A missing-evidence section should name absent layers, months, field data and out-of-scope claims.',
          'No remote-sensing pack proves carbon stock, biodiversity value, additionality, legal title or compliance by itself.',
          'Confidence is not a probability of approval. It describes fit between the sources, the boundary and the window.',
        ],
      },
      {
        heading: 'Write back with exact references',
        paragraphs: [
          'A useful review response is short and specific. Name the row, the figure and the question. For example: “Rainfall row: please state the reference period used for the normal and confirm whether any months are preliminary.” That is easier to get than a general request for more confidence.',
        ],
      },
    ],
    reviewerTakeaway:
      'The fastest review is not a shorter one; it is one that can point to a row. If the pack lets you do that, the follow-up conversation is about the project, not the file format.',
    sources: [
      { label: 'TNFD — LEAP approach', url: 'https://tnfd.global/' },
      { label: 'IFC Performance Standards', url: 'https://www.ifc.org/' },
      { label: 'CHIRPS v3.0 data archive (doi:10.15780/G2JQ0P)', url: 'https://doi.org/10.15780/G2JQ0P' },
    ],
    related: ['reviewers-baseline-checklist', 'what-your-lender-or-verifier-will-ask-next', 'why-rainfall-numbers-changed'],
    cta: { href: '/library/why-rainfall-numbers-changed', label: 'Read why rainfall numbers change' },
    faqs: [
      {
        q: 'How long should reviewing a baseline pack take?',
        a: 'A well-structured pack with an evidence register and manifest can usually be reviewed in 30 to 60 minutes for a single site. The time goes into checking scope and limits, not into hunting for sources.',
      },
      {
        q: 'What is the first thing to check?',
        a: 'The boundary and the time window. If the scope is undefined or the area figure is a bounding box rather than the polygon, the rest of the numbers are difficult to interpret.',
      },
    ],
    howToSteps: [
      'Write the decision, date and standard the evidence must support.',
      'Confirm the pinned boundary, true polygon area and exact time window.',
      'Read the evidence register for source, version, resolution, date, status and limit.',
      'Test the findings against the transition table, reference period and confidence reasons.',
      'Check the missing-evidence list and what the pack says it cannot prove.',
      'Send a short written request naming the exact row or figure you need clarified.',
    ],
  },
  {
    slug: 'what-your-lender-or-verifier-will-ask-next',
    title: 'What your lender or verifier will ask next',
    description:
      'The follow-up questions that arrive after a baseline is accepted: assumptions, re-baselining, comparability across sites, and how to answer from the file instead of rebuilding it.',
    category: 'After acceptance',
    datePublished: LIBRARY_DATE_PUBLISHED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '8 min read',
    answer:
      'After acceptance, reviewers ask about comparability, version history, next-period changes, the evidence behind a specific assumption, and whether field observations support the map. Answering them requires the baseline to remain versioned and linked to notes and change digests, not buried in an email attachment.',
    sections: [
      {
        heading: 'The questions that arrive after “accepted”',
        bullets: [
          '“Which version of the baseline is in the credit report?”',
          '“The boundary changed slightly — is this the same site?”',
          '“What happened in the next twelve months, compared with this baseline?”',
          '“Why does this rainfall anomaly differ from the national dataset?”',
          '“Can your field team confirm the land-cover class in this area?”',
          '“How does this site compare with the other sites in my portfolio?”',
          '“This number was revised — which one should we rely on?”',
        ],
      },
      {
        heading: 'Comparability across sites and products',
        paragraphs: [
          'A lender comparing several projects needs the same definition of boundary area, the same reference period for norms and comparable confidence rules. Differences in data availability are fine if they are stated; silent differences are not. If one site uses CHIRPS v3.0 and another falls back to ERA5 because it lies outside the 60°N–60°S domain, that must appear in the evidence register and the manifest.',
          'The same logic applies across time. Re-baselining with a new data release or a revised boundary creates a new version. The earlier reading should remain retrievable so the change can be explained.',
        ],
      },
      {
        heading: 'Re-baselining without rewriting history',
        bullets: [
          'Keep the original boundary and window pinned; record changes as a new version.',
          'Store notes against the exact version they concern.',
          'Bind field observations to a file name, count and hash so they can be compared later.',
          'Produce a plain-language change digest between versions: what changed, why, and what it means.',
          'Keep the review links, the source versions and the licence attribution with each version.',
        ],
      },
      {
        heading: 'What to say when the evidence cannot answer',
        paragraphs: [
          'Sometimes the right answer is that the baseline cannot support the follow-up: the grid is too coarse for the claim, the field sample is not representative, or no independent verification exists. Saying that in writing, with the limit named, is more useful than a confident answer that will not survive verification.',
        ],
      },
    ],
    reviewerTakeaway:
      'A static PDF ages quickly. Look for a version history, reviewer notes and a change digest tied to the same pinned baseline — that is what makes the next question answerable.',
    sources: [
      { label: 'Verra — VCS Standard', url: 'https://verra.org/' },
      { label: 'Gold Standard — Land Use & Forests requirements', url: 'https://www.goldstandard.org/' },
      { label: 'Plan Vivo Standard', url: 'https://www.planvivo.org/' },
      { label: 'TNFD — Disclosure recommendations', url: 'https://tnfd.global/' },
    ],
    related: ['after-acceptance-keeping-evidence-answerable', 'how-to-review-a-baseline-pack', 'what-a-baseline-can-and-cannot-prove'],
    cta: { href: '/workspace', label: 'See how the Evidence Room works' },
  },
  {
    slug: 'what-a-baseline-can-and-cannot-prove',
    title: 'What a baseline can and cannot prove',
    description:
      'An honest boundary for remote-sensing baselines: what elevation, land cover, vegetation, rainfall and field data can support — and the claims they cannot carry without separate assessment.',
    category: 'Review & verification',
    datePublished: LIBRARY_DATE_PUBLISHED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '7 min read',
    answer:
      'A baseline pack can show what a boundary looked like, what changed between dates and how confident the sources are for that window. It cannot prove impact, additionality or carbon or biodiversity value, is not a certification or legal opinion, and a confidence grade is not a probability of approval.',
    sections: [
      {
        heading: 'What the evidence can support',
        bullets: [
          'A pinned description of the study area: true polygon area, location, landscape context.',
          'Screen-level terrain description from a 30 m DEM with stated limits.',
          'Land-cover composition and cell-by-cell change between named years.',
          'Vegetation condition and change against a stated normal, with resolution and date.',
          'Rainfall totals and anomalies against a stated product and reference period.',
          'Placement of field observations against map classes, with flags where they disagree.',
        ],
      },
      {
        heading: 'What it cannot prove on its own',
        bullets: [
          'No causal impact or counterfactual: change between two dates is not proof that a project caused it.',
          'No carbon stock, emission reduction, removal or additionality determination.',
          'No soil health, species richness or biodiversity value assessment.',
          'No legal title, land tenure, compliance verdict or certification.',
          'No independent assurance or verification — those require a qualified independent party.',
          'No site-level microclimate from a 20–28 km weather grid.',
        ],
      },
      {
        heading: 'Why confidence is not a probability',
        paragraphs: [
          'A confidence grade describes how well the available source fits the question and the boundary: resolution, completeness, agreement between layers, and whether the reading is preliminary. A “high” grade does not mean an 80% chance of regulator approval, and a “medium” grade does not mean the project is weak. It means the evidence has a known limitation that the reviewer should see.',
        ],
      },
      {
        heading: 'Where field evidence changes the claim',
        paragraphs: [
          'Field points can test whether a mapped class matches the ground and can document what a model cannot see. They still sample rather than cover the boundary, so a baseline should state the count, dates, locations and any mismatch flags. Field data that agrees with the map strengthens confidence in that class; field data that disagrees is a finding, not a failure.',
        ],
      },
    ],
    reviewerTakeaway:
      'If a pack promises impact, additionality, carbon or biodiversity value from remote-sensing layers alone, treat that as a scope overreach. Ask which dedicated assessment will carry that claim.',
    sources: [
      { label: 'IFC Performance Standard 6', url: 'https://www.ifc.org/' },
      { label: 'TNFD — Recommendations and LEAP approach', url: 'https://tnfd.global/' },
      { label: 'Gold Standard — Safeguarding Principles', url: 'https://www.goldstandard.org/' },
      { label: 'RMI — Rocky Mountain Institute finance and climate work', url: 'https://rmi.org/' },
    ],
    related: ['how-to-read-a-land-cover-change-table', 'field-data-that-strengthens-a-baseline', 'why-rainfall-numbers-changed'],
    cta: { href: '/sample', label: 'Read the limits on a real sample' },
  },
  {
    slug: 'how-to-read-a-land-cover-change-table',
    title: 'How to read a land-cover change table',
    description:
      'How transitions, stable area, classifier drift and resolution affect a land-cover change figure — and why change is not the same thing as degradation.',
    category: 'Data & methods',
    datePublished: LIBRARY_DATE_PUBLISHED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '8 min read',
    answer:
      'A land-cover change table compares two classified maps cell by cell. Read the years, the resolution, the share of cells that changed, the largest transitions and the stable share. A change percentage is a map difference, not evidence of degradation, and it can include classifier drift between annual products.',
    sections: [
      {
        heading: 'What the table is comparing',
        paragraphs: [
          'Annual land-cover products assign each pixel to a class for a year. A change table counts how many pixels moved from one class to another between two named years. The numbers describe the two maps, not the ecological process behind them. Seasonal confusion is common in rangelands and shrublands: a dry season can look like bare or sparse ground, and management changes can look like class change.',
          'Always read the resolution first. At 250 m a pixel is about 6.25 hectares; at 10 m it is 100 square metres. A change percentage on a coarse grid and a fine grid are not interchangeable descriptions of the same site.',
        ],
      },
      {
        heading: 'A reading order for the table',
        steps: [
          'Check the from-year and to-year. Confirm both maps exist for those years and no missing year was silently skipped.',
          'Read the stable share and the changed share. They should sum to about 100%.',
          'Look at the top transitions: which class became which, and how many square kilometres.',
          'Compare the changed area with the site area (true polygon area, not bounding box).',
          'Check the resolution and confidence reason for classifier drift or mixed classes.',
          'Ask whether the change is consistent with known management, fire, rainfall or season — as a question, not an explanation.',
        ],
      },
      {
        heading: 'Change is not degradation',
        paragraphs: [
          'A transition from dense vegetation to open rangeland might reflect grazing, drought, fire, clearing or a classification artefact. Conversely, an increase in tree cover might be a plantation or an invasive species rather than restoration. Remote-sensing change describes the direction of a class label; degradation and impact are judgements that need context, field evidence and a counterfactual.',
        ],
      },
      {
        heading: 'Common traps',
        bullets: [
          'Reporting a changed percentage with no area and no years.',
          'Mixing two land-cover products between years so a classifier difference appears as real change.',
          'Treating a 250 m product as if it resolves a 10-hectare clearing.',
          'Presenting a transition table without the stable share, which hides whether the site is mostly unchanged.',
          'Calling “trees → rangeland” loss without checking whether the next map year is missing or the season differed.',
        ],
      },
    ],
    reviewerTakeaway:
      'Ask for the transition table, the years and the resolution. If “change” is presented as degradation or impact without field and counterfactual evidence, mark it as a map difference only.',
    sources: [
      { label: 'Esri 10 m Land Cover / Impact Observatory (Microsoft Planetary Computer catalog)', url: 'https://planetarycomputer.microsoft.com/dataset/io-lulc-annual-v02' },
      { label: 'TNFD — LEAP approach (state of nature)', url: 'https://tnfd.global/' },
      { label: 'IPCC — land use and land-cover change guidance', url: 'https://www.ipcc-nggip.iges.or.jp/' },
    ],
    related: ['what-a-baseline-can-and-cannot-prove', 'reviewers-baseline-checklist', 'field-data-that-strengthens-a-baseline'],
    cta: { href: '/library/why-rainfall-numbers-changed', label: 'See how source changes alter a reading' },
  },
  {
    slug: 'why-rainfall-numbers-changed',
    title: 'Why rainfall numbers changed: CHIRPS v3 vs ERA5',
    description:
      'What changed when GeoContextualize moved its default rainfall product to CHIRPS v3.0: 5.6 km daily resolution, 1991–2020 normal, final vs preliminary months, the 60°N–60°S domain and ERA5 fallback.',
    category: 'Data & methods',
    datePublished: LIBRARY_DATE_MODIFIED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '8 min read',
    answer:
      'GeoContextualize now reads rainfall from CHIRPS v3.0 — a daily 0.05° (about 5.6 km) satellite-and-gauge product — aggregated to monthly totals and compared with a 1991–2020 normal computed from final data. ERA5 (0.25°, about 27.8 km) remains the explicit alternative and automatic fallback outside CHIRPS v3.0’s 60°N–60°S land domain. Rainfall figures can differ from older readings because the product, resolution and reference archive changed, not because the weather was revised.',
    sections: [
      {
        heading: 'What changed',
        table: {
          headers: ['Property', 'CHIRPS v3.0 (new default)', 'ERA5 (alternative and fallback)'],
          rows: [
            ['Type', 'Observed satellite-and-gauge blend', 'Modelled reanalysis'],
            ['Native resolution', '0.05° daily (~5.5–5.6 km)', '0.25° hourly (~27.8 km)'],
            ['Period', 'Final 1981–present; preliminary 2025–present', '1940–present'],
            ['Domain', 'Land between 60°N and 60°S', 'Global'],
            ['Aggregation', 'Daily rates summed to complete-month totals', 'Monthly totals'],
            ['Normal', '1991–2020 from CHIRPS v3.0 final only', '1991–2020 from ERA5'],
            ['Licence', 'CC-BY-4.0', 'CC-BY-4.0 (Earthmover edition)'],
            ['DOI', '10.15780/G2JQ0P', '10.24381/cds.adbb2d47'],
          ],
        },
      },
      {
        heading: 'Why the numbers move',
        paragraphs: [
          'CHIRPS v3.0 and ERA5 are different measurements of rainfall, not two versions of the same number. ERA5 is a global reanalysis that assimilates observations into a model; CHIRPS combines satellite infrared estimates with station data and is available at a much finer grid. Over a 16,700 km² landscape such as Greater Mara, CHIRPS reads from about 313 grid cells where ERA5 reads from a handful, and the 1991–2020 normal is built from a different archive. A 2025 window can therefore show a different annual total and a different anomaly percentage even though both readings are honest.',
          'The change is a product migration, not a correction of one archive’s error. Older readings produced with CHIRPS v2.0 or ERA5 are invalidated by a processing-version bump so a v2 series can never be served as v3.',
        ],
      },
      {
        heading: 'Final versus preliminary months',
        paragraphs: [
          'CHIRPS v3.0 publishes final data monthly, after quality control, and preliminary data daily for recent periods. A reading uses final months for every completed month. Months after the latest complete final month are read from the preliminary product only when that product has a complete month, and each such month is named in preliminary_months, in the API payload, the manifest, the PDF and the Studio.',
          'If the current month is incomplete, it is not forced into a monthly total. A month is kept only when every calendar day is present and at least one study-area cell is finite. Missing days and missing months are listed as unreadable or incomplete rather than summed partially or filled.',
          'Any reading with preliminary months is downgraded in the rainfall confidence row and carries a caveat: provisional values may be revised when final data replace them.',
        ],
      },
      {
        heading: 'The 60°N–60°S limit and ERA5 fallback',
        bullets: [
          'CHIRPS v3.0 covers land between 60°N and 60°S. A boundary outside that domain is not clipped or guessed at.',
          'When a boundary is outside the domain, intersects no CHIRPS land cells, has no readable month in the window, or the CHIRPS store is unavailable, GeoContextualize falls back to ERA5.',
          'A fallback reading is labelled product: “rainfall” (ERA5), carries requested_product: “chirps”, and states the fallback reason in the caveats, evidence, manifest and UI.',
          'A fallback never returns an empty series silently.',
        ],
      },
      {
        heading: 'What a reviewer should check',
        steps: [
          'Read the product name and version in the rainfall row: CHIRPS v3.0 or ERA5.',
          'Check the reference period — it should be the 1991–2020 WMO normal, computed from final data.',
          'Confirm whether preliminary_months is non-empty and whether the confidence row was lowered accordingly.',
          'Check the resolution against the boundary: a 5.6 km cell is about 31 km²; a 27.8 km cell is about 774 km².',
          'Look for the 60°N–60°S domain caveat if the site is outside it or the reading fell back to ERA5.',
          'Check the attribution, licence and DOI in the evidence register or manifest.',
        ],
      },
      {
        heading: 'Attribution and licence',
        paragraphs: [
          'CHIRPS v3.0 is CC-BY-4.0. The attribution carried in every reading and PDF is: “UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org from the Climate Hazards Center data archive. Funk, C., Peterson, P., Harrison, L. et al. The Climate Hazards Center Infrared Precipitation with Stations, Version 3. Sci Data 13, 718 (2026), data https://doi.org/10.15780/G2JQ0P.” GeoContextualize is not endorsed by UCSB, the Climate Hazards Center or dynamical.org.',
        ],
      },
    ],
    reviewerTakeaway:
      'When rainfall figures differ between two versions of a pack, check the product, resolution, reference period and final/preliminary status before treating the difference as a data error. The evidence register and manifest name all four.',
    sources: [
      { label: 'CHIRPS v3.0 DOI and data archive', url: 'https://doi.org/10.15780/G2JQ0P' },
      { label: 'CHIRPS v3.0 STAC collection (final)', url: 'https://stac.dynamical.org/ucsb-chc-chirps-analysis-final/collection.json' },
      { label: 'CHIRPS v3.0 STAC collection (preliminary)', url: 'https://stac.dynamical.org/ucsb-chc-chirps-analysis-preliminary/collection.json' },
      { label: 'ERA5 single levels (Copernicus Climate Data Store)', url: 'https://doi.org/10.24381/cds.adbb2d47' },
    ],
    related: ['what-a-baseline-can-and-cannot-prove', 'how-to-review-a-baseline-pack', 'reviewers-baseline-checklist'],
    cta: { href: '/sources', label: 'Read all sources and licences' },
    faqs: [
      {
        q: 'Why is my rainfall total different from the previous version of the pack?',
        a: 'The default product changed from ERA5 (or CHIRPS v2.0) to CHIRPS v3.0, a finer daily satellite-and-gauge product with a 1991–2020 normal built from its own final archive. Different products and resolutions produce different totals and anomalies; the product and version are named in the evidence register.',
      },
      {
        q: 'Does a preliminary month change my confidence grade?',
        a: 'Yes. A reading that includes preliminary CHIRPS v3.0 months has its rainfall confidence lowered to medium and carries a caveat that provisional values may be revised.',
      },
      {
        q: 'What happens for a site above 60°N or below 60°S?',
        a: 'CHIRPS v3.0 covers land between 60°N and 60°S. A boundary outside that domain automatically falls back to ERA5, with product “rainfall”, requested_product “chirps” and a plain-language fallback reason in the caveats, manifest and UI.',
      },
    ],
  },
  {
    slug: 'field-data-that-strengthens-a-baseline',
    title: 'Field data that actually strengthens a baseline',
    description:
      'What to collect, how to format CSV or GeoJSON observations, how to flag disagreements and sampling gaps, and why a few honest points beat a large unverifiable spreadsheet.',
    category: 'Field evidence',
    datePublished: LIBRARY_DATE_PUBLISHED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '8 min read',
    answer:
      'Field data strengthens a baseline when each observation has coordinates, a timestamp, an observer or source, a class or measurement and a note, falls inside the boundary and window, and is joined to the same pinned reading. CSV or GeoJSON works; a few well-located points with honest flags beat hundreds of undated rows.',
    sections: [
      {
        heading: 'What makes a field observation usable',
        bullets: [
          'Location: longitude and latitude in WGS84 decimal degrees, or a GeoJSON Point geometry.',
          'Date or timestamp: ISO date at minimum; time helps if conditions matter.',
          'Class or measurement: the same vocabulary the baseline uses where possible (for example rangeland, trees, crops, built, water).',
          'Observer or source: who recorded it or which device/survey exported it.',
          'Note: anything the class cannot carry — grazing pressure, season, recent fire, erosion, uncertainty.',
          'File name and row count travel with the reading so a reviewer can trace the sample.',
        ],
      },
      {
        heading: 'CSV and GeoJSON templates',
        paragraphs: [
          'A CSV can use these column names; the Studio also accepts common spreadsheet exports. A GeoJSON FeatureCollection can use the same fields inside properties with Point geometry.',
        ],
        table: {
          headers: ['Field', 'Example', 'Why it matters'],
          rows: [
            ['lon', '36.1524', 'WGS84 longitude, decimal degrees'],
            ['lat', '-1.4310', 'WGS84 latitude, decimal degrees'],
            ['timestamp', '2025-06-14', 'Observation date; must fall inside the reading window'],
            ['class', 'rangeland', 'Matches or maps to a land-cover class'],
            ['observer', 'field team A', 'Provenance and repeatability'],
            ['note', 'burned patch, recovering', 'Context the map cannot show'],
            ['confidence', 'medium', 'Observer uncertainty, optional'],
          ],
        },
      },
      {
        heading: 'Sampling and representativeness',
        paragraphs: [
          'Field points sample a site; they do not cover it. If points were chosen opportunistically along roads or near water, say so. A small stratified sample — a handful of points in each major land-cover class, including hard-to-reach areas if possible — is more useful than many points in one corner. Report the count and dates rather than calling the sample “representative” without evidence.',
          'The baseline should flag disagreement between the field class and the mapped class. A mismatch can mean the map is coarse, the season differs, or the boundary includes a recent change; each is a finding for the reviewer.',
        ],
      },
      {
        heading: 'What not to attach',
        bullets: [
          'Personal contact details or identifiers that are not needed for the evidence check.',
          'Undated points with only a class label and no location precision.',
          'Points outside the boundary presented as validation of the boundary.',
          'A single “ground-truthed” claim with no file, count or dates behind it.',
        ],
      },
    ],
    reviewerTakeaway:
      'Look for the file name, count, dates, geometry and mismatch flags. Field data that is modest but traceable makes a baseline stronger; a large unverifiable spreadsheet does not.',
    sources: [
      { label: 'IFC Performance Standard 6', url: 'https://www.ifc.org/' },
      { label: 'Gold Standard — stakeholder and field verification guidance', url: 'https://www.goldstandard.org/' },
      { label: 'Plan Vivo Standard', url: 'https://www.planvivo.org/' },
      { label: 'KoboToolbox — export formats', url: 'https://www.kobotoolbox.org/' },
    ],
    related: ['what-a-baseline-can-and-cannot-prove', 'how-to-review-a-baseline-pack', 'reviewers-baseline-checklist'],
    cta: { href: '/app', label: 'Attach field data in the Studio' },
  },
  {
    slug: 'how-to-choose-a-geospatial-evidence-vendor',
    title: 'How to choose a geospatial evidence vendor',
    description:
      'The questions the category avoids: resolution, provenance, reference periods, limits, licensing, versioning and what happens after acceptance. A plain buyer’s guide for conservation and nature-finance teams.',
    category: 'Buying & scoping',
    datePublished: LIBRARY_DATE_PUBLISHED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '8 min read',
    answer:
      'Choose a vendor that states the boundary definition, data versions, resolutions, reference periods, licences and limits in the artefact itself; gives you exports and a manifest rather than only a dashboard; keeps versions and reviewer questions after acceptance; and is explicit about what it does not certify.',
    sections: [
      {
        heading: 'Ask for the artefact, not the demo',
        paragraphs: [
          'A dashboard can look authoritative while hiding its assumptions. Ask for one real reading of a boundary you know, with the evidence register, manifest, limits and exports. Then check whether the numbers can be traced to a named public dataset and a stated method.',
        ],
      },
      {
        heading: 'The questions worth asking',
        bullets: [
          'How is area calculated — true polygon geodesic area or the bounding box — and where is each used?',
          'Which data products, versions and dates are used, and what is their native resolution against the site?',
          'What reference period is used for anomalies, and is the normal computed from the same product as the reading?',
          'How are missing months, preliminary data or fallbacks handled, and are they visible in the output?',
          'Are licences, attribution and DOIs included in the exported files and PDF?',
          'Can I export PDF, CSV, JSON and a manifest with hashes, without asking permission?',
          'What happens when a reviewer asks a follow-up six months later — versions, notes, change digest?',
          'What does the vendor explicitly refuse to claim: certification, legal advice, carbon or biodiversity value, additionality, independent assurance?',
          'Who is the evidence for — the buyer or the reviewer — and does the output read like it?',
        ],
      },
      {
        heading: 'Signals of a weaker offering',
        bullets: [
          'A single opaque score with no per-source rows or reasons.',
          'No date, version or resolution next to a map layer.',
          'Conflating change with degradation or impact.',
          'A price based on “insights” rather than a fixed boundary, window and deliverable.',
          'No export or manifest, locking the evidence inside a subscription.',
          'Claims of being “verifier-approved”, “certified” or “AI-powered” without a specified standard or audit.',
        ],
      },
      {
        heading: 'Where GeoContextualize fits',
        paragraphs: [
          'GeoContextualize produces source-traced baseline and change evidence from public Earth-observation sources, with exports and an Evidence Room for the questions after acceptance. It is not a certification, a VVB, a legal opinion or an impact assessment. If you need carbon or biodiversity quantification, independent assurance or legal advice, you need those specialists — and the baseline pack is designed to give them a cleaner starting file.',
        ],
      },
    ],
    reviewerTakeaway:
      'The best vendor makes your review easier, not more dependent. If the output does not let you point to a source row, a limit and a manifest, you are buying a picture rather than evidence.',
    sources: [
      { label: 'TNFD — Nature-related disclosure framework', url: 'https://tnfd.global/' },
      { label: 'RMI — Rocky Mountain Institute', url: 'https://rmi.org/' },
      { label: 'CHIRPS v3.0 data archive (doi:10.15780/G2JQ0P)', url: 'https://doi.org/10.15780/G2JQ0P' },
    ],
    related: ['reviewers-baseline-checklist', 'what-a-baseline-can-and-cannot-prove', 'after-acceptance-keeping-evidence-answerable'],
    cta: { href: '/pricing', label: 'See transparent pricing' },
  },
  {
    slug: 'after-acceptance-keeping-evidence-answerable',
    title: 'After acceptance: keeping evidence answerable',
    description:
      'Why a baseline should stay a living record: versions, reviewer notes, change digests and field observations tied to the same pinned boundary and window.',
    category: 'After acceptance',
    datePublished: LIBRARY_DATE_PUBLISHED,
    dateModified: LIBRARY_DATE_MODIFIED,
    readingTime: '7 min read',
    answer:
      'After a baseline is accepted, keep the evidence answerable by pinning the original version, recording each boundary or window change as a new version with a plain-language digest, tying reviewer notes to the exact version, and keeping exports and the manifest with the licence and attribution intact.',
    sections: [
      {
        heading: 'Acceptance starts the record, not ends it',
        paragraphs: [
          'A baseline is a statement about a boundary and a window at a moment in time. The next period arrives, a reviewer asks about an assumption, a boundary is corrected, or a source is updated. If the only artefact is a PDF in an inbox, every follow-up becomes a rebuild or a guess.',
        ],
      },
      {
        heading: 'What an Evidence Room should hold',
        bullets: [
          'The pinned boundary, window and reading for each version.',
          'A change digest that says what changed between versions and why.',
          'Reviewer notes and questions attached to the version they concern.',
          'Field observations bound to the reading with file name, count and hash.',
          'The manifest, exports and source attribution for each version.',
          'A reviewer link that shows the dossier read-only, without edit access.',
        ],
      },
      {
        heading: 'Versioning rules that prevent confusion',
        steps: [
          'Never overwrite a reading that has been shared; create a new version.',
          'Record the reason for the new version in one sentence.',
          'Keep the old reviewer link resolving to the old version, or state clearly what changed.',
          'Re-run the same checks after a source migration — for example CHIRPS v3.0 — and name the processing version.',
          'Keep field observations attached to the version they were collected against.',
        ],
      },
      {
        heading: 'The handover test',
        paragraphs: [
          'A useful test: if someone new joins the review six months from now with only the reviewer link and the manifest, can they tell which boundary and window were assessed, which sources were used, what was missing and what changed since? If yes, the evidence is answerable. If no, the record lives in someone’s memory rather than in the file.',
        ],
      },
    ],
    reviewerTakeaway:
      'Ask whether the reviewer link resolves to a versioned reading and whether a change digest exists. That tells you more about long-term evidence quality than the polish of the first PDF.',
    sources: [
      { label: 'Verra — VCS Standard (monitoring and verification)', url: 'https://verra.org/' },
      { label: 'Gold Standard — monitoring and reporting', url: 'https://www.goldstandard.org/' },
      { label: 'TNFD — Disclosure recommendations', url: 'https://tnfd.global/' },
    ],
    related: ['what-your-lender-or-verifier-will-ask-next', 'reviewers-baseline-checklist', 'how-to-review-a-baseline-pack'],
    cta: { href: '/workspace', label: 'Open the Evidence Room' },
  },
];

export const GUIDE_BY_SLUG: Record<string, LibraryGuide> = Object.fromEntries(
  GUIDES.map((guide) => [guide.slug, guide]),
);

export const GLOSSARY: Array<{ term: string; definition: string; guide?: string }> = [
  {
    term: 'Reviewer-ready baseline pack',
    definition:
      'A source-traced description of one boundary and one time window written for the person who has to check it: what is here, what changed, how confident the evidence is, what is missing, with sources, dates, resolutions, licences and limits beside the figures. It is not a certification or a verdict.',
    guide: 'how-to-review-a-baseline-pack',
  },
  {
    term: 'Evidence Room',
    definition:
      'The workspace that keeps a baseline answerable after delivery: versioned readings, reviewer notes, reviewer links, field observations and a what-changed digest tied to the same pinned boundary and window.',
    guide: 'after-acceptance-keeping-evidence-answerable',
  },
  {
    term: 'Evidence manifest',
    definition:
      'A machine-readable record of a reading: boundary hash, summary hash, window, datasets, source versions, licences, attribution, resolutions, confidence rows and field-observation count and hash. It lets someone check later exactly which reading they are looking at.',
    guide: 'reviewers-baseline-checklist',
  },
  {
    term: 'Confidence grade',
    definition:
      'A per-source statement of how well the evidence fits the boundary, window and question, with a written reason. Grades are high, medium or low; they describe source fit and completeness, not a probability of approval or a compliance score.',
    guide: 'what-a-baseline-can-and-cannot-prove',
  },
  {
    term: 'Baseline window',
    definition:
      'The exact start and end dates a reading covers. Monthly rainfall and vegetation series include only complete months; partial or missing months are listed rather than filled.',
    guide: 'why-rainfall-numbers-changed',
  },
  {
    term: 'Land-cover change',
    definition:
      'The cell-by-cell difference between two classified land-cover maps for named years, reported as changed area, changed share, stable share and a transition table. It describes map differences, not degradation or causal impact.',
    guide: 'how-to-read-a-land-cover-change-table',
  },
  {
    term: 'Reference period',
    definition:
      'The normal against which anomalies are measured. GeoContextualize uses the WMO 1991–2020 normal, computed from the same product as the reading: CHIRPS v3.0 final data for the CHIRPS rainfall product and ERA5 for the ERA5 product.',
    guide: 'why-rainfall-numbers-changed',
  },
  {
    term: 'Final vs preliminary',
    definition:
      'CHIRPS v3.0 final months are quality-controlled and published monthly; preliminary months are provisional and published sooner. A reading uses final months for completed months and flags any preliminary month explicitly in the payload, manifest, PDF and interface.',
    guide: 'why-rainfall-numbers-changed',
  },
  {
    term: 'Field observation',
    definition:
      'A dated, located record collected on the ground — class, measurement, observer and note — attached to the same baseline as the remote-sensing layers. Field points sample the boundary; they do not cover it.',
    guide: 'field-data-that-strengthens-a-baseline',
  },
  {
    term: 'What it is not',
    definition:
      'GeoContextualize is not a certification body, VVB, legal opinion, independent assurance or carbon/biodiversity quantification tool. A baseline pack does not prove impact, additionality, carbon value or compliance.',
    guide: 'what-a-baseline-can-and-cannot-prove',
  },
];

export const FAQS: Array<{ q: string; a: string; group: string }> = [
  {
    group: 'Product',
    q: 'What is a reviewer-ready baseline pack?',
    a: 'It is a source-traced record of one boundary and one time window written so a lender, fund, VVB or technical adviser can check it without a call: what is here, what changed, how confident the evidence is, what is missing, and the sources, dates, resolutions, licences and limits behind each figure.',
  },
  {
    group: 'Product',
    q: 'Is GeoContextualize a certification?',
    a: 'No. It is source-traced baseline and change evidence. It is not a certification, compliance verdict, legal opinion, independent assurance or VVB verification, and confidence grades are not probabilities of approval.',
  },
  {
    group: 'Product',
    q: 'How is it different from a GIS consultant?',
    a: 'A consultant brings judgement, local context and bespoke analysis. GeoContextualize delivers a repeatable, fixed-scope evidence pack with exports, a manifest and a versioned room in days. Many teams use both: the pack carries the standard evidence and the consultant focuses on interpretation.',
  },
  {
    group: 'Data',
    q: 'What data sources does it use?',
    a: 'Copernicus DEM GLO-30 for elevation and terrain, Esri 10 m annual land cover for land cover and history, MODIS/Landsat/Sentinel-2 for vegetation, and CHIRPS v3.0 by default for rainfall (0.05° daily aggregated monthly, 1991–2020 normal) with ERA5 (0.25°) as the explicit alternative and automatic fallback outside CHIRPS’s 60°N–60°S domain. Sources, versions, DOIs and CC-BY-4.0 licences are listed in /sources and in every evidence register.',
  },
  {
    group: 'Data',
    q: 'Does it work in South Africa, Kenya and Brazil?',
    a: 'Yes. The three sample packs are real readings of Greater Mara (Kenya), O.R. Tambo (Eastern Cape, South Africa) and Brasil Novo (Pará, Brazil). All are within CHIRPS v3.0’s 60°N–60°S land domain, so rainfall uses CHIRPS v3.0.',
  },
  {
    group: 'Data',
    q: 'Why did rainfall numbers change?',
    a: 'The default rainfall product moved from ERA5/CHIRPS v2.0 to CHIRPS v3.0: a daily 0.05° (~5.6 km) satellite-and-gauge product with a 1991–2020 normal computed from final data. Different products, resolution and archives produce different totals and anomalies. Preliminary months are flagged, and a processing-version bump prevents old v2 series from being served as v3.',
  },
  {
    group: 'Pricing',
    q: 'What does it cost?',
    a: 'The Baseline Pack is $2,500 per site one-time: one boundary, one window, all five sources, field-data enrichment, a human-checked final PDF/CSV/JSON/manifest, one revision round and Evidence Room onboarding. The Evidence Room is $500/month (Starter) or $1,500/month (Professional), with annual billing at ten times monthly (two months free). Enterprise is custom. Reading one boundary in the Studio is free and produces a clearly marked DRAFT reading.',
  },
  {
    group: 'Limits',
    q: 'What does it not measure?',
    a: 'It does not measure soil carbon, species richness or biodiversity value, additionality or counterfactual impact, legal title or compliance. It cannot give site-level microclimate from a 20–28 km weather grid, and it is not certification, legal advice or independent assurance.',
  },
  {
    group: 'After acceptance',
    q: 'What happens after the baseline is accepted?',
    a: 'The pack lives in the Evidence Room with versions, reviewer notes, a reviewer link and a change digest. When the next period arrives or a reviewer asks about an assumption, you answer from the versioned record instead of rebuilding it.',
  },
  {
    group: 'Product',
    q: 'Is there a free way to try it?',
    a: 'Yes. Read one boundary in the Studio for free and download a clearly marked DRAFT reading (PDF/CSV/JSON/manifest) with no reviewer link. The Reviewer’s Baseline Checklist and the Library guides are free, ungated and need no email. The paid Baseline Pack is the human-checked final pack with one revision round and Evidence Room onboarding.',
  },
  {
    group: 'Product',
    q: 'Can I use the sample files?',
    a: 'Yes, with attribution. They are real readings of real boundaries and include PDF, CSV, JSON and manifest exports. Public datasets remain under their own licences (CC-BY-4.0 for CHIRPS v3.0 and ERA5); the reading structure and text are GeoContextualize’s.',
  },
  {
    group: 'Product',
    q: 'Who is GeoContextualize not for?',
    a: 'Teams without an active deadline or reviewer; anyone needing certification, legal advice or independent assurance; carbon, biodiversity or soil quantification; site-level microclimate from a coarse weather grid; a generic map or weather-catalog viewer; or a PDF without attaching field data or sharing a boundary.',
  },
];

export const FAQ_GROUPS = Array.from(new Set(FAQS.map((item) => item.group)));
