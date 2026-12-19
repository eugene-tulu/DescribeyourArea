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
  confidence: string;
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
  reviewerUrl: string;
  downloads: {
    pdf: string;
    csv: string;
    json: string;
    manifest: string;
  };
}

export const SAMPLES: SampleSlide[] = [
  {
    "id": "greater-mara",
    "tab": "Greater Mara \u00b7 Kenya",
    "kicker": "East Africa \u00b7 Greater Mara Ecosystem",
    "title": "Greater Mara baseline pack",
    "displayTitle": "Greater Mara baseline pack",
    "tagline": "A real 16,704 km\u00b2 Greater Mara, Kenya reading taken from the live dashboard: 80.3% rangeland, 10.1% land-cover change (2017\u20132023), 1,065 mm rainfall in 2025 \u2014 and the limits that come with it.",
    "location": "Greater Mara, Kenya",
    "window": "2025-01-01 \u2192 2025-12-31",
    "windowShort": "2025 \u00b7 full year",
    "area": "16,704 km\u00b2",
    "topLine": "80.3% rangeland, 15.8% trees, 3.6% crops (2023 classification).",
    "figures": [
      {
        "label": "Area",
        "value": "16,704 km\u00b2",
        "note": "Boundary \u00b7 equal-area bbox"
      },
      {
        "label": "Elevation",
        "value": "1,824 m",
        "note": "Mean \u00b7 602\u20132,662 m \u00b7 Copernicus DEM"
      },
      {
        "label": "Land cover",
        "value": "80.3% rangeland",
        "note": "15.8% trees, 3.6% crops \u00b7 2023 \u00b7 resolved at 250 m"
      },
      {
        "label": "Land-cover change",
        "value": "10.1%",
        "note": "Changed 2017\u20132023 \u00b7 \u2248818 km\u00b2"
      },
      {
        "label": "Vegetation",
        "value": "NDVI 0.51",
        "note": "Mean of 4 scenes \u00b7 MODIS MOD13Q1 (250 m, 16-day) \u00b7 250 m"
      },
      {
        "label": "Rainfall",
        "value": "1,065 mm",
        "note": "12 months \u00b7 +6.6% vs normal \u00b7 CHIRPS v2.0 (satellite and gauge, 0.05 degrees), via Digital Earth Africa"
      }
    ],
    "findings": [
      {
        "n": "01",
        "title": "What is here",
        "body": "80.3% rangeland, 15.8% trees, 3.6% crops (2023 classification). Mean elevation is 1,824 m (highly variable or mountainous). Rainfall over the 12 available months of 2025 totalled 1,065 mm, +6.6% vs the stated normal."
      },
      {
        "n": "02",
        "title": "What changed",
        "body": "10.1% of analysis cells changed land-cover class between 2017 and 2023 \u2014 about 818 km\u00b2. The largest transition is rangeland to trees (52% of changed cells); next is crops to rangeland (19%). Change is a cell-by-cell comparison of annual maps, not a causal attribution."
      },
      {
        "n": "03",
        "title": "How confident we are",
        "body": "Boundary: high \u2014 Valid polygon with 256 vertices. Elevation: medium \u2014 Elevation extrema are flagged as outliers. Land cover: medium \u2014 Resolution is 250.0 m. Vegetation: high \u2014 Source returned a complete result for the selected window. Rainfall: high \u2014 Source returned a complete result for the selected window."
      },
      {
        "n": "04",
        "title": "What is missing",
        "body": "field observations (none attached; land-cover agreement with the ground is untested); Elevation: 92% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land; Rainfall series ends 2025-12-01; soil, species/biodiversity value, carbon stock and additionality are not measured by this pack."
      }
    ],
    "evidence": [
      {
        "dataset": "Boundary",
        "answers": "What area is being judged?",
        "source": "GME_Maasai_mara.geojson",
        "when": "Pinned for this reading",
        "confidence": "High",
        "limit": "Depends on the outline supplied. No cadastral or legal verification."
      },
      {
        "dataset": "Elevation & terrain",
        "answers": "What is the physical setting?",
        "source": "Copernicus DEM GLO-30 (30 m, TanDEM-X)",
        "when": "2021 release",
        "confidence": "Medium",
        "limit": "92% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land."
      },
      {
        "dataset": "Land cover",
        "answers": "What is here now?",
        "source": "Esri 10 m Land Cover",
        "when": "2023-01-01 \u2192 2023-12-31",
        "confidence": "Medium",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Land-cover history",
        "answers": "What changed?",
        "source": "Esri 10 m Land Cover (Impact Observatory, Sentinel-2)",
        "when": "2017-01-01 \u2192 2023-12-31",
        "confidence": "\u2014",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Vegetation",
        "answers": "How is the cover performing?",
        "source": "MODIS MOD13Q1 (250 m, 16-day)",
        "when": "2016-12-16 \u2192 2026-12-16",
        "confidence": "High",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Rainfall",
        "answers": "Was the window normal?",
        "source": "CHIRPS v2.0 (satellite and gauge, 0.05 degrees), via Digital Earth Africa",
        "when": "2025-01-01 \u2192 2025-12-31",
        "confidence": "High",
        "limit": "Gridded product; check its resolution against the boundary. Series ends 2025-12-01."
      },
      {
        "dataset": "Field observations",
        "answers": "Does the ground agree?",
        "source": "None attached in this sample",
        "when": "\u2014",
        "confidence": "Unconfirmed",
        "limit": "Upload CSV/GeoJSON/Kobo/ODK or connect ArcGIS/EarthRanger to close this gap."
      }
    ],
    "manifest": {
      "schema": "geocontext.evidence-manifest.v1",
      "application_version": "1.23.0",
      "window": {
        "start": "2025-01-01",
        "end": "2025-12-31"
      },
      "datasets": [
        "dem",
        "landcover",
        "landcover_history",
        "ndvi",
        "rainfall"
      ],
      "area": {
        "label": null,
        "bbox_area_km2": 16704.36,
        "bbox": [
          34.77798194400003,
          -2.1067465069999685,
          36.080073510000034,
          -1.0640831729999718
        ],
        "quality": null
      },
      "boundary_sha256": "2e430ec17f8319728a348482be3169ebfbc2bf7d58e959b0fa3a6c7173cce0f7",
      "summary_sha256": "9bf051f2b0d17af60517dc688ac0806f6df48dbd6e2b80bbe860958057396fa7",
      "field_observations": {
        "count": 0,
        "file_name": null
      },
      "confidence": {
        "rows": [
          {
            "label": "Boundary",
            "grade": "high",
            "reasons": [
              "Valid polygon with 256 vertices."
            ]
          },
          {
            "label": "Elevation",
            "grade": "medium",
            "reasons": [
              "Elevation extrema are flagged as outliers."
            ]
          },
          {
            "label": "Land cover",
            "grade": "medium",
            "reasons": [
              "Resolution is 250.0 m."
            ]
          },
          {
            "label": "Vegetation",
            "grade": "high",
            "reasons": [
              "Source returned a complete result for the selected window."
            ]
          },
          {
            "label": "Rainfall",
            "grade": "high",
            "reasons": [
              "Source returned a complete result for the selected window."
            ]
          }
        ],
        "verdict": "defensible_with_caveats",
        "label": "Defensible with caveats"
      }
    },
    "whatsMissing": [
      "No field observations attached; ground agreement is untested.",
      "Elevation: 92% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land.",
      "Rainfall series ends 2025-12-01.",
      "Soil, species/biodiversity value, carbon stocks and additionality are out of scope."
    ],
    "reviewerUrl": "https://geocontextualize.tech/d/909f82fff31a7805",
    "downloads": {
      "pdf": "/samples/greater-mara-pack.pdf",
      "csv": "/samples/greater-mara-series.csv",
      "json": "/samples/greater-mara-reading.json",
      "manifest": "/samples/greater-mara-manifest.json"
    }
  },
  {
    "id": "eastern-cape",
    "tab": "Eastern Cape \u00b7 South Africa",
    "kicker": "Southern Africa \u00b7 Eastern Cape rangelands",
    "title": "O.R. Tambo baseline pack",
    "displayTitle": "O.R. Tambo baseline pack",
    "tagline": "A real 23,611 km\u00b2 O.R. Tambo, Eastern Cape, South Africa reading taken from the live dashboard: 52.6% rangeland, 17.7% land-cover change (2017\u20132023), 1,149 mm rainfall in 2025 \u2014 and the limits that come with it.",
    "location": "O.R. Tambo, Eastern Cape, South Africa",
    "window": "2025-01-01 \u2192 2025-12-31",
    "windowShort": "2025 \u00b7 full year",
    "area": "23,611 km\u00b2",
    "topLine": "52.6% rangeland, 23.8% trees, 11.3% built area (2023 classification).",
    "figures": [
      {
        "label": "Area",
        "value": "23,611 km\u00b2",
        "note": "Boundary \u00b7 equal-area bbox"
      },
      {
        "label": "Elevation",
        "value": "681 m",
        "note": "Mean \u00b7 2\u20131,733 m \u00b7 Copernicus DEM"
      },
      {
        "label": "Land cover",
        "value": "52.6% rangeland",
        "note": "23.8% trees, 11.3% built area \u00b7 2023 \u00b7 resolved at 250 m"
      },
      {
        "label": "Land-cover change",
        "value": "17.7%",
        "note": "Changed 2017\u20132023 \u00b7 \u22482,147 km\u00b2"
      },
      {
        "label": "Vegetation",
        "value": "NDVI 0.64",
        "note": "Mean of 4 scenes \u00b7 MODIS MOD13Q1 (250 m, 16-day) \u00b7 250 m"
      },
      {
        "label": "Rainfall",
        "value": "1,149 mm",
        "note": "11 months \u00b7 +25.1% vs normal \u00b7 ERA5 (Earthmover Icechunk edition)"
      }
    ],
    "findings": [
      {
        "n": "01",
        "title": "What is here",
        "body": "52.6% rangeland, 23.8% trees, 11.3% built area (2023 classification). Mean elevation is 681 m (highly variable or mountainous), mean slope 6.6\u00b0. Rainfall over the 11 available months of 2025 totalled 1,149 mm, +25.1% vs the stated normal."
      },
      {
        "n": "02",
        "title": "What changed",
        "body": "17.7% of analysis cells changed land-cover class between 2017 and 2023 \u2014 about 2,147 km\u00b2. The largest transition is crops to rangeland (30% of changed cells); next is rangeland to trees (22%). Change is a cell-by-cell comparison of annual maps, not a causal attribution."
      },
      {
        "n": "03",
        "title": "How confident we are",
        "body": "Boundary: high \u2014 Valid polygon with 1435 vertices. Elevation: high \u2014 Source returned a complete result for the selected window. Land cover: medium \u2014 Resolution is 250.0 m. Vegetation: high \u2014 Source returned a complete result for the selected window. Rainfall: high \u2014 Source returned a complete result for the selected window."
      },
      {
        "n": "04",
        "title": "What is missing",
        "body": "field observations (none attached; land-cover agreement with the ground is untested); Elevation: 94% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land; Terrain: slope, aspect and ruggedness are modelled from the 30 m Copernicus DEM (about 4 m vertical accuracy). That grid cannot resolve a gully, cut slope or stockpile edge; use it to screen and describe, not to certify site stability. Aspect is only named where at least 1% of the area is steeper than 2\u00b0; Rainfall series ends 2025-12; soil, species/biodiversity value, carbon stock and additionality are not measured by this pack."
      }
    ],
    "evidence": [
      {
        "dataset": "Boundary",
        "answers": "What area is being judged?",
        "source": "geoBoundaries ZAF ADM2 \u00b7 O.R. Tambo",
        "when": "Pinned for this reading",
        "confidence": "High",
        "limit": "Depends on the outline supplied. No cadastral or legal verification."
      },
      {
        "dataset": "Elevation & terrain",
        "answers": "What is the physical setting?",
        "source": "Copernicus DEM GLO-30 (30 m, TanDEM-X)",
        "when": "2021 release",
        "confidence": "High",
        "limit": "94% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land."
      },
      {
        "dataset": "Land cover",
        "answers": "What is here now?",
        "source": "Esri 10 m Land Cover",
        "when": "2023-01-01 \u2192 2023-12-31",
        "confidence": "Medium",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Land-cover history",
        "answers": "What changed?",
        "source": "Esri 10 m Land Cover (Impact Observatory, Sentinel-2)",
        "when": "2017-01-01 \u2192 2023-12-31",
        "confidence": "\u2014",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Vegetation",
        "answers": "How is the cover performing?",
        "source": "MODIS MOD13Q1 (250 m, 16-day)",
        "when": "2025-01-01 \u2192 2025-12-31",
        "confidence": "High",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Rainfall",
        "answers": "Was the window normal?",
        "source": "ERA5 (Earthmover Icechunk edition)",
        "when": "2025-01-01 \u2192 2025-12-31",
        "confidence": "High",
        "limit": "Gridded product; check its resolution against the boundary. Series ends 2025-12."
      },
      {
        "dataset": "Field observations",
        "answers": "Does the ground agree?",
        "source": "None attached in this sample",
        "when": "\u2014",
        "confidence": "Unconfirmed",
        "limit": "Upload CSV/GeoJSON/Kobo/ODK or connect ArcGIS/EarthRanger to close this gap."
      }
    ],
    "manifest": {
      "schema": "geocontext.evidence-manifest.v1",
      "application_version": "1.23.0",
      "window": {
        "start": "2025-01-01",
        "end": "2025-12-31"
      },
      "datasets": [
        "dem",
        "landcover",
        "landcover_history",
        "ndvi",
        "rainfall"
      ],
      "area": {
        "label": null,
        "bbox_area_km2": 23611.49,
        "bbox": [
          28.302029998000023,
          -32.05934999799996,
          30.04764,
          -30.77166959899995
        ],
        "quality": null
      },
      "boundary_sha256": "7c5ff1d1883a53ccd4d574e8c3d4880b14b00bc36f7acbd8112bf3c3e5bf8f78",
      "summary_sha256": "8702edf2b4d95beb09ac8922d626f5f7dfa90351bf63752b93ee554b0b1c7f54",
      "field_observations": {
        "count": 0,
        "file_name": null
      },
      "confidence": {
        "rows": [
          {
            "label": "Boundary",
            "grade": "high",
            "reasons": [
              "Valid polygon with 1435 vertices."
            ]
          },
          {
            "label": "Elevation",
            "grade": "high",
            "reasons": [
              "Source returned a complete result for the selected window."
            ]
          },
          {
            "label": "Land cover",
            "grade": "medium",
            "reasons": [
              "Resolution is 250.0 m."
            ]
          },
          {
            "label": "Vegetation",
            "grade": "high",
            "reasons": [
              "Source returned a complete result for the selected window."
            ]
          },
          {
            "label": "Rainfall",
            "grade": "high",
            "reasons": [
              "Source returned a complete result for the selected window."
            ]
          }
        ],
        "verdict": "defensible_with_caveats",
        "label": "Defensible with caveats"
      }
    },
    "whatsMissing": [
      "No field observations attached; ground agreement is untested.",
      "Elevation: 94% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land.",
      "Terrain: slope, aspect and ruggedness are modelled from the 30 m Copernicus DEM (about 4 m vertical accuracy). That grid cannot resolve a gully, cut slope or stockpile edge; use it to screen and describe, not to certify site stability. Aspect is only named where at least 1% of the area is steeper than 2\u00b0.",
      "Soil, species/biodiversity value, carbon stocks and additionality are out of scope."
    ],
    "reviewerUrl": "https://geocontextualize.tech/d/8466692d60474135",
    "downloads": {
      "pdf": "/samples/eastern-cape-pack.pdf",
      "csv": "/samples/eastern-cape-series.csv",
      "json": "/samples/eastern-cape-reading.json",
      "manifest": "/samples/eastern-cape-manifest.json"
    }
  },
  {
    "id": "xingu",
    "tab": "Par\u00e1 \u00b7 Brazil",
    "kicker": "South America \u00b7 Xingu basin frontier",
    "title": "Brasil Novo baseline pack",
    "displayTitle": "Brasil Novo baseline pack",
    "tagline": "A real 14,522 km\u00b2 Brasil Novo, Par\u00e1, Brazil reading taken from the live dashboard: 67.8% trees, 7.6% land-cover change (2017\u20132023), 1,465 mm rainfall in 2025 \u2014 and the limits that come with it.",
    "location": "Brasil Novo, Par\u00e1, Brazil",
    "window": "2025-01-01 \u2192 2025-12-31",
    "windowShort": "2025 \u00b7 full year",
    "area": "14,522 km\u00b2",
    "topLine": "67.8% trees, 31.8% rangeland, 0.2% crops (2023 classification).",
    "figures": [
      {
        "label": "Area",
        "value": "14,522 km\u00b2",
        "note": "Boundary \u00b7 equal-area bbox"
      },
      {
        "label": "Elevation",
        "value": "162 m",
        "note": "Mean \u00b7 13\u2013376 m \u00b7 Copernicus DEM"
      },
      {
        "label": "Land cover",
        "value": "67.8% trees",
        "note": "31.8% rangeland, 0.2% crops \u00b7 2023 \u00b7 resolved at 250 m"
      },
      {
        "label": "Land-cover change",
        "value": "7.6%",
        "note": "Changed 2017\u20132023 \u00b7 \u2248486 km\u00b2"
      },
      {
        "label": "Vegetation",
        "value": "NDVI 0.70",
        "note": "Mean of 4 scenes \u00b7 MODIS MOD13Q1 (250 m, 16-day) \u00b7 250 m"
      },
      {
        "label": "Rainfall",
        "value": "1,465 mm",
        "note": "11 months \u00b7 -17.8% vs normal \u00b7 ERA5 (Earthmover Icechunk edition)"
      }
    ],
    "findings": [
      {
        "n": "01",
        "title": "What is here",
        "body": "67.8% trees, 31.8% rangeland, 0.2% crops (2023 classification). Mean elevation is 162 m (moderately undulating), mean slope 2.4\u00b0. Rainfall over the 11 available months of 2025 totalled 1,465 mm, -17.8% vs the stated normal."
      },
      {
        "n": "02",
        "title": "What changed",
        "body": "7.6% of analysis cells changed land-cover class between 2017 and 2023 \u2014 about 486 km\u00b2. The largest transition is trees to rangeland (59% of changed cells); next is rangeland to trees (36%). Change is a cell-by-cell comparison of annual maps, not a causal attribution."
      },
      {
        "n": "03",
        "title": "How confident we are",
        "body": "Boundary: high \u2014 Valid polygon with 519 vertices. Elevation: high \u2014 Source returned a complete result for the selected window. Land cover: medium \u2014 Resolution is 250.0 m. Vegetation: high \u2014 Source returned a complete result for the selected window. Rainfall: high \u2014 Source returned a complete result for the selected window."
      },
      {
        "n": "04",
        "title": "What is missing",
        "body": "field observations (none attached; land-cover agreement with the ground is untested); Elevation: 89% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land; Terrain: slope, aspect and ruggedness are modelled from the 30 m Copernicus DEM (about 4 m vertical accuracy). That grid cannot resolve a gully, cut slope or stockpile edge; use it to screen and describe, not to certify site stability. Aspect is only named where at least 1% of the area is steeper than 2\u00b0; Rainfall series ends 2025-12; soil, species/biodiversity value, carbon stock and additionality are not measured by this pack."
      }
    ],
    "evidence": [
      {
        "dataset": "Boundary",
        "answers": "What area is being judged?",
        "source": "geoBoundaries BRA ADM2 \u00b7 Brasil Novo",
        "when": "Pinned for this reading",
        "confidence": "High",
        "limit": "Depends on the outline supplied. No cadastral or legal verification."
      },
      {
        "dataset": "Elevation & terrain",
        "answers": "What is the physical setting?",
        "source": "Copernicus DEM GLO-30 (30 m, TanDEM-X)",
        "when": "2021 release",
        "confidence": "High",
        "limit": "89% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land."
      },
      {
        "dataset": "Land cover",
        "answers": "What is here now?",
        "source": "Esri 10 m Land Cover",
        "when": "2023-01-01 \u2192 2023-12-31",
        "confidence": "Medium",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Land-cover history",
        "answers": "What changed?",
        "source": "Esri 10 m Land Cover (Impact Observatory, Sentinel-2)",
        "when": "2017-01-01 \u2192 2023-12-31",
        "confidence": "\u2014",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Vegetation",
        "answers": "How is the cover performing?",
        "source": "MODIS MOD13Q1 (250 m, 16-day)",
        "when": "2025-01-01 \u2192 2025-12-31",
        "confidence": "High",
        "limit": "See the reading limits and confidence reasons."
      },
      {
        "dataset": "Rainfall",
        "answers": "Was the window normal?",
        "source": "ERA5 (Earthmover Icechunk edition)",
        "when": "2025-01-01 \u2192 2025-12-31",
        "confidence": "High",
        "limit": "Gridded product; check its resolution against the boundary. Series ends 2025-12."
      },
      {
        "dataset": "Field observations",
        "answers": "Does the ground agree?",
        "source": "None attached in this sample",
        "when": "\u2014",
        "confidence": "Unconfirmed",
        "limit": "Upload CSV/GeoJSON/Kobo/ODK or connect ArcGIS/EarthRanger to close this gap."
      }
    ],
    "manifest": {
      "schema": "geocontext.evidence-manifest.v1",
      "application_version": "1.23.0",
      "window": {
        "start": "2025-01-01",
        "end": "2025-12-31"
      },
      "datasets": [
        "dem",
        "landcover",
        "landcover_history",
        "ndvi",
        "rainfall"
      ],
      "area": {
        "label": null,
        "bbox_area_km2": 14522.24,
        "bbox": [
          -53.20959472699997,
          -3.935607909999931,
          -52.274108886999954,
          -2.672302245999958
        ],
        "quality": null
      },
      "boundary_sha256": "16c3993eb62243f0ce1792c863cf9c80c37a9e8e1a41dbf812ada3ab7cc64b3e",
      "summary_sha256": "4f2516f98d02c330cb0663b0a14deedacc73d4ba9650e317e58c715a7310e212",
      "field_observations": {
        "count": 0,
        "file_name": null
      },
      "confidence": {
        "rows": [
          {
            "label": "Boundary",
            "grade": "high",
            "reasons": [
              "Valid polygon with 519 vertices."
            ]
          },
          {
            "label": "Elevation",
            "grade": "high",
            "reasons": [
              "Source returned a complete result for the selected window."
            ]
          },
          {
            "label": "Land cover",
            "grade": "medium",
            "reasons": [
              "Resolution is 250.0 m."
            ]
          },
          {
            "label": "Vegetation",
            "grade": "high",
            "reasons": [
              "Source returned a complete result for the selected window."
            ]
          },
          {
            "label": "Rainfall",
            "grade": "high",
            "reasons": [
              "Source returned a complete result for the selected window."
            ]
          }
        ],
        "verdict": "defensible_with_caveats",
        "label": "Defensible with caveats"
      }
    },
    "whatsMissing": [
      "No field observations attached; ground agreement is untested.",
      "Elevation: 89% of the source pixels were 0 m void/water and were excluded; the terrain is based on the remaining land.",
      "Terrain: slope, aspect and ruggedness are modelled from the 30 m Copernicus DEM (about 4 m vertical accuracy). That grid cannot resolve a gully, cut slope or stockpile edge; use it to screen and describe, not to certify site stability. Aspect is only named where at least 1% of the area is steeper than 2\u00b0.",
      "Soil, species/biodiversity value, carbon stocks and additionality are out of scope."
    ],
    "reviewerUrl": "https://geocontextualize.tech/d/818dc1c44a180b89",
    "downloads": {
      "pdf": "/samples/xingu-pack.pdf",
      "csv": "/samples/xingu-series.csv",
      "json": "/samples/xingu-reading.json",
      "manifest": "/samples/xingu-manifest.json"
    }
  }
];
