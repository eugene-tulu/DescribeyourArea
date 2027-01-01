# Sources & licences

GeoContextualize uses public Earth-observation datasets. Every reading carries the source, version, resolution, reference period, licence and attribution in its evidence register, manifest and PDF. This page is the canonical list.

## CHIRPS v3.0 — default rainfall

- **Provider:** UCSB Climate Hazards Center; analysis-ready Icechunk catalog by dynamical.org from the Climate Hazards Center archive.
- **Product:** CHIRPS version 3.0, daily, 0.05° (~5.6 km), land 60°N–60°S. Final 1981–present; preliminary 2025–present.
- **STAC collections:** `https://stac.dynamical.org/ucsb-chc-chirps-analysis-final/collection.json` and `https://stac.dynamical.org/ucsb-chc-chirps-analysis-preliminary/collection.json` (the `icechunk-https` asset is resolved at runtime, not hard-coded to a version path).
- **Variable:** `precipitation_surface` (kg m⁻² s⁻¹).
- **Reference period:** WMO 1991–2020 normal computed from CHIRPS v3.0 final data only.
- **Licence:** CC-BY-4.0 — https://creativecommons.org/licenses/by/4.0/
- **DOI:** 10.15780/G2JQ0P
- **Attribution:** UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org from the Climate Hazards Center data archive. Funk, C., Peterson, P., Harrison, L. et al. The Climate Hazards Center Infrared Precipitation with Stations, Version 3. Sci Data 13, 718 (2026), data https://doi.org/10.15780/G2JQ0P.
- **Our modifications:** daily rate × 86,400 to mm/day; area-weighted mean over CHIRPS 0.05° cells intersecting the study polygon (cos-latitude weights, NaN cells skipped); sum to complete-month totals only when every calendar day is present; preliminary months used only after the latest complete final month and flagged; missing/incomplete months reported, never filled.
- **Limits:** land 60°N–60°S only; satellite-gauge estimate, not a site gauge; grid-cell mean over the boundary; preliminary values may be revised.

## ERA5 — explicit alternative and automatic fallback

- **Provider:** Copernicus Climate Change Service (C3S) / ECMWF; Earthmover Icechunk edition.
- **Product:** ERA5 hourly single levels, 0.25° (~27.8 km), 1940–present.
- **Reference period:** WMO 1991–2020 normal from ERA5.
- **Licence:** CC-BY-4.0 (Earthmover Icechunk edition); underlying ERA5 Copernicus licence terms apply.
- **DOI:** 10.24381/cds.adbb2d47
- **Attribution:** ERA5 hourly data on single levels from 1940 to present, Copernicus Climate Change Service Climate Data Store, https://doi.org/10.24381/cds.adbb2d47. Analysis-ready edition: Earthmover Icechunk ERA5, CC-BY-4.0. Neither the European Commission nor ECMWF is responsible for any use of this data.
- **Our modifications:** monthly totals per ERA5 cell intersecting the study bbox, cos-latitude weighted; nearest-cell assignment; used when CHIRPS v3.0 is outside its domain, intersects no land cells, has no complete month or is unavailable, with `product: "rainfall"`, `requested_product: "chirps"` and a fallback reason.
- **Limits:** modelled reanalysis; coarse cell (~774 km²); regional signal, not a site gauge.

## Copernicus DEM GLO-30

- **Provider:** European Space Agency / Copernicus Programme (DLR, Airbus).
- **Product:** GLO-30, 30 m.
- **Licence:** Copernicus DEM free and open licence (see provider terms).
- **DOI:** 10.5270/ESA-copdem-glo
- **Attribution:** © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
- **Our modifications:** zero-metre void/water pixels excluded with the excluded share reported; mean/min/max elevation; slope, aspect and ruggedness derived from the DEM — screening descriptors only.
- **Limits:** cannot resolve a gully, cut slope or stockpile edge; not a ground survey or site-stability certification.

## Esri 10 m Annual Land Use Land Cover

- **Provider:** Esri, Impact Observatory and Microsoft (Sentinel-2).
- **Product:** annual 9-class series; 10 m source (readings state the resolution used).
- **Licence:** CC-BY-4.0 (via Microsoft Planetary Computer).
- **DOI:** 10.5061/DZYR-JMP
- **Attribution:** Esri 10m Annual Land Use Land Cover (9-class) · Impact Observatory, Microsoft, and Esri.
- **Our modifications:** cell-by-cell comparison between named years; changed/stable shares; transition table.
- **Limits:** annual classification; dry-season rangeland/shrub confusion; classifier drift can appear as change; change is not degradation or causal impact.

## MODIS / Landsat / Sentinel-2 NDVI

- **Provider:** NASA LP DAAC, USGS, ESA Copernicus via public archives.
- **Product:** MODIS MOD13Q1 v061 (250 m, 16-day), Landsat Collection 2 (30 m) or Sentinel-2 L2A (10 m), chosen per area and stated.
- **Licence:** public open data with attribution.
- **DOI:** 10.5067/MODIS/MOD13Q1.061
- **Attribution:** MODIS/Terra Vegetation Indices 16-Day L3 Global 250m SIN Grid V061, NASA LP DAAC. Landsat Collection 2, USGS. Sentinel-2 L2A, ESA Copernicus.
- **Limits:** cloud/composite gaps flagged; coarse pixels may not represent small parcels; vegetation index is not a biodiversity or carbon measurement.

## Overture Maps — Place Context

- **Provider:** Overture Maps Foundation (AWS, Meta, Microsoft, TomTom and others).
- **Products:** Places (POIs, taxonomy, confidence) and Transportation (road segments). Release pinned in the reading and manifest (default `2026-12-16.0`); monthly releases.
- **Licence:** Places — CDLA-Permissive-2.0 / Apache-2.0; Transportation — ODbL. Attribution: © Overture Maps Foundation; Transportation: © OpenStreetMap contributors.
- **Our modifications:** bounding-box query against the pinned GeoParquet release, confidence filter (`>= 0.5` on Places), grouping of `basic_category`/taxonomy into seven amenity groups, straight-line distance from the project boundary in a local azimuthal equidistant projection, nearest features and counts in 2/5/10 km bands; major-road straight-line distance and length within 5/10 km.
- **Limits:** mapped places are not all amenities — coverage varies by area and category; places can be duplicated or misclassified; no drive time, capacity, quality or affordability; straight-line road distance, not routing. Title, planning, geotechnical and valuation matters are outside this layer.

## Basemaps

- Esri ArcGIS Online basemaps and OpenStreetMap (ODbL) for map orientation only; not evidence layers.

## No endorsement

GeoContextualize is independent. Reference to UCSB, the Climate Hazards Center, dynamical.org, Copernicus, ECMWF, ESA, NASA, USGS, Esri, Impact Observatory, Microsoft or OpenStreetMap does not imply endorsement of this product or of any reading. Provider names identify data and required attribution only. No website text from dynamical.org is reproduced; the CHIRPS v3.0 attribution above is the citation supplied with the data.


## Sample boundaries

- **Greater Mara, Kenya:** `GME_Maasai_mara.geojson` (1 polygon, 8,076.39 km² true polygon geodesic area; supplied as the Maasai Mara ecosystem boundary).
- **O.R. Tambo, Eastern Cape, South Africa:** GAUL ADM2 boundary from the server's GAUL data API (12,150.98 km²).
- **Brasil Novo, Pará, Brazil:** GAUL ADM2 boundary from the server's GAUL data API (6,390.21 km²).

Boundary sources are not evidence of tenure or legal title; they are the pinned study outlines for the sample readings.
