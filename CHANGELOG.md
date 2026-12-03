# Changelog

All notable changes to GeoContextualize, newest first. This file is the running
record of what changed, why, and what evidence supported it. Update it on every
major change or milestone.

## Conventions

Each entry records:

- **What** changed, at file:line granularity where it matters.
- **Why** — the defect, constraint, or measurement that prompted it.
- **Evidence** — a measurement, a reproduction, or a real-data test. Changes
  without evidence belong in the code, not here.
- **Supersedes** where a decision was later reversed. Reversals are kept, not
  deleted: knowing what was tried and why it failed is worth more than a clean
  history.

Verification commands used throughout:

```bash
# backend, offline core suite (must terminate without network)
~/miniconda3/envs/ndvi/bin/python -m pytest -q -m "not network" tests

# backend, live Planetary Computer / STAC integration only
RUN_NETWORK_TESTS=1 ~/miniconda3/envs/ndvi/bin/python -m pytest -q -m network tests

# frontend
cd client && npx tsc --noEmit && npm run lint && npm run build
```

Current baseline: **720 core tests passing**, 6 skipped, 30 live-network tests
deselected, plus 177 subtests. Live network tests are opt-in.

---

## Unreleased — Security and evidence fixes · 2026-12-03

**What** — the full audit remediation: project reads and writes are now
authenticated and org-scoped; the public project list and connector-secret reads
are gone; sessions are HttpOnly cookies and the map popup no longer renders
record ids as HTML; connector fetches block private and link-local addresses and
redirects; viewer writes, attach pre-writes, regex ReDoS, rainfall spawn
amplification and the duplicate `/API` proxy bypass are closed; MODIS fill and
tile mosaicking, Sentinel-2 BOA offset, CRS inheritance and geodesic polygon area
are corrected; report labels are XML-escaped; nginx sends security headers and
uses the real client address; PostHog strips URLs and is consent-gated; and
The DEM now carries slope, aspect and Riley ruggedness, not just elevation
statistics: `dem.terrain` reports mean and p95 slope in degrees, a five-class
slope profile, the dominant aspect and north/south-facing shares where at least
1% of the area is steeper than 2°, and mean/p95 TRI. Voids and nodata are masked
before the gradient so a flat site cannot report a 70° p95. The map and copy
both read the same number. `deploy/backup.sh` snapshots both state volumes. A
detailed MultiPolygon no
longer travels in tile query strings: the analysis stores the outline under a
short-lived area key and the map addresses tiles by that key, so a 20-feature,
1,604-vertex upload renders its DEM and land-cover overlays instead of a blank
map with 414s on every tile.

**Why** — the audit found the project API was anonymously writable, which made
the stored-XSS popup an account takeover, and called out several evidence paths
that returned plausible but wrong numbers. The server was updated in place and
the two existing Spaces and admin keys were deliberately left unchanged.

**Evidence** — `720 passed, 6 skipped` in the offline suite; `tsc`, ESLint and
`next build` pass; live `/api/health` is 200 with CSP/HSTS/XFO headers,
`GET /api/v1/projects` is 405, unauthenticated `POST /api/v1/projects` is 401 and
an empty `/api/areas/resolve` is 422. A 41 MB backup of `usage-events` and
`rainfall-cache` was written before the rebuild.

---

## Unreleased — Baseline evidence product · 2026-12-03

### Commercial site and application separated

The root URL is now the commercial landing page. `/app` is the product:
map, reading, workspace controls and results. `/pricing`, `/portfolio`,
`/workspace` and `/d/[id]` remain focused pages. Old `/?area=...` and
`?workspace_project=...` links redirect to `/app` with the query intact.

- `client/app/home/page.tsx`: landing page; `client/middleware.ts`: root rewrite
  and legacy redirect.
- `client/app/app/page.tsx`: the product, with the marketing hero removed.
- `client/components/LeadMagnetCard.tsx`: email capture for the playbook and
  pilot interest. `POST /v1/leads` stores and deduplicates leads.
- `client/public/lead-magnet/portfolio-land-evidence-playbook.pdf` and
  `sample-portfolio.geojson`: distribution assets.
- Evidence: `/` renders “Know the ground before you raise capital”; `/app`
  renders the map without the landing hero; legacy `/?area=` returns `/app?area=`
  and selects the area; mobile 390 px has no horizontal overflow; home has no
  React hydration errors.

### Workspace: organisations, portfolios and review

The workspace now has organisations, users, roles, invites, token sessions,
projects, portfolio import, comments, versions, review status and watches.

- `workspace.py`: PBKDF2 passwords, hashed session/API tokens, tenant-scoped
  projects, invite/accept flow, `create_portfolio`, review/version/comment and
  refresh/diff storage.
- `main.py`: `/v1/auth/*`, `/v1/workspace/*`, invite and API-key endpoints.
- `client/app/workspace/page.tsx`: signup/login, invite links, bulk GeoJSON
  import, sample portfolio, per-site review status, Check now, manifest and API
  keys.
- `quality.py`: portfolio validity, duplicate-name and overlap checks.
- `refresh.py` and `worker.py`: watched projects are refreshed on a 30-day
  cadence; previous and current summaries produce a digest, with email delivery
  when AgentMail is configured.
- Evidence: bulk sample import created three sites; overlap QC flagged both
  overlapping sites; invite acceptance returned an analyst session; manual
  refresh moved a project to `ready`, incremented version and recorded a digest.

### Partner API for nature-finance platforms

Platforms can request evidence asynchronously with an API key, poll the job,
and retrieve a server-generated manifest.

- `partners.py`: queued evidence jobs.
- `main.py`: `POST /v1/partner/evidence`, `GET /v1/partner/evidence/{id}` and
  `GET /v1/partner/evidence/{id}/manifest`; API keys under the workspace.
- Partner jobs include land-cover history and rainfall series, not only a
  synchronous snapshot.
- Evidence: the R3WILD-style pilot job completed with a 5.58% land-cover change
  and rainfall payload; the manifest returned schema `geocontext.partner-evidence.v1`
  with boundary and summary SHA-256 hashes.

### Evidence verdict, confidence, manifest and monitoring

- The reading opens with **Defensible / Defensible with caveats / Not yet
  defensible**, reasons and “what to inspect”.
- Rule-based confidence grades and AOI quality checks sit beside the evidence.
- Server manifests expose boundary/summary hashes, window, datasets and sources.
- The monitoring card and `/v1/alerts/{cache_key}` evaluate rainfall, vegetation
  and land-cover rules; the worker evaluates watched areas and sends through the
  configured email/webhook channel.
- `report.py` produces a branded PDF; `Download report (PDF)` and the evidence
  manifest are in Share / export.

### Map and cartography

- MapLibre is the sole map renderer; Leaflet is removed.
- Hybrid is the default, all basemaps are keyless, and the draw toolbar is one
  native toolbar with centered SVG icons.
- The AOI is cyan with a dark halo; thematic layers are single-select; the
  change layer is high-contrast orange.
- DEM and NDVI use adaptive per-AOI stretches; land cover uses majority
  generalization at low zoom; low-zoom tiles mosaic every intersecting COG.
- Raster sources are bounded to the AOI envelope and alpha-clipped to the exact
  AOI server-side.
- Evidence: production tile endpoints returned 256×256 RGBA with 57,296 opaque
  and 8,240 transparent pixels at the test tile; low-zoom coverage matched land
  cover and DEM.

### Reliability and contracts

- Fixed a production-only hydration mismatch by making the initial reading
  window empty on the server and setting both dates from the browser clock after
  mount. Verified no hydration errors on the deployed home and app.
- Split live-network tests from the core suite with a `network` marker.
- Removed the unused Vercel Analytics integration from the self-hosted app.
- Fixed the vegetation-series `estimated_seconds` contract to return an integer.
- Raised nginx API limits and separated the map-tile quota so a normal viewport
  cannot exhaust the reading status/alerts budget.

### Superseded decisions

- **Save dashboard is removed.** The workspace now attaches a reading to a
  project; the old generic “Save dashboard” button and `handleSaveDashboard`
  are gone. Existing saved `/d/<id>` dashboards remain readable.
- **Leaflet is removed.** References to Leaflet tiles below describe the earlier
  renderer and are retained for history.
- **A fixed 1991–2020 rainfall normal remains intentional.** Historical
  comparison uses one WMO baseline; the UI labels it rather than silently
  rolling it forward.


---

## Unreleased — KoboToolbox connector

### Field surveys into the same evidence pipeline

`fetch_kobo` pulls KoboToolbox submissions (server URL + asset UID, optional
token), filters by AOI bbox and submission date, maps `_geolocation` / `_submission_time`
/ scalar attributes, and returns the same `Observation` shape as Survey123/ArcGIS.
`/v1/projects/{id}/ingest` dispatches `kobo`; the connect form now selects
**ArcGIS / Survey123** or **KoboToolbox**.

- `connectors.py`: `fetch_kobo`.
- `main.py`: `/ingest` dispatch; `_as_feature` normalises a bare geometry or
  FeatureCollection before the AOI bbox.
- Evidence: Kobo unit tests pass (11); an invalid asset returns 200 with
  `observations: []` and a clear 404 error.

## Unreleased — Saved project dashboard

> **Superseded 2026-11-30:** the generic “Save dashboard” button was removed.
> Readings are now attached to workspace projects, with versions, review status
> and manifests. Existing `/d/<id>` dashboards remain readable.

### `/d/<id>` renders a saved reading

Projects now persist the AOI, window, datasets, cache key, enriched records and a
summary snapshot. `client/app/d/[id]/page.tsx` renders a dashboard: a KPI strip,
the AOI map with observation points and raster layers, the rainfall/vegetation
charts, the observation table, CSV/GeoJSON export, and print. The results pane
can save the current reading as a project with one action.

- `contract.py`: `Project.cache_key/records/snapshot`, `ProjectRecords`.
- `projects.py`: file-backed project store with cache key and record/snapshot
  persistence.
- `main.py`: `POST /v1/projects/{id}/records`.
- `client/app/page.tsx`: “Save dashboard” / “Open dashboard”.
- Evidence: Greater Mara project `90cc189147f16d63` returns 200 with 2 records
  and the AOI snapshot; `/d/90cc189147f16d63` returns 200.

## Unreleased — Map tiles and dMRV field data

> **Superseded:** the client renderer is now MapLibre. The raster tile contract
> and alpha clipping remain; the Leaflet-specific notes below are retained for
> history.

### The map renders the requested datasets, not raw COG hrefs

The overlay used to hand Leaflet signed COG hrefs; `TileLayer` requested
`...tif/{z}/{x}/{y}.png`, which cannot render. The map now uses a self-hosted
`rio-tiler` endpoint (`GET /tiles/{cache_key}/{indicator}/{z}/{x}/{y}.png`) that
reads the COG overview matching each zoom, with `Cache-Control: public,
max-age=86400`, so pans and zooms are cached. DEM, land cover, NDVI
(worker-written median-composite COG) and per-year land-cover history are
selectable layers with a legend and a year selector.

- `main.py`: `/tiles/...` endpoint; `_render_tile_png`; NDVI composite COG written
  by `_load_and_summarize_ndvi`; `tile_path` in the artefact.
- `client/components/MapComponent.tsx`: `tileLayers` prop (XYZ URLs).
- `client/app/page.tsx`: layer control, `tileLayers` memo, dynamic legend.
- `requirements.txt`: `rio-tiler`, `morecantile`.
- Sync reads: `/tiles/bbox/{indicator}/{z}/{x}/{y}.png?bbox=...` uses the AOI
  bounding box when there is no artefact; NDVI is served from
  `/tiles/sync/{key}/ndvi/{z}/{x}/{y}.png`, backed by the worker-written NDVI
  COG and exposed as `ndvi.sync_key` / `ndvi.tile_path`.
- Enrichment: `/v1/enrich` samples NDVI, DEM and land cover **per observation**
  from the COGs (signed source tiles; `ndvi_cache_key`/`ndvi_sync_key`), with
  the AOI mean and dominant class as fallbacks.
- Evidence: two Mara points returned distinct elevation (1,587 m / 1,929 m),
  land cover and NDVI (0.311 / 0.330) with no flags.
- Evidence: live Mara AOI (`cache_key 2e430ec...`) returns 200 `image/png` tiles
  at z=10 and z=12 for DEM, land cover, NDVI and 2017–2023 history; the bbox
  route returns the same DEM/land-cover/history tiles; an invalid key returns 422.

## Unreleased — The CHIRPS cache that was checked but never written

### /generate-context honours the rainfall product

The live preview accepted the ERA5/CHIRPS choice and dropped it. `GeoJSONRequest`
declared only `geojson`, so Pydantic ignored the frontend's `product`; and even
once read, `cached_context()` and `_with_rainfall_evidence()` were both called
without it — so the preview always read the ERA5 cache and labelled the result
"ERA5 monthly precipitation". A reader who chose CHIRPS (finer 5.6 km, fresher,
observed-class) got an ERA5 answer with no sign the choice was silent, even
though `CHIRPS_STORE_URI` was configured. Evidence: a differential
`POST /api/generate-context?...&product` returned identical ERA5 evidence for
both `product:"rainfall"` and `product:"chirps"`.

- `GeoJSONRequest` gains `product: str = "rainfall"` (matches `SubmitRequest`).
- `main.py`: `cached_context(geom, product=request.product)` reads the product's
  own cache; `_with_rainfall_evidence(rainfall_context, product=request.product)`
  labels the evidence for the product that answered.
- Regression test in `tests/test_chirps.ApiPlumbingTests` asserts the product
  reaches `cached_context` and the series is labelled `observed`; it fails on the
  pre-fix code (product defaulted to `rainfall`).
- Post-fix live check: `product:"chirps"` now returns
  `"CHIRPS v2.0 (satellite and gauge, 0.05 degrees), via Digital Earth Africa"`
  while `product:"rainfall"` returns `"ERA5 monthly precipitation, 0.25 degrees"`.

### Contract tests refreshed to the current surface

`tests/test_client_contract.py` pinned three strings the refactors had removed:
`setResponse('')` → `setResultPhase('idle')`, `responseIsError` →
`resultPhase === 'error'`, and the date control's `aria-label="Window start"` /
`windowYears === years` → `aria-label="Window start date"` / `periodAmount ===
years`. The first two were already red on `e432715` (stale from the phase-machine
refactor); the date one was displaced by the window redesign. Refreshed to assert
the same intent against the live surface.

### Frontend test runner (Vitest)

The client had no JS-level test runner (`dev`/`build`/`lint` only); the
backend's `test_client_contract.py` text-scanned the source, but nothing ran the
frontend's own logic. Added Vitest (node env, `lib/**/*.test.ts`) and extracted
`computeStartDate` into `client/lib/window.ts` as a pure module — no clock, no
React — so the end-date+lookback arithmetic is testable without the page. Six
cases pin whole years, months, days, month/year-boundary rollover, the zero-padded
`YYYY-MM-DD` shape, and the 1-of-anything floor. PostCSS is overridden to an
empty plugin set in the Vitest config because the Tailwind v4 config cannot load
outside Next's runtime. Vitest installs in the Docker builder stage only, so the
production image is unchanged.

### Date window control: end-date + lookback

`client/app/page.tsx` moved the date control to an end-date + lookback model:
the window is `(end − period)` by default, with `startDate`/`endDate` derived
locally and sent as `window_start`/`window_end` so a shared link reproduces the
analysed window rather than an approximation of it. A custom start is preserved
as an override, so an asymmetric window ("since the last rains") is still
reachable; presets set the lookback and clear both custom dates. Legacy
start/end and `years` links still round-trip.

- `periodAmount`/`periodUnit`/`customEnd` (plus `customStart` override) replace
  `windowYears`; `startDate = customStart || computeStartDate(endDate, ...)` and
  `endDate = customEnd || todayISO()` are derived, not entered.
- `todayISO()`/`computeStartDate()` are the single source of the bounds;
  `customRangeValid = endDate <= today && startDate <= endDate`.
  `customRangeValid = endDate <= today` (a future end is a misread, not a refusal).
- Share links now encode `end` + `period` + `unit`; the URL parser still reads
  legacy `years` and exact `start`/`end` so old links round-trip.
- Presets (1/3/10/30y) set `periodAmount`/`periodUnit` and clear the custom end.

`npx tsc --noEmit`, `npx eslint app/page.tsx --max-warnings=0`, and
`npx next build` (compiled ✓, static prerender of `/` and `/_not-found` ✓) all
pass. Deployed to `209.38.197.161`: `app/page.tsx` md5 matches locally and
remotely (`83839facaab42e80af961f2a1e21fadf`), `geocontextualize-frontend-1`
rebuilt and running, `https://209.38.197.161/` → HTTP 200, and
`/api/health` → healthy (v1.21.0).

CHIRPS is published as one GeoTIFF per month. Every job wanted the 1991-2020
climatology plus a recent window, which is 555 separate object opens over the
network, and none of it was reused between jobs. Two defects made that permanent
rather than merely slow.

### The cell cache was never written

`rainfall.py:read_cell_monthly` keys its entry on the product — correctly, since
31c3ca8 made `cellset_key` product-aware — but returned early whenever a reader
was supplied, which is every CHIRPS call. So the entry was looked up, never
found, and never written. Only ERA5 ever populated `cells/`.

Anyone reading that directory would have concluded the per-cell months were being
reused. They were not. A second identical job repeated the entire 3.2 GB fetch.

Fixed by computing through to the write for both readers.

**Evidence.** A CHIRPS read now leaves exactly one entry, a second read returns
without calling the reader at all (`tests/test_chirps_store.py`, two tests
guarding precisely this). Before the fix both would have been zero entries.

### The two windows were read as two passes

`compute_series` read the series window and the climatology window
independently, so every shared month was fetched twice — for a typical request,
the entire climatology. Now one read over the union of both, sliced afterwards.
That is also one cache entry rather than two.

**Evidence.** A union read produces one entry; the two-window form produced two
(`UnionWindowTests`). Each window now sees only its own unreadable months, since
the union spans decades and passing its full list on would have made a series
claim to be missing months from a period it never covers.

### A month the archive does not have

CHIRPS does not publish every month, and the store has to keep the axis complete
rather than concatenate what exists, or every later date shifts silently.

Probing the source directly: **2023-12, 2024-07 and 2024-08 are absent** — the
three already documented — and **2022-07 is absent too**, which no note recorded.
Verified by three HEAD probes each, all 404, so it is a real gap and not a
transient failure. 2026-09 and 2026-10 are absent as well, consistent with the
30-60 day publication lag recorded in `CHIRPS_LATENCY_DAYS`.

### The CHIRPS tensor store

New: `tools/build_chirps_zarr.py` ingests the record into one contiguous, chunked
array in DigitalOcean Spaces, read through the same Icechunk path ERA5 already
uses. `rainfall.py:chirps_cell_monthly` prefers it and falls back to the
per-month GeoTIFFs, which remain the authority when no store is configured.

Stored as published — EPSG:4326 at 0.05 degrees, byte values unchanged except
that the `-9999` sentinel becomes NaN. **No reprojection**: `registry.py` declares
`native_grid_degrees=0.05` and the product caveat compares CHIRPS's grid with
ERA5's, so a reprojected store would falsify the product's own metadata. Instead
the reader weights each ERA5 cell's CHIRPS pixels by `cos(latitude)`, which makes
the cell mean an area mean and is exact for a regular lat/lon grid. Worth
recording the size of what that fixes: at 9°N a 0.25° cell is 1.23% smaller than
at the equator, under 0.4% across Kenya — real, and well below CHIRPS's own
uncertainty, so this is correctness of principle rather than a number that moves.

Chunks are `(12, 32, 32)` — one calendar year of months, matching the ERA5 store's
own year-per-chunk convention — so committing a year never leaves a partial
chunk.

**Evidence.** A 24-month slice was ingested and verified against freshly-read
source pixels for whole months, not samples: identical shapes, identical nodata
masks (1,162,393 NaN cells/month), and `max |delta| = 0 mm` across four months.
All three holes read back as entirely NaN. No `-9999` and no negative value
anywhere in the store.

### Two things the ingest got wrong first, caught by verifying rather than trusting

1. **South-up data under north-up coordinates.** The first build flipped the
   arrays to ascending latitude and left the coordinate array derived from the
   north-up source transform. Pixel values were bit-exact and every value check
   passed; the *coordinates* ran 39.97 to -39.98, so each pixel was paired with
   the wrong hemisphere. A `.sel(latitude=...)` lookup would have silently
   returned the other side of the equator. Caught only because the verification
   compares the axis, not just the numbers.
   Both are now flipped together and the order is asserted before writing.
   `read_month` also refuses a source that is not 1500x1600 at 0.05°, which is
   what would let a single cube silently become wrong.
2. **A published month that read as absent was refused, not absorbed.** A full
   ingest aborted partway because the network failed mid-run, and the tool
   declined to commit rather than writing those months as NaN — which would have
   shortened the record while looking exactly like the real archive holes.

The reader now also checks the store's latitude axis is ascending and falls back
to the per-month archive if it is not, so a mis-built store degrades to slow
rather than to wrong.

### Missing dependency

`rainfall.py` imported `boto3` for the Spaces-backed series cache, and
`requirements.txt` did not list it. `icechunk` talks S3 through its own Rust
client, so nothing pulled it in transitively: the remote series cache was a no-op
in the built image. Added.

### Also verified: DigitalOcean Spaces can host an Icechunk repository

Measured against the real bucket rather than assumed, because the documented S3
support table lists `If-Match`/`If-None-Match` for GET and HEAD but **omits them
from PUT**, which reads as "unsupported".

They are supported. `If-None-Match: *` returns 200 for an absent key and 412 for
an existing one; `If-Match` returns 200 for a matching ETag and 412 otherwise;
`GET` immediately after `PUT` reflects the write. Icechunk's defaults
(`unsafe_use_conditional_create`/`_update`, both true) are therefore safe with no
trade-offs needed.

One caveat worth carrying: the ETag must be **unquoted**. A quoted `If-Match`
returns 412. Icechunk strips quotes before sending (`icechunk-s3/lib.rs`:
`req.if_match(strip_quotes(etag))`), so it sends the form that works — and a
hand-written client that passes `head_object()["ETag"]` straight through will get
412 on a correct ETag and conclude the store is broken.

The endpoint must be **regional**. Icechunk prepends the bucket itself, so a
bucket-qualified endpoint produces
`primero.primero.fra1.digitaloceanspaces.com` and fails TLS validation.
`rainfall.py` normalises both spellings; the compose comment says so too.

### The full ingest, and what it bought

**Run 2026-10-05 on the droplet.** 548 months, 544 published, 4 holes, committed
as snapshot `QT300W6AXWW3JRSZVTYG`. Staging ran at 0.58 months/s; the whole build
took about 20 minutes. It could not be done from the machine it was written on:
that host sustained ~125 months before its network failed broadly and the guard
described above stopped it. The droplet reads the source at 2.93 MB/s.

The store verifies against the source: 548 × 1600 × 1500, latitude ascending
(−39.975 → 39.975), the four holes recorded, provenance intact.

Measured on the droplet, one ERA5 cell, 2010-01 → 2024-12 (180 months), with all
three paths returning **identical** results — 180 months, 176 finite cells, 4
unreadable:

| | before | after |
|---|---|---|
| Per-month GeoTIFFs, cold cache | 282.95 s | — |
| Store, cold cache | — | **0.15 s** |
| Store, warm cell cache | — | **0.01 s** |

**1,875× on a cold read, 35,000× on a warm one.** Through the real job path
(`build_and_cache`, polygon in, series out) a 2015–2024 series is **5.3 s cold
and 0.03 s warm**, against a per-month estimate of 3.4 s/month the code had been
carrying in `registry.py`.

Those are the same answer, not a different one, which is the part that matters.
A Kenyan bimodal climatology comes back with the long rains peaking in April at
185.8 mm, January at 59.2 and June at 30.0, and April 2015 at +34.4% against the
WMO normal. The four archive holes surface in the payload's coverage as
`["2022-07-01", "2023-12-01", "2024-07-01", "2024-08-01"]`, so the interface still
says which months it does not have.

### A read amplification bug the benchmark found

The first measurement after the ingest was **67 s**, not the sub-second the design
implied. The cause was in the new reader, not the store: it took a time slice and
then materialised it while keeping the full global latitude/longitude extent.
That is 180 × 1600 × 1500 = **1.7 GB fetched to answer a question about one
5×5-pixel cell**, because a lazily-indexed array only fetches the chunks a
selection actually overlaps.

Bounding the box before touching values took it from 67.16 s to 0.15 s — **480×
from one line of slicing.** Worth recording the lesson: "lazy" is not the same as
"cheap". The store was lazy and still moved a gigabyte per job.

The same mistake caused an out-of-memory kill on the build machine while
verifying the store, which took the droplet's API down with it.

### Disk, since the box was at 80% full

38 GB used of 48 GB, none of it data. Reclaimed **19 GB** (now 19 GB of 154 GB,
13%):

- **15.2 GB** Docker build cache, entirely unused, pruned
- **3.4 GB** journald, now capped at `SystemMaxUse=300M` so it does not regrow
- 470 MB dangling images, 119 MB apt cache, a 126 MB rotated dmesg

**Deliberately not removed: the five stale `gaul-api` image tags (4.4 GB).** The
gaul-api source is not on this host — no Dockerfile, no git repository, only
`/root/docker-compose.yml` pointing at `gaul-api:latest`. Those tags are the only
copy of that image here, so deleting them would be unrecoverable on this machine.
With 136 GB free there is no reason to spend that safety net.

### An unrelated latent bug this turned up

`geocontextualize-backend-1` is configured `restart: on-failure:5` while every
other service is `unless-stopped`. It took a graceful shutdown during a droplet
resize — exit 0 — and did not come back, so the API stayed down until started by
hand. `on-failure` does not fire on a clean exit, which is exactly what a resize,
a `docker stop` or a daemon shutdown produces. It is the only service a routine
operation can leave down.

---

### Verification

```bash
# 20 new tests, plus the 59 CHIRPS tests
~/miniconda3/envs/ndvi/bin/python -m unittest tests.test_chirps_store tests.test_chirps

# broader
~/miniconda3/envs/ndvi/bin/python -m unittest tests.test_rainfall tests.test_measure \
    tests.test_lookup tests.test_scale tests.test_usage tests.test_contract \
    tests.test_deployment_config
```

202 passed in the broader run; 59 in the CHIRPS run.

One existing test changed rather than being deleted:
`tests/test_chirps.py:HoleHandlingTests._gappy` blanked a *fixed row* to simulate a
hole. With the union read that row falls in the climatology, not the series under
test, so the stub now names its hole by month. The assertions are unchanged; a
positional stub would have silently stopped testing what it was written for.

---

### The measure envelope

`measure.py` existed with its `Measure` class, `measures_for()` and `headline()`
functions, but `/generate-context` never used it. The response carried raw module
dicts per evidence-wrapped call site (`_with_dem_evidence`, `_with_vegetation_evidence`,
etc.), so the client still had to remember the shape of each product's result rather
than a single uniform `measures` list.

Now `/generate-context` builds `Measure` objects for each module that produced a number
and returns them at `summary.measures` via `measure.Measure.describe()`. Each entry
carries `product`, `measure`, `label`, `value`, `units`, `evidence`, `extent`,
`observed_through`, `computed_at`, `source`, `doi`, and `caveats` — all derived from
the registry at construction time, so a measure cannot disagree with its product's
declaration.

The `measures` field is added to `contract.py:ContextSummary` and is `null` when no
dynamic measures were produced (e.g., only static products answered).

**Evidence.** `Measure.__post_init__` rejects construction without `observed_through`
for any product with `latency_days` set (ERA5 rainfall `latency_days="45-90"`), which
is the exact failure that previously produced "as of" dates on some cards and not
others. DEM and land-cover products have no `latency_days`, so they construct without
it.

### The result pane was driven by a string, not a state

The results pane decided what to render by overloading one `response` string:
prose on success, or `"Error: ..."` on failure, told apart by splitting on the
prefix at render time (`responseIsError`, `errorHeadline`, `errorDetail`). That
made the error branch a parse of its own output, and left two latent bugs:

- A queued-offline area that had finished was re-read with `/generate-context`,
  which still refuses anything past the synchronous cap — so four completed
  modules showed an error over the result. `pollSubmission` now hands
  `showComputedResult(cacheKey)` the key it polled, and that reads
  `/context?cache_key=` instead, which returns the stored summary.
- `CopySummary` shadowed `response` while an error was shown, so copying "the
  reading" copied the *previous* success prose. Prose is now derived once from
  `analysisSummary` via `useMemo`, so there is no value left to shadow.

The pane is now a switch over `resultPhase` (`idle | searching | error |
success`) with a structured `ResultError` (`{headline, detail}`) set by a
single `reportError()`; `LoadingState`, `ErrorView` and `EmptyState` are now
extracted presentational components, and the `measures` panel and CSV/JSON
exports read the same derived `analysisSummary`. Submitting a pre-existing area
for rainfall (`submitForPreprocessing`) previously rendered its failure as
green prose; it now routes through `ErrorView` like every other failure.

**Evidence.** Smoke-tested against the live deployment before restructuring
(see verification block): a 6 km² area returns `summary.measures`
(`Elevation 1800.7 m`), a 276.9 km² area is refused with HTTP 413 and
`"synchronous limit is 100 km²"`, `/rainfall/plan` returns the same limit,
`/rainfall/submit` yields a `cache_key`, polling reaches `ready`, and
`GET /context?cache_key=` returns the completed `landcover` summary — the
exact data path `showComputedResult` now relies on.

### The vegetation chart never read its own series

A completed `vegetation_series` job reached `ready` in the queue, and
`pollSubmission` handled every indicator the same: it called
`showComputedResult(cacheKey)`, which reads `/context` — and `/context` does
not contain the vegetation series (it carries the rainfall/dem/ndvi summary
only). So the chart stayed on "not computed" forever and `TimeSection`
rendered its fallback. `pollSubmission` now branches on the indicator:
`vegetation_series` is reloaded via `loadVegetationSeries` (GET
`/rainfall?cache_key=…&indicator=vegetation_series`, the artefact the worker
writes), while the offline-summary path keeps using `showComputedResult`.

**Evidence.** Queued `vegetation_series` for a small area against the live
deployment: submission → `cache_key d2a853…`, poll reached `ready`
(`pending → running → ready`), and `GET /rainfall?cache_key=d2a853…&indicator=vegetation_series`
returned HTTP 200 `status: ok` with 196 monthly series points — the exact
payload `loadVegetationSeries` now consumes on completion.

---

## 1.22.0 — An instrument, not a report

Follows 1.21.0. Four things were wrong with it: the charts were too small to
read, a snapshot user got a 35-year rainfall chart, the vegetation trend was
effectively hidden, and the product read as well-designed rather than as
something worth paying for. The last of those is the least measurable and the
one that needed the most structural change.

The reference for the charts is the Digital Earth Africa conservancies dashboard
(`community-conservancies-dashboard`), which the first users responded to in a
webinar. Its standard is the one held here: one question per plot, full width,
type you can read across a room.

### The charts got a room

`RainChart` and `ClimateChart` are gone. They drew two plots inside a module,
inside a two-column grid, which worked out at roughly 480x150 rendered pixels
with 9px type. That is not a chart you read, it is a chart you lean into. The
replacement is `TimeSection.tsx`, a full-width section under the dossier with
three plots at ~960x300 and 12px axis type, sharing one x scale so the year ticks
and the hover crosshair land in identical pixels in all three.

One question, one plot, is the load-bearing decision. Rainfall totals, rainfall
departure and vegetation condition are three claims about three different units;
overlaying them forced a shared axis that flattened all three. Departure from
normal is now its own diverging plot, because "was it dry" and "how much did it
rain" do not belong on one scale.

Axis ticks are snapped to 1 / 2 / 2.5 / 5 x 10^n (`TimeSection.tsx:82`). A scale
ending at 251 mm because 251 is what the data needed looks computed rather than
read.

### The anomaly axis stopped being destroyed by one month

A single month at +236% — real, this catchment has months like that — set a
symmetric axis that compressed the other 114 into a hairline around zero. The
axis now comes from the 97th percentile of |anomaly|, outliers clamp to the edge
with a flat cap, and the count of clamped months is stated in the subtitle rather
than left to be noticed.

### The range follows the question

A user who picked a one-year window was looking at a snapshot and got 35 years of
rainfall back, which reads as the product answering a different question than the
one asked. The section now defaults to the analysed window and offers the full
record as an explicit, labelled second option. The four summary figures — rain
over the span, dry months, vegetation now, change across the span — recompute
over whatever is on screen, so they are the section's summary and not a caption.

The rail's copy said "the rainfall series is always the full monthly record",
which is true of the record and false of the chart. It now says both.

### The vegetation series is a headline, and it was broken

The audience responded most strongly to vegetation trends, and the feature was
sitting behind a ghost button that only appeared when the series was missing —
the least discoverable place to put the thing people had come for. It is now the
third plot in the section, with the cost of building it stated.

It also did not work. Two jobs had been marked `running` for 18 hours with the
worker idle at 0.19 load and zero bytes of network traffic in 20 seconds, and no
`vegetation_series/` artefact directory existed on the deployment at all. Two
separate causes, both in `jobs.py`:

`run_pending` tested `rainfall.read_cache(key)` regardless of indicator. For any
area that had a rainfall series — which is every area anyone would ask a
vegetation trend for — the runner marked the job complete using the *rainfall*
payload, and because `complete()` defaults to `indicator="rainfall"` it rewrote
the rainfall record and left the vegetation record marked `running` forever, with
no artefact ever written. The skip path is now indicator-aware in both directions.

A job left in `running` by a worker that died, hung or was cancelled was never
reclaimed: `claim_next` only ever looked at PENDING (and FAILED, and only under
`retry_failed`), so one interrupted compute retired that indicator for that area
permanently. Its docstring claimed `retry_failed` provided this recovery; that
flag never added RUNNING to the candidate states, so the recovery it described
did not exist. There is now a 30-minute lease (`RAINFALL_JOB_LEASE_SECONDS`)
after which a running job is reclaimed, and an orphaned job is no longer
permanent. `CancelledError` descends from `BaseException`, so the `except
Exception` around the compute never saw it; it is now caught and recorded before
being re-raised.

Verified after the fix: the two orphaned jobs were reclaimed, both completed, and
the section renders `Vegetation now 0.250` against a `Change across span` of
`+0.034`.

### The min/max band was drawn, measured, and removed

The backend returns a per-pixel min and max for every month, and drawing the band
between them looked like a substantial addition to the chart. Measured on
Naibunga Upper — 196 months, 5,596 pixels a month — the band runs -0.30 to 0.997
while the area mean lives between 0.23 and 0.69. Keeping both a readable axis and
the band meant clipping it, and it ran past the axis in 191 of 196 months. Two
bars pinned to the top and bottom edges look like information and carry none.

The band is removed. The spread is still reported where it belongs: the
vegetation module's middle-50% and range rows, and valid-pixel count under Show
the working.

### Premium, which mostly means fewer and better things

The brief was to make it feel like an established brand. What that turned out to
mean structurally:

- **The wordmark is now set in the display serif.** The interface is Inter, so
  anything in Instrument Serif at the same size already reads as chosen rather
  than inherited. The mark is a 2x2 sampling grid with one cell read — the
  raster, which is what every number here came from.
- **Material instead of value.** A premium dark surface is not a lighter colour,
  it is a different material, and the difference is carried by light falling on
  it from above. Three surfaces and no more; a 2.5% film of noise so the ground
  is never a flat fill.
- **A segmented control with one moving thumb** rather than four bordered
  buttons. Four borders is a form; a track with a thumb is an instrument.
- **Four radii and one easing curve**, used everywhere. Restraint here is most
  of what reads as expensive.
- Motion remains confined to things genuinely in flight: a sweep across the plot
  while a series is being read, and a line drawing itself in. Nothing animates on
  arrival, because a static screen is easier to trust.

### A regression, caught and fixed

Darkening the draw toolbar by inverting the sprite also inverted the button's own
background, turning it white on a dark map. The sprite is now discarded and the
four glyphs this app enables are redrawn as CSS masks — filled with the
interface's own ink, no sprite file, crisp at any DPR.

The hint telling you to draw on the map is at bottom-left. It was at top-left,
directly over Leaflet's zoom control, so the only way to zoom was to find the
control underneath the thing telling you to use the map.

### The charts were rendering in the wrong column

Reported as the controls panel obscuring the charts. It was the opposite in the
markup and the same in the effect: `TimeSection` was the third child of the
two-column workspace grid, so it auto-placed into column one, row two — the
380px rail column, directly beneath the sticky rail — and the charts rendered at
380px wide with a horizontal scroller, which is what made them look like
something half-hidden behind the controls. A comment in the source had claimed
the section was full width; only the structure was wrong, and it had been wrong
for every deploy of 1.22.0.

It is now a sibling of the grid rather than a child of it. Measured on the
deployed page at 1920x1080: the grid has exactly two children, the rail at
x=264 w=380 and the results column at x=668 w=972, and the time section sits
below at x=264 w=1376.

### Supersedes

Nothing in 1.21.0 was reversed. The design basis there — the ramp, the contrast
floors, the self-hosted type — carried through unchanged and is the thing the
premium pass is built on.

### Evidence

```
npx tsc --noEmit && npm run lint && npm run build        # clean
python3 -m unittest tests.test_jobs                      # 19 tests, OK
python3 -m unittest discover -s tests -q                  # 7 failures / 58 errors
curl -s https://209.38.197.161/api/health                # 200
```

The full suite figures are identical with and without these changes: 58 of them
are module import failures from dependencies missing in the local environment
(`fastapi` and others), verified by baselining against HEAD.

End to end on the deployed site, not a local build:

- Small box inside Naibunga Upper: all four modules read, both charts at the
  window's 115 months, axis 0/50/100/150/200/250 mm, the vegetation series built
  and rendered at 0.250 with +0.034 across the span.
- Naibunga Upper proper (a real conservancy, 5,596 valid pixels a month): the
  series was queued by the runner, went pending → running → ready, and the
  mean-driven domain gives 0.20–0.65, ten gridlines.
- The 366 km² draw from 1.21.0 still correctly refuses a live read and offers the
  offline route.

### Known limitation

The two NDVI charts were designed against synthetic data and a 2-pixel test
polygon, and the browser tooling kept timing out on the real conservancy, so the
large-area rendering is verified on its axis maths and its DOM rather than by
screenshot. Worth one look in a real browser before it goes in front of anyone.

---

## 1.21.0 — The land is the interface

A full visual re-skin. The brief was to make the product worth opening for a
land manager or an EIA reviewer, drawing on two sources of taste rather than on
the existing house style: Chris Do's argument that a product is positioned rather
than decorated, and Rory Sutherland's argument that delight is differentiation
and that nobody would ever design it like this.

### The design basis, stated rather than assumed

The previous system was International Typographic Style: a warm off-white paper,
near-black ink, one blue. It was honest, it was rigorous, and it looked like
every government geospatial form ever issued. `client/app/globals.css:1` is now
built on one idea instead: **the colour language is the product's own.**

Every person who opens this has already read a false-colour vegetation
composite. Bare ground is red, stressed cover is amber, vigorous cover runs
yellow-green into deep green. That ramp is in every product they have ever used,
so the ramp became the interface rather than decorating it:

| token | value | contrast on `--void` | meaning |
|---|---|---|---|
| `--void` | `#05080a` | — | satellite night |
| `--text` | `#ecf3ee` | 17.0:1 | body |
| `--text-2` | `#9cac9f` | 8.4:1 | secondary |
| `--text-3` | `#6e7f72` | 4.7:1 | labels, and the floor for the 11px label |
| `--signal` | `#b9e84b` | 14.1:1 | vigorous cover, and the only accent |
| `--deep` | `#4fa83c` | — | established cover |
| `--stressed` | `#e3a72f` | 9.4:1 | the caution lane |
| `--bare` | `#e0644a` | 5.8:1 | the error lane |

Ratios were computed against the page ground, not assumed. `--text-3` is the
worst case in the system because it is the smallest text, and 4.7:1 clears AA
there too — a floor the previous `--ink-3` also held, which was worth keeping.

The dark ground is a working decision rather than a mood: a lot of this work gets
done in a vehicle in open sun, and a lime NDVI value on near-black reads as
emitted rather than printed.

### The number the reader came for stopped being the loudest thing

`Headline` set the result value at 24px beside a 15px caption (`page.tsx:463`).
That is a comfortable document size and a completely forgettable tool size. A
land manager opening a result is scanning for a magnitude, and magnitude is a
size relationship, not a value. The figure is now `clamp(2.25rem, 5.5vw, 3.5rem)`
in the same monospace as every other figure, with the caption beneath rather than
beside it. Nothing about the number changed; how loudly it arrives did.

### Colour on the charts encodes the anomaly the axis already shows

`RainChart.tsx:108` and `ClimateChart.tsx:142` painted 120-odd bars in grey and
picked out only the driest ones. A reader had to compare every bar to a stepped
line they were holding in their head. Bars are now coloured by `anomaly_pct` on
the same ramp — green above normal, amber below, red at or below 50%.

This is redundant encoding, not decoration, and it is the test the project has to
keep passing: hue never says anything the axis does not already say. The dry
months are now findable pre-attentively.

### A collision in the map chrome made the zoom control unreachable

The "Draw a polygon or rectangle" hint was absolutely positioned at `top-4
left-4` (`MapComponent.tsx:255`) — directly over Leaflet's zoom control, which
also defaults to top-left. The only way to zoom was to find the control
underneath the thing telling you to use the map. Moved to bottom-left.

Three further Leaflet defects, all invisible until rendered: `.leaflet-bar a`
kept Leaflet's `#fff` because the container rule sat underneath it, so the zoom
buttons were a white box on satellite imagery; the draw toolbar's sprite has no
colour hook and disappeared against a dark control (`filter: invert(1)`); and
the `alerts` shadcn tokens the `ui/` primitives referenced (`--primary`,
`--ring`, `--card`, `--input`) were never defined in this stylesheet, so those
components were shipping with no styles at all. All now resolve.

### Alerts stopped shouting

`Alert` was a red block. Almost every refusal in this product has a route
through it — a large area is queued, not rejected — and a wall of red trained
people to ignore the panel. Only a genuine failure now takes the bare end of the
ramp, and even that is a wash rather than a block.

### Copy that behaves like a colleague

The empty state was "Select an area on the map and click Analyze Area to see
results", which describes a control. It is now "Nothing here yet. That is
normal.", which confirms the promise. The analysis cap used to be an amber alarm
across the top of the page, read on arrival and never again; it is now a quiet
note with the controls it actually constrains.

### Self-hosted type, because the audience is in bad connections

Instrument Serif, Inter and JetBrains Mono, latin subset only, 123 KB across four
files, preloaded (`layout.tsx:26`). Not a CDN at runtime: this audience is often
in a vehicle or on a rural connection, and a page that falls back to Helvetica
because a font CDN was slow is a page that looks like every other geospatial
form.

### What was deliberately kept

The rules that were right the first time survived the re-skin unchanged: every
figure is monospaced and tabular, provenance travels with the value, printing a
result gives you the result. The print stylesheet inverts the ground to ink on
paper and darkens the accent to `#3f6b00`, which an ordinary non-laminating
printer can actually lay down — the previous `#0b4f9c` was a gamble.

### Supersedes

Nothing in 1.20.0 was reversed. Three behaviour fixes ride along because the
re-skin made them visible: an error used to render in the same paragraph style
and weight as a successful result, so "Error: Raster processing timed out" was
readable as a finding; the ClimateChart year ticks and the "where am I"
read-out were drawn on the same baseline at the same x, so the first year label
was overlapped by the read-out; and a disabled primary action was the accent at
45% opacity, which on a dark ground is a muddy olive that reads as broken rather
than unavailable.

### Evidence

Verified against the deployed site, not a local build:

```
npx tsc --noEmit && npm run lint && npm run build     # clean
curl -s https://209.38.197.161/api/health             # 200
```

End to end in a real browser, both paths:

- 366 km² rectangle → correctly refused a live read, offered the offline route
  with per-module resolutions listed, queued, and a 503 from the upstream
  rendered as an error panel with a route through it rather than as a result.
- 19.69 km² box inside Naibunga Upper → all four modules read. Elevation range
  200 m, NDVI 0.272, rainfall 431 mm / −7% against the 464 mm normal, land cover
  69.7% shrubland. Status pills rendered `OBSERVED` / `DERIVED` / `MODELLED`,
  the caveats block showed "Rainfall series ends 2026-09-01", the offline
  precipitation job went `RUNNING` → `READY`, and the rainfall chart rendered
  with its bars coloured by anomaly.

The result dossier and the module grid were checked visually against the
compiled production CSS on the deployed origin, since the results view is only
reachable by interaction and a screenshot service cannot click.

---

## 1.20.0 — What a first-time user actually needs

An audit of what a stranger can do, rather than what the code contains. Every
item below is something a person arrives at within a minute of the landing page.

### A rejected upload told the user nothing

`useToast` dispatched into an in-memory store that nothing rendered. No
`<Toaster />` was mounted anywhere, so all four messages the app produced --
"Invalid GeoJSON file", "File is too large", "GeoJSON file uploaded
successfully", "Choose at least one dataset" -- went nowhere. A rejected upload
was not a poor experience, it was an absent one: the user pressed a button and
could not tell whether the file had loaded. `<Toaster />` is now mounted at the
root, and a failed place search reports itself instead of leaving a dropdown that
never appears.

### Drawing a second shape silently deleted the first

`handleCreated` called `clearLayers()` before adding, so a user drawing two forest
stands got whichever they drew last, with nothing on screen saying so. Shapes now
accumulate. The backend already dissolves a multi-part area to a MultiPolygon, so
this is a supported request, not a new capability -- it just never reached it.

### Results for the old area sat under the new one

Changing the area cleared nothing. The previous area's numbers, caveats, offline
panel and job progress all stayed on screen under a freshly drawn boundary, and
read as the numbers for *this* area -- the one thing they were not. `clearAnalysis`
resets every piece of state derived from the area when the area changes.

### A finished job never showed its result

The progress line reached "Done" and the rainfall card still read "No series has
been processed for this exact boundary yet", with the same button offered again.
The only way to see the work was to notice and press Analyze a second time. The
queue is now the difference between a finished job and a black hole: reaching
`ready` re-runs the analysis. `handleAnalyze` is declared below the poller that
needs it, so the call goes through a ref rather than a temporal-dead-zone error.

### Errors rendered as findings

A failure was written into the same string slot as a successful summary and drawn
in the same paragraph style, in the same panel. "Error: Raster processing timed
out" was formatted exactly like a result, so it read as a finding. Errors now get
an alert role, a red panel, the detail on its own line, an honest note that
nothing was charged, and a Try again button.

Raw codes reached the reader too: a land-cover failure displayed
`landcover_area_exceeded`. Five backend codes are now translated, and anything
unrecognised falls through to a sentence rather than to the identifier -- so a
code added later cannot leak the same way.

### Every 413 was treated as "area too large"

A 413 is three different refusals: area too large, payload too large, and too
many vertices. Only the first has an offline route, so sending all three to the
offline panel told users to wait for a job that could not help. The client now
distinguishes them, and matches on a phrase the contract test pins in the
backend, so a rename breaks a test rather than the interface.

The banner also hard-coded "100 km²" while the cap is a server setting the plan
response reports. A deployment that changed the cap published a number its own
API disagreed with; the banner now reads the real value.

### Withdrawing an area

The app holds a series derived from the submitted geometry and a job record
naming it. There are no accounts, and the only deletion route required an admin
secret a browser does not have, so a user had no way to take any of it back.
`POST /rainfall/forget` takes the cache key alone.

The key is the capability: it is a hash of the submitted geometry, so holding it
means you submitted that geometry, and guessing one is a 128-bit preimage. The
limitation is real and is written into the handler's docstring: two people who
analyse the *same* boundary get the *same* key, so one can remove the other's
series. That is the price of no accounts. It is bounded, because what is removed
is a derived climate series over a published reanalysis -- not personal, not
secret, and recomputed by the worker on the next request. Narrow by construction:
exact 32-hex keys, that key's artefacts only, and the shared per-read cell cache
left alone because it is keyed by grid and other areas still read from it.

### Getting the numbers out

Prose to the clipboard was the only exit, and prose is the wrong shape for the
likely need: someone who wants the monthly figures for a report or a spreadsheet.
CSV for the series, JSON for everything the cards show, and a print stylesheet
that hides the map -- the one thing that cannot be printed -- instead of scaling
a thousand basemap tiles into a smear.

### Evidence

- 422 backend tests, 1 failure: `test_contract.CaveatTests` depends on live
  Planetary Computer search, fails intermittently in the full suite and passes in
  isolation (3 of 3 runs). Pre-existing, and it now looks like a real signal
  because it shares a name with the work above.
- 15 new tests covering the withdrawal route and the user-facing surface.
- `tsc --noEmit`, `eslint` and `next build` clean.
- TLS: the droplet serves a valid Let's Encrypt certificate for the IP address
  itself, so a shared link opens without a browser warning.

---

## 1.19.0 — The seam, and what the window actually governs

### Four breaks, one cause: nothing tested the contract

The client has always called exactly five backend endpoints. Between them, four
defects shipped, each of which broke a feature that was otherwise complete and
announced:

- **`GET /rainfall` was a 405.** The client fetches a vegetation series with
  `GET /rainfall?cache_key=…&indicator=vegetation_series`; the route was
  registered POST-only. No GET existed, and nginx does a plain `proxy_pass` with
  no method rewriting. So `loadVegetationSeries` returned at `page.tsx:1041`
  before it could set state, and the `catch` was an explicit silent no-op.
  **The 1.14.0 headline chart -- rainfall and vegetation on one time axis -- had
  never rendered, and could not.** A key-addressed read is a GET by any reading
  of the verb, so the route follows the intent rather than the other way round.
- **The offline offer planned one of four modules.** The client sent `indicator`
  as a query parameter; `plan_rainfall` reads it from the body
  (`SubmitRequest.indicator`) and ignores unknown query parameters, falling back
  to `["rainfall"]`. A user who selected every dataset and drew a large area was
  told "Process 1 module offline", and only rainfall was ever queued -- while
  `indicators.plan_indicator` could plan all four. This is 1.16.0's headline claim
  ("a large area is a route, not a refusal") holding for one dataset.
- **`/rainfall/status` ignored its own `indicator`.** The route declared only
  `cache_key`, so `jobs.status_for(key)` always reported the *rainfall* job. A
  queued vegetation submission read `not_submitted` when no rainfall series
  existed and a false `ready` when one did.
- **The share link was write-only.** It encoded the area, datasets, sensor and
  window into `?area=…`, and nothing in the client ever read a query parameter.
  It was also gated on an *uploaded* file, so a drawn area -- the case the map
  actually invites -- got no link at all. It copied cleanly and opened a blank
  page, which is worse than having none.

None of these would have failed a test. The client is TypeScript, the server is
Python, each side is internally consistent and thoroughly tested, and the only
thing they share is a string in a `fetch` call. `tests/test_client_contract.py`
now reads that string. It scans the client for backend calls, resolves each
method and path against the live route table, and fails on the one direction
that breaks: a client calling something the server does not serve. It also pins
the two specific regressions by name, and the share link by behaviour -- whatever
keys the link writes, each must be read back.

A new backend route is not a failure. A new client call to a missing route is.

The share link is also fixed: it now encodes whatever area is loaded, restores
all four fields on arrival, and refuses to mint a link longer than 8,000
characters. A 10,000-vertex boundary is a megabyte of coordinates and the link
dies the moment it is pasted into a chat client, so it says so instead of
handing over something that looks shareable and is not.

### The window governed one dataset out of four, and said "Window"

The control sat above all four dataset cards under the bare word **Window**, so
selecting `1y` read as a claim about all of them. It is a claim about one:

| dataset | time dimension | what the window does |
|---|---|---|
| vegetation | yes | selects the composite period, in full |
| precipitation | yes | sets how many monthly reads are needed, so it sets the **sampling resolution**; the series returned is always the whole record |
| elevation | none | nothing -- NASADEM is a static surface |
| land cover | none | nothing -- WorldCover is a single-date classification |

The changelog has said since 1.14.0 that two of the four have no time dimension
at all, and that the control was offering a capability they do not have. The
data was telling us; the interface was not.

So the control is now **Vegetation window**, and states plainly that it also
sets the precipitation sampling resolution, that the rainfall series is always
the full monthly record, and that elevation and land cover have no time
dimension. The rainfall card's fitted slope is labelled **trend per year (N
months)**: it is a least-squares fit over the whole record, and sitting next to
a `1y` button it invited the reader to attribute sixteen years of slope to their
year.

`describe()` in `rainfall.py` takes no window, deliberately. A series is a
record, not a window. `TemporalScopeTests` asserts that, so changing it has to be
a decision rather than a drift.

**Not built:** the two-question redesign proposed under 1.14.0 -- "What is it
like now?" against "Is it changing?". It remains the right shape, and the mode is
also the unit of cost, since a snapshot is a cache read and a series is a job.

### Still missing, and not fixed here

- **Four user-facing messages go nowhere.** `useToast` dispatches to a store that
  is never rendered; no `<Toaster />` is mounted. A rejected or unparseable file
  upload therefore gives *no indication at all* -- not a poor experience, an
  absent one.
- **No way to withdraw an area.** Nothing in the UI deletes anything, and the one
  endpoint that does is admin-gated. We hold the user's queued job geometry and
  their derived series, and they cannot ask us to remove it.
- **No way to get the numbers out.** Prose to clipboard only: no CSV, no JSON, no
  print stylesheet, no table of monthly values. "Give me the table for my report"
  is the likely real need and it is unmet.
- Drawing a second shape silently discards the first (`MapComponent.tsx:79`), and
  the offline panel is never cleared, so it persists across new areas.

### Evidence

- 408 backend tests, 1 failure: `test_contract.CaveatTests` depends on live
  Planetary Computer search and passes on isolated rerun. Pre-existing flake.
- 15 new contract and temporal tests. `tsc --noEmit`, `eslint` and
  `next build` clean.
- Confirmed live before the fix and after: `GET /api/rainfall?cache_key=…`
  returned **405**; the plan endpoint returned `['rainfall']` for
  `?indicator=dem,landcover,ndvi,vegetation_series`.

---

## 1.18.0 — The endpoint anyone could call, and the volume nobody could write

Both of these were found by deploying and then actually using the service, rather
than by reading the code. Neither would have shown up in a test run.

### An open delete, and a queue that had never run

`POST /admin/rainfall/forget` took a `geojson` or a `cache_key` from anyone who
reached the API. The cache is keyed by a hash of the submitted geometry, so a
request carrying a study area removed that area's monthly series -- local copy
and object store together. There was no credential, no rate limit, and no log
line. Anyone who found the host could have deleted records one at a time, and
nothing would have said so.

It is now gated by a shared secret in `X-Admin-Key` (`main.py:1768`,
`require_admin_key`), compared with `secrets.compare_digest`, and returning
**503 when the key is unset rather than 200**. That distinction is the point: a
deployment that forgets to set the key gets a disabled endpoint, not an open
one. Four tests cover the four cases -- no key, wrong key, unset, and correct
key -- because the failure mode that matters is the one nobody tests.

The pattern is not new. The other service on this host, gaul-api, already gates
its `/stats/monitoring` behind `GAUL_ADMIN_API_KEY` the same way; it was worth
copying a convention from a neighbouring project rather than inventing a second
one.

Verified live through nginx after deploy:

```
no key:   401
bad key:  401
good key: 200 {"cache_key":"aaa…","removed":false,…}
```

### A named volume that remembered who it used to belong to

`/rainfall/submit` returned 500 and the worker restarted 29 times without
processing a single job. The two symptoms pointed in opposite directions -- a
write failure in the request path and a `PermissionError` on `worker.lock` --
and neither one mentions the actual cause.

The cause: **Docker only applies a directory's ownership when it *creates* a
named volume.** The containers run as uid 999 (`USER app`), and
`Dockerfile:28` chowns `/app` before dropping privileges, so a fresh volume
inherits the right owner. The volume on the droplet predated that line, so it
was still `root:root` from a 10-day-old image, and ten days of nothing was
enough to be permanent. `chown -R 999:999` on the volume fixed it, and the
worker has processed jobs ever since without a restart.

The lesson is not the chown, it is that a stale volume fails in a way that
looks like two unrelated bugs. `scripts/fix-cache-ownership.sh` now repairs it,
is a no-op when ownership is already correct, and `docker-entrypoint.sh` refuses
to start with the cause and the remedy in the log. A crash loop that says
"Permission denied" on its own line was the wrong answer; a startup refusal that
says *what* is wrong and *what to run* is the right one.

The worker still sets `entrypoint: []` in `docker-compose.yml:62`, so the guard
does not run for it. That is deliberate and noted: the worker is the process
that most needs the diagnosis, and it is the one that skips the check. Repairing
the volume at the start of a deploy is the real fix, and the script makes that
one command.

### Evidence

- 381 backend tests, 1 failure: `test_contract.CaveatTests` depends on live
  Planetary Computer search and fails intermittently, passing on isolated
  rerun. Pre-existing, unrelated to either change, and worth pinning.
- A real queued job, submitted through nginx and processed by the worker,
  produced **195 monthly ERA5 values** (2010-01 to 2026-03) with anomalies
  against the 1991-2020 normal, served warm in 2.2s and labelled `modelled`.
- Frontend rebuilt and verified current by fetching all 9 assets the page
  references and confirming the markers from the newest client commit
  (`rainfall/plan`, `offline`, `queued`) are present.

---

## 1.17.0 — Two notification channels, and a completion message

### Webhook for machines, email for people

`notify.py` separates the two rather than letting one carry both. The alerting
pipeline stays on the webhook, because a webhook delivers in seconds and returns
something an automated system can act on. **Email is for humans** -- a breach a
conservancy manager should hear about, and the case a polling browser tab cannot
solve: someone submits an area, closes the tab, and three minutes later the work is
done.

A completion notice is a new trigger, not an alert. It carries the indicator, the
month count, the resolution, the grid cells, and **the cache key, which is the
retrieval handle** -- a test caught that a message without it was not actionable
even when the area had a name.

The webhook payload now sends both `text` and `content`, so a Slack or Mattermost
endpoint shows the message and a Discord one is not silently empty. That was the
one common exception worth handling.

### Email over AgentMail

Plumbed over plain HTTP with no SDK, matching how the webhook already works and
keeping the dependency list shorter.

```bash
AGENTMAIL_API_KEY=am_...
AGENTMAIL_INBOX_ID=inbox_...
ALERT_EMAIL_TO=you@example.org,someone@example.org
```

Neither channel is required. Unconfigured, both are no-ops and the sweep is
unaffected, and a channel that fails never prevents another from being tried nor
loses the record of which episodes are open.

An email carries the area *label* and key, the value, the threshold and the source.
Never a submitted geometry, never a raw area, never a client address -- an alert
that names a place is a disclosure of interest in that place, which is the same
restraint the usage log follows.

### The Spaces key

Confirmed the secret is rejected, not malformed: no carriage return, no quotes, no
stray whitespace, correct lengths. The value itself is wrong, so it needs re-copying
from the panel -- and the access key ID alongside it, because DigitalOcean issues
both together and a new secret with an old ID is a pair that never existed.

Tests 362 -> 377.

---

## 1.16.0 — A large area is a route, not a refusal

The last gap between "refused" and "answered". A bounding box past the
synchronous cap used to produce a string explaining the refusal and nothing else,
even though the worker will happily compute the same area at a coarser
resolution. The caller was told no and offered no alternative.

`POST /rainfall/plan` is the honest way to state the alternative: **read-only, no
queueing**, returning per module the resolution it would use and how long it
should take, with `already_computed` set for any that exist. A test asserts the
plan leaves the queue empty, because a preview that starts jobs is a different
thing than a preview.

The interface then offers it: on a 413 it shows the area against the cap, one row
per module with its resolution and estimate, and a single button to queue them all
and watch the progress line. **The resolution is listed rather than buried**,
because a 100 m land-cover composition is a different kind of claim from a 10 m one
and the user should see it before waiting three minutes for it.

Measured for a 2,462 km² landscape:

| module | resolution | estimate |
| --- | --- | --- |
| elevation | 100 m | 81 s |
| land cover | 100 m | 81 s |
| vegetation | 100 m | 81 s |
| rainfall | 27.8 km grid | 60 s |

### Blocked on a credential

The Spaces key pair in `.env` is rejected with `InvalidAccessKeyId`. Both values
are non-placeholder and correctly formatted, and the bucket worked earlier in the
session with the original pair, so the new secret is very likely paired with the
old access key ID. **Both halves must come from the same key.** Nothing is lost:
the 21 series already in the bucket are the ones published earlier, and pulling
still works once the pair is right.

Tests 356 -> 362.

---

## 1.15.0 — A wait you can read, and instrumentation that gates everything else

### "Ready in about 3 minutes"

A vegetation series is minutes of monthly reads, not seconds, and a spinner over
an unquantified wait is exactly what this product should not ship. So the
estimate is computed from the measured rate and **named as an estimate** rather
than presented as a promise:

> Ready in about 3 minutes. 201 monthly reads at 232 m.

It comes from `0.68 s per month measured at 4-way concurrency, plus overhead`, and
the reason is stated too: *cost is request latency, not pixels, so it barely moves
with area*. A 60 km² area and a 5,505 km² one both read in about 1.3 s, which is
why the plan for a small area and a large one is the same number. A test asserts
exactly that, so a future "optimisation" that makes the estimate area-dependent has
to be deliberate.

The estimate also corrected a blanket lie. The submit endpoint returned
`compute_seconds_typical: 60` for every indicator, which was roughly right for
rainfall and off by three times for a vegetation series. Planning is now per
indicator, because the cost drivers genuinely differ: the raster modules are
bounded by pixels at a policy resolution, a rainfall series by one annual ERA5 read,
and a vegetation series by the number of months it has to read.

The rainfall card now offers **"Build a vegetation series"** when there is none,
states why the wait is minutes rather than seconds, and shows the estimate rather
than a queue with no end.

### Instrumentation, complete and wired

One event per analysis, verified end to end: datasets requested, a per-module
verdict, per-module and total duration, a coarse area band, the sensor chosen,
and a truncated client prefix. No submitted geometry, no raw area, no full address
— asserted by tests that walk the record for anything coordinate-shaped.

The developer side is `GET /analytics/summary`: outcome counts by module, dataset
request counts, area-band distribution, sensor distribution, and p50/p95 latency.
**Aggregates only.** The per-event rows are deliberately not returned — a row
carries a timestamp, a duration and an area band, and a long enough tail of those
starts to describe a person even with no directly identifying field. A test
asserts the response contains no raw area value and only the band.

This is the piece that gates prioritising everything else: which modules are
actually used, which silently degrade, and where the latency sits.

Tests 346 -> 356.

---

## 1.14.0 — Rainfall and vegetation on one time axis

The comparison the DEA dashboard appears to offer, built on data that is actually
there: 189 months of ERA5 rainfall and 189 months of MODIS NDVI over the same
months, each with its own climatological normal, on one shared time axis.

### Two panels, not a dual axis

Millimetres and NDVI cannot share a scale without implying they are comparable,
and implying that is the one thing this product exists not to do. So: rainfall as
bars with its normal as a stepped rule on top, vegetation as a line with its
normal dashed beneath, sharing the time axis. The reader compares the *shape* of the
two seasons vertically, which is the honest reading.

The single-series chart remains for a series with no vegetation counterpart, and the
figure degrades to it rather than showing an empty panel.

### Why MOD13Q1 and not Landsat

A 16-day NDVI **product**, already cloud-masked by NASA, so no cloud decisions are
made here and its cadence maps onto ERA5's monthly buckets. Landsat monthly is
possible but thin at 16-day revisit, and thin composites produce swings that look
like change and are not — the failure mode already diagnosed once in this project
and again in the Baringo work.

Two facts taken from that work rather than re-derived: the QA_PIXEL bit mask it
uses is exactly ours, and so are the radiometric constants. Its more useful
contribution is the principle behind its water mask — a single index cannot
separate open water from moist soil, so each pixel must satisfy several
physically independent signals. That is structurally our SCL class-5 problem, and
it is the pattern for any classifier in a surface where one signal is unreliable.

### Measured cost, and the concurrency that made it viable

Over a 5,505 km² area: 1.42 s per month sequentially, **0.41 s at 4-way
concurrency**, so 1991 to present is about 3.5 minutes. Eight-way was *worse* than
four, which is server-side contention rather than local, so the default is four.

Four bugs found by building it, all of the same species as the rest of this
project — a right-looking number that is not what it claims:

- One STAC search per month meant 420 requests for a 35-year span, and one came
  back as a connection reset. Now one paged search for the whole span, bucketed
  locally, with the search rebuilt per retry so a reset cannot yield silence.
- `geometry_mask` does not reproject, and the MODIS grid is a custom sinusoidal
  CRS. The unprojected WGS84 polygon landed millions of metres away and the mask
  came back empty, which surfaced as "this area covers no whole MODIS cell".
- The baseline was labelled **1991-2020**. MOD13Q1 begins in 2000-02, so it was
  really 2000-2020. It now reports the period it actually used, and names
  `nominal_start` separately.
- The native resolution is **231.656 m**, not 250. The grid is sinusoidal. Calling
  it 250 m would be a small lie propagated into every stated resolution.

### What the data shows

Over Melako, the vegetation climatology is textbook East African bimodal: low
through June to September (0.206 down to 0.179), peaking at **0.300 in April** for
the long rains and **0.279 in November** for the short rains. Driest month
2022-03 at 0.107, wettest 2018-04 at 0.667, and **zero thin months** across 189.
The 32 KiB artefact is smaller than a screenshot.

### Honesty, structurally

- A rainfall overlay beside vegetation is exactly where an implied causal claim
  creeps in, so the caveat is a module constant, asserted by a test, and printed
  under the figure: *co-variation is not attribution; vegetation responds with a
  lag that varies by season, and water is not always the limiting factor.*
- Every month carries its valid-pixel fraction, and any month below 90% is listed
  as thin and surfaced beneath the chart.
- The two series carry different epistemic statuses — rainfall `modelled`,
  vegetation `derived` — and the figure says so.

Tests 331 -> 346.

---

## 1.17.0 — Snapshot and series are different questions, and the window could not tell them apart

Asked how to tell a user who wants a quick look at a place from one who wants a
trend. Answering the question turned up a defect in how the window worked at all.

### A 30-year window was returning six weeks

`_search_items` capped the STAC query at `limit=max_items=max_scenes` and *then*
sorted the results by cloud cover. The search therefore returned only the most
recent items, the sort had nothing to choose from, and the "clearest scenes" logic
was decorative. Measured over the same study area:

| window asked for | scenes returned | what they actually were |
| --- | --- | --- |
| 90 days | 4 | 2026-08-06 to 2026-08-30, 0.2–17.5% cloud |
| **30 years** | 4 | **2025-11-23 to 2025-12-09 — six weeks** |

Both were then medianed into a single number and returned as though the window
meant something. Raising the candidate pool to `max(4 × scenes, 50)` and
truncating *after* the sort fixes it: the 5-year window now selects from 50
candidates spanning 1.9 years, with the widest pool for selection and only the best
four composited, so the read cost is unchanged. This is the same failure the
project keeps finding — a number that looks like what was asked for and is not —
and it was there precisely because one control was being asked to serve two
incompatible intents.

### Why one control cannot do both

A snapshot is a **state** and a series is a **trajectory**. They are not the same
computation over a different span:

- A snapshot is a median composite over a handful of recent, clear scenes. That is
  a legitimate estimate of "what this place looks like now", and `max_scenes=4`
  is the right shape for it.
- A series is **monthly values**. It cannot be produced by medianing four scenes
  chosen for clarity, at any window length. Widening the window does not make a
  median into a trend; it only makes the sample more arbitrary.

So the fix is not a wider window, it is a different reduction, and the mode has to
be explicit because one is cheap and synchronous and the other is worker work.

### The uncomfortable third thing

**Elevation and land cover have no time dimension at all.** NASADEM is a static
DEM and ESA WorldCover a single-date classification, which the evidence line
already says: *"a single-date classification, so it reflects the scene, not a
year."* The data has been telling us this and the window control was offering a
capability two of the four modules do not have.

### What is proposed, not yet built

A question rather than a mode toggle, because the audience is mixed and "snapshot
vs time series" means nothing to a ward planner:

- **"What is it like now?"** — the numbers, no chart, no window control, cache
  hit, synchronous. The default, and what the webinar audience actually asked for.
- **"Is it changing?"** — monthly values, a per-decade slope, the series shown so
  it can be checked. Worker territory, and visibly a different cost.

The mode is also the unit of cost, which matters against the droplet credits and
eventually for pricing: a snapshot is a cache read, a series is a job.

Tests 328 -> 331.

---

## 1.16.0 — The watermark removed from the satellite basemap, and user-defined date ranges

### The watermark was CARTO, not Esri

Reported as a subtitle reading `carto.com/basemaps/apikey`. The map had **two**
tile layers: Esri World Imagery underneath, and CARTO's `light_only_labels`
overlaid on top. The watermark belonged entirely to the second.

The first attempt at this got two things wrong. It read only the first tile
layer, so it blamed Esri, and it then replaced that layer — removing the satellite
imagery the product had — while leaving the CARTO overlay in place, watermark and
all. Replaced again, correctly this time.

**Shipped:** Esri World Imagery retained as the base, with CARTO's label overlay
swapped for Esri's own `Reference/World_Boundaries_and_Places`, which is the same
idea — light labels and boundaries drawn over dark imagery — and is keyless. All
four candidate services were fetched and confirmed to return real tiles before
being wired in:

| service | key | bytes at z6 |
| --- | --- | --- |
| `World_Imagery` (base) | no | 6,008 JPEG |
| `Reference/World_Boundaries_and_Places` (labels) | no | 885 PNG, mostly transparent |
| `Canvas/World_Light_Gray_Base` | no | 2,419 JPEG |

CARTO is gone from the client entirely.

### On the alternatives considered

**CARTO Positron is not an option any more.** As of 2026 the basemaps require a
free API key even for non-commercial use, so it would have replaced one watermark
with another.

**OpenFreeMap is the right answer for a vector basemap** — keyless, no limits, no
cookies, MIT, commercial use explicitly allowed, self-hostable — but it is a
light cartographic base, not imagery, so it does not serve this requirement. It
remains the answer if the design later moves to a printed-map aesthetic.

For imagery, the honest position is that **Esri's keyless tile service is what
works today and its terms have tightened**, so it belongs in the same category as
the MapTiler key it replaces: functional, unkeyed, and worth re-checking before
any growth. The durable keyless alternative is **Copernicus Sentinel-2 cloudless**,
which is thematically ideal for conservation and is the imagery the product
already analyses — but it is published as WMS rather than XYZ tiles, so Leaflet
would want it as a WMS layer. Recorded as the fallback rather than wired in blind.

### User-defined date ranges

The backend has accepted an explicit `window_start`/`window_end` since 1.14.0 — only
the control was missing. There are now two date inputs beside the 1/3/10/30 presets,
a stated effective window so it is never ambiguous which is in force, and an invalid
range blocks the request rather than producing a 422.

Wiring it up exposed a real gap: **an inverted or malformed window was absorbed by
the vegetation module and returned `unavailable`**, which tells an API caller the
area has no data when the truth is that the request was wrong. Both are now `422`
with a specific message. A window that predates the sensor's archive is still
`skipped`, but it now says so and names the archive start.

Verified against live Planetary Computer: 1997-01 to 1999-12 returns NDVI
0.2396, which is the 1997/98 signal the range exists to ask for.

Tests 324 -> 328.

---

## 1.15.1 — The light theme was unreadable; contrast is now tested

Reported as "I am struggling to see the copy". Measured, the cause was a hard
failure, not a matter of taste:

| class | on the new paper ground | |
| --- | --- | --- |
| `text-white` (17 occurrences, left from the dark theme) | **1.08:1** | invisible |
| `text-slate-200` | 1.14:1 | fails badly |
| `text-slate-300` (10) | 1.37:1 | fails badly |
| `text-slate-400` (9) | 2.37:1 | fails badly |
| `--ink-3` (my own label grey) | 2.63:1 | fails at 11px uppercase |

I changed the ground from a dark gradient to paper and did not change the ink.
Tailwind made that possible, which is the actual lesson: a utility like
`text-slate-300` is an **absolute** colour, so moving `--paper` moved the
background and not one piece of text. The same commit also shipped a label grey
that failed at the size it is used.

### Fixed by measurement, not by eye

- `--ink-2` and `--ink-3` darkened until every text token clears its floor on both
  the paper and a white card. `--ink` 16.8:1, `--ink-2` 7.2:1, `--ink-3` 5.5:1,
  `--accent` 7.4:1, `--caution` 6.6:1, the modelled-data chip 6.4:1.
- All 65 dark-theme class occurrences replaced with the token utilities. No
  `text-white`, `text-slate-*`, `bg-slate-9*` or `bg-white/10` remains.

### The durable answer to "what about Tailwind"

We already use it — v4, CSS-first, with `@theme inline` surfacing `:root` tokens
as `--color-*`. It is the right tool and it stays.

What changes is the rule: **tokens are the only way colour is expressed.** That is
what makes `text-ink-2` a semantic utility rather than a hex, and it is why a
future theme change moves ink and ground together.

### Now tested rather than trusted

`tests/test_theme_contrast.py` resolves each token through the `@theme` mapping and
asserts it clears its contrast floor on both surfaces, that the ink hierarchy is
ordered, that `--paper` is actually light, and that the dark theme's ink classes
appear nowhere in the markup. Sixteen assertions that fail the moment this
regresses, which is the response to having shipped an unreadable page and called
it verified.

Tests 316 -> 324. Two failures on the first run were transient live-data reads
against Planetary Computer; they pass on rerun.

---

## 1.15.0 — The interface rebuilt as a document rather than a dashboard

A design change with a rule behind it: the page should read like a survey
document, because that is what it is.

### The basis

**International Typographic Style, as a system.** Müller-Brockmann and Ruder built
the visual language of Swiss cartography and scientific information out of a grid
and a type hierarchy with no ornament. That is not decoration for this product; it
is the honest form for measured values with stated uncertainty, arranged so a
reader can check them.

**Crouwel is the constraint behind it.** Two greys, one accent, one prose face, one
figure face, one grid, written down once and applied without discussion. The
invention appears in what you do with the constraint, and the page becomes
coherent without anyone needing taste.

**Ruder: hierarchy through position and rule weight, never through containers.**

**Vignelli, against originality.** "A system, not a style." Do not redesign; make
one system and apply it. Unfashionable, and correct for a small product.

**Sutherland, taken literally.** Everyone claims to be excellent, so the claim is
worthless. What we can claim, and can be checked, is narrower: *we tell you what
kind of number this is, and we tell you when we do not know.* That is now the most
distinctive thing on the page rather than a grey footnote.

### What changed

- **`globals.css` rewritten** around the system: paper, ink, two greys, one accent,
  a caution colour reserved for modelled or unconfirmed figures, a 68-character
  measure, and rules instead of boxes.
- **Every figure is monospaced and tabular, everywhere, without exception.** The
  single highest-value rule in the set: aligned digits cannot be misread
  column-wise, and it reads as instrumentation rather than marketing.
- **The card grid is gone.** One column divided by rules. A card grid reads as a
  dashboard; this reads as a document.
- **The evidence panel.** Each module states what kind of number it is, its source,
  and its method, in the same monospace as the figure, so provenance reads as part
  of the measurement instead of a disclaimer underneath it.
- **"Working", disclosed.** Grid cells, pixels, scenes examined, valid-pixel
  fraction, the resolution actually read against the one requested, the window,
  the DOI. All of it was already computed and thrown away.
- **The wait is described rather than decorated.** A submitted area shows its real
  stages, timestamps and planned resolution and pixel count. Every one of those
  fields existed; none was rendered. This is the same move as the evidence panel
  applied to time.
- **A 1/3/10/30-year window and a source picker** that says why `auto` chose what
  it chose, plus a least-squares trend per year beside the mean.
- The `ResultCard` and `Metric` components are deleted, along with the dark
  gradient surface.

### A stale limit, found by looking

The help text still advertised a 10 km² vegetation limit, raised to 100 km² in
1.11.0. It survived a release and a review because nothing rendered the page.
It is now correct.

### Honest limits of this verification

`tsc`, `eslint` and a production build are clean, and the new components are
confirmed present in the client bundle. **The results layout has not been seen in a
browser** — there is no headless browser available in this environment, and the
results branch only mounts after an analysis. The shell, the controls and the
caveats were fetched and inspected; the module sections, the evidence line and the
Working panel were verified by type-check, build and bundle inspection only. They
should be looked at before anyone else is.

Tests unchanged at 316; this was a frontend change with no backend behaviour
touched.

---

## 1.14.0 — A declared contract, a resolution policy, and analytics you can refuse

The consolidated list. Four capabilities, all verified against live data.

### The response contract is declared, and every figure says what kind it is

The endpoint declared `summary: Dict[str, Any]`, so `/openapi.json` documented
nothing and the frontend carried twelve hand-written TypeScript interfaces with
nothing asserting they matched. That is how a duplicated literal drifted and
shipped a stale limit to production — found by writing a test after the fact,
which is the wrong order.

`contract.py` now declares the summary, and the response validates against it
before it leaves, so a producer that changes shape fails the request rather than
shipping. It caught a design slip on its first live request: the status enum
omitted `"ok"`, which is the only value a successful response ever has.

Each figure carries an **epistemic status**, borrowed from a Japanese data map
that marks every value 実測 or 推計:

| module | status | why |
| --- | --- | --- |
| elevation, land cover | `observed` | a measurement of the surface |
| vegetation index | `derived` | computed from a reflectance product |
| rainfall | **`modelled`** | ERA5 is a reanalysis, not a gauge reading |

That last one is the distinction most worth stating and easiest to lose. An
absent module is `unconfirmed` rather than silently missing, and a `caveats` list
names every skipped module, a repaired boundary, suspicious months, and where the
rainfall series stops.

### A resolution policy, so a large area is answered rather than refused

The 100 km² cap is a guard on the *request* budget, not a claim about what the
data can do. It was standing in for a resolution policy recommended in review and
never implemented.

| bounding box | resolution | pixels |
| --- | --- | --- |
| ≤ 100 km² | 20 m | 0.25 M |
| ≤ 1,000 km² | 60 m | 0.28 M |
| ≤ 10,000 km² | 100 m | 1.0 M |
| beyond | 250 m | — |

A **2,462 km² landscape** — the "Laikipia, not a conservancy" unit from the
webinar — is now computed end to end: DEM, land cover and vegetation, all three
at 100 m over 246,176 pixels, through the worker. A coarser source is never
upsampled, and when the chosen source publishes a coarser product than requested
the artefact records both the target and what was actually read, with the reason.

### Jobs handle one indicator each, and the queue grew an indicator dimension

`jobs` was wired to rainfall alone, keyed by geometry — so submitting dem and
ndvi for one area collapsed into a single record and the second silently replaced
the first. Now `(area, indicator)` is the job identity, artefacts live in separate
directories, and a runtime indicator skips the request budget entirely, because
answering what the request path refused is the worker's whole purpose.

### Analytics you can refuse

We recorded usage events with no opt-out, for an audience of community
organisations. `GET /analytics` now states plainly what is recorded; a caller can
send `Analytics-Do-Not-Track: true` for one request, or an operator can set
`ANALYTICS_DISABLED=1`.

### Frontend

A 1/3/10/30-year window selector and a source picker that defaults to `auto`, a
least-squares **trend per year** beside the mean, an evidence line under every
card, the caveats rendered where they will be read, and a share link that
reproduces the analysis.

### Cleaned payload

`response_model_exclude_none` removed the nulls FastAPI was re-adding to every
declared field: a 2,282-byte response instead of one padded with empties, and a
module that was not requested is absent rather than a field of nulls.

### Bugs found while building this

- The autorun handed a coroutine to `asyncio.to_thread`, which never awaited it,
  so submissions sat pending forever. It now spawns the same worker process the
  container runs, which also avoids sharing the server's event loop with a
  vegetation path that takes a loop-bound semaphore.
- `complete()` inferred the indicator from the payload instead of being told, and
  wrote the job record to a different directory than the reader looked in.
- The resolution policy's comparison was inverted, so it returned native
  resolution at every size.
- A bare `NameError` on the DEM path was invisible because a failing job records
  a one-line reason. `RAINFALL_JOB_DEBUG=1` now re-raises with the traceback.

Tests 291 -> 316.

---

## 1.13.0 — A visitor can submit an area; launch-readiness audit

### The headline feature was unreachable from the UI

A pre-launch walkthrough of exactly what a first-time visitor does — draw a box,
press Analyse — found that `POST /rainfall/submit` had **zero references in the
frontend**. The backend could queue an area and the API could report its state,
and a user could do neither. The question the conservancy webinar asked five times
had an endpoint and no button.

The rainfall card now offers **"Process precipitation for this area"** on a
missing series, shows a queued or queue-full state, and the submission is keyed by
the cache key the backend already returned, so switching areas does not show
another area's progress. The active geometry is now one `currentGeojson()` helper
shared by analysis and submission, replacing a block of duplicated logic.

Verified end to end against live ERA5 and the live bucket: analysis returns
`not_computed` with a key, the button queues it, the worker has it `ready` in
under a second, and a re-analysis returns `ok` with 195 months and a 628.8 mm
annual normal.

The not-computed card also stopped explaining a dead end. It said why no series
existed and offered nothing to do about it; it now says no series has been
processed for this boundary yet, and offers the action.

### What else the audit found, and what is still open

- **A modest draw can be refused.** A 0.1° × 0.1° box is a 123 km² bounding box
  against a 100 km² synchronous cap, and gets `413` with a clear reason. Correct,
  but the UI does not route the visitor to the uncapped rainfall path, which would
  have served it. Left as a follow-up; the cap is measured, and raising it is a
  deployment decision rather than a UI fix.
- **Alerting is inert until a webhook is set.** Rules evaluate and episodes are
  recorded, but nothing is delivered. One environment variable.
- **`@radix-ui/*` packages are unused** after the component trim, still in
  `package.json`.

Not blockers, but worth knowing before a post drives traffic: an area over the
cap is refused rather than partially served, and NDVI defaults to Landsat rather
than Sentinel-2 because its cloud mask is the one that can be trusted.

---

## 1.12.1 — Credential rotated, and the repository trimmed

### Credential rotated

The Spaces secret was exposed in plaintext by `docker compose config` during
1.12.0 and has been rotated. Recorded here because the exposure is a fact about
this repository's history, and because the lesson generalises: `docker compose
config` resolves `env_file` values, so it is not a safe way to inspect a rendered
configuration on a machine holding live credentials. Verify mounts from the
compose file, or from output with the credential lines filtered.

### A store outage could fail work that had already succeeded

Found by the full suite, not by reading the code: `publish()` had no error
handling, so when the object store was unreachable the upload raised inside
`run_pending`, which caught it and marked the job **failed** — even though the
series had been computed and written to the local cache, and was fully usable.
A transient Spaces fault was discarding a successful ERA5 computation.

`publish()` now returns a boolean and never raises. The job is recorded `ready`
with `published: false`, which is the truth: the series exists locally, the upload
did not happen, and the next deploy's pull reconciles it. The same principle the
alert webhook already followed — a side effect that can fail must not destroy the
result of the work that succeeded.

It also turned out the queue tests had been reaching ERA5, because `run_pending`
builds a real `UnionReader` before the compute is stubbed. They now pass a source,
so the queue is testable without a network.

### Files removed

Everything below was tracked but not part of the product, and the first three were
actively misleading.

- **`__pycache__/main.cpython-312.pyc`** — a compiled bytecode artefact, tracked,
  and for Python 3.12 while the environment runs 3.13. It is in `.gitignore` now
  but had been committed before that, so ignoring it did nothing.
- **`benchmark_final.json`, `benchmark_results.json`** — a loading micro-benchmark
  of an EOPF/Zarr path removed in 1.5.0. They measured code that no longer exists
  and their numbers were being cited as if current.
- **`Procfile`** — a Heroku `web:` declaration, from a deployment model this project
  does not use. It deploys by Docker Compose to a droplet, and its presence
  implied otherwise.
- **`.kilocode/`, `.vscode/`** — editor and agent configuration, already listed in
  `.gitignore` but committed before it.
- **`client/README.md`** — the Next.js scaffold readme, pointing at
  `describeyourarea-production.up.railway.app`, a Railway deployment that is not
  the one in use. Stale infrastructure information in a tracked file is worse than
  no file. The root README documents the client configuration.
- **35 unused `client/components/ui/` components** — the shadcn/ui library was
  scaffolded in full and six were ever used (`alert`, `button`, `card`, `input`,
  `label`, `toast`). The rest are dead weight in the image.
- **Five scaffold SVGs** in `client/public/` — `file`, `globe`, `next`, `vercel`,
  `window`. Nothing referenced them; `icon8.png` is used by `layout.tsx` and stays.

`NEXT_FEATURE.md` is **kept** and given a status header. Its *Guardrails* and *Not
in the first release* sections are the record of what was deliberately left
unbuilt, which is worth more than a clean tree, and it links two GitHub issues.

One follow-up not taken: the dropped components leave their `@radix-ui/*` packages
in `package.json`. Pruning them is worth doing, but it is a dependency change with
a real blast radius and no user-visible benefit, so it is noted rather than rushed.

Tests 288 -> 291; `tsc`, `eslint` and `next build` clean after the removals.

---

## 1.12.0 — Worker supervision and alerting

### Supervision

A `worker` service runs `python -m worker`, a supervised loop around the existing
queue: it drains pending jobs, sleeps, and sweeps alerts. Three things make it
more than a `while True`:

- **An `flock` on the shared volume**, so a second worker exits rather than
  duplicating ERA5 reads. `flock` rather than a lock file, because the kernel
  releases it when the process dies and a container restart cannot leave a stale
  lock wedging the queue.
- **Exit after three consecutive sweep failures**, so a worker that cannot do its
  job is restarted rather than spinning quietly. A queue that looks healthy while
  nothing is computed is worse than a visible crash. A single failure, or a bad
  area, does not trip it.
- **A shared volume.** The cache lived in the image filesystem, so a separate
  worker would have written series the backend never sees. `rainfall-cache` is now
  a named volume mounted into both. The frontend does not mount it, and the worker
  does not run the portfolio pull, which the backend owns.

### Alerting

`alerts.py` re-checks the precomputed series on every sweep and notifies on a
threshold crossing. Three shipped rules against each calendar month's 1991-2020
normal, so a percentage means the same thing in a wet and a dry month: a
12-month anomaly at or beyond −40% (severe drought), −20% (drought watch), and
+40% (flood watch).

Two properties matter more than the thresholds:

- **Once per episode.** State is keyed by area and rule, so a dry season produces
  one message rather than one an hour for months. **Recoveries are announced too**,
  because a notification that only ever says "bad" teaches people to ignore it.
- **Self-describing.** Every message carries the value, the threshold, the window,
  the source and its DOI, because the recipient has to defend the number to
  somebody.

`evaluate_and_notify` returns what was **delivered**, not what was attempted, so
"what was sent" is a fact rather than a claim. Episodes are persisted even when
nothing was delivered, so configuring a webhook later does not re-announce every
open alert. A webhook that is down prints a line and does not stop the sweep.
Delivery is one generic POST, which covers Slack, Discord and anything else.

Series now carry a `label` and a `recent_3m` window, so a notification can name
its area and the three-month metric works.

Verified against the live portfolio: **4 of 21 conservancies currently in drought
watch** — Melako −37.7%, Biliqo Bulesa −34.7%, Sera −24.8%, Kalepo −24.0% — with
4 episodes recorded and nothing delivered, because no webhook is configured.

### Two things I got wrong, both from testing against reality

**I published a test polygon to the live bucket.** Verifying the submit loop
earlier, the autorun computed a throwaway area and uploaded it. I dropped the
local job record and never deleted the object, so a test artefact sat in
production storage until the alert sweep counted 22 series where 21 were
expected. Removed.

Because that had already happened once with orphaned pre-repair objects, the sync
tool gained `--prune`, which reconciles the bucket against the areas a GeoJSON
accounts for. It lists by default and only deletes with `--yes`. The bucket now
matches the expected 21 exactly.

**A broad `except` hid a code fault as bad data.** `load_areas` still referenced
the two constants removed in 1.11.0, so every area raised `NameError` and printed
as `INVALID` — twenty-one identical lines that read like a data problem. It now
catches `HTTPException` separately, reports an unexpected exception with its type
as `ERROR`, and uses the current single payload cap with the vertex check waived.

### A credential was exposed in a terminal transcript, and rotated

While verifying the volume I ran `docker compose config`, which **prints resolved
secrets in plaintext** — the Spaces access key and secret went into that shell's
scrollback. The secret has been rotated. Worth knowing for next time: render
compose config with the credentials stripped, or verify the volume mount from the
file rather than the resolved output.

### Tests: 263 -> 288

25 new: lock exclusivity and release, a worker that stops on repeated failure and
survives one blip, sweeps draining the queue, rule evaluation with evidence
attached, a breach announced once, recovery announced, a second episode announced
again, state surviving a process boundary and a corrupt file, an unconfigured
webhook recording the episode without announcing, a delivery failure losing
neither the sweep nor the state, and the webhook payload carrying its evidence.

---

## 1.11.0 — Self-service submission, and the cap consolidation

### Self-service submission

`POST /rainfall/submit` queues a study area and returns immediately; computing a
series takes about 60 seconds of ERA5 reads, so the submit path never waits. The
job record is what makes this durable rather than a promise: it lives on disk, so a
submission survives a restart, and a runner completes whatever is still pending.
The polygon is kept with the job so the runner needs no caller, and is dropped the
moment the series exists.

`GET /rainfall/status?cache_key=` reports `not_submitted`, `pending`, `running`,
`ready` or `failed` without resending the polygon. The cache is authoritative
over the record: if a series exists the area is ready whatever the record says,
because a runner may have completed without updating it.

Verified end to end against live ERA5 and the live bucket: `not_submitted` →
`pending` → `ready` → lookup `ok`, with the polygon gone from the job record
afterwards. An area that already has a series is reported ready and never queued;
resubmitting a pending one returns the existing job; a queue with no worker behind
it is bounded at 25 so it cannot grow without limit.

There is no supervision. `jobs.run_pending` is the runner, and running it from
cron or a sidecar is the difference between "usually works" and "reliably works".

### The cap consolidation

There were 19 operational knobs, and having four numbers where one belongs is how
the wrong one ships — which is exactly what happened with the vegetation cap in
`docker-compose.yml`, left at its pre-1.4.0 value while the code moved on.

**Removed:**

- `MAX_NDVI_BBOX_KM2` — duplicated the synchronous cap at the same value, so it
  configured nothing and only created a second number to keep in step.
- `MAX_LOOKUP_BYTES` and `MAX_LOOKUP_VERTICES` — added in 1.10.0 because the lookup
  path reuses the raster canonicaliser. The correct fix was one cap with the
  lookup exempt, not a second pair.
- `MAX_WINDOW_DAYS` — set at 12,000, above the 29 years between 1997 and today,
  i.e. above any request a person would make. A cap that provably cannot fire is
  documentation pretending to be a control.

**Now 14 knobs in three labelled groups:** 8 guards, each with a measured failure
behind it; 3 timeouts, which bound waiting rather than input; 2 product defaults,
which are choices rather than limits (`MAX_PC_SCENES`, `NDVI_TARGET_EPSG`). Data
quality thresholds in `rainfall.py` and `sensors.py` are grouped separately so
they stop reading as limits.

### The duplication was concealing a broken deployment

`client_max_body_size` was 512k in both Nginx configs while the application
advertised 4 MB, so the 1,358 KB NRT conservancies — the largest in the published
portfolio — **could not be submitted through the deployed service at all**. They
only ever worked in a local test. Both configs are now 4m, matching a single
`MAX_GEOJSON_BYTES` of 4,000,000, and a test asserts the proxy is never *below*
the application, because a lower proxy limit only moves the rejection somewhere
less explicable. This closes the mismatch DEPLOYMENT has flagged since 1.3.0.

### A test-hygiene bug worth recording

`load_dotenv()` ran at import, so a developer's own bucket and credentials entered
**every test process**. An assertion that an area had no cached series could be
satisfied by the live bucket — which is exactly how `test_a_miss_is_reported` came
to fail intermittently, and why a run was mutating real storage. Tests now set
`GEOCONTEXT_NO_DOTENV=1` before importing the app, tests that assert a miss clear
the remote explicitly, and a stubbed object client is installed with
`mock.patch` so it is restored rather than outliving the test.

### Tests: 242 -> 263

16 for the job queue, including idempotence, a failure not stopping the run, a
bounded queue, a stale `ready` record, and the polygon being dropped. Plus tests
that the removed caps are really gone, that the lookup is exempt from the vertex
cap, and that the proxy and application agree on body size.

---

## 1.10.0 — The portfolio is live, and reachable

Built and published all 21 Northern Rangelands Trust conservancies to Spaces
(21 objects, 603 KiB) and served **21/21 from a cold local cache in 22 s** with no
local build. Getting there exposed four defects, three of them structural.

### Rainfall was gated behind the raster admission policy

Putting rainfall in `/generate-context` was my mistake. The admission policy there
is about bounding *raster* work, but reading a cached series costs about a
millisecond and 1 KB. Applied to rainfall it rejected the portfolio it had just
been built for: **8 of 21 on payload size** (the largest is 1,358 KB against a
500 KB cap) and the rest on vertex count, before a cached value was consulted.

`POST /rainfall` is now separate, with its own measured limits —
`MAX_LOOKUP_BYTES` 4,000,000 and `MAX_LOOKUP_VERTICES` 250,000 — and no area cap
at all. It also accepts a bare `cache_key`, so a caller with the key never
resends a polygon: a lookup for Melako answers in **7 ms with a 2-byte request**,
against 800 KB for the polygon.

The separation is tested in both directions: a 12,000 km² area is refused by
`/generate-context` and served by `/rainfall`.

### Two published conservancies could never be looked up

The build path hashed the **raw** geometry while the read path canonicalised it.
Two of the 21 — Kalama and Leparua — carry ring self-intersections in the
published source file, so the build published series under a key the lookup could
never derive. Two entries in the portfolio were permanently unreachable.

Both now go through one shared canonicaliser, and a self-intersecting ring is
**repaired rather than refused**: a defect in someone else's file is not a reason
to lose a conservancy. The repair is reported as `geometry_repaired` in the
canonical properties rather than applied silently, and it is refused when the
area would change by more than half.

A bow tie has no meaningful signed area, so the area-similarity guard is skipped
for exactly the case it was written for. That is now deliberate and commented: the
repair is the only way such a geometry becomes usable, and a genuine problem
fails the `is_valid` check on the result instead.

This also left **3 orphaned objects** in the bucket from the earlier build, which
were unreachable by construction. Removed; the bucket now matches the expected set
exactly at 21.

### A network blip looked like "this area has no data"

`fetch` swallowed every exception, so a transient Spaces failure was
indistinguishable from a genuine miss — a wrong answer to a user rather than an
absent one. It now tells them apart and retries only the former: a `NoSuchKey` is
believed immediately, a connection reset is retried once. Verified against both a
flaky and a missing-object stub.

### Tests: 223 -> 242

19 new, covering the admission split, the repair (including that both paths hash
identically, which is the invariant that was broken), the lookup endpoint and its
guards, and the fetch reliability split. Plus 5 fix passes on my own test bugs —
including a bow-tie area assertion that divided by zero because a
self-intersecting ring has no signed area.

---

## 1.9.1 — Spaces round trip verified against the live bucket

With credentials configured, the first end-to-end run against the real DigitalOcean
Spaces bucket found three defects that the stub client could not, because both
sides of every assertion shared the same wrong convention.

### 1. A bucket-qualified endpoint is unusable as given

DigitalOcean documents both `https://<bucket>.fra1.digitaloceanspaces.com` and
`https://fra1.digitaloceanspaces.com`. boto3 puts the bucket in the hostname
itself, so the first form requests
`<bucket>.fra1.digitaloceanspaces.com/<bucket>/...` and fails with `NoSuchKey`.
Measured against the live bucket:

| Endpoint form | Result |
| --- | --- |
| `https://primero.fra1.digitaloceanspaces.com` | `NoSuchKey` |
| `https://primero.digitaloceanspaces.com` | `NoSuchKey` |
| `https://fra1.digitaloceanspaces.com` | works |

Both spellings are now accepted: a leading bucket is stripped so boto3 adds it
back, and a legacy form takes the region from the configuration.

### 2. Publishing and listing disagreed about the key

Publishing wrote to `geocontextualize/rainfall/series/<key>.json`; the sync tool
listed under `primero/geocontextualize/rainfall/series`, so a **successful
publish reported zero objects**. An object key does not repeat the bucket. The
write side and the read side now share one helper. A stub client could not catch
this, because the stub agreed with both.

### 3. Deletion only cleared one of the two stores

`forget` removed the local file and left the published object in the bucket —
which is the copy that survives a redeploy, and therefore the copy a deletion
request most needs to reach. It now clears both and reports `local` and `remote`
separately, so a partial failure is visible rather than assumed.

### Also fixed: the upload flag shadowed the upload function

`build_and_cache(..., publish=False)` shadowed the module-level `publish()`, so
`--publish` called a **bool** and raised `TypeError: 'bool' object is not
callable`. That path only executes when uploading, which is why no test had
reached it. The flag is now `upload`, with a test that asserts the name and
another that asserts an upload actually happens.

### Verified against the live bucket

Build from ERA5 → publish → list → pull into a clean cache on a second "host" →
serve a request from that cold cache → forget → bucket empty. The served series
carried its full provenance: ERA5, 2 cells, 135 months, a 735.1 mm annual normal
and the source DOI. Test objects were removed; the prefix is empty.

### One test flake of my own

Two window tests asserted `date.today()` across the call. A run that crossed
midnight UTC saw `2026-09-26` on one side and `2026-09-27` on the other. They now
assert the span, with a day of tolerance on the end date.

Tests 211 -> 223.

---

## 1.9.0 — Privacy-preserving usage events, and a way to honour a deletion request

### The schema, with the privacy properties made structural

`usage.py` exists so the guarantees cannot be forgotten. `build_event` has **no
parameter that could carry a submitted polygon** — a test asserts the absence of
every geometry-shaped name in its signature — the area is reduced to a band
before it leaves the builder, and the client address is truncated to a /24 (or a
/64) inside it. `assert_no_geometry` walks the finished record for anything
coordinate-shaped, so a future field cannot reintroduce a polygon unnoticed.

Bands align with the shipped caps (`0-10`, `10-100`, `100-1000`, `1000+`), so a
pile-up in the `10-100` band reads directly as "the synchronous cap is too tight".
A recorded outcome is a verdict — `ok`, `skipped`, `unavailable`, `not_computed`,
`error` — never a measurement, because `{"mean": 1650.25}` is a fact about a
place. A test asserts the numbers are absent from the serialised record.

```json
{"v":1,"at":"2026-09-26T20:52:11+00:00","datasets_requested":["dem","landcover","ndvi"],
 "outcomes":{"dem":"ok","landcover":"ok","ndvi":"ok","rainfall":"not_requested"},
 "duration_ms":{"dem":3591,"landcover":3591,"ndvi":24010},"total_ms":33180,
 "aoi_area_km2_band":"10-100","sensor":"landsat","client_prefix":"203.0.113.0/24"}
```

### The client address needed a trust decision

`request.client.host` is the *proxy*, because Compose binds the API to loopback
and only Nginx can reach it — so the obvious implementation logs Nginx's address
and is useless for rate limiting or spotting scraping. The forwarded chain is read,
but **only when the peer can only be our own Nginx**, so a client cannot forge it.
Proxy ranges are enumerated explicitly rather than taken from
`ipaddress.is_private`, which also reports the documentation ranges as private and
would make `203.0.113.9` look like a proxy. This is safe only while the port stays
loopback-bound, and the docstring says so.

### The cache is a data store about specific land

The rainfall cache is keyed by a hash of the submitted geometry and holds that
area's monthly series, so it is a record about a particular place even though the
polygon is never stored. A request to remove an area's data could not be honoured.
`POST /admin/rainfall/forget` takes a geometry or a 32-character key, deletes only
that series, and is idempotent. It refuses anything that is not an exact
lowercase-hex key, refuses a path outside the cache, and leaves the shared
per-read cell cache alone.

### Tests: 168 -> 211

43 on the schema and the endpoint: band edges against the shipped caps, IPv4 and
IPv6 truncation, verdicts that drop their measurements, the absent-geometry
parameter, a record that carries no geometry, append-as-JSON-lines, a write
failure that cannot raise, aggregation with no area values recoverable, deletion
by geometry and by key, idempotency, a sibling area surviving, seven malformed
keys refused, non-polygon geometry refused, forwarded-header trust including the
forgery case, and the timer.

### Four bugs found by writing the tests

1. **The endpoint called `_emit_usage_event` but the function did not exist** —
   every successful request would have returned 500. My own test missed it because
   it only exercised the rejection path, which returns before the emit site. A
   string-anchored replacement had silently not applied.
2. **The NDVI duration read 14,738,217 ms** — four hours. The timer was
   constructed but never entered, so it measured the interval since the epoch.
3. **The raster timer recorded nothing** for the same reason, so `duration_ms` was
   empty.
4. **`_PRIVATE_PEERS` was a fixed string set** that did not recognise the Docker
   bridge range, so the forwarded branch never ran and every prefix came out
   `unknown`.

Two of these were string-anchored replacements that silently failed to apply. I
now assert the replacement landed.

---

## 1.8.0 — Sensor ladder: Landsat 30 m and MODIS 250 m, chosen by measurement

One code path now serves three sensors, selected automatically, and the selection
is driven by a cross-sensor measurement rather than by resolution alone.

### The cross-sensor measurement that changed the default

The same 60 km2 study area, the same 90-day window, three sources:

| Sensor | Mask | NDVI mean |
| --- | --- | --- |
| MODIS MOD13Q1 | NASA, producer-masked | **+0.418** |
| Landsat C2 L2 | QA_PIXEL bits | **+0.357** |
| Sentinel-2 L2A | SCL, relaxed | **+0.161** |

MODIS and Landsat agree to within 0.06. Sentinel-2 read **0.20 low**, because
its SCL classes 4 and 5 are deliberately kept — that relaxation is what stops
bright desert being flagged as cloud, but in cloudy conditions it lets cloud into
the composite and cloud drags the median down.

So `auto` now prefers **Landsat** despite being coarser. At 30 m a 100 km2 area
gains nothing from 10 m, and the QA_PIXEL mask can be trusted. Sentinel-2 still
wins for the last few days, where Landsat has no scene yet, and its result is
labelled "relaxed cloud mask" so a low reading is explainable. Both facts live in
the registry as `mask_authoritative`, and the tests assert the direction of the
disagreement rather than a bare number.

### The Landsat offset trap, confirmed rather than assumed

`landsat-c2-l2` publishes `scale=2.75e-05, offset=-0.2` **in the STAC item only** —
the file's own band tags are empty. The offset is in reflectance units and does
**not** cancel in the NDVI ratio: on a real scene it moved the mean from 0.085 to
0.147, a 73% change, while staying comfortably inside [-1, 1]. It is therefore a
constant in the registry, applied before any band arithmetic, with a test that
fails if the ratio and the scaled ratio ever agree.

### MODIS is a product, not a computation

`modis-13Q1-061` ships `250m_16_days_NDVI`: int16, `scale=0.0001`, fill -3000, in
a sinusoidal projection. No band arithmetic and no cloud mask to get wrong, which
makes it both the cheapest and the most defensible source at country scale. Two
details handled: its items carry `datetime: null` and only `start_datetime`, so
ordering falls back to that, and the product is read at its own resolution rather
than resampled from bands.

### A historical window is now expressible

`window_days` is a lookback, so a user could not ask for 1997 — which was the
whole point of adding Landsat. `window_start` and `window_end` accept an explicit
ISO range, and the 1997/98 El Niño question is answered end to end: Landsat, NDVI
0.240 over 1997-01 to 1999-12.

`MAX_WINDOW_DAYS` is 12,000 and explicitly **not** a cost limit: a request takes
`max_scenes` however long the window is, so a decade costs the same as a month. It
catches a mistyped year.

### Surface

- `?sensor=auto|sentinel-2|landsat|modis` and `?window_start=&window_end=`.
- Every vegetation result carries its sensor provenance — collection, native
  resolution, scale, offset, cloud mask, whether NDVI is computed or a product —
  plus the reason the sensor was chosen and the window read.
- `/version` publishes the whole ladder.
- The vegetation card names the sensor and flags a relaxed mask; the text summary
  says "Vegetation (Landsat Collection 2 Level 2)".

### Tests: 128 -> 168

- 33 offline tests: registry completeness, the offset trap, the SCL and QA bit
  masks, the plausibility filter, the full selection-policy table, and window
  resolution including inverted, malformed and over-long ranges.
- 7 real-data cross-sensor tests, including the one that matters: MODIS and
  Landsat must agree within 0.20, which is what catches a mis-scaled sensor. A
  per-sensor "plausible value" test cannot, because a mis-scaled sensor still
  returns something inside [-1, 1].

### Mistakes made

Index-based slicing of `main.py` to generalise a function deleted three helpers
(`_read_window`, `_reproject_to_grid` and the scene reader) that only showed up
as a `NameError` at runtime, then twice more under new names. Restored by
rewriting the block once and verifying by name, rather than by inspecting splices.

---

## 1.7.0 — Deployment configuration aligned with the code; Spaces wired end to end

### A real deployment bug, found while prefilling `.env`

`docker-compose.yml` pins defaults in its `environment:` block, and that block
**overrides** `env_file` and the compiled defaults. It had been left at the
pre-1.4.0 values while the code moved on:

```yaml
MAX_NDVI_BBOX_KM2: ${MAX_NDVI_BBOX_KM2:-10}        # code default is 100
MAX_CONCURRENT_ANALYSES: ${MAX_CONCURRENT_ANALYSES:-1}  # code default is 8
```

So the container would have run with a 10 km² NDVI cap and a single concurrency
slot, and **the entire 1.4.0 concurrency work would have been dead in
production** while `/version` reported the tuned values from the code. Nothing
would have failed; it would simply have served 429s at the old rate.

All twelve injected values are now declared and asserted equal to the code
defaults, so the two cannot drift apart again. Also aligned: the payload cap
against Nginx's 512k, and the cache directory against a writable non-root path.

### Environment files

- **`.env.example` rewritten.** It was documenting the pre-1.4.0 values and was
  missing six variables. It now lists every knob, the shipped default, and what
  it controls, with a note that `MAX_GEOJSON_BYTES` must not exceed Nginx's
  `client_max_body_size`.
- **`.env` prefilled** with the Spaces variables and the web settings, using
  explicit `REPLACE_WITH_...` placeholders for the bucket and keys. The bucket
  name and credentials are not guessable and were not invented.
- **The dead `GEMINI_API_KEY` removed** from `.env`. It had no effect since 1.3.0
  removed the narrative module.

### Container entrypoint

`docker-entrypoint.sh` pulls the portfolio before serving, then `exec`s the server.
A missing or unreachable remote is **not fatal** — the service starts and rainfall
reports "not computed" for areas it lacks. Two tests execute the script with a
failing remote and assert the command after it still runs, rather than
string-matching the source.

### Test flake distinguished from a defect

The real-data NDVI test failed once with a 75 s timeout — a slow CDN, not a code
fault. But four separate defects surfaced during development as a polite
"unavailable", so the test cannot simply tolerate it. It now retries **once**, and
only for a timeout; any other failure mode still fails outright.

---

## 1.6.0 — Rainfall portfolio published to an S3-compatible store

The rainfall series is a **build artefact**, so it has to exist somewhere durable
and outside the image. Spaces is the natural home: it is S3-compatible, already
running, and the portfolio is tiny — **21 conservancies, 590 KB, ~25 KB each**.

### Design: the hot path never touches the network

`cached_context()` reads the local file first and consults the remote **only on a
miss**, caching the result locally so the next request is a plain file read again.
Two consequences worth relying on:

- A cache hit gains no latency and no new failure mode.
- A miss stays a miss: an unreachable remote returns `not_computed`, so a Spaces
  outage degrades to "not processed yet" rather than a failed request. Verified
  against a stub client that raises.

### Interfaces

```bash
# build and publish
python -m tools.precompute_rainfall --conservancies areas.geojson --start 2010-01-01 --publish

# deploy: fetch before serving
python -m tools.sync_rainfall_cache --pull
```

Configured with `RAINFALL_CACHE_S3_URI`, plus optional `RAINFALL_S3_ENDPOINT` and
`RAINFALL_S3_REGION`; credentials come from the standard `AWS_ACCESS_KEY_ID` /
`AWS_SECRET_ACCESS_KEY` pair. **All optional** — unset, everything stays local and
every remote call is a no-op, so nothing about local development changes.

The per-read cell cache under `cells/` is a build accelerator, not an artefact, and
is deliberately not transferred.

This is also the mechanism self-service submission needs later: a submitted polygon
gets computed and published, and the next deployment or cache miss picks it up with
no rebuild.

### Failure modes and their exits

- No remote configured: exit 2 with the variables to set.
- Unreachable or misconfigured remote: exit 1 with the client error and the four
  knobs to check, rather than a botocore traceback.
- `--publish` with no remote configured: refuses rather than silently skipping.

### One bug found and fixed

`_remote_key` built the object key from the whole configured prefix, which
duplicated the bucket name into the key — every upload and fetch addressed a
non-existent object. The bucket is not part of an S3 key, so it is now stripped;
the test asserts the exact key.

Ten new offline tests cover the remote layer against a stub client: no-op when
unconfigured, URI parsing, rejection of a malformed URI, upload, fetch-then-cache,
stale-version rejection, survival of an unreachable remote, miss-then-remote
fallback, and that **a local hit makes no remote call at all**.

---

## 1.5.0 — Rainfall and drought anomaly from ERA5

The indicator asked about twice in the conservancy webinar ("can we see how the
97/98 situation was, along the Ewaso Ng'iro" and "what does the dashboard have
for drought preparedness"), and effectively absent from the incumbent dashboard.

### Data source: why ERA5, and from where

- **ERA5, read from the Earthmover Icechunk store on AWS Open Data**
  (`s3://earthmover-icechunk-era5/icechunkV2`). It is **public and anonymous — no
  account, no AWS credentials, no login** — CC-BY 4.0, CF-compliant, 1940 to
  present, 35 surface fields, and citable (`doi.org/10.24381/cds.adbb2d47`).
- **Not the Planetary Computer copy.** `era5-pds` there is the deprecated
  1979–2020 subset: a search for 2024 returns zero items. Earthmover's own
  comparison table lists it as "same stale subset as ERA5-PDS, no longer
  maintained".
- Note the Earthmover *docs sample* (`earthmover-public/era5-surface-aws`) is a
  different, smaller repo with 18 variables and no precipitation. The registry
  repo used here has 39 variables including `tp`.
- Requires `xarray`, `zarr`, `icechunk` and `pcodec` — **offline build only**. The
  request path reads a cache and needs none of them.

### Why it is precomputed

Reading a single ERA5 grid cell over the 30-year climatology takes about
**20 seconds**, against a whole request budget of 20–30 seconds. So the request
path never computes: `rainfall.cached_context()` returns a cached series, or an
explicit `not_computed` with the reason and the cache key. Computing is
`rainfall.build_and_cache()`, driven by `tools/precompute_rainfall.py`.

### The union read

A portfolio of adjacent areas would pay that 20 s once per area. The 21 Northern
Rangelands Trust conservancies need 11 distinct cell sets, whose **union is only
9 longitudes × 2 latitude bands**, so `UnionReader` reads the union once and
slices each area's cells out of it. Measured: **47.2 s for the first area, then
0.0–0.1 s for the other 20** — 48 s for the whole portfolio against roughly 16
minutes naive. The ERA5 `temporal` chunks are `time=8736, lat=12, lon=12`, so a
small read still decodes a year of a 12×12 tile, which is why a wide read is
nearly free.

### Results, and what they show

Built for all 21 conservancies, 195 months each, 0 failed, 0 months dropped,
142,416/142,416 hours valid per area.

Annual normals run **894 mm (Naibunga Upper, on the Mau Escarpment) down to
289 mm (Biliqo Bulesa, arid Baringo)** — the correct gradient. The monthly
climatology is textbook bimodal East African: long rains March–May (268 mm),
short rains October–December (253 mm), dry June–August (63 mm). A test asserts
that shape, because a units or aggregation error destroys it.

Requested to cover 1995–2000 over Baringo, the trailing-12-month anomaly peaks at
**+74.3% ending September 1998** — the 1997/98 El Niño, which Sentinel-2 cannot
reach. The 1999–2000 dip to about −49% is a real signal, not an artefact: those
years rank among the driest in the full 86-year record alongside documented
regional droughts in 1942–45, 1984, 2008/09 and 2022.

### Guards, each added after being bitten

- **Plausibility range.** An off-by-1000 bug produced an annual "normal" of
  **0.8 mm** for semi-arid rangeland, which reads as catastrophic drought and is
  absurd to anyone who knows the region. `_assert_plausible` now refuses anything
  outside 20–12,000 mm/yr.
- **Hourly coverage per month.** A month is dropped unless ≥80% of its hours are
  present and finite, so a mostly-missing month is never reported as a dry one.
  `valid_hours`/`expected_hours` and the dropped list are published in the payload.
- **Suspect-month flagging.** A month under 0.5 mm over a cell whose normal
  exceeds 5 mm is flagged `near_zero_month_worth_review` and surfaced in the
  summary, rather than silently dropped — real extremes should be visible.
- **`processing_version` on every cache entry.** Bumping it invalidates everything,
  so a cached value can never outlive the code that produced it.

### Bugs found while building it

Recorded because each produced a confident, plausible, wrong number:

1. **Hourly timestamps labelled as months** — 0.8 mm/yr instead of 735.
2. **A per-month counter used as an index into the global time axis**, so every
   month after the first read the wrong hours. Symptom: the seasonal cycle
   flattened to three repeating values and the annual total roughly doubled.
3. **`np.savez_compressed` appends `.npz` to a path that lacks it**, which broke
   the atomic rename and failed every write.
4. **Cell slicing on the wrong axis** — `matrix[rows][:, cols]` selects the time
   axis, taking the first N *months* instead of the area's cells.
5. **Iterating a `(months, lat, lon)` array yields single 2-D months**, not the
   whole array.
6. **A stale cache in the wrong directory, which cost the most time.** The code
   was correct and the artefact I was deleting was not the one being read: several
   commands cleared `/tmp/kilo/raincache` while the module defaulted to
   `./.rainfall-cache`. The 1611 mm result survived a cache wipe, a version bump
   and a full rewrite because the wiped directory was never consulted. Fixed by
   gitignoring the cache, always setting `RAINFALL_CACHE_DIR` explicitly, and
   treating a "fix" that changes nothing as evidence the fix is not the problem.
7. **Two hard-coded copies of the dataset set** (in `main.py` and a test)
   drifted when rainfall was added. Both are now derived from
   `AVAILABLE_DATASETS`.

A hypothesis that measurement refuted: suspected months were assumed to be NaN
gaps, but the coverage report shows 0 missing hours. The near-zero values are
real, and 447,057 of 756,048 hours are exactly 0.0 because most hours have no
rain.

### Surface

- `rainfall` is the fourth selectable dataset, default-on in the UI.
- New card: last 12 months, percentage against the 1991–2020 normal, the annual
  normal, the driest month, and a provenance line carrying source, grid resolution
  in km, cell count and retrieval date. Suspect months surface in amber.
- The copy/summarise text now states the trailing-12-month anomaly in words.
- `/version` lists the dataset; the rainfall card appears in the text summary.

---

## 1.4.0 — Concurrency limits re-derived from measurement

### What changed

- `MAX_CONCURRENT_ANALYSES` raised from **1 to 8**.
- New `MAX_CONCURRENT_NDVI`, default **3**, guarding the NDVI path separately.
- New `ANALYSIS_ACQUIRE_SECONDS` (2 s) and `NDVI_ACQUIRE_SECONDS` (20 s) replace
  the hard-coded 2-second wait, so the two guards can be tuned independently.
- A caller that cannot enter the NDVI guard still receives terrain and land cover,
  with NDVI marked unavailable and a "busy" reason. Previously the whole request
  would have been rejected.
- Both limits exposed on `/version`.

### Why — and a wrong turn of my own

The previous entry stated that a 100 km² request costs ~480 MB and that an
1,800 MB container therefore sustains ~3 concurrent analyses. **That was wrong.**
It came from per-process `ru_maxrss` deltas, which are high-water marks for a
one-shot process and include first-touch allocation, not from the marginal cost
of a request. Measuring N=1/2/4/6/8 concurrent requests through the real ASGI
app gives:

| | N=1 | N=2 | N=4 | N=6 | N=8 |
| --- | --- | --- | --- | --- | --- |
| Peak RSS (all datasets) | 265 MB | 265 MB | 288 MB | 298 MB | **301 MB** |
| CPU, share of one core | 3% | 9% | 15% | 11% | **14%** |
| dem+landcover wall time | 7.0 s | 6.9 s | 6.8 s | 5.0 s | **4.4 s** |
| dem+landcover+ndvi p50 latency | 33.3 s | 24.3 s | 38.7 s | 50.3 s | **47.8 s** |

Marginal memory is **~25 MB per concurrent request**, and CPU never passes 14% of
one core. **Neither memory nor CPU is the binding constraint — remote read
latency is.** The single limit sized on memory was the wrong instrument.

The two paths also behave completely differently, which is why there are two
guards rather than one:

- `dem+landcover` is I/O-bound and scales *better* with concurrency: wall time
  falls from 7.0 s to 4.4 s as N goes 1→8, because requests overlap their waits.
- `dem+landcover+ndvi` degrades: p50 latency 52 s at N=4 and 67 s at N=8 against
  a 75 s budget. Left unbounded, a burst of eight NDVI requests would have timed
  most of them out.

### Result

Eight concurrent full analyses, all returning 200, in 55.2 s wall with p50 latency
47.8 s. Throughput rises from roughly **0.035 to 0.145 requests per second, about
4×**, and no request is refused. The limit is not free — a full analysis now takes
~48 s under load instead of ~30 s — so the numbers are a latency-for-throughput
trade, documented as such.

### Operational note

The Nginx `limit_req` zone is 5 requests per second with a 10-second burst, which
is looser than anything the application now does. If concurrency is raised
further, that outer throttle will return 503s before the application's own guards
engage, so raise both together.

---

## 1.3.0 — NDVI path rewritten; five features removed; correctness pass

The largest change so far. Two separate efforts: a code review that found seven
silent wrong-answer defects, and a rewrite of the NDVI path that cut its memory
by an order of magnitude.

### Removed

- **Dropped four external datasets and the Gemini narrative**: soil organic
  carbon, population, climate normals, hydrology, and AI-generated narrative
  text. `main.py` went from 1,044 to 727 lines as a result.
- Deleted `prompts/study_area_v1.txt` and `prompts/study_area_v2.txt` with the
  narrative code, and `.github/ISSUE_TEMPLATE/sprint-2-extra-datasets.md`, which
  specified the reverted sprint.
- Removed `google-generativeai` and `overpy` from `requirements.txt`.

This also disposed of four defects that the review found in the removed code:
`get_aoi_centroid` raised `KeyError` on every call (climate was permanently
`None`); `fetch_hydrology` queried Overpass with `out body`, which does not
populate element geometry, so it always reported zero water; the `audience`
parameter was accepted and then never interpolated into the prompt; and the NDVI
citation block read singular `scene_date`/`scene_id` keys that no code ever
wrote.

### Correctness fixes

- **Per-tile statistic accumulation.** `_find_core_assets` searched with
  `limit=1` and returned a single tile regardless of how many intersected the
  study area. Measured against Melako (5,505 km², 4 NASADEM tiles): the single
  returned tile covered **3.0% of the bounding box**, so the reported elevation
  statistics described a fraction of the requested area with no error raised.
  Now every intersecting tile is collected (bounded by `MAX_SOURCE_TILES=64`) and
  statistics accumulate per tile via sum/count/sum-of-squares. Mosaicking is
  deliberately avoided: a zonal mean does not need it and it would multiply peak
  memory by the tile count.
- **All-nodata guard.** `compute_raster_stats` returned `float(np.nanmean(...))`.
  Pydantic serialises NaN as `null`, and `interpret_terrain` compared NaN against
  thresholds — every comparison is False, so an all-nodata raster fell through
  to the `else` branch and reported `terrain_type: "highly variable or
  mountainous"`. Now an empty tile returns a stable error code, and terrain
  interpretation rejects any non-finite statistic.
- **No credential leakage.** `compute_raster_stats` and
  `compute_landcover_percentages` returned `{"error": str(e)}` to the client.
  rasterio and GDAL error text routinely embeds the URL being read, and these are
  `planetary_computer.sign()` outputs **with SAS tokens**. Errors now return
  stable codes; the detail goes to the server log. The generic 500 no longer
  echoes exception text. A real-data test asserts `sig=`, `skoid=`,
  `blob.core.windows.net` and `se=20` never appear in a response body.
- **Empty dataset selection rejected.** `datasets=` parsed to an empty set and
  returned 200 with every module null. Now a 422.
- **Latitude-aware NDVI grid.** The metres-to-degrees conversion used a fixed
  `111320.0` divisor, so a "20 m" cell was ~40 m on the ground at 60°N. Now
  divided by `cos(latitude)`, with a polar clamp because `cos(90°)` would blow
  the cell size up.
- **Concurrency guard covers real work lifetime.** `asyncio.wait_for` cancels the
  *await*, not the thread, so the semaphore was released while a timed-out
  analysis kept occupying a thread, memory, and bandwidth to Planetary Computer.
  `run_blocking` now uses a shielded executor future with a done-callback, and
  the middleware drains outstanding work before releasing the guard. Tested with
  real threads and events: the count stays at 1 after cancellation.
- **Frontend graticule leak.** The graticule was added inside the draw-control
  effect, whose handlers changed identity on every parent render, so a new
  graticule was added and never removed. Moved to its own `[map]`-only effect
  with a `removeLayer` cleanup, and the two callbacks are now `useCallback`-stable.
- **Reversed a wrong turn of my own.** I claimed the raster functions called
  `src.read(1)` on the whole tile and that this cost 1.30 GB per request. The
  measurement was real (an ESA WorldCover tile genuinely is 36,000 × 36,000 and a
  full read genuinely costs 1.296 GB, 1,818 MB RSS, 133.6 s) but the production
  code uses `mask(..., crop=True)`, which is already windowed. I had asserted it
  without reading the function, and drew a deployment conclusion on top of it.
  Superseded; the 1.3 GB figure is a hazard to avoid, not a bug that existed.

### Measured caps, replacing unvalidated defaults

`MAX_SYNC_BBOX_KM2 = 100.0` and `MAX_NDVI_BBOX_KM2 = 10.0` had no derivation
anywhere — only a comment stating a governance intent. `git log -S` found no
introducing commit, and the `benchmark_*.json` files measured a loading
micro-benchmark of an EOPF/Zarr path that is not in the code. They were
unvalidated defaults.

Re-derived from measurement (peak RSS delta per request, fresh process):

| Bounding box | nasadem 30 m | worldcover 10 m | sentinel-2 20 m |
| --- | --- | --- | --- |
| 10 km² | 2.4 s / 17 MB | 3.6 s / 21 MB | 22.9 s / 394 MB *(odc-stac)* |
| 100 km² | 2.4 s / 18 MB | 3.0 s / 42 MB | 31.8 s / 453 MB *(odc-stac)* |
| 1,000 km² | 3.7 s / 31 MB | 6.2 s / 235 MB | exceeds the 75 s budget |
| 5,500 km² | 5.2 s / 69 MB | 22.3 s / 1,205 MB | — |

Only land cover has a genuinely area-driven memory curve, so it received its own
`MAX_LANDCOVER_BBOX_KM2 = 1000.0`. NDVI is bounded by its time budget, not its
area — its ~372 MB floor was framework overhead — so `MAX_NDVI_BBOX_KM2` moved
from 10 to **100**, where it measures 32 s against a 75 s budget. All caps are
now env-overridable and the derivation is in `main.py` next to the constants.

**Documented side effect:** the cap applies to the *bounding box*, not the
polygon, so an irregular outline is penalised by the area of its own rectangle.
II Ngwesi is a real 89 km² conservancy whose bounding box is 120 km², so the
synchronous path rejects it; Melako's 5,505 km² polygon has a 9,237 km² bounding
box. A test records this.

### NDVI path rewritten

Replaced the `odc-stac`/dask cube with direct COG window reads. Measured at
60 km²: **423 MB → 3–53 MB**, **20–32 s → 16–23 s**. `dask`, `xarray`,
`rioxarray` and `odc-stac` are gone from `requirements.txt`, verified via
`sys.modules`.

- **COG overviews are read explicitly.** B04/B08 are published at 10 m while the
  composite is 20 m. GDAL serves a request from an overview only when the
  *window* is expressed on the overview's own grid; passing `out_shape` alone
  did nothing. A single band read went **11.0 s → 2.5 s**.
- **Composite grid is EPSG:6933** (WGS 84 / NSIDC EASE-Grid 2.0 Global) —
  equal-area, in metres, so a pixel is the same area everywhere and a reported
  percentage means the same thing in Kenya as in Canada, with no UTM zone-edge
  stitching. Valid only to ~86° latitude, so polar areas fall back to a local UTM
  zone.
- **Scenes are sorted least-cloudy first.** Scene-level `eo:cloud_cover` describes
  the whole 110 km tile, so a scene scoring 0.00006% was still fully overcast
  over the study area.
- Every raster module now reports `valid_pixel_count` and `valid_pixel_fraction`,
  making AOI coverage observable rather than implied.

### Scene-class masking corrected

The old mask was `isin([4, 5, 6, 7, 11])`, which **keeps** class 4 (cloud) and
5 (bright cloud) and rejects 2 (dark) and 3 (shadow). The previous NDVI figures
over cloudy areas were therefore cloud-contaminated, and legitimate
dark-vegetation pixels were discarded.

Correcting it naively emptied every result. Control-testing against the Sahara
explained why: **Sentinel-2 class 5 flags bright semi-arid ground and desert as
"bright cloud" across entire tiles.** A Sahara tile reads 100% class 5 while its
B04/B08 reflectance (0.41/0.49) and NDVI (~0.09) are plainly desert. Rejecting
class 5 wholesale destroys the result for exactly the rangeland this service
targets.

Current policy: reject only the unambiguous classes (`0, 1, 3, 8, 9, 10, 11`) and
remove residual cloud by discarding implausible NDVI, since both cloud and open
water give a near-zero or negative index. A real-data test asserts the Sahara
returns `ok` with mean NDVI < 0.4 — sparse vegetation, not empty.

### Bugs found while building the rewrite

Four of my own, all of which failed silently as a polite `"unavailable"` result:

1. **Inverted decimation condition** — triggered only when the source was
   *coarser* than the target, so B04/B08 were read at full 10 m resolution.
2. **Height/width transpose in `geometry_mask`** — `out_shape` needs
   `(rows, cols)`, so the mask was transposed.
3. **Geometry mask not reprojected** — `geometry_mask` does not reproject, and a
   WGS84 geometry was passed with a projected transform, so the mask matched
   nothing.
4. **`dst_nodata=np.nan` in `reproject`** — GDAL then treats every output pixel
   as no-data and writes nothing. Verified in isolation: 0 valid pixels with
   `dst_nodata=nan` versus 14,300 with `dst_nodata=None`.

The integration test was therefore strengthened to require `status == "ok"` for a
known-good AOI rather than merely accepting `"unavailable"`. The lenient
assertion would have shipped all four.

### Tests

From 9 to **67**, in two suites:

- `tests/test_raster_pipeline.py` — 39 offline tests: terrain classification and
  the NaN guard, dataset selection, the cap derivation, latitude-aware
  resolution, the in-flight guard, the SCL policy, target-grid construction, and
  geometry-mask orientation. No network, no mocks.
- `tests/test_planetary_computer.py` — 28 tests against live MPC using the real
  Northern Rangelands Trust conservancy polygons. Melako spans four NASADEM
  tiles and is the case that used to break; a test asserts the accumulated read
  covers materially more of the AOI than a single-tile read. Skips itself when
  MPC is unreachable.

Mocked tests for the tile-coverage defect were tried and **discarded**: the defect
is about real source-tile boundaries and no mock can reproduce it.

### Performance notes

Concurrency is memory-bound, not CPU-bound — requests spend most of their time
waiting on the network. At 100 km² a request costs ~480 MB, so an 1,800 MB
container sustains ~3 concurrent analyses regardless of vCPU count. This should be
re-measured now that NDVI is ~50 MB; see *Next*.

---

## 1.2.0 and earlier — bounded synchronous analysis

- Synchronous `POST /generate-context` over DEM (NASADEM), land cover (ESA
  WorldCover), and a bounded Sentinel-2 NDVI composite from Planetary Computer.
- AOI admission policy: union FeatureCollections rather than taking the first
  feature, `is_valid`/`is_empty` checks, 500 KB payload cap, 10,000-vertex cap,
  geodesic bounding-box cap, concurrency semaphore, and explicit `skipped` NDVI
  with no MODIS fallback.
- Docker Compose on a single droplet behind Nginx, with ports bound to loopback.

---

## Evaluated and rejected

Kept here so the reasoning is not repeated.

| Option | Verdict | Reason |
| --- | --- | --- |
| `spyndex` (Awesome Spectral Indices) | not now | v0.12.0, actively maintained, MIT, but self-classifies as pre-alpha and pre-1.0. The one index in use is 3 lines and correct. Trigger: needing EVI + NBR + NDVI together. |
| Zarr / Kerchunk for the series store | no | Portfolio outputs are a few thousand scalar numbers — a table, not a cube. Revisit only if publishing per-pixel raster cubes. |
| `lazycogs` | no, structurally | See below. |
| `deck.gl-raster`, `@developmentseed/deck.gl-geotiff` | later | Real and client-side COG rendering with no server. A genuine differentiator for this audience, but it competes with backend work that is worth more. |
| Earthmover Arraylake Community tier | adopt, $0 | Permanent free tier: 10 GB, one connected bucket, 50 compute credits/month, unlimited free Marketplace datasets. The free **ERA5 Icechunk cube** retires the blocking rainfall-data question at no cost. |
| Admin-gated portfolio | no | That is the incumbent's exact failure mode, and the most-asked question in the conservancy webinar was "how do I add my polygon" — asked five times by four people, answered zero times. |
| Charging individual users | no | That audience is the acquisition channel. The buyers are NRT, DE Africa, county governments, and EIA consultancies. |

### lazycogs spike — findings

Tested against live MPC. `rustac` works well: it harvested a 20-item Sentinel-2
catalogue to GeoParquet in 1.5 s. The blocker is the read path, and it is
structural rather than a missing line of code:

- MPC requires a per-request SAS token, and `obstore.HTTPStore` double-encodes
  the query string (`?` → `%3F`, `%` → `%25`), so the token arrives mangled and
  Azure returns `409 PublicAccessNotPermitted`.
- `lazycogs.open` accepts a single `store`, but MPC's Sentinel-2 scene set spans
  multiple storage accounts (`sentinel2l2a01`, `sentinel2l2a02`, …) for adjacent
  MGRS tiles.
- The installed version is 0.5.0, which predates the `path_from_href` and
  custom-store API documented for 0.7.0.

Its `rustac` component is the part worth keeping for a future precompute worker.

---

## Known limitations

- **Residual thin cloud depresses NDVI.** Because scene classes 4/5 are retained,
  NDVI over a persistently cloudy area is biased low. `valid_pixel_fraction`
  describes AOI coverage, not cloud contamination, so it does not warn about this.
  Treat a figure below ~0.2 as uncertain rather than as bare ground. A
  `scl_bright_cloud_fraction` field would be the proper fix.
- **The area cap applies to the bounding box**, penalising irregular polygons by
  up to ~2× their true area.
- **No request-size guard in the application.** The 500 KB check happens after
  FastAPI has parsed the body. Mitigated by `client_max_body_size 512k` in
  Nginx and the loopback-only port bind, but the app itself has no cap — and
  512 KiB in Nginx admits bodies the app then rejects at 488 KiB.
- **No rain, historical, or country-scale indicator.** The three questions most
  asked in the conservancy webinar remain unanswered.

---

## Next

Ordered by value per unit of effort.

1. **Sentinel ladder: Landsat 30 m and MODIS 250 m.** Landsat is the only source
   that reaches before 2015 for the vegetation index, matching what ERA5 now does
   for rainfall. Two traps: the band is `nir08`, not `nir`, and PC's Landsat C2 L2
   surface reflectance carries `scale=2.75e-05, offset=-0.2` — the offset does
   **not** cancel in NDVI, so a naive port yields plausible wrong numbers. MODIS
   `modis-13Q1-061` ships NDVI as a finished 16-day product, a stronger
   provenance claim than anything computed.
2. **Usage instrumentation.** The schema is already written in
   `NEXT_FEATURE.md`; ship it with the current app. Aggregate outcomes, duration,
   selected datasets, coarse AOI-size band, no raw geometry, no full IP. Nothing
   else can be prioritised without it.
2. **Self-service polygon submission.** Submit any polygon, queue it for
   precompute, return a permanent shareable page. The rainfall miss state is
   already the hook: it names the cache key and explains why. This is the
   loudest unanswered question in the webinar — "how do we share our polygons",
   asked five times by four people — and `NEXT_FEATURE.md` as written answers it
   with the wrong answer, an administrator-gated portfolio.
2. **Alerting.** A dashboard is visited once; a subscription is visited monthly.
   Diff the precomputed series on refresh and notify. No new infrastructure, and
   it cannot be retrofitted cheaply.

Only with evidence from 1–2: a durable queue and a monitoring view. The store
should be Postgres or DuckDB — a table, not a cube.
