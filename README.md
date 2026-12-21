# GeoContextualize

**Reviewer-ready baseline evidence for conservation and nature finance — and an Evidence Room that keeps it answerable.**

Turn one boundary and one window into a source-traced pack: what is there, what changed, how confident we are, and what is missing. Every figure carries its source, date, method, confidence and limit. Field observations join the same baseline. PDF, CSV, JSON and a manifest travel with a reviewer link, and the Evidence Room holds versions, notes, a review queue and a change digest for the questions that come after acceptance.

**Not** a certification, compliance verdict, legal advice or a field verification. Evidence, not a verdict.

---

## Who it is for

- **Project developers / conservation organisations** with an active trigger — capital raise, loan, credit issuance, verification, disclosure.
- **MRV / ESG / environmental consultancies** delivering reviewer-ready baselines across clients.
- **Nature-finance platforms and lenders** comparing projects on one source-traced standard.
- **Reviewers** (VVBs, lenders, funds, auditors) are the audience, not the payer.

The full ICP research, including the next problem after the baseline pack, is in [`docs/ICP_RESEARCH.md`](docs/ICP_RESEARCH.md).

---

## What is live

| Product | What it does | Price |
|---|---|---|
| **Baseline Pack** (paid pilot) | One boundary, one window, all five sources (elevation & terrain, land cover, land-cover history, vegetation, rainfall — CHIRPS v3.0 by default), field-data enrichment, human-checked final PDF/CSV/JSON/evidence manifest, reviewer link, one revision round, Evidence Room onboarding | **$2,500 / site**, one-time |
| **Evidence Room — Starter** | 10 active sites, 1 seat; monthly re-reads + change digest, reviewer links, versions/notes, review queue, exports | **$500/mo** or **$5,000/yr** (two months free) |
| **Evidence Room — Professional** | 100 active sites, 5 seats; adds portfolio grouping, API access, partner evidence jobs, admin/analyst/viewer roles | **$1,500/mo** or **$15,000/yr** (two months free) |
| **Enterprise** | Unlimited sites and seats, annual invoicing, custom terms, onboarding | Custom |

Reading one area is free and produces a clearly marked **DRAFT** reading (PDF stamped DRAFT, manifest status `draft`, no reviewer link). The Baseline Pack is the human-checked final pack. A 14-day trial is available for the room (10 sites, 1 seat, no card). Self-serve billing checkout is not configured yet: plan CTAs route to `/contact`. SSO/SAML is **not live yet** and is listed as such.

---

## Routes

| Route | Purpose |
|---|---|
| `/` | Landing page: the problem evidence, the pack, field data, the next problem, who it is for, who it is not for, the uncomfortable questions, the free Library and the ungated Reviewer's Baseline Checklist |
| `/app` | **The Studio** — one flow: boundary → window → read → pack preview (PDF/CSV/JSON/manifest, order form) |
| `/sample` | Slideshow of three real dashboard readings — Greater Mara (Kenya), O.R. Tambo (Eastern Cape, South Africa), Brasil Novo (Pará, Brazil) — with live reviewer links and the real PDF, CSV, JSON and manifest |
| `/pitch` | **Pitch it without us** — 30-second script, email template, Q&A, who this is not for, the uncomfortable questions, what not to say |
| `/contact`, `/privacy`, `/terms` | Contact form, privacy and terms; password reset lives in `/workspace` |
| `/pricing` | Offer, comparison, DRAFT vs paid pack, honest limits, FAQ (server-rendered + FAQPage JSON-LD), enterprise enquiry |
| `/library`, `/library/[slug]` | Free, ungated, printable guides for reviewers and project teams (9 guides), with answer-first summaries, primary sources and Article/BreadcrumbList/FAQPage JSON-LD |
| `/methodology`, `/sources` | Methodology & limits, and Sources & licences (datasets, versions, DOIs, CC-BY-4.0 attribution, modifications, no-endorsement) |
| `/about`, `/glossary`, `/faq` | Entity facts, stable definitions and the answer hub (FAQPage JSON-LD) |
| `/sitemap.xml`, `/robots.txt`, `/llms.txt`, `/llms-full.txt`, `/og` | Technical SEO, crawler rules (public allowed, utility noindex), AI-readable summaries and generated 1200×630 OG images |
| `/workspace` | **Evidence Room** — sites, versions, notes, watch/refresh, change digest, manifests, reviewer page, team, API keys |
| `/d/[id]` | Read-only reviewer dossier: findings, confidence, limits, field observations, PDF/manifest from the saved snapshot; no GIS editing controls |
| `/home` → `/`; `/portfolio` → `/workspace` | Redirects for old links; duplicates removed |

One design system everywhere: warm paper, deep ink, one moss accent, Instrument Serif / Inter / JetBrains Mono. See [`docs/UX_AND_DESIGN.md`](docs/UX_AND_DESIGN.md).

---

## Stack and local setup

- **Backend:** FastAPI (`main.py`), Python; geospatial analysis over public sources (Copernicus DEM GLO-30, Esri 10 m Land Cover and annual history, vegetation index, CHIRPS v3.0 rainfall by default with ERA5 fallback), workspace auth/orgs, leads, billing (not configured).
- **Rainfall (Phase 1):** CHIRPS v3.0 daily 0.05° (~5.6 km) via the public dynamical.org Icechunk catalog, aggregated to monthly totals, 1991–2020 normal from final data only, preliminary months flagged, land 60°N–60°S; ERA5 (0.25°, ~27.8 km) is the explicit alternative and automatic fallback with a stated reason. Attribution, DOI (10.15780/G2JQ0P) and CC-BY-4.0 licence travel in every payload, manifest, CSV and PDF. Legacy CHIRPS v2/DEA store code is removed and the cache processing version is bumped.
- **One area definition:** true polygon geodesic area everywhere (Studio, workspace, reviewer page, PDF, JSON, CSV, manifest, samples); bounding-box area is stored separately as `bbox_area_km2`, labelled "bounding-box area" and used only for live-read limits.
- **Unsell / education:** ungated checklist and `/library`, "Who this is not for", "The uncomfortable questions", in-product teaching links, DRAFT vs paid Baseline Pack distinction.
- **Frontend:** Next.js 16 (App Router), React, TypeScript, MapLibre GL, Tailwind CSS v4, custom dossier design system.

```bash
cp .env.example .env
python -m pip install -r requirements.txt
uvicorn main:app --reload
```

In a second terminal:

```bash
cd client
npm ci
npm run dev
```

The frontend calls `/api` by default; Next rewrites `/api/*` to the local backend (`BACKEND_PROXY_TARGET`, default `http://127.0.0.1:8000`). Set `NEXT_PUBLIC_BACKEND_URL` only when intentionally using another API origin.

### Tests and checks

```bash
# Backend (offline suite)
pytest -q -m "not network" tests

# Focused output + contract + theme tests
pytest -q tests/test_client_contract.py tests/test_theme_contrast.py tests/test_report.py tests/test_evidence_output.py

# Client
cd client
npm run lint
npx tsc --noEmit
npm run build
```

Live Planetary Computer/STAC tests are marked `network` and run explicitly with `RUN_NETWORK_TESTS=1`.

---

## The rebuild in one screen

- **Research first:** `docs/ICP_RESEARCH.md` covers the ICP, triggers, buyer language, alternatives, what to drop, and the **next problem** (duplicative data requests, reviewer follow-ups/CARs, monitoring/re-baselining, field gaps, version handoff, portfolio assurance).
- **One flow:** the 4,871-line studio was rebuilt into `client/app/app/page.tsx` + `client/components/StudioReading.tsx` + `client/components/StudioPackPreview.tsx` + `client/lib/studio.ts`. Cut: benchmarks, 3D terrain, raw control sprawl, admin resolver, duplicate routes/themes.
- **Contradictions fixed:** PDF rainfall false-missing flag (`report._rain_totals`), JSON `area_km2` label bug (new export writes numeric area), manifest `area` block (never null; client/server mirror), sample manifest schema, middleware `/` → `/home` loop, pricing limits/annual math/SSO claims.
- **Pitch in our absence:** `/pitch` and `docs/PITCH_IN_ABSENCE.md`.
- **Post-audit fixes:** one normalized summary/confidence/caveat state across rail, reading, JSON, manifest, workspace and PDF; field observations persisted to the room and included in manifest/PDF/reviewer page; saved-site links use `workspace_project=<id>` and Studio fetches the saved boundary/window/product/reading from the authenticated workspace API (no giant URL, no offline-offer detour); reviewer page read-only with terrain-gap labels, history confidence and tile debounce/backoff; workspace CSV rounding, styled remove modal and upgrade paths; 3-region sample slideshow with real CHIRPS v3.0 downloads; vegetation-series bug fixed; mobile overflow; password reset; contact/privacy/terms; refresh digest fixed.
- **Visual upgrade:** landing hero map + proof bento + sample trio; workspace live portfolio map, transparent evidence-readiness ranking, data-rich site cards with map glyphs; sample slideshow maps and motion primitives (no new dependencies). See [`docs/VISUAL_DIRECTION.md`](docs/VISUAL_DIRECTION.md).
- **Docs kept coherent:** old strategy/audit/research docs removed. Remaining: [`ICP_RESEARCH.md`](docs/ICP_RESEARCH.md), [`PITCH_IN_ABSENCE.md`](docs/PITCH_IN_ABSENCE.md), [`SALES_PACK.md`](docs/SALES_PACK.md), [`SOURCES_AND_LICENCES.md`](docs/SOURCES_AND_LICENCES.md), [`COMPETITIVE_POSITIONING.md`](docs/COMPETITIVE_POSITIONING.md), [`PRICING_REVIEW.md`](docs/PRICING_REVIEW.md), [`METRICS.md`](docs/METRICS.md), [`UX_AND_DESIGN.md`](docs/UX_AND_DESIGN.md), [`VISUAL_DIRECTION.md`](docs/VISUAL_DIRECTION.md), [`RESTORE_AND_BACKUP.md`](docs/RESTORE_AND_BACKUP.md), [`DEPLOY_VERIFICATION.md`](docs/DEPLOY_VERIFICATION.md).

---

## Key API routes used by the rebuilt client

- `POST /generate-context?datasets=dem,landcover,landcover_history,ndvi,rainfall&window_start=…&window_end=…&sensor=auto` — immediate reading for boundaries under the live cap.
- `POST /rainfall/plan`, `POST /rainfall/submit`, `GET /rainfall/status`, `GET /context` — background queue for larger boundaries and missing series.
- `GET /rainfall?cache_key=…&indicator=…` — cached monthly series (rainfall product or vegetation series).
- `GET /rainfall/status` — per-indicator job state.
- `POST /rainfall/forget` — user withdrawal of a cached series for an outline.
- `POST /areas/canonicalize` — validate/reproject an uploaded or searched boundary.
- `POST /v1/enrich` — enrich field observations against the baseline.
- `GET /v1/report/{cache_key}.pdf` — PDF dossier.
- `POST /v1/leads` — lead magnet, pack order request, enterprise enquiry.
- Workspace: `/v1/auth/*`, `/v1/workspace/*` (projects, attach, refresh, manifest, open-dashboard, invites, API keys, billing).

Production notes remain in [`DEPLOYMENT.md`](DEPLOYMENT.md); backup/restore drill in [`docs/RESTORE_AND_BACKUP.md`](docs/RESTORE_AND_BACKUP.md).
