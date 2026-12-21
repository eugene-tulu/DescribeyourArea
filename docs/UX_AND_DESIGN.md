# UX, design and rebuild decisions

**Date:** 2026-12-19 · This supersedes `UX_FLOW_AND_PROTOTYPE.md`, `SCOPE_CUT.md`, `BOARD_AUDIT.md`, `180_DAY_EXECUTION_PLAN.md` and `CUSTOMER_RESEARCH.md`.

The rebuild follows the research in `ICP_RESEARCH.md`: the wedge is a reviewer-ready baseline pack, and the product after it is the **Evidence Room** that keeps the pack answerable.

---

## 1. The brief, translated into rules

**Steve Jobs**
- One flow: **boundary → read → pack**. One route, one theme, one voice.
- One primary action per screen. The studio shows a map, a rail, and one button.
- Cut the rest: no benchmark dashboards, 3D terrain, standalone portfolio screener, administrative-name resolver, raw layer controls, duplicated marketing routes or dark app theme.
- Say it in a sentence; let the proof (figures, sources, manifest) do the persuading.

**Chris Do**
- Scale contrast: Instrument Serif display against 13–15px Inter body and 10–11px JetBrains Mono labels.
- One accent (deep moss), lots of warm paper, rules instead of boxes, real numbers as visual proof.
- The hero shows a real dossier preview; the sample page shows the evidence register, limits and manifest excerpt.
- Every section has one job; no feature grid with equal-weight cards.

**Rory Sutherland**
- The costly signal is rigour: **provenance, dates, limits and a manifest**, not adjectives.
- Reframe: not a map dashboard — "the file that survives the room"; "you don't have a data problem, you have a review problem".
- "What it is not" is placed on the landing page, the sample, the pricing FAQ and the pack modal. Honesty is the conversion mechanism.
- Charge for the outcome (one pack, one price), not for access to a feature list.

**Board ideas borrowed**
- Naval: specific knowledge and a category, not a feature — own the reviewer-ready evidence file.
- Rockefeller: own the bottleneck and the standard — the evidence manifest and the room.
- Thiel / PayPal mafia: small monopoly first — the triggered project developer / consultancy baseline, not "all geospatial".
- Bezos: work backwards from the reviewer's first question; one north-star metric (paid packs delivered).
- Horowitz: tell the truth about what is hard and what it is not; no overselling.
- Hormozi: a grand-slam offer — fixed scope, one price, read first, paid pack as the pilot, annual two months free.

---

## 2. One design system: Alabaster & Moss

All surfaces use `client/app/globals.css` tokens. There is no second theme.

| Role | Token | Value |
|---|---|---|
| Ground | `--void` | `#F4F0E6` |
| Card | `--surface` | `#FCFAF4` |
| Raised | `--raised` | `#FFFFFF` |
| Body ink | `--text` / `--ink` | `#1A211D` |
| Secondary | `--ink-2` | `#3E4843` |
| Label | `--ink-3` | `#5A655F` |
| Accent | `--signal` | `#1E4A31` |
| Caveat | `--caution` | `#8A4B1A` |
| Error | `--bare` | `#9F3A26` |
| Rule | `--line` | `#D8D0BE` |

- Typography: Instrument Serif (display), Inter (UI), JetBrains Mono (labels, figures, tabs).
- Radius: 999px buttons and segmented tabs; 14–22px panels.
- Figures are monospaced and tabular everywhere (`.fig`).
- Status badges: observed, derived, modelled, unconfirmed; modelled and unconfirmed use ochre + wash.
- A single full-bleed moss band carries the "next problem" reframe on the landing page, sample and pricing.
- Accessibility: contrast floors are tested in `tests/test_theme_contrast.py`; focus rings on controls; reduced-motion support.

---

## 3. Route map

| Route | What it is now | What changed |
|---|---|---|
| `/` | Landing page: hero + dossier preview, problem evidence (RMI), pack, field data, the next problem, ICP, what it is not, offer + lead magnet | Rewritten from scratch. One home. |
| `/home` | Redirect to `/` | Duplicate marketing route removed. Middleware no longer rewrites `/` to `/home`. |
| `/app` | **The Studio**: one flow (area → window → read), results below the map, pack preview modal | Rebuilt from a 4,871-line page into an orchestrator + `StudioReading` + `StudioPackPreview` + `lib/studio.ts`. Cut benchmarks, 3D, raw control sprawl, resolver, share state sprawl. Kept map draw/upload/search, all five sources, offline queue, field enrichment, exports, forget-area. |
| `/sample` | Static representative Greater Mara baseline pack (window 2024, 16,700 km²) with 60-second read, figures, findings, evidence register, manifest excerpt, "what it is not" | Replaced the redirect to a live project. No backend dependency. Clearly labelled representative. |
| `/pricing` | Baseline Pack ($2,500/site) + Evidence Room tiers + Enterprise + comparison + FAQ | New coherent offer. Limits match `PLAN_LIMITS` (10/1, 100/5, unlimited/unlimited). Annual = 10× monthly (two months free). 14-day trial. SSO/SAML honestly marked "not live yet". Enterprise lead form. |
| `/pitch` | **Pitch it without us**: 30-second script, one-liner, email template (copy buttons), eight Q&As, three reviewer questions, what not to say | New page. Mirrors `docs/PITCH_IN_ABSENCE.md`. |
| `/workspace` | **Evidence Room**: auth, sites, versions, notes, watch, refresh, change digest, manifests, reviewer page, team, API keys | Restyled by the unified theme + reframed copy. Logic retained. `/portfolio` redirects here. |
| `/d/[id]` | Reviewer page / shared reading | Keeps light dossier theme through tokens; manifest download updated to new area-aware manifest. |
| `/portfolio` | Redirect to `/workspace` | Standalone screener dropped; portfolio grouping lives in the room. |
| `/lead-magnet/reviewer-baseline-checklist.pdf` | Lead magnet PDF | Kept; linked from landing + footer. |

---

## 4. The studio flow (one page)

1. **Boundary** — search a place (Nominatim, polygon or bounding box), upload GeoJSON (≤500 KB, canonicalized by `/areas/canonicalize`), or draw with map tools. One boundary selector; clear resets everything.
2. **Window** — lookback presets 1y/3y/5y/10y + end date; copy states the window is inclusive and land-cover history uses the annual series available; rainfall product is a collapsed disclosure (CHIRPS 5.6 km default, ERA5 optional) with resolution/class explained.
3. **Read** — requests all five datasets in one `/generate-context` call; if the boundary exceeds the live cap, `/rainfall/plan` returns the server's limit and work plan, then `/rainfall/submit` queues each indicator and `/context` loads stored artefacts; poll status per indicator.
4. **Reading** — findings first (four questions), six key figures, evidence register (source, found, origin, status, confidence, limit), caveats, monthly charts (rainfall + vegetation), field data enrichment panel, pack CTA.
5. **Pack** — modal preview: figures, findings, what is in the file, what it is not, $2,500 order form (posts a lead with the site/window), PDF (when rainfall is ready), CSV, JSON, manifest.

Key guards preserved:
- Changing area/window/product clears the previous reading.
- Errors are `role="alert"` with retry.
- Offline queue shows per-indicator state; the live limit comes from the server.
- The user can forget the cached series for the current outline (`/rainfall/forget`).
- Field observations are enriched via `/v1/enrich` with a local fallback and joined to the reading.
- `workspace_project` query attaches the reading to an Evidence Room site.

---

## 5. Copy rules

- Lead with the reviewer's question, not our technology.
- One number per claim, with its source beside it.
- State the limit in the same breath as the figure.
- Never say: certified, compliance-ready, guaranteed, verifier-approved, replaces a consultant/VVB/field team, "all-in-one".
- The paid pilot is the Baseline Pack. Reading one area is free.
- Annual pricing is stated as **two months free** with exact numbers, never a mismatched percentage.
- If it is not live (e.g. SSO/SAML), say so.

---

## 6. What was dropped

- Dark "satellite night" theme and split theme classes.
- `/home` duplicate page + middleware rewrite.
- `/portfolio` standalone screener route (redirect only).
- Studio: benchmarks, 3D terrain, opacity sliders, vegetation-series controls, alert bells, admin-area resolver as a separate path, share-URL state machine, duplicate exports helpers, 4,871-line monolith.
- Old sales/research/audit/plan docs that contradicted the rebuild.
- Old marketing claims and old pricing (unlimited insights, “up to 10 sites” vs “one site”, annual math).

Retained deliberately: field data connectors, review queue, watch/refresh digest, versions, notes, manifests, API keys (Professional+), lead magnet, offline queue, forget-area, privacy/consent.

---

## 7. Output contradictions fixed

- PDF no longer reports rainfall as missing when a cached rainfall series exists without a `status` field (`report._rain_totals`).
- JSON reading export writes the actual numeric `area_km2` in the site block and keeps the location label separate (the old export put the label into `area_km2`).
- Evidence manifest now carries a non-null `area` block (label, `bbox_area_km2`, bbox, quality); the server computes `bbox_area_km2` from the boundary when the summary lacks analysis, and the client mirrors the shape.
- The sample manifest excerpt uses the real schema `geocontext.evidence-manifest.v1`.
- Middleware no longer rewrites `/` to `/home` (which would loop with the new redirect).

---

## 8. Verification

- `cd client && npm run lint` — 0 errors.
- `cd client && npx tsc --noEmit` — pass.
- `cd client && npm run build` — pass.
- `python3 -m pytest -q tests/test_theme_contrast.py tests/test_client_contract.py tests/test_report.py tests/test_evidence_output.py` — pass.
- Headless Brave screenshots at 1440 and 390 widths checked for `/`, `/sample`, `/pricing`, `/pitch`, `/app`, `/workspace`.
- Not yet verified with a live backend + worker: full read on a real boundary, field connector OAuth, Stripe checkout. These use existing endpoints and are the next manual smoke test.

---

## 9. Second R3WILD audit pass (2026-12-19)

The first end-to-end audit exposed output contradictions, a broken Evidence Room→studio path, lost field observations and mobile overflow. Fixes implemented:

1. **One reading state:** server `evidence.normalise_summary` and client `normalizeSummary` refresh confidence and drop stale "Rainfall: unavailable" caveats after background merges; rail/reading/JSON/manifest/PDF/reviewer all use the normalized state. Land-cover source IDs are humanised.
2. **Field data persists:** attach sends enriched records + file name + vegetation series; public project stores `field_file_name` and records; workspace rows hydrate from the linked reading; PDF, JSON, manifest, workspace and reviewer page all show them.
3. **PDF rebuilt** (`report.build_pack_pdf`): four findings, confidence, limits, key figures, map, change table, charts, evidence register, field observations, "what this is not", provenance. New `POST /v1/report` takes the exact on-screen summary/records; `GET /v1/projects/{id}/report.pdf` builds from the saved snapshot so the reviewer PDF matches the reviewer page.
4. **Workspace restore:** `areaHref` includes name + window start/end; the studio restores boundary, label and custom window and auto-reads; `Open reading` / `Review changes` now work. Workspace hydration fixes `0/5 sources`, portfolio footprint/thumbnails, status badges (no "CHECKED" on drafts), copy reviewer link, remove site; portfolio comparison table + CSV export; Refresh uses the site product on `GeoJSONRequest`, normalizes confidence and stops noisy "unavailable" digest entries.
5. **Reviewer page** rewritten read-only: findings, confidence, limits/caveats, 8 KPI tiles, layer switches without draw/3D/opacity controls, field observations from saved records, saved vegetation series, PDF/manifest/print; mobile overflow removed.
6. **Vegetation series:** fixed `planetary_computer.sign([list])` TypeError; the series now completes and loads into the reading/PDF/CSV; failure surfaces a notice plus a working Build/retry action.
7. **Samples:** three slideshow packs (Greater Mara, Eastern Cape, Xingu) with real downloadable PDF/CSV/JSON/manifest under `/samples`, generated by `scripts/build_samples.py`.
8. **Trust and access:** auto session detection in the header; contact/privacy/terms pages; password reset (`/v1/auth/forgot`, `/v1/auth/reset`, `/workspace?reset=`); CSV observation export duplicate columns removed; mobile `overflow-x-clip` + `min-w-0`; pricing plan CTAs go to the contact form while billing is off, with portfolio/ZAR terms added to Enterprise copy.
9. **Billing** remains deliberately unconfigured (last step, founder green light pending).


## Clarity and restraint pass (2026-12-21)

- Lead the landing page with the category and outcome ("Environmental baselines, ready for review.") and a one-sentence definition of the Baseline Pack and Evidence Room.
- Show a real reviewer dashboard capture in the first screen; explain the product in three concrete steps (define the site → get the reading → share and keep it).
- Removed decorative motion (word-rise, count-up, spotlight cards) and the illustrative field-observation table; field data is shown honestly as a format and a missing-evidence note in the samples.
- Typography: sentence-case labels in Inter (not tiny uppercase mono everywhere), non-italic moss accents, tighter display tracking; buttons respond on press with a 60 ms scale-down; header is a translucent material with solid fallbacks for reduced transparency and reduced motion.
- Navigation names the things people look for: Sample packs, Pricing, Library, Evidence Room, Sign in, Read a boundary. Pitch it lives in the footer.
