# Visual direction — maps, charts and motion

**Date:** 2026-12-19 · Companion to `UX_AND_DESIGN.md`.

The brief: win on looks before the visitor understands the workflow. Keep the Alabaster & Moss dossier system — warm paper, Instrument Serif, one moss accent — but make the product's best assets (maps, charts, evidence rows, field points) the first thing a visitor sees.

## References scanned

| Reference | What we took | What we changed for GeoContextualize |
|---|---|---|
| **Felt** (felt.com) | The map is the hero, bleeding beside big editorial serif; floating labels and small report cards; soft warm ground. | Landing hero now leads with a real studio map in a framed "Studio" window with a finding card and metric tiles; workspace hero puts a live portfolio map beside the headline with a selected-site card. |
| **CARTO** (carto.com) | Product UI as the centrepiece; floating analytics panels over a map; dark premium contrast. | Workspace hero combines a live satellite map with an overlaid selected-site card and a portfolio ranking; kept the paper palette rather than dark navy. |
| **Esri ArcGIS Location Platform** | Product-led enterprise hero; real interface as proof; clear split between message and capability. | Landing hero uses an actual product map screenshot (`hero-map-change.webp`) rather than an abstract illustration; copy remains short. |
| **Sylvera** | Oversized editorial headline on off-white; a row of small visual product cards (maps, matrices, ratings, line charts) that explain the product at a glance. | New "Proof, not a promise" section: four visual proof cards — land-cover mosaic + stacked bar, rainfall/NDVI charts, evidence register, field observations. |
| **details.so / refero.design / designspells.com** | Details that feel like magic; interaction polish over decoration. | Subtle motion only: word-rise headline, scroll reveals, spotlight hover on proof cards, animated score rings, slide progress, pinned map markers. |
| **motion-primitives.com / animejs.com / 21st.dev / Kokonut UI / Watermelon UI** | Copy-paste animation primitives, hover/tap feedback, card glow. | Wrote zero-dependency primitives in `client/components/Motion.tsx` (`Reveal`, `CountUp`, `SpotlightCard`) using CSS + IntersectionObserver + `requestAnimationFrame`, respecting `prefers-reduced-motion`. |
| **Bklit UI** (ui.bklit.com) | Design-engineered charts: smooth curves, soft gradients, restrained grids. | `SparkLine` now uses a Catmull-Rom-style cubic path with a soft gradient; `SparkBars` uses rounded bars; `ScoreRing` draws in on view. |
| **OriginKit / Supahero / MotionSites / kawaii text animation** | Expressive motion and hero energy layered on top of a strong composition. | Used a restrained word-by-word hero reveal with a blurred rise (no bouncy kawaii motion), keeping the Jobs/Chris Do editorial tone. |

## What shipped

### Landing (`/`)
- **Hero:** live product map screenshot in a "Studio · KwaNojoli, Eastern Cape" window, a source-lined "What changed" finding, three metric tiles, floating output chip (`PDF · CSV · JSON · manifest · reviewer link`), word-rise headline.
- **Visual proof section:** map mosaic card, rainfall + NDVI chart card, evidence register card, field observations card; staggered reveals and spotlight hover.
- **Sample trio:** Greater Mara, Eastern Cape and Xingu cards with representative map illustrations, deep-linking to `/sample?site=<id>`.
- **Problem stats:** count-up animation (60%, 18 months, $100k+).

### Workspace (`/workspace`)
- **Hero:** editorial left column with stats/plan use; **live MapLibre portfolio map** on the right with site polygons, clickable labelled pins, attribution, and an overlay selected-site card showing area, cover, rainfall and readiness. Empty state uses a real NDVI map visual with instructions.
- **Portfolio ranking (above site cards):**
  - Transparent **Evidence readiness** score out of 100: sources read 40 · confidence grades 40 · field observations 10 · review state 10.
  - Sort by Readiness, Change, Area, Rain anomaly, Name; rank numbers update.
  - Summary tiles: average readiness ring, sites read, field-data gaps, largest mapped change.
  - Each row: rank, dynamic site glyph map, name/group/version, land-cover stacked bar, rainfall spark bars + anomaly, change + NDVI, animated readiness ring, and actions (Reviewer page / Open reading). Selecting a row highlights it and syncs the hero map.
  - "How readiness is built" disclosure makes the formula explicit: **workflow screen, not ecological value**.
- **Site cards:** left map glyph from the real boundary with read/draft badge and readiness chip; right side with status/actions and four visual metric tiles (land-cover stacked bar, rainfall sparkline + anomaly, change + NDVI, field observations) or a clear "not read yet" CTA.
- Site glyphs are deterministic SVG (`SiteGlyph.tsx`) — fast first paint, no per-card map tiles.

### Samples (`/sample`)
- The samples are now **real readings of real boundaries** captured from the live reviewer dashboard: Greater Mara (supplied GME GeoJSON), O.R. Tambo (geoBoundaries ZAF ADM2) and Brasil Novo (geoBoundaries BRA ADM2, Xingu basin). Each slide shows an actual dashboard screenshot (`/samples/<id>-dashboard.webp`), a live reviewer link, and the real PDF/CSV/JSON/manifest generated from the saved project. The illustrative map generator was removed.

### Components added
- `client/components/Motion.tsx` — `Reveal`, `CountUp`, `SpotlightCard`.
- `client/components/MiniCharts.tsx` — `SparkBars`, smooth `SparkLine`, `StackedBar`, `ScoreBar`, animated `ScoreRing`.
- `client/components/SiteGlyph.tsx` — boundary-derived SVG landscape thumbnail.
- `client/components/PortfolioMap.tsx` — live MapLibre portfolio map with pins and status polygons.
- `client/components/PortfolioRanking.tsx` — visual comparison and ranking.
- `client/lib/portfolio.ts` — shared metrics, readiness formula, ranking sort.
- `scripts/build_samples.py` — builds the sample CSV/manifest and `samples.ts` from the real saved readings; source data in `client/public/samples/*-reading.json`.
- Hero assets: `client/public/images/hero-map-change.webp`, `hero-map-ndvi.webp` (real studio captures).

## Guardrails kept
- No animation libraries added; no layout shift; all motion respects `prefers-reduced-motion`.
- All map visuals keep attribution; sample screenshots are captures of the actual reviewer dashboard with its live numbers and limits.
- No ranking score is presented as a nature/impact score; the formula is always one click away.
- Mobile width verified 390/390 on landing, samples, workspace and public pages.
