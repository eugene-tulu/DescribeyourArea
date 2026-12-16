# Scope cut — 2026-12-16

Board directive: drop unnecessary files and features; keep the product focused on
the paid baseline/change pack for conservation and nature finance.

## Removed

**Historical / non-core feature**
- `questions.py` and the `/questions`, `/questions/compare`, `/questions/plan`
  routes. This was a planning/historical question layer, not a sold feature or a
  core baseline/change workflow.
- `tests/test_questions.py`.

**Dead code**
- `mosaic.py`: no importers; tile mosaicking lives inline in `main.py` via
  `rio_tiler.mosaic.mosaic_reader`.

**Planning/scratch/handoff files**
- `NEXT_FEATURE.md`, `DEFERRED_COMPUTE_OPTIONS.md`,
  `VEGETATION_SERIES_PERF_REPORT.md`, `ROADMAP.md`: historical planning/perf
  notes, not runtime product.
- `AGENT_HANDOFF.md` (temporary working notes), `Generate`, `identity一张cn`
  (accidental scratch/git-log dumps).
- Generated caches: `__pycache__`, `.pytest_cache`, `.ruff_cache`.

## Retained (sold, operational, or core)

- Core analysis/evidence pipeline: elevation/terrain, land cover/history, NDVI,
  rainfall, change detection, reports/manifests.
- Field-data enrichment (`/v1/enrich`, connectors) — a core differentiator and
  Starter feature.
- Workspace/projects/auth/billing — the commercial/multi-tenant spine.
- Watches/refresh/alerts — recurring monitoring and subscription operations.
- Benchmarks, partner evidence jobs, and vegetation series — advanced/sold or
  operational capabilities, not dead or non-core. They are deferred from the
  initial offer if the board wants a narrower launch, but removing them now would
  change paid promises and API contracts.

## Verification after the cut

- Backend: 714 passed, 6 skipped, 32 deselected, 173 subtests.
- Frontend: `tsc --noEmit` and `npm run build` pass.
- The live NDVI tile fix and fail-closed workspace remain in place.
- Deployed and verified: `/api/questions` returns 404, health 200, NDVI tile 404
  (not 500); post-cut backup/restore drill passed.

## If the board wants a narrower launch

The next candidates are benchmarks, partner evidence jobs, and vegetation series.
Each has pricing/API/UI impact; remove them together with their pricing and
contract tests, not as isolated route deletions. Alerts/field enrichment should
stay with the recurring subscription and core pack respectively.