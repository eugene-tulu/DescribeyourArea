# Board audit — outputs review

Date: 2026-12-16. Scope: the outputs produced through the modal implementation and
deployment — git history, code/tests, the lead-magnet PDF, lead form, pack-preview
modal, prototype, UX/copy assets, deployment, and backups.

## Verdict

No critical blockers were found in the current build. The outputs are coherent,
tested, deployed, and backed up. The board can approve the current build for
continued use, with the conditions below before a broad rebuild or any new
commercial commitment.

This is a technical/output audit, not legal, security, IP, or financial due
diligence.

## What was checked

- Git history, author identity, commit split, working tree, and deployment state.
- PDF metadata, page count, text extraction, file hash, and live download.
- Lead form in Brave: email/company/use-case submission, success state, PDF link,
  and cleanup of the audit lead.
- Pack-preview modal in Brave: open/close, site/window/datasets/contents/exclusions.
- Prototype states: Pack, Field data, Partial.
- Backend test suite, frontend typecheck/build, live routes, backups, restore drill.

## Passed

### Git / commits

- 11 implementation/audit commits since the audit baseline, all authored as
  **Eugene Tulu <gntulu@gmail.com>**.
- Logical stages: workspace fail-closed, tile regression, lead checklist, scope
  removals, CI/restore drill, field-data/paid-pilot copy, pack modal, research/
  metrics docs, remaining question routes, deploy record, click-through record.
- Local working tree clean. No push performed; commits are local draft history.

### PDF

- `reviewer-baseline-checklist.pdf`: 4 pages, A4, 8,568 bytes, PDF 1.4.
- Hash matches the live download (`d35e2b24…d2e920`).
- Text extraction contains all 12 questions, the evidence checklist, site brief,
  red flags, what-to-ask list, and the non-compliance disclaimer.
- Metadata: title, author, subject, producer; no forms/JS/encryption.
- Minor: PDF is untagged and not optimized. If accessibility is a commitment,
  add tagged structure/reading order; otherwise accept as a working lead magnet.

### Lead form

- Brave submission with a test email, company, and “Raising capital” returned the
  success state and the new checklist PDF URL.
- The test lead was removed from the production lead store; it is now `[]`.
- No real customer data was added.

### Modal and prototype

- Brave click-through: **Preview pack** opens; site, window, datasets, contents,
  and “What it is not” are visible; **Close** dismisses it.
- The analytics-consent dialog is a separate overlay; it must be dismissed before
  interacting with the pack modal. That is a test-harness nuance, not a product
  defect.
- Prototype states Pack / Field data / Partial switch correctly with no console
  errors.

### Backend / frontend / deployment

- Backend: 714 passed, 6 skipped, 32 deselected, 173 subtests (470s; the slow
  chirps test explains the earlier timeout, not a failure).
- Frontend: `tsc --noEmit` and production build pass.
- Live: `/`, `/pricing`, `/app` 200; checklist PDF 200; old playbook URL 404;
  `/api/questions` 404; `/api/health` 200.
- Final backup/restore drill passed (6 orgs, 6 users, 120 projects, 313 cache
  files).

## Findings / conditions

1. **PDF accessibility/polish:** untagged and unoptimized. Acceptable for a lead
   magnet; add tags/reading order if the board commits to accessibility.
2. **Visual PDF inspection:** this model cannot read image input, so page raster
   visual sign-off was not possible. Text/metadata/hash/page count were verified.
   A human/PDF visual check remains optional.
3. **Server hygiene:** the deployment working tree is not clean: root-level
   leftovers (`ci.yml`, `restore_drill.sh`, `prototype/`, test files, docs) and
   uncommitted changes remain. The old playbook PDF was removed and returns 404;
   the new PDF returns 200. Use a clean deploy branch/commit-push workflow for
   the next release.
4. **Modal downloads:** content/close were verified; the actual PDF/manifest
   download clicks were not automated.
5. **Field-data connectors:** upload/UI and copy were verified, but live
   ArcGIS/EarthRanger connector round-trips were not. Test one CSV and one live
   connector in staging before broad rollout.
6. **Test runtime:** the full suite is slow because of a ~45s chirps test; CI
   should cache/shard or mark it slow. Not a failure.

## Board sign-off

Approve the current build for continued operations with the conditions above.
Do not authorize a broad rebuild until: clean deploy workflow, connector/download
end-to-end checks, and the accessibility/PDF decision are closed.

## Not verified here

Actual customer response, legal/IP review, financial due diligence, and visual
raster sign-off of the PDF.