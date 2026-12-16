# UX flow and prototype

The product should feel like one instrument whose output is a document the buyer
can trust — not a GIS dashboard with a report attached.

## Primary flow

**01 Area → 02 Read → 03 Pack**

1. **Area**
   - One “Where?” control: admin-area search, place search, GeoJSON upload, draw,
     and “which unit is this in?” Keep advanced modes behind a secondary control.
   - Before committing: area size, vertex count, validity, scene/window implications,
     and the 100 km²/queue behavior. Explain remedies plainly.
   - Recommended baseline selected by default (terrain, land cover, NDVI); rainfall,
     history, and field data as clear add-ons with value/limits.
2. **Read**
   - Lead with a one-sentence “What this means,” then key figures, then evidence.
   - Map as the hero: clear AOI, legend, attribution, scale, coordinates; minimal
     layer controls; draw/upload feedback.
   - Time view: one headline trend + one main chart + range/normal; table on demand.
     Explain what the window does per dataset.
   - Field data is core, not an add-on: upload/connect → preview enriched rows → exceptions; the same evidence feeds the pack.
   - Per-module state: ready / limited / not read, with consequences.
3. **Pack**
   - Preview the pack: PDF, JSON/CSV, manifest, tiles; exactly what is included.
   - Share with reviewer (permissions/expiry) or export; print/present mode.
   - Evidence line and limitations visible in the pack, not buried.

## Screen details

- **Header:** product, current step, project/site, status, primary action.
- **Area:** search/upload/draw; live validation; cap/queue note attached to the
  control; clear next step.
- **Read:** finding sentence, key figures, map, time/field modules, evidence and
  limitations; sticky “Create pack.”
- **Pack:** contents checklist, in-app preview (site, window, datasets, contents,
  exclusions, export actions), export/share, permissions, print/present.
- **States:**
  - Empty: sample site/project + three ways to start.
  - Loading: what is being read, order, rough time, cancel; partial results as
    modules complete.
  - Error: module, plain-language reason, remedy, preserve partial results.
  - Partial/limited: persistent “limited” state, not a silent fallback.

## Prototype

Open `docs/prototype/index.html` in a browser. It is a static, self-contained
prototype with four states: Read, Pack, Field data, Partial. Use it to test the flow, the
finding-first language, and the pack contents — not the numbers.

Implementation notes:

- Keep the dossier language: rules over boxes, one accent, ochre only for caution,
  strong typography, restrained motion.
- Instrument the prototype interactions (step changes, pack preview, share) for
  research; do not ship analytics that capture geometry or PII.
- Accessibility: keyboard, focus, contrast, screen-reader labels, touch targets;
  print/tablet/phone for the pack.
- Performance: first useful result first; skeletons/progressive states; prefetch
  next step; avoid blocking spinners.

## What to test

- First-click and time-to-first-insight for an analyst.
- Comprehension of confidence/caveats and what “limited” means.
- Task success for “read → review → export/share.”
- Whether the pack preview changes trust or raises reviewer questions.
- Compare the current long page against the three-step flow with 5–8 analysts and
  3–5 reviewers; measure task success, errors, and subjective confidence.