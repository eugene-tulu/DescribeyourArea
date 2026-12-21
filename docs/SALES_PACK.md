# Sales pack — evidence before the meeting

**Companion to** `docs/ICP_RESEARCH.md`, `docs/PITCH_IN_ABSENCE.md` and `/pitch`.

---

## 1. Positioning

**The baseline pack a reviewer can follow — and an Evidence Room that keeps it answerable.**

- What we sell first: a **Baseline Pack** for one boundary and one window: what is there, what changed, how confident we are, what is missing, with every figure traced to a source and a manifest.
- What we sell next: the **Evidence Room** — versions, reviewer links, notes, review queue, re-checks and a change digest.
- What we are not: a certification, a compliance verdict, legal advice, a field verification, a replacement for a VVB or consultant, or an "AI geospatial intelligence platform".

**Wedge:** project developers / conservation organisations with an active trigger (capital raise, loan, issuance, verification, disclosure), sold through and with MRV/ESG consultancies and nature-finance platforms.
**Audience, not payer:** verifiers, lenders, funders, auditors, boards, regulators. They read the pack. VVBs must stay independent.

---

## 2. The problem and the problem after it

**Before the pack (the wedge):** evidence is assembled in QGIS, spreadsheets, PDFs and inboxes; the baseline is slow, inconsistent, and hard for a reviewer to check. Every figure needs source, date, method, confidence and limits.

**After the pack (the retention/differentiation):** acceptance starts the next questions — reviewer follow-ups, CAR/CL responses, the next monitoring period, re-baselining, field-data gaps and repeated due diligence. RMI's Carbon Crediting Data Framework documents developers spending up to 60% of their time on duplicative data requests, buyers spending up to 18 months on due diligence for one project, $15k–$50k per provider and data-related transaction costs over $100k per project. The Evidence Room answers this: one source-linked file per site that stays current and reviewable.

---

## 3. The offer (exact numbers)

| Offer | Price | Scope | What the buyer gets | Why it closes |
|---|---|---|---|---|
| **Baseline Pack** (the paid pilot) | **$2,500 / site**, one-time | One boundary, one window, all five sources (elevation & terrain, land cover, land-cover history, vegetation, rainfall — CHIRPS v3.0 by default), field-data enrichment, human-checked final PDF/CSV/JSON/manifest, reviewer link, one revision round, Evidence Room onboarding | The reviewer-ready file | Anchored below consultant rebuilds and RMI's $15k–$50k provider / $100k transaction costs. No annual commitment. Read the area first (free DRAFT reading); order the pack when boundary & window are right. |
| **Evidence Room — Starter** | **$500/mo** or **$5,000/yr** (two months free) | 10 active sites, 1 seat | Re-reads + change digest, reviewer links, versions & notes, review queue, exports, manifest | Keeps the pack answerable after acceptance. 14-day trial, no card. |
| **Evidence Room — Professional** | **$1,500/mo** or **$15,000/yr** (two months free) | 100 active sites, 5 seats | Everything in Starter + portfolio grouping, API access and partner evidence jobs, admin/analyst/viewer roles, onboarding | For consultancies and platforms running a pipeline. |
| **Enterprise** | **Custom** | Unlimited sites and seats, annual invoicing, custom terms | Everything in Professional + onboarding and custom terms | For lenders/platforms with multi-country portfolios. No SSO/SAML claim until shipped. |

**Pricing rules**
- Reading one area is free and produces a clearly marked **DRAFT** reading: PDF stamped "DRAFT READING — not a reviewed Baseline Pack", manifest status `"draft"`, no reviewer link. The **Baseline Pack is the paid pilot** and the human-checked final pack; there is no "free pilot".
- Self-serve billing is not configured yet: plan CTAs route to `/contact`; no checkout wiring. Keep the "billing not configured" honesty.
- Annual is ten times monthly = two months free. Never quote percentages that contradict the annual number.
- Plan limits match the product: Starter 10 sites/1 seat; Professional 100 sites/5 seats; Enterprise unlimited.
- Do not promise SSO/SAML; it is not live.

---

## 4. 30-second pitch (use the customer's voice)

> When a capital raise, loan, verification or disclosure deadline arrives, someone has to prove what a site looked like, what changed and how confident we are. GeoContextualize turns one boundary and one window into a reviewer-ready baseline pack — every figure traced to a source, with the gaps stated plainly. And because acceptance is only the first question, the pack lives in an Evidence Room with versions, notes and a change digest. It is not a certification. It is the evidence file that makes the next review faster.

Full scripts and email template: `docs/PITCH_IN_ABSENCE.md` and `/pitch`.

---

## 5. Discovery questions (ask, then listen)

1. What is the next deadline where someone will ask you to prove what this site looked like? (raise, loan, issuance, verification, disclosure)
2. What boundary and period will they expect? What did you use last time?
3. What was the last reviewer/verifier/lender question you could not answer quickly? What did you do, how long did it take, what did it cost?
4. Which sources and documents did you assemble? Who assembled them? Where do they live now?
5. What happened after the baseline was accepted — follow-ups, revised periods, field data, re-baselining, another buyer asking the same questions?
6. Who signs for the pack, and who reads it?
7. What would make you say "this is not for us"?

Qualify on **active trigger**. No deadline → nurture with the Reviewer's Baseline Checklist; do not discount a pack.

---

## 6. Demo script (10 minutes)

1. **They name a real boundary.** Search a place or upload their GeoJSON in `/app`. Window: their real period.
2. **Read.** Show the finding first, then the evidence register: source, date, status, confidence, limit. Point at one caveat and say it before they ask.
3. **Field data.** Attach one CSV/GeoJSON row (or mention connectors) and show it joined to the baseline with a flag.
4. **Pack preview.** Show the clearly marked DRAFT exports and explain what the $2,500 Baseline Pack adds: human check, final manifest/PDF, one revision round, reviewer link and Evidence Room onboarding. "This is the file your reviewer reads."
5. **The next problem.** Open the Evidence Room. "This is where the reviewer's next question lives: versions, notes, change digest, one link. $500/month keeps it alive."
6. **Close on the paid pilot:** "We'll confirm the boundary and window and invoice the $2,500 pack. One revision round included."

If the live read is unavailable, use `/sample` and be explicit that it is a representative sample.

---

## 7. Objection handling

| Objection | Answer |
|---|---|
| "We already have a GIS consultant." | Good — they provide judgment. We make the repeatable file in days, with a manifest and a room that survives the next question. Consultancies use us too. |
| "Is this certification / will the VVB accept it?" | No. It is source-traced baseline and change evidence. VVBs decide verification; we make their questions faster to answer and the limits explicit. |
| "Just send me the PDF; we don't need a room." | The pack is yours. The room exists because the reviewer asks a follow-up and the next period arrives; Starter is $500/month when that happens. |
| "Why $2,500?" | One boundary, one window, five sources, field data, four exports, one revision round — below a consultant rebuild and far below the RMI-documented transaction costs of proving impact. |
| "We need SSO." | Not live yet. Today: roles, HttpOnly sessions, versioned sites, exports, manifest. We will list SSO when it ships. |
| "Can you do a free pilot?" | Read one area free. The paid pilot is the pack: fixed scope, $2,500, no annual commitment. |
| "You're more expensive than a dashboard." | A dashboard does not answer the reviewer. The pack is the deliverable; the room keeps it answerable. |
| "Can it replace our field team / verifier?" | No. It joins field observations to the baseline and makes them legible; it does not verify on the ground or provide independent assurance. |

---

## 8. Channel motion

- **Consultancies:** offer the room + pack pass-through; fit their QA and client templates; they deliver more sites without lowering judgment. Target multi-site/Professional.
- **Platforms/intermediaries:** standardise due-diligence evidence across the pipeline; start with one site pack + room, expand to portfolio grouping/API.
- **Developers:** trigger-based outreach (raise, issuance, verification, disclosure); lead magnet checklist; sample pack; read-first funnel.
- **Partners/complement:** Space4Good/FORESTER and MRV platforms may need a fast baseline/evidence layer; position as a complement, not a feature-count war.
- **Trigger calendar:** monitor issuance/verification cycles, funding announcements, disclosure dates; contact with the reviewer's question, not "geospatial insights".

---

## 9. Metrics that decide the next 90 days

- Paid Baseline Packs delivered.
- Pack → Evidence Room conversion and room revenue.
- Time from first contact to paid pack; time from boundary to pack.
- Reviewer follow-up time saved; re-reads with change digest; active sites and seats.
- Win/loss reasons (trigger absent, price, scope, trust, competitor).
- Do not optimise for raw signups, areas read, or impressions.

---

## 10. Claims and proof

**Approved claims:** source-traced, confidence-graded, manifest, reviewer-ready, field-data enrichment, versions/notes/change digest, 10/100/unlimited limits, role-based access, API on Professional+.
**Forbidden claims:** certified, compliance-ready, verifier-approved, guaranteed approval, unlimited insights, replaces VVB/consultant/field verification, "AI platform", SSO/SAML (until live).
**Proof to send:** `/sample` (three real readings with CHIRPS v3.0 provenance, limits, PDF/CSV/JSON/manifest), `/library` (free ungated guides), `/pitch` (the argument without us), `/sources` (licences and attribution), RMI CCDF source link, one real anonymised pack when available.

---

## 11. Who this is not for

Say this early and plainly; a qualified no is cheaper than a misread pack.

- No active deadline or reviewer — wait until a decision depends on the evidence.
- Needs certification, legal advice or independent assurance. We are not a VVB, a certification body or a legal opinion.
- Needs carbon, biodiversity or soil quantification, or an impact/additionality determination.
- Needs site-level microclimate from a 20–28 km weather grid.
- Wants a generic map or weather-catalog viewer.
- Wants a PDF without attaching field data or sharing a boundary.

## 12. The uncomfortable questions

State these before the buyer asks — they are the objection underneath the objection.

- A 20–28 km weather grid cannot tell you the rainfall on your 500-hectare reserve.
- A baseline pack does not prove impact, additionality or carbon/biodiversity value.
- We are not a VVB, a certification body or a legal opinion.
- A confidence grade is not a probability of approval.
- We can only read what your boundary, window and field data let us see.

## 13. Data provenance to quote accurately

- Default rainfall: CHIRPS v3.0, daily 0.05° (~5.6 km) aggregated to monthly totals, 1991–2020 WMO normal from final data only, preliminary months flagged, land 60°N–60°S, CC-BY-4.0, DOI 10.15780/G2JQ0P. Attribution: UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org from the Climate Hazards Center data archive. Funk, C., Peterson, P., Harrison, L. et al. The Climate Hazards Center Infrared Precipitation with Stations, Version 3. Sci Data 13, 718 (2026), data https://doi.org/10.15780/G2JQ0P.
- ERA5: 0.25° (~27.8 km) reanalysis, explicit alternative and automatic fallback outside the CHIRPS domain, CC-BY-4.0 (Earthmover Icechunk edition), DOI 10.24381/cds.adbb2d47.
- Area everywhere is true polygon geodesic area; bounding-box area is separate and labelled, used only for live-read limits.
- Do not claim endorsement by UCSB, the Climate Hazards Center, dynamical.org, Copernicus, ECMWF, ESA, NASA, USGS, Esri, Impact Observatory, Microsoft or OpenStreetMap.
