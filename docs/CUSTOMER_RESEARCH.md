# Customer and buyer research

Date: 2026-12-16. This is a synthesis of 2026 public sources plus product/code
evidence. It is directional; willingness to pay must be validated with 15–25
interviews and paid pilots. Market-size estimates vary by definition and should
not be used as a price anchor.

## The short answer

The strongest buyers are **MRV/ESG/environmental consultancies**, **nature-finance
platforms/intermediaries**, and **project developers with an active trigger**
(raise, loan, credit/offset issuance, verification, or location-specific
disclosure). EIA/ESIA experts are a narrower, complementary buyer for the
biophysical baseline/landscape/change/monitoring portion, not a full ESIA buyer.
Land managers, conservancies, and NGO MEL staff are users, not the primary payer.

The pain is a **painkiller at a trigger** and a **vitamin for routine monitoring**
unless change or an obligation is material. The product should sell a
source-traced, confidence-graded baseline/change pack — not a map subscription —
and should lead with the trigger (raise, loan, issuance, verification, disclosure)
rather than “monitoring.”

## Primary vs secondary buyers

| Segment | Who / budget | Why now | Fit |
|---|---|---|---|
| MRV/ESG/environmental consultancies | Heads of sustainability/MRV, GIS/remote-sensing leads, partners/ops; firm budget | Many clients/sites, repeatable reports, verifier comments, PDD/monitoring evidence, billable labor | Strongest subscription/API fit; multi-client scale |
| Nature-finance platforms/intermediaries | Product/operations/partners; platform budget | Need embedded, auditable evidence for many projects/clients; trust/security/API | Strong Professional/Enterprise/API; channel |
| Project developers (NbS/carbon/biodiversity) | CEO/COO, project director, finance; project budget tied to credit/loan economics | Baseline/PDD/change evidence for validation, issuance, lenders; fixed verification costs price out small projects | Strong paid pack/pilot; price-sensitive; aggregation/PoA |
| EIA/ESIA consultancies/experts | ESIA leads, ecologists/biodiversity, GIS/RS, social specialists, QA/auditors; project/proposal budgets | Baseline data, sensitivity/critical habitat, land-use/change, monitoring, reviewer/lender comments | Narrow complement for biophysical/landscape/change/monitoring; not full ESIA |
| Lenders/investors/DFIs/impact funds | Investment/due-diligence, risk/finance; larger budgets but procurement | Due diligence, portfolio monitoring, site-specific evidence; need defensibility | Enterprise/services/partner; often don’t buy the tool directly |
| Governments/agencies/conservancy networks | Program/finance/legal; public/grant budgets | Landscape/conservancy baselines, 30x30, NBSAP, donor reporting, public accountability | Anchor/partner; long procurement |
| End users: land managers, conservancies, NGO MEL/field staff | Program/MEL staff; grants/donor budgets | Monitoring, field data, reporting, community accountability | Users, not primary payers; free/simplified or grant-funded |

Geography: the repo’s examples are Kenya-heavy (II Ngwesi, NRT conservancies, Mara).
The broader market is global, with Africa and Latin America as high-pain regions.
Kenya’s current environment is unusually active: the **Thamani Asili** US$160M
project-finance-for-permanence initiative covers ~17.3M hectares across 31
counties; Kenya has ~230 conservancies covering ~10.8M hectares; the biodiversity
financing gap is estimated at KSh 645B; and 30x30/NBSAP reporting is driving
demand. That creates buyers at the fund/KWS/conservancy-network/MRV-firm level.

## Their world and workflow

Typical project lifecycle: idea/pre-feasibility → design/PDD → validation →
issuance → monitoring → verification → credits/revenue; plus loans, ESG/nature
disclosure, and portfolio monitoring. Current tools are a mix of QGIS/ArcGIS,
Google Earth, satellite imagery (Sentinel/Planet), spreadsheets, field-data apps
(Survey123/Kobo/ODK), consultants, MRV platforms, registries/VVBs, and PDFs. The
recurring problems are data silos, manual consolidation, weak version/audit
trails, verifier/investor questions, and rework — not a lack of imagery.

Cost context (2026 sources):

- **MRV:** ~US$0.15–1.4 per tCO2e; traditional field inventory for large REDD+
  projects ~US$5–15 per hectare per year; MRV can be up to ~20% of total credit
  cost. Remote sensing does not replace field plots, but it changes the cost of
  knowing *when* change happened and lets field effort target change.
- **Verification/registry:** Gold Standard validation ~£15k–25k, annual
  verification ~£8k–15k, registry 5–7%, minimum viable ~3,000–5,000 tCO2e/yr;
  Verra VCS ~£10k–20k + £6k–12k, 4–6%, ~5,000–10,000 t/yr; Plan Vivo
  ~£5k–12k + £4k–8k, 4–6%, ~2,000–4,000 t/yr. A 2,000 t/yr project at £12/t
  can be roughly cash-negative in year one and modest in year two; smaller
  projects need aggregation/PoA/Plan Vivo/Puro-style routes. A poorly prepared
  PDD can add 3–6 months and significant cost.
- **Labor:** US independent environmental consultants often bill $125–250/hour;
  UK GIS consultants ~£650–850/day technical and £900–1,400/day advisory;
  GSA environmental consultant rates ~$86–117/hour. Conservation GIS analyst
  salaries ~$61–85k, manager ~$78–113k.
- **Credit value:** avoidance credits ~€8–30/t, nature-based removal ~€14–50/t,
  durable removal ~€105–550/t (Senken Q4 2026). Biodiversity credits are often
  priced per hectare: Terrasos-type schemes ~$733–1,052/ha/year; MRV credits
  ~$5/ha/month and pre-certified ~$7.50/ha/month. Market-size estimates vary
  widely; treat forecasts with caution.

## The painkiller

Ranked by acute cost/urgency:

1. **Defensible baseline/change evidence before a trigger.** “Before we raise,
   borrow, issue credits, or submit for verification, I need this exact boundary
   and window documented, source-traced, and understandable to a
   verifier/investor/lender — without re-running spreadsheets.” Failure modes:
   delayed raise/closing, rejected PDD, failed verification, lost credits,
   extra audit cost, reputational/legal risk.
2. **PDD/monitoring-report/evidence assembly and audit trail.** Verifier
   comments, missing provenance, version chaos, and rework are expensive; a poor
   PDD can add months. This is labor and risk pain, not a “map” pain.
3. **Portfolio/landscape monitoring and early warning.** Catch
   change/encroachment/land-use shifts across many sites, with an audit trail.
   Recurring, but value depends on whether change or an obligation is material.
4. **Location-specific nature disclosure (TNFD/CSRD/ISSB).** Investors/regulators
   increasingly want site-level, not aggregated, nature data; guidance cautions
   against aggregating sites with different ecological characteristics. Direct
   buyers may be companies/investors, with developers/consultancies as suppliers.
5. **Field-data reconciliation.** Bridging satellite evidence with field
   observations/plots/ground truths; valuable for conservation/land projects,
   often a feature rather than the core.
6. **Small-project economics.** Fixed verification/registry fees price out small
   standalone projects; aggregation, programmes of activity, consortia, and
   lower-cost standards are the workaround.

What they would **not** pay for: generic maps/dashboards, unverifiable numbers,
another tool that adds steps, certifications/legal advice/field verification,
one-off analyses below cost-to-serve, or features not tied to a budget owner and
trigger.

## EIA/ESIA specifics

EIA/ESIA work: screening/scoping and ToR → baseline (physical, biological,
social, cultural, heritage, health, resettlement) → impact prediction/significance
→ mitigation hierarchy → ESMP/EMP → stakeholder engagement → report/public
consultation → regulator/lender review → monitoring/auditing/closure. GIS/remote
sensing is used for baseline, critical habitats/sensitivity, land-use/change,
spatial constraints, and monitoring; cloud/atmospheric/image-processing/spectral
limits and data quality remain real constraints. Expert judgment and site-specific
adaptation remain essential; software is a supplement, not a replacement.

The product fits the **biophysical/landscape/change/monitoring** side: terrain,
land cover/history, NDVI/vegetation, rainfall/drought, maps, time series,
confidence/provenance. It does **not** cover social/cultural/health/resettlement
assessment, impact prediction/significance, mitigation hierarchy, ESMP/EMP
authoring, legal/regulatory compliance, or full report writing. Position it as
“EIA baseline and change evidence,” not “EIA software.”

EIA consultants bill high enough that a modest subscription is small versus a day
or project: GSA environmental consultant ~$86–117/hour (I/II), ~$125–154
(III/IV), ~$195–266 (principal I–III), ~$297–333 (expert III);
environmental/sustainability consulting median ~$132/hour, middle half
$100–182; independent specialist ~$250–500+/hour; day rates often $1,500–5,000.
They pay if it reduces billable hours, review cycles, or proposal risk and outputs
fit their formats; they will not pay for another login or a tool that claims to
replace judgment. Channel through consultancies/independent specialists; propose
an add-on/module, not a replacement.

## Price tolerance

The ceiling is set by the alternative and the trigger, not software cost:

- A **$500–1,500/month** tool is roughly **2.5–12 consultant hours per month** at
  $125–250/hour, or a fraction of one validation/verification event. If it saves
  a few hours a month or prevents one verifier comment round/delay, it is an easy
  yes.
- A **paid baseline pack at $2k–10k** is roughly **1–8 consultant days** (UK
  £650–1,400/day; US $1,000–2,000/day) or ~2–10% of a Gold Standard validation.
  If it improves the chance of passing validation/verification or avoids a
  3–6 month delay, the price is plausible.
- At **100 sites**, $1,500/month is **$15/site/month** — small against field MRV
  at $5–15/hectare/year and biodiversity credit values, but the buyer must see
  labor/rework/risk reduction.
- **Small projects/community/consortium:** fixed costs dominate; a $500/month
  subscription may be too much for one small site. Offer per-pack/per-project,
  aggregation/PoA/consortium, and low minimums; annual prepay only where budget
  is certain.
- **Platforms/consultancies:** $1,500/month for 100 sites is attractive if it
  replaces/consolidates staff time and serves multiple clients; API/usage/enterprise
  tiers may fit better.
- **Institutions/governments:** larger budgets, but procurement/security/pilot
  cycles; enterprise/services and anchor partnerships may fit better than self-serve.

## Buying process/channel

Consultancies/platforms: pilot/POC, integration, security, references,
per-seat/usage, reseller/channel. Developers: paid diagnostic/pilot with their own
site/PDD, verifier/investor acceptance, then expand; small budgets and
grant/aggregator funding may help. Lenders/investors: procurement/security,
portfolio pilot, longer cycle; often buy services/reports or a platform. Governments/
conservancy networks: public/grant procurement, consortium, transparency; long
cycles, potential anchor/partner. Budget owners: head of sustainability/MRV,
COO/CEO, finance/investment, program director; procurement/legal/security gate.

Strongest motion: founder-led, trigger-qualified, paid pilot/diagnostic — not free
generic demos. Consultancies/platforms are the best first revenue channel because
they repeat across clients; project developers provide volume and land-and-expand;
institutions provide anchor/enterprise proof.

## Evidence gaps / next research

- Direct interviews with 15–25 buyers (consultancies, platforms, developers, EIA/ESIA,
  lenders/institutions) on current spend, trigger, decision process, and price.
- 5–10 paid pilots/diagnostics on real sites/PDDs; measure conversion,
  time-to-delivery, rework avoided, verifier/lender acceptance, renewal.
- Price tests: per-pack vs subscription vs per-site; small-project/aggregation;
  annual prepay; platform API/usage.
- Confirm data licenses/commercial use/redistribution and `gaul-api` provenance.
- Treat market-size forecasts and software-price listings as directional; definitions vary.

Key sources: Treeo MRV cost benchmarks; The Carbon Workbench 2026 verification
fees; Gold Standard VVB fee schedule; Senken 2026 credit prices; Restoration Scope
2026 software guide; TNC/Mongabay on Thamani Asili; KWCA on Kenya conservancies;
TNFD/BSR on CSRD/TNFD; Geo Careers/GSA/consultancy rate guides; ScienceDirect
biodiversity-credit review for Terrasos per-hectare pricing; IFC/Equator Principles
and NEMA/EMCA for regulatory drivers.