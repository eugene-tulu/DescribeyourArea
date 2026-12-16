# 180-day execution plan (10-year direction compressed)

This is the operating plan if the board includes the founder lens plus Alex
Hormozi’s offer/lead/cash/velocity discipline. The 10-year destination is a
trusted, repeatable evidence layer/standard for nature finance. The 180-day goal
is not to rebuild everything; it is to buy a **trust baseline and proof of a
repeatable paid motion** in a narrow beachhead.

## The six-month thesis

- **Who:** MRV/ESG/environmental consultancies and nature-finance platforms first;
  project developers with active triggers second; EIA/ESIA as a narrow complement/
  channel; lenders/institutions as enterprise/partner; end users are not primary
  payers.
- **Offer:** a source-traced, confidence-graded baseline/change pack — not a map
  subscription — delivered fast, with a manifest and explicit limitations. Then
  monitoring/subscriptions and API/enterprise for platforms.
- **Trigger:** capital raise, loan/credit, credit/offset issuance, verification,
  TNFD/CSRD/ISSB disclosure, or lender diligence. Painkiller at the trigger;
  vitamin otherwise.
- **Price:** test paid pack + subscription/annual; anchor to consultant day rates,
  verification/registry fees, MRV costs, and avoided delay/rework. No free generic
  pilots.
- **Moat:** workflow/trust/standards/integration/channel, not public data or code.
  Build verifier/lender/regulator acceptance, standardized evidence, benchmarks,
  and channel distribution.

## Days 0–30: trust and thesis

**Deliverables**
- Fix the live NDVI sync tile 500; add route/E2E regression tests.
- Make workspace loading fail-closed (quarantine/raise); add tests.
- CI: offline backend tests, frontend typecheck/build.
- Backup/restore drill script and runbook; automated offsite copy plan; secrets
  rotation; security/data-license review; `gaul-api` acquisition/pin/replacement.
- Choose one beachhead/offer; write the paid pilot/packaging/price hypotheses.
- 15–25 buyer interviews; 2–3 channel conversations; kill list.

**Gate:** production is stable/tested; a clear paid offer; enough interview/channel
signal to proceed.

## Days 30–90: proof and core

**Deliverables**
- 5–10 paid diagnostics/pilots on real sites/PDDs; measure conversion,
  time-to-delivery, rework avoided, reviewer/lender acceptance.
- Modular-monolith refactor/strangler; JSON→Postgres/object-storage migration
  plan/initial step; API/versioning/contracts; performance/limits.
- UX: one flow, conclusion-first, pack-as-hero, progressive disclosure, states;
  prototype validation and incremental implementation.
- Live billing/invoicing/dunning; support/onboarding; content/case studies.
- Unit economics/CAC/payback baselines; risk register.

**Gate:** at least some paid pilots convert or show strong acceptance; delivery
quality and trust are stable; unit economics are understood.

## Days 90–180: repeatability and scale

**Deliverables**
- Convert/renew paid pilots; expand to monitoring/portfolios; API/embed for
  platforms; enterprise/anchor proofs (lenders/institutions).
- Channel partnerships and case studies; sales/CS hiring; billing/support scale.
- Reliability/scale: multi-instance/autoscaling, DR, SLOs, cost optimization,
  security/compliance roadmap.
- Decision: bootstrap vs raise; acquisition/partnership; adjacent expansion only
  after repeatability.

**Gate:** repeatable acquisition/retention and positive unit economics or a
credible path; then expand. If pilots don’t convert after a genuine offer/price
test, stop/reposition rather than adding features.

## Operating cadence

- Weekly metrics/operating review: pipeline, paid conversion, CAC/payback, ACV,
  gross margin, NRR, delivery time, errors, support, blockers.
- Monthly cohort/pricing/channel review; quarterly go/no-go on expansion.
- One hypothesis per experiment where possible; predate metrics; kill features
  without a signal.
- Parallel workstreams; feature flags/rollback; postmortems; no big-bang rewrite.
- Hormozi lens: make the offer crisp, generate qualified leads, sell the outcome,
  deliver fast, and create cash/velocity; focus on the big rocks (offer, lead
  quality, conversion, delivery, retention). Naval/Bezos: specific knowledge,
  leverage, long-term games, customer obsession. Rockefeller: control the evidence
  bottleneck/standard, integrate/scale where it matters. Jobs: simplify the pack
  and the flow. PayPal maven: beachhead, speed, trust, API/channel. Sutherland:
  perception/value/proof.

## What is already in place

- Core analysis/evidence pipeline and domain modules; existing tests and design
  system; deployment/backup scaffolding; customer/buyer research and pricing
  hypotheses; UX prototype; metrics/sales assets in `docs/`.
- Known risks: live production 500 (being fixed), fail-open workspace (being
  fixed), no CI/automated backup drill (being added), single-maintainer/bus
  factor, data-license/`gaul-api` provenance, and unproven paid conversion.