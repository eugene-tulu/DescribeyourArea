# Metrics and instrumentation

## Principle

Measure the commercial and trust behaviors that decide whether this is a business:
paid conversion, repeatability, delivery quality, and retention — not demo count
or page views. The current 10 demos/no paid conversion is the signal to explain.

## Metric tree

### Acquisition
- Qualified pilot requests: buyer + trigger + site/PDD + decision process.
- Paid diagnostic/pilot conversion: paid pilots / qualified requests.
- CAC by channel (founder, consultancy, platform, inbound, events).
- CAC payback months = CAC / monthly gross margin.
- Pipeline by stage/source; win/loss reasons.
- Channel partner influence/attribution.

### Activation
- Time-to-first-insight (start → first finding/screen).
- Read→pack completion: started a read → created/previewed a pack.
- Pack preview/export/share rate.
- Lead-magnet sends/previews and use-case mix; field-data upload/connect success, enrichment coverage, and partial/limited rate.
- Time-to-delivery (request → pack ready).
- Support tickets per 10 packs; top reasons.

### Retention/expansion
- 30/60/90-day active accounts; weekly active seats/sites (aggregate only).
- Renewal rate; net revenue retention (NRR); gross revenue retention.
- Expansion: sites, seats, portfolios, watches, API/enterprise.
- Churn reasons and save-rate.

### Product quality/trust
- 5xx rate; tile 500/name errors; p95/p99 latency; queue/job failure.
- Partial/limited rate and reasons; cache hit rate; external provider failures.
- Backup drill success; restore time; security findings; data-license issues.
- Error budget/SLO burns; postmortems.

### Unit economics
- COGS per pack/account (compute, storage, external data, support).
- Gross margin per pack/account; ACV; ARPA; cost to serve.
- Payback; gross margin by segment/channel; payback threshold (e.g., <12 months
  for self-serve, <18–24 for enterprise/partner, subject to cash).

## Proposed targets (validate, don’t anchor)

- Paid pilot conversion: ≥30% of qualified, trigger-matched pilots (low base; treat as a hypothesis).
- Time-to-first-insight: median <10 minutes for a standard pack; delivery <1 business day for a standard pack.
- Read→pack completion: ≥50% of completed reads.
- 30/90-day renewal: establish baseline; aim for >85% at 90 days for paid packs after the first cohort.
- 5xx rate <0.5%; tile 500 = 0; p95 latency within the stated SLO.
- Backup drill success 100%; restore rehearsed before major changes.
- CAC payback: <12 months where possible; enterprise/partner cases reviewed individually.

These are hypotheses. Replace with observed cohorts and cash constraints.

## Instrumentation

- Use existing usage events for analysis volume/module verdicts/durations/coarse area
  band (no geometry/raw area/full IP). Add structured product events for:
  `pilot_started`, `pilot_paid`, `pack_previewed`, `pack_exported`, `pack_shared`,
  `limited_pack`, `lead_magnet_preview`, `lead_magnet_sent`, `field_data_uploaded`,
  `field_data_connected`, `field_data_export`, `support_ticket`, `renewal_offered`,
  `renewal_confirmed`.
- Separate acquisition/source and product events; keep a stable event schema and
  version. Do not send geometry, exact area, free text, or full IPs.
- Use `/analytics/summary` for aggregates; expose internal dashboards only. Add a
  weekly founder review with the same definitions.
- Track channel/source on the account and pilot, not just the visit. Use
  coupon/UTM/partner referral codes where possible.
- Capture win/loss and pilot outcomes in a small internal table; review monthly.

## Dashboards

1. **Founder weekly:** pipeline, paid pilots, revenue, CAC, conversion, churn, top
   blockers.
2. **Product:** activation, completion, delivery time, errors, partial/limited,
   support.
3. **Trust/ops:** backup drills, restore time, SLOs, security/license issues.
4. **Channel:** partner-sourced pipeline, conversion, influence, CAC.

Review cadence: weekly operating review; monthly cohort/pricing/channel review;
quarterly go/no-go on expansion/acquisition.

## Experiment cadence

- One change per hypothesis where possible; predate the metric and minimum sample.
- Pricing/packaging tests with real buyers, not only clicks.
- UX tests with 5–8 analysts and 3–5 reviewers; task success/time/comprehension.
- Stop or kill features with no activation/retention/willingness-to-pay signal after
  a fair test.