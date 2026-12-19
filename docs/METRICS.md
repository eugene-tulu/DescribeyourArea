# Metrics and instrumentation — after the rebuild

**Principle:** measure paid packs, reviewer outcomes and retention of the Evidence Room. Do not optimise for signups, page views, areas read or demo count.

**North-star metric:** **paid Baseline Packs delivered**.

---

## 1. Metric tree

### Acquisition (trigger-bound)
- Qualified conversations: active trigger (raise, loan, issuance, verification, disclosure) + boundary + reader.
- Packs ordered / qualified conversations; pack paid / pack ordered.
- Channel mix: founder, consultancy partner, platform partner, inbound (`/sample`, `/pitch`, lead magnet), events.
- Win/loss reasons: no trigger, price, scope, trust, timing, competitor/status quo.
- CAC by channel; payback months = CAC / monthly gross margin.

### Activation
- Read started → read completed → pack previewed → pack ordered.
- Time to first finding; time from paid order to pack delivered.
- Lead magnet sends; sample → studio click-through; pitch page copy/print usage.
- Field data attached (upload or connector), observations enriched, flags surfaced.
- Offline-queue success rate; background rainfall/history completion time.

### Revenue and retention
- Paid packs delivered and revenue per pack / site.
- Pack → Evidence Room conversion (target: majority of paid pack buyers keep the room when a follow-up is expected).
- Active sites, seats, groups; watches enabled; re-reads with change digest.
- Monthly → annual mix; two-months-free adoption.
- Gross revenue retention, net revenue retention, churn reasons, save rate.
- Enterprise pipeline and contract value.

### Trust and quality
- Reviewer follow-up time to answer; questions answered from the file.
- 5xx rate <0.5%; tile errors; p95 read latency; queue failures; partial/missing source rates.
- Reread/version completeness; manifest success rate (non-null area, hashes present).
- Report/PDF defects: rainfall wrongly flagged missing (should be 0), area_km2 label bug (should be 0).
- Backup drill success, restore time, security findings, data-license issues.

### Unit economics
- COGS per pack/site (external data, compute, storage, support).
- Gross margin per pack and per room account; ACV/ARPA; cost to serve.
- Payback target: define from cash; review enterprise separately.

---

## 2. Offer definitions used in reporting

| Metric | Definition |
|---|---|
| Paid Baseline Pack | $2,500 order confirmed and delivered for one boundary/window (one revision round included). |
| Paid pilot | The Baseline Pack. Not a free trial. |
| Trial | 14-day Evidence Room access: 10 sites, 1 seat, no card. Reads/exports continue after trial; writes stop. |
| Evidence Room Starter | $500/mo or $5,000/yr, 10 sites, 1 seat. |
| Evidence Room Professional | $1,500/mo or $15,000/yr, 100 sites, 5 seats, API. |
| Annual discount | Two months free = 10× monthly. Never report it as an inconsistent percentage. |
| Reviewer follow-up time | Time from a reviewer question to an answer sent from the room/pack. |

---

## 3. Instrumentation

- Use existing usage events for analysis volume, module verdicts, durations and coarse area band (no geometry, exact area, raw IP or free text).
- Structured product events to add/wire: `read_started`, `read_completed`, `offline_queued`, `pack_previewed`, `pack_ordered`, `pack_paid`, `pack_exported` (PDF/CSV/JSON/manifest), `lead_magnet_sent`, `field_data_attached`, `field_data_flagged`, `room_created`, `room_recheck`, `room_review_link_opened`, `room_note_added`, `forget_requested`.
- Keep acquisition source on the account/order, not just the visit (UTM/partner/referral code).
- Store win/loss and pack delivery time in a small internal table reviewed monthly.

---

## 4. Dashboards and cadence

1. **Founder weekly:** qualified conversations, packs ordered/paid/delivered, pack→room conversion, revenue, active sites, conversion, blockers.
2. **Product:** read→pack funnel, offline queue, background series completion, field data, errors, latency, partial results.
3. **Trust/ops:** output contradictions (must be zero), manifest checks, backup/restore drill, SLOs, security/license.
4. **Channel:** partner-sourced packs and rooms, conversion, influence.

Cadence: weekly operating review; monthly cohort/pricing/channel review; quarterly go/no-go on expansion.

---

## 5. Targets (hypotheses — replace with observed cohorts)

- 5 trigger-bound conversations per week; 1 paid pack per week by week 8; 25%+ pack order conversion from qualified trigger conversations.
- Time to first finding <10 minutes (live areas); paid pack delivered in one working day after boundary/window confirmation.
- Majority of paid pack buyers with an active review keep an Evidence Room within 30 days.
- Zero output contradictions (rainfall, area, manifest); <0.5% 5xx; backup drill 100%.
- Kill/stop: any surface with no activation, retention or willingness-to-pay signal after a fair cohort; any claim that cannot be evidenced.
