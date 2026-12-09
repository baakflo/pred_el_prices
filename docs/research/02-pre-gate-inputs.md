# Pre-gate inputs: own RES forecast, load surrogate, weather vintages

15 to 31 August 2026. Newest entry first. Moved verbatim from the project plan.

### Registered experiment (2026-08-31): load-forecast surrogate (`load-de`)

**Hypothesis: a small tree model on weather + calendar imitates the TSO
day-ahead load forecast well enough that losing the ENTSO-E feed costs the
price forecast about as little as the 12Z weather fallback (+0.004 rMAE /
+0.14 EUR/MWh).**

Design (mirrors `res-de`): HistGradientBoosting, expanding window with
monthly refits, every month predicted by a model trained strictly on earlier
data. **Target is the TSO day-ahead load forecast, not actual load** — LEAR's
weights were calibrated against that series including its biases, so the
surrogate imitates the missing *input*, not the physical quantity. Features:
the D−7 load forecast at the same hour (the naive copy, demoted from method
to feature — HGB tolerates it going NaN in a long outage), ENS temperature
and radiation ensemble stats from `ens_features.parquet` (t2m nat/south,
ssrd nat/east/west/south; the ECMWF chain is independent of ENTSO-E and
stayed up through this outage), hour, weekday, day-of-year, and
`holiday_share` for D−1/D/D+1 — population-weighted share of Germany on
public holiday (computus + fixed dates + regional dict; deterministic,
offline, no calendar service to fail). Span: 6-variable ENS era, first fit
2024-10-01 (the `res-de` v2 protocol).

Endpoints, decision rule pre-committed:

1. **Surrogate level (E1)**: OOS MAE/nMAE vs the D−7 copy baseline, overall
   and on the holiday-affected slice (`holiday_share > 0` on D−1/D/D+1).
   The tree must beat the copy overall — else the copy ships and the tree is
   recorded as refuted.
2. **Price level (E2)**: `lear-de` academic, window 364, test 2024-10-01..,
   production-mode arms — (A) own-RES 00Z + true load forecast (the
   2026-08-27 00Z swap arm, reference rMAE 0.409, rerun on the identical
   span) vs (B) own-RES 00Z + surrogate load. The delta is the cost of
   losing the ENTSO-E load feed entirely.
3. **Wiring rule**: E2 cost ≤ +0.005 rMAE → the surrogate becomes a flagged
   automatic fallback that still counts in the public scorecard (like 12Z
   weather days: badge + measured-cost note). +0.005 to +0.015 → fallback
   publishes but is excluded from the headline mean (like post-gate days).
   Above +0.015 → no auto-publish; a missed day stays a missed day.

Guess, written in advance: the tree lands near 1.5–2.5% nMAE against the
copy's 3–5%, and E2 comes in at or under the 12Z scale — load's LEAR
coefficients matter, but less than RES post-2021. The risk case is holiday
clusters, which is why E1 gets a holiday slice.

**RUN (2026-08-31, laptop, runs load-de-20260831-072618 +
lear-de-20260831-{073835,075144}): both endpoints decided, middle band.**
E1: surrogate nMAE **2.58%** vs D−7 copy 3.56% (16,653 h / 694 days); on the
holiday-touched slice **3.79% vs 7.63%** — the copy's error doubles on
exactly the days the tree was built for. Tree beats copy → copy refuted as
the shipping method. E2 (arm A reran locally at rMAE 0.409, matching the
pod reference exactly): surrogate-load arm rMAE **0.418** — cost
**+0.0090 rMAE / +0.31 EUR/MWh**, concentrated in Q4-2024 (+1.0 MAE);
2025 barely notices (+0.09). The advance guess ("at or under the 12Z
scale") was too optimistic by ~2× — recorded as such. Per the
pre-committed wiring rule, +0.005 < 0.0090 ≤ +0.015 → **the surrogate
ships as an automatic fallback that publishes with its own flag and stays
OUT of the headline 30-day mean** (post-gate-style exclusion, unlike the
counted 12Z weather days). Production wiring is the follow-up step.

**Ship decision (2026-08-31, same day, supersedes the plain-fallback
wiring): the surrogate enables the evening vintage** — the parked
first-post-launch experiment becomes the shipping shape. Flow: on D−2
evening, once the 12Z ENS vintage is archived (~20:35 UTC), publish a
first forecast for delivery day D from 12Z weather + surrogate load (the
TSO load forecast for D does not exist yet in the evening — the surrogate
is the enabler). The normal D−1 morning run then replaces it pre-gate:
true TSO load + 00Z weather when ENTSO-E delivers, surrogate load + 00Z
weather when it does not. The evening forecast carries its own flag; a day
whose *standing* forecast is evening-vintage or surrogate-built stays out
of the headline mean; a day replaced by a true-data morning run is a
normal day. Registered arm C (before running): **12Z weather + surrogate
load — the exact evening product.** Guess in advance: costs are roughly
additive, ≈ rMAE 0.421–0.423 against the 0.409 true/true anchor.

**Arm C RUN (2026-08-31, lear-de-20260831-082242): rMAE 0.421 / MAE 15.02
— +0.012 rMAE / +0.43 EUR/MWh vs the true/true anchor. The additive guess
hit exactly. Middle band confirmed for the full evening product → ships as
designed: published D−2 evening with its own flag, replaced pre-gate the
next morning, excluded from the headline mean whenever it is the standing
forecast.**

## Status addendum (2026-08-29): registered observation — the missing kink at zero

**The linear model mis-shapes negative prices: frequency roughly right, depth
and duration wrong.** Checked 2026-08-29 against the seed backtest
(`lear-de-20260811-074202`, 66,408 h 2019–2026) and the live pre-gate log
(310 h since 2026-08-16). The model calls *fewer* negative hours than clear
(3.2% vs 3.7% backtest; 2.3% vs 5.5% live) but its negatives are far too
deep: median forecast negative **−15.0 €/MWh** (backtest) / **−20.3** (live)
against actual medians **−2.9** / **−1.2** — 5× / 17× too deep. The market's
negatives pin just below zero in long shallow spells (live: every actual
negative hour sat in [−5, −0.4], mean spell 5.7 h); the model either stays
positive or dives. Sign recall 60% backtest / 41% live at 70% / 100%
precision — live it has yet to produce a single false negative-hour call,
it just calls them an order of magnitude too deep.

**Reading: the market has a behavioral floor just under zero that a linear
response cannot represent.** Must-run units bid small negatives rather than
cycle off, and §51 EEG cuts the market premium during negative-price
stretches, so curtailment bids from subsidized RES cluster at small negative
prices and pin the clearing price there. LEAR extrapolates the
residual-load→price slope straight through zero, and the Invariant/asinh
transform is symmetric around the *median* price (far above zero) — no kink
anywhere. Verified: no code inhibits negative price predictions; the only
clip in the chain is the own-RES capacity factor (≥ 0, physical).

**Registered implication for phase 2 (written before any nonlinear model is
built):** a model that can represent the zero regime should (a) lift sign
recall on negative hours well above 60%/41%, and (b) shrink the depth error
on jointly-negative hours from 5–17× toward 1×, without giving back MAE on
positive hours. Cheapest falsification first: a **hinge feature at low
residual load inside plain LEAR**. If that alone captures most of the
effect, "this needs a neural net" is overstated and gets recorded as such —
the same bar every other improvement here has had to clear.

## Status addendum (2026-08-27): 12Z backfill COMPLETE; open-data access tightened

**12Z vintage archive complete: 890/890 dates (2024-03-19..2026-08-25), QA
green** (all files readable, 50-51 members, 6 variables, consistent row
counts). This unblocks the registered 12Z-vs-00Z swap experiment (day-9
OPEN item): rerun the res-de swap on a pod to price the fallback-day
accuracy penalty for honest site disclosure.

**Why the pod backfill had stalled (~300 missing dates): ECMWF/AWS
tightened open-data access ~2026-08-18, unannounced** (forum-only trail;
ECMWF: "storage is in charge of AWS"). Measured empirically 2026-08-26:
(1) the S3 bucket deterministically 503s the default `python-requests`
User-Agent from ANY ip; (2) cloud/datacenter IPs (AWS EC2, RunPod NAT) are
hard-throttled even with allowlisted UAs — bulk range reads refused;
(3) Azure mirror now requires a SAS token. The "download from inside AWS"
hypothesis was tested and REFUTED: SigV4-signed requests from an EC2
instance in the bucket's own region throttle identically (~$1 of EC2 spend,
account kept for future use). **Fix that worked: Google mirror**
`storage.googleapis.com/ecmwf-open-data` — full archive, no UA filter, no
cloud-IP throttling, 30-150 MB/s — plus curl-class UA for the S3 fallback
and env-tunable request pacing (`PEP_ENS_PACING_S`, default 0.5 s kept for
production; 0.2 s used for the backfill). Four cheap pods overnight
(28 workers, ~50 dates/h peak; OOM on 4 GB pods at 6 workers — cap at 4).

**12Z-vs-00Z swap RUN (2026-08-27, 32-core pod, runs
{res,lear}-de-20260827-*): fallback-day penalty is NEGLIGIBLE at the price
level.** Same registered setup as 2026-08-15 (academic exog, window 364,
test 2024-10-01.., n=16,680 h / 695 days, identical eval span both arms):
LEAR swap rMAE 0.409 (00Z) vs 0.413 (12Z) — **+0.004 rMAE / +0.14 EUR/MWh
MAE**. The weather-level degradation is real but the price model barely
feels it: onshore nMAE 2.23→2.40%, offshore 4.73→5.20%, solar unchanged
(0.92%), aggregate RES MAE 2,109→2,262 MW. Site can disclose: "fallback
mornings use 12-hour-older weather, historically ~+0.1 EUR/MWh MAE". The
00Z swap on this extended span (0.409) also revalidates the 2026-08-15
pre-gate cost (+0.026 vs the 0.381 true-exog baseline, was 0.406 on the
shorter span).

**Production incident + lesson (2026-08-26): mirror order is a freshness
decision.** Putting GCS first broke the nightly 12Z fallback job — GCS
syncs a fresh run HOURS after publication, so both evening slots 404'd the
just-published 12Z while backfills (old dates) never noticed. Order is now
freshness-first (S3, data.ecmwf.int, GCS last; commit f3a9dd1); the missing
2026-08-26 vintage was healed by hand into the archive repo (ea8f468).
Corollary of the access-tightening: "we can backfill later" is no longer a
safe assumption — the daily pre-gate archiver is the only reliable source
of history.

## Status addendum (2026-08-17, day 9): 12Z fallback vintage; publish path live

**Production robustness: 12Z ENS fallback shipped.** The publish-forecast
workflow failed 2026-08-15..17 (six runs): first the missing
`WEBSITE_REPO_TOKEN` (now set; website repo pushed to
`baakflo/pred_el_prices_website`, seed JSON in `public/data/`), then —
three runs in a row — S3 `503 Slow Down` throttling exhausted the ECMWF
download retries. The 00Z herd right after publication can throttle the
bucket for longer than any sane in-run retry budget, and a missed morning
is an unrecoverable scorecard gap. Changes:

1. **Evening fallback vintage.** New `archive-ens-12z` workflow (20:35 /
   21:35 UTC) archives the same-day 12Z ENS run (steps +33h..+60h — covers
   delivery D = run date + 2) into the weather archive. `ecmwf.py`,
   `run_features` and `update_features` are run-hour aware; a delivery day
   is "primary-backed" when its rows come from the 00Z run of D-1, and
   fallback rows are replaced by 00Z rows once those backfill (the table
   converges to the backtest vintage).
2. **Fallback is retry-slot-only.** `pep forecast --allow-ens-fallback` is
   passed on the 09:50 UTC slot and manual dispatches, NOT on 09:15 — a
   late 00Z should wait for the retry, not lock in stale weather
   (the forecast log is idempotent per delivery day).
3. **Retry hardening.** ECMWF `_get`: 12 attempts / 15 min per request
   (was 8 / ~6.5 min), exponential backoff to 180 s plus 0-20 s jitter,
   pacing 0.5 s. The morning run also best-effort re-archives the last
   three 00Z runs, healing archive gaps from failed mornings.
4. **Epistemics note:** the fallback does not weaken the pre-gate claim —
   inputs stay pre-gate either way; freshness affects accuracy only.
   OPEN: quantify the 12Z-vs-00Z accuracy cost (backfill 12Z history via
   `pep backfill-ecmwf --run-hour 12`, rerun the res-de swap on a pod) so
   the site can disclose the fallback-day penalty honestly.

## Status addendum (2026-08-15, day 7): pre-gate availability audit; own-RES forecast registered

**Finding (changes the production design): no public source publishes German
day-ahead wind/solar generation forecasts before the 12:00 CEST auction
gate.** Audited empirically on 2026-08-15 morning (D-1 for 2026-08-16) plus
documented schedules: all four TSO portals, netztransparenz (incl. the
WebAPI Vermarktungsprognose successor), ENTSO-E 14.1.D (zone and
control-area), SMARD, energy-charts — all publish at/by 18:00 CEST D-1,
~6 h post-gate. Anchored in law: EEV § 3 (18:00 deadline; the forecast IS
the TSOs' marketed quantity, so pre-gate publication would reveal their
auction bids) and Reg. 543/2013 (18:00 Brussels). The forecasts are
*generated* pre-gate (Amprion's CSV column: "8:00 Uhr Prognose"; 50Hertz:
"data as of 09:00, published 18:00") — so backtests using ENTSO-E 14.1.D
exog carry a mild publication (not information) look-ahead; disclose, keep.
Consequences: (1) the live daily forecast must generate its own RES
forecast from the pre-gate weather archive (ECMWF ENS 00Z, on S3 ~07:00
UTC); (2) the entsoe-forecasts snapshot cron slots are pre-gate and will
never capture wind/solar — add an evening slot (~16:30 UTC) and treat the
series as "TSO evening vintage", not a pre-gate snapshot.

### Registered experiment (2026-08-15): own-RES pre-gate forecast (`res-de`)

**Design (registered before any fit).** Targets: the three TSO day-ahead
forecast series (wind onshore/offshore, solar) from `hourly.parquet`,
normalized to capacity factors via monthly installed capacity
(energy-charts/MaStR, linearly interpolated; Solar AC). Rationale: the TSO
forecast — not the outturn — is what LEAR trained on and what the market
prices off; CF normalization removes the fleet-growth non-stationarity
that a tree model cannot extrapolate. Features: hourly-interpolated
ensemble means from the archived 00Z ECMWF ENS run of D-1 (ws100
nat/north/south/sea computed per member-cell before averaging; ws10 nat;
t2m nat; ssrd de-accumulated, nat/south) plus hour-of-day and day-of-year
harmonics. Model: one sklearn `HistGradientBoostingRegressor` per target,
near-default params. Split: expanding-window monthly refits, first fit
2024-10-01 (≥6.5 months train, 6-var era starts 2024-03-19), out-of-sample
predictions 2024-10-01..2026-07-29. LEAR swap: `lear-de` academic config
with a predict-day-only exog override (training rows keep published TSO
values — exactly production's information set), evaluated on override days.

**Pre-registered predictions (before any fit):**
1. Solar: all-hours nMAE <= 1.5% of AC capacity, R^2 >= 0.97.
2. Wind onshore: nMAE <= 3% of capacity, R^2 >= 0.93.
3. Wind offshore (lumpy fleet, coarse sea cells): nMAE <= 6%, R^2 >= 0.85.
4. Aggregate own-RES vs TSO aggregate: MAE <= 3 GW.
5. LEAR(364, academic) with own-RES override degrades <= +0.02 rMAE vs the
   TSO-exog baseline on the same days.

**Results (2026-08-15; res-de-20260815-061233, lear-de-20260815-{062141
baseline, 062802 override}, 16-core pod):** (1) MET — solar nMAE 0.99%,
R^2 0.977. (2) MET — onshore 2.51%, 0.942. (3) MISSED — offshore 7.46%,
R^2 0.779: an 11 GW fleet in two small sea patches vs one coarse >=54N
cell group mixing North Sea, Baltic and coast. (4) MET — aggregate MAE
2.49 GW (~1.3% of installed RES). (5) **MISSED** — on the 667 override
days MAE 13.53 -> 14.83 EUR/MWh, rMAE 0.380 -> 0.417, i.e. **+0.037**,
nearly double the registered +0.02 bound. Mechanism verified, not
artifact: non-override days bit-identical between runs; own-vs-TSO
same-day corr 0.977 vs 0.731 day-shifted (no alignment bug); daily
price-MAE delta correlates +0.34 with daily own-RES error (input-error
propagation). Read: LEAR is more sensitive to RES-input error than
predicted — 2.5 GW aggregate MAE is not yet cheap. The honest live
number today: pre-gate legality costs ~+0.035 rMAE (0.382 -> 0.417 on
2024-10..2026-08; still ~2.4x better than naive). Improvement levers,
in expected order: offshore North/Baltic cell split, capacity-weighted
cells, wind-speed member quantiles, hub-height power-curve features.

### Registered experiment (2026-08-15): res-de v2 feature iteration

**Motivation.** v1 swap attribution: the worst price-damage days were
driven by onshore wind (up to 4.7 GW daily MAE) and solar (3.7-4.8 GW)
blowups, NOT offshore (0.7 GW mean). One bounded feature iteration before
launch; same model, same expanding-monthly split, same spans.

**Design.** Feature set v2 (21 features): wind 100 m speed over
north/center/south belts plus separate North Sea (>=54N, <=8E) and Baltic
(>=54N, >=10E) groups; ensemble q10/q90 across members for ws100
nat/northsea/baltic and ssrd nat; ssrd east/west split (morning/evening
cloud asymmetry); t2m south added. Swap rerun: same baseline run
(lear-de-20260815-062141), override with v2 predictions.

**Pre-registered predictions (before any fit):**
1. Wind onshore nMAE <= 2.2% (v1: 2.51).
2. Wind offshore nMAE <= 6.0%, R^2 >= 0.85 (v1: 7.46 / 0.779).
3. Solar nMAE <= 0.85% (v1: 0.99).
4. Aggregate MAE <= 2.1 GW (v1: 2.49).
5. Swap degradation <= +0.025 rMAE on override days (v1: +0.037).

**Results (2026-08-15; res-de-20260815-064815, lear-de-20260815-065153;
note: dataset refresh extended eval to 680 days vs v1's 668):**
(1) MISSED by a hair — 2.24 vs 2.2 (from 2.51). (2) MET — 4.76%, R^2
0.907 (from 7.46/0.779): the North Sea/Baltic split was the right
mechanism. (3) MISSED — 0.92 vs 0.85 (from 0.99). (4) MISSED by 10 MW —
2.11 vs 2.1 GW (from 2.49). (5) MISSED by 0.0007 — **+0.0257** vs
+0.025 (from +0.037; baseline 0.381 -> own-RES 0.406 on the 680
override days). Read: the iteration cut the pre-gate price by ~30% and
fixed offshore emphatically; the other bars were set aggressively and
missed by rounding-level margins. DECISION: ship v2 for launch — live
expectation rMAE ~0.41, still ~2.4x better than naive, with the honest
"+0.026 cost of pre-gate legality" as a first-class site number. v3
levers (capacity-weighted cells via MaStR coordinates, hub-height power
curve, per-farm offshore features) are post-launch work.
