# Model rework: scarcity prices, the price level and the band width

From 9 December 2026. Registered before any arm ran.

## Why

The published forecast gets the hourly shape of a scarcity day right and the
level wrong, and its upper percentiles blow up on those days. The rework aims
at better scores on scarcity days without losing on normal days.

## Diagnosis (2026-12-09, existing backtests and logs, nothing trained)

Scripts and tables: `_scratch/scarcity_diag/` (local).

Definitions used below:

- **Recent level**: median of the daily mean price over days D-29 to D-2.
- **Scarcity hour**: price at least twice the recent level.
- **Tight hour**: residual load forecast in the top 5 % of the trailing 365
  days. Known without looking at the price.
- **Jump day**: daily mean price more than 25 % above the median of the
  previous 7 days. "First day" follows at least 3 days that were not jump days.

Findings:

1. **Every model under-reacts to a jump.** Bias of the median on the daily mean
   price, EUR/MWh:

   | Forecast | Span | First day | Second day | First day back | Other days |
   |---|---|---|---|---|---|
   | Quantile network, fuel scale on | 2020-26 | -7.1 | -5.6 | +1.8 | +1.8 |
   | Quantile network, fuel scale off | 2020-26 | -15.9 | -15.4 | -4.5 | -3.9 |
   | LEAR | 2019-26 | -8.0 | -6.5 | -2.0 | +0.2 |
   | t0 zero-shot | 2025-10 to 2026-09 | -11.8 | -6.7 | +2.5 | +1.0 |
   | t0 fine-tuned | 2025-10 to 2026-09 | -8.8 | -6.6 | +3.7 | +1.8 |
   | Production networks, replay | 2025-10 to 2026-09 | -10.9 | -12.4 | +2.1 | +0.3 |

   34 to 207 first days per row. At the peak hour of a first day the bias is
   -39 to -70. The first day back is about neutral.
2. **The members miss together.** On spike days the spread between seeds is 4
   to 8 % of the ensemble error and the sign is shared on about 9 days in 10.
   The two heads differ by about 4 EUR, networks and t0 by 3 to 7.
3. **The band blow-up is live-only.** In the backtests the bands on jump days
   are not wider than normal. In the live log, on 61 scarcity hours since
   October, the 5-95 band of the recalibrated networks is 2.8 times the median
   (raw 2.3, t0 zero-shot 0.7), and the 99 % level is above twice the price in
   75 % of those hours.
4. **Scarcity hours per year**: 119 to 513 since 2020, on 31 to 117 days.
5. **The recent level is the steadier unit.** Variation across years of the
   price-against-residual-load curve at its top: 0.09 when divided by the
   recent level, 0.21 by the fuel scale, 0.56 raw. The curve bends upward at
   the top in every year, more steeply since 2024.
6. **The fuel scale** halves the first-day bias over 2020-26, mostly in
   2021-22. Over 2025-10 to 2026-09, on and off are equal (-13.1 and -13.5).
7. **Tight hours catch half of the scarcity hours** (recall 0.50, precision
   0.27).

Caveat: jump days and scarcity hours are chosen by outcome, so a perfect
forecast would also show some negative median bias there. On tight hours,
which are not, the bias is still -11 to -31.

## Protocol

- Quantile network as in `qnn-de`, weekly refits, 4 seeds, 2020-01-01 to
  2026-12-08.
- Scorecard per arm: pinball overall; bias, MAE, pinball, 5-95 coverage and
  relative band width on tight hours and on scarcity hours; first-day and
  first-day-back bias. Cells under 30 hours or 5 days are not read.
- Differences are judged with DM tests on the daily pinball series.
- **B0**: today's network, fuel scale on, gas and carbon as inputs.

## Arms and predictions

### A: what sets the level

| Arm | Change against B0 | Prediction |
|---|---|---|
| A1 | no scale, no fuel inputs | **P78**: overall pinball at least 15 % worse than B0, the loss concentrated in 2021-22. |
| A2 | scale by the recent level (28 days), no fuel inputs | **P79**: overall pinball within 2 % of B0; 2022 pinball worse by less than 10 %; scarcity-hour pinball in 2025-26 equal or better. |
| A4 | scale by a 7-day level, no fuel inputs | **P80**: better than A2 in 2022 and on second-day bias; worse than A2 on the first day back (bias above +3). |
| A3 | the better of A2 and A4, plus gas and carbon as plain inputs | **P81**: within 1 % of that arm overall and on scarcity hours. |

Open question behind A: a level taken from past prices lags by construction.
The fuel scale follows fuel news within 2 days, and misses a jump that fuel
does not explain (2026-11-09). If B0 beats A2 and A4 clearly, the fuel scale
stays.

### B: tightness and the bend (on the winner of A)

| Arm | Change | Prediction |
|---|---|---|
| B1 | residual load as its percentile within the trailing year, for Germany and for the neighbour load sum | **P82**: bias on tight hours 10 to 20 % smaller. |
| B2 | B1 plus a monotone, convex path from tightness to price | **P83**: bias on tight hours at least a third smaller than the A winner; overall pinball no worse than +1 %. |
| B3 | B2 plus three times the weight on tight hours in training | **P84**: scarcity-hour pinball better than B2, overall pinball up to 1 % worse. |

Neighbour wind and solar forecasts are published after the gate, so the
neighbours enter with their load only. An own surrogate for their residual
load (arm B4, P85) was registered and withdrawn the same day, before any run:
no inputs for it are at hand.

### C: do we still need the networks?

| Arm | What it is | Prediction |
|---|---|---|
| C1 | t0 zero-shot plus an offset network: a shift and a bounded width factor per hour, inputs of the best B arm | **P86**: pinball 5 to 10 % better than t0 zero-shot alone; bias on tight hours halved. |
| C2 | equal-weight mix of the best B network and t0 zero-shot | **P87**: within 2 % of C1 overall. |

Decision rule: the networks go if C1 is within 1 % of C2 overall and not
worse on tight and scarcity hours.

C needs t0 zero-shot forecasts for the whole span; today they exist from
2025-09.

#### C, revised 2026-12-11 (before any C arm ran)

Decision: the 24 networks go and t0 is developed further. Block C runs
without fuel prices. C2 (the mix) is withdrawn. P86 and P87 are replaced.

The base is t0 zero-shot with residual load and holidays as covariates,
backfilled from 2018-12 with the pinned weights. Horizon wind and solar come
from the TSO forecast, as in A and B.

The offset network works in a per-day unit u: the day's mean q10-q90 width
of t0, divided by 2.563, floored at 1 EUR/MWh. Per hour it gives a shift d
and a width factor w between 0.5 and 2:

    percentile p = t0 median + u * d + w * (t0 percentile p - t0 median)

With d = 0 and w = 1 this is t0. Inputs: the residual (price minus t0
median, in u) of the last days, load, wind and solar, neighbour load, the
two tightness percentiles, t0's median and band width, weekday. Body,
window, refits and seeds as in A and B. The loss is the pinball loss in
units of u.

| Arm | What it is | Prediction |
|---|---|---|
| C0 | t0 zero-shot alone | reference |
| C1a | offset network | **P92**: pinball 5 to 10 % better than C0 overall; bias on tight hours at least a quarter smaller. |
| C1b | C1a with the monotone path on the shift and weight 3 on tight hours | **P93**: bias on tight hours at least 20 % smaller than C1a; scarcity pinball better; overall within 1 %. |
| | C1b against B3 (best network arm, with fuels) | **P94**: overall pinball within 3 % of B3; scarcity pinball not worse. |

The shift is in EUR up to the factor u, so the path is rising and convex in
EUR at every level.

### D: fine-tuning t0 (registered 2026-12-09, after block E)

Same fine-tuning protocol and holdout as the t0-all release
([write-up](06-t0-foundation-model.md)). The reference is today's fine-tune
with 13 covariate rows.

| Arm | Change | Prediction |
|---|---|---|
| D1 | fine-tune without the gas and carbon rows (11 rows) | **P90**: holdout pinball within 1 % of the reference, overall and on scarcity hours. |
| D2 | D1 plus German tightness as a covariate row | **P91**: bias on tight hours 10 to 20 % smaller than D1; overall pinball within 1 % of D1. |

Block C then also compares C1 against the best fine-tune alone.

#### D, revised 2026-12-11 (after block C, before any D arm ran)

The reference is the study-split fine-tune with all 13 rows
(`s4_ALL_full_lr3e-6`, three stored seeds): Germany only, training days
2021-10-20 to 2025-03-31, early stopping on 2025-04-01 to 2025-09-30, scored
on 2025-10-01 to 2026-09-24 with the own renewables forecast over the
horizon. The new arms change nothing else. Code: `research/t0ft/`.

| Arm | Change | Prediction |
|---|---|---|
| D1 | without the gas and carbon rows (11 rows), same training days | **P95**: pinball at most 2 % worse than the mean of the three reference seeds. |
| | D1 against t0 zero-shot plus the offset network (G1b) | **P96**: D1 2 to 6 % better. |
| D1w | D1 with weight 3 on tight hours in the training and early-stopping loss | **P97**: bias on tight hours at least 10 % smaller than D1; overall pinball within 1.5 %. |
| D1 + offset | offset network on D1's forecasts | **P98**: less than 2 % better than D1. |

One seed per arm first. Same-seed retrains of the reference moved by up to
1.5 %, so a difference below 2 % between two arms decides nothing; in that
case two more seeds each. The early-stopping window holds only 19 tight
hours, so in D1w the weight acts through the training loss. D2 (tightness as
a covariate row) is on hold.

### E: the band blow-up (replay of stored raw forecasts, no training)

| Arm | Change | Prediction |
|---|---|---|
| E1 | cap the recalibration's tail stretch at 1.5 times the raw gap | **P88**: relative band width on live scarcity hours below 1.5 (today 2.8), 5-95 coverage on them at least 0.85. |
| E2 | tie the 99 % level to the raw 99 % level | **P89**: width as E1 within 0.2, coverage up to 0.03 lower. |

## Order

E first. Then A and B. Then D, the t0 backfill and C.

All A and B arms take German wind and solar from the TSO forecast, which is
published after the gate. The leak is shared by every arm, so the comparison
between arms holds. The winner is confirmed on the production-path replay,
which uses the own renewables forecast.

## Result: blocks A and B (2026-12-10)

Eight arms, 1,448 fits each, 2,534 days from 2020-01-01 to 2026-12-08, raw
percentiles, neighbour load only. Scripts and tables: `_scratch/rework_AB/`
(local). "Recent" below is 2025-10-01 to 2026-12-08.

Rule for the base of block B, fixed before the run: the better of A2 and A4
if within 2 % of B0 on overall pinball, otherwise B0. Neither was, so B ran on
the fuel scale with fuel inputs.

| | B0 | A1 | A2 | A4 | A3 | B1 | B2 | B3 |
|---|---|---|---|---|---|---|---|---|
| Pinball, all hours | 4.89 | 6.06 | 5.30 | 5.76 | 5.24 | 4.92 | 4.86 | 4.88 |
| Pinball, 2022 | 9.99 | 13.97 | 11.82 | 11.46 | 11.73 | 10.14 | 10.10 | 10.15 |
| Pinball, recent | 5.28 | 6.04 | 5.68 | 6.33 | 5.65 | 5.26 | 5.18 | 5.16 |
| Pinball, tight hours | 10.83 | 13.87 | 11.38 | 11.47 | 11.58 | 11.01 | 10.38 | 10.18 |
| Pinball, tight hours, recent | 18.23 | 20.57 | 18.26 | 19.01 | 18.57 | 17.87 | 16.38 | 15.93 |
| Pinball, scarcity hours | 19.71 | 26.34 | 23.69 | 20.13 | 23.77 | 19.93 | 19.15 | 18.38 |
| Pinball, scarcity hours, recent | 32.18 | 36.21 | 31.91 | 32.17 | 32.78 | 32.81 | 30.95 | 28.91 |
| Bias, tight hours | -21.7 | -29.7 | -18.5 | -18.7 | -17.0 | -22.3 | -16.9 | -14.4 |
| Bias, tight hours, recent | -48.2 | -39.9 | -35.1 | -34.1 | -37.0 | -46.5 | -37.1 | -28.8 |
| Bias, second jump day, recent | -25.6 | -22.5 | -8.9 | -10.9 | -10.7 | -24.3 | -20.4 | -16.7 |
| Bias, first day back, recent | -0.9 | +2.7 | +4.6 | +2.8 | +5.1 | -1.2 | -0.2 | +0.1 |
| Coverage 5-95, tight hours | 0.82 | 0.82 | 0.83 | 0.84 | 0.83 | 0.80 | 0.80 | 0.78 |
| Band width / median, scarcity hours, recent | 1.03 | 0.69 | 0.77 | 0.78 | 0.69 | 1.02 | 0.78 | 0.71 |

B0 is the baseline, A1 no scale, A2 the 28-day level, A4 the 7-day level, A3
the 28-day level plus fuel inputs, B1 tightness inputs, B2 B1 plus the
monotone path, B3 B2 plus three times the weight on tight hours.

Predictions:

- **P78 passed.** A1 is 23.9 % worse than B0; 69 % of the loss falls in
  2021-22.
- **P79 failed.** A2 is 8.3 % worse overall and 18.3 % worse in 2022. Only
  the third part held: scarcity hours in 2025-26 are equal (-1.0 %).
- **P80 failed.** A4 is better than A2 in 2022. Its second-day bias is larger
  (-11.6 against -6.6) and its first day back smaller (+1.1 against +3.0).
- **P81 held, at the edge.** A3 is 1.0 % better than A2 overall and 0.4 %
  worse on scarcity hours.
- **P82 failed.** B1 changes the bias on tight hours by -2.6 %.
- **P83 failed on the size.** B2 cuts the bias on tight hours by 22 %, not by
  a third. Overall pinball is 0.6 % better.
- **P84 passed.** B3 beats B2 on scarcity hours (18.38 against 19.15) and is
  0.5 % worse overall.

Reading:

1. **The fuel scale stays.** A level taken from past prices removes the
   recent bias and the second-day miss, and loses 7 to 8 % on ordinary hours
   in every year from 2024. A shorter level is worse. Fuels as plain inputs
   next to a price level recover almost nothing.
2. **Telling the network that an hour is tight does nothing.** It already has
   the residual load.
3. **A forced rising shape helps, and weights on tight hours help more.** B3
   against B0: bias on tight hours a third smaller (40 % recent), scarcity
   pinball 6.7 % better (DM p = 0.011), recent scarcity pinball 10 % better
   (p = 0.29, 95 days), overall pinball equal.
4. **B3 pays with coverage on tight hours**, 0.78 against 0.82.

Open: B3 on gate-safe inputs with the daily recalibration (the production-path
replay), and whether a larger weight or a steeper path gains more.

## Result: block C (2026-12-11)

2,534 days, 2020-01-01 to 2026-12-08, raw percentiles, the same days as
blocks A and B. Pinball and bias in EUR/MWh. "Recent" is 2025-10-01 to
2026-12-08. B0 and B3 are the network arms with the fuel scale.

| | C0 | C1a | C1b | B0 | B3 |
|---|---|---|---|---|---|
| Pinball, all | 4.43 | 4.23 | 4.23 | 4.89 | 4.88 |
| Pinball, 2022 | 9.01 | 8.57 | 8.55 | 9.99 | 10.15 |
| Pinball, recent | 4.96 | 4.73 | 4.72 | 5.28 | 5.16 |
| Pinball, tight | 10.24 | 9.50 | 9.41 | 10.83 | 10.18 |
| Pinball, tight, recent | 16.27 | 15.75 | 15.32 | 18.23 | 15.93 |
| Pinball, scarcity | 18.48 | 17.02 | 16.73 | 19.71 | 18.38 |
| Pinball, scarcity, recent | 29.50 | 28.49 | 27.60 | 32.18 | 28.91 |
| Bias, tight | -14.0 | -9.4 | -7.9 | -21.7 | -14.4 |
| Bias, tight, recent | -17.3 | -16.2 | -13.3 | -48.2 | -28.8 |
| Bias, scarcity, recent | -62.0 | -58.3 | -54.3 | -92.6 | -70.0 |
| Bias, 2nd jump day, recent | -6.9 | -7.3 | -4.1 | -25.6 | -16.7 |
| Coverage 5-95, all | 0.90 | 0.89 | 0.89 | 0.87 | 0.87 |
| Coverage 5-95, tight | 0.86 | 0.85 | 0.86 | 0.82 | 0.78 |

- **P92 failed on size.** C1a is 4.5 % better than t0 alone (p < 0.001),
  just under the predicted 5 to 10 %. The bias on tight hours is a third
  smaller.
- **P93 failed on size.** The path and the weight make the bias on tight
  hours 16 % smaller, not 20 %. Scarcity pinball is 1.7 % better
  (p < 0.001), overall pinball is equal.
- **P94 failed, in the good direction.** C1b is 13.3 % better than B3 overall
  (p < 0.001) and 9.0 % better on scarcity hours (p = 0.007). The prediction
  was within 3 %.

Reading:

1. t0 zero-shot alone beats the fuel-scaled networks by 9 % overall, in
   every year. Its coverage is close to nominal without recalibration.
2. The offset network adds 4.5 % overall and 9 % on scarcity hours, with no
   fuel prices.
3. The path and the weight help where they are meant to and cost nothing
   elsewhere. The gain is smaller than on the networks, because t0 leaves
   less bias on tight hours to remove.
4. Scarcity hours stay under-forecast: -54 EUR/MWh recently.

Caveats:

- t0 was pretrained on data we do not know. If German prices of these years
  were part of it, the backtest flatters t0. The live log since 2026-09-24
  is the clean test.
- Wind and solar over the horizon come from the TSO forecast, published
  after the gate, for every arm.
- One arm takes 8 minutes on 32 vCPU, against 40 to 70 for a network arm.

### Two checks on block C (2026-12-11)

**After the weights were pinned.** The t0 weights are those of 2026-09-24, so
no price after that day can be in the pretraining. On the 75 days from
2026-09-25 to 2026-12-08:

| | C0 | C1a | C1b | B0 | B3 |
|---|---|---|---|---|---|
| Pinball, all | 7.85 | 7.53 | 7.40 | 8.85 | 8.36 |
| Bias, tight (199 h) | -35.4 | -33.4 | -25.9 | -79.3 | -41.4 |
| Pinball, scarcity (62 h) | 52.7 | 51.9 | 49.1 | 58.4 | 46.2 |
| Coverage 5-95, all | 0.91 | 0.90 | 0.90 | 0.82 | 0.82 |

C0 is 11.2 % better than B0 (p = 0.09) and C1b 11.5 % better than B3
(p = 0.04). Before the pin the two gaps are 9.2 % and 13.4 %. The lead does
not shrink after the pin. On the 62 scarcity hours B3 is ahead of C1b. The
rows the production run logged each morning, made with the own renewables
forecast, score 2.4 % worse than C0 on the same 69 days (p = 0.17).

**Own wind and solar forecast.** 389 days, 2025-09-01 to 2026-09-24, where
the own forecast is stored. G arms use it over the horizon and as the
network input for these days; the training rows before 2025-09 stay on the
TSO forecast. B0 and B3 keep the TSO forecast.

| | C0 | G0 | C1a | G1a | C1b | G1b | B0 | B3 |
|---|---|---|---|---|---|---|---|---|
| Pinball, all | 4.36 | 4.62 | 4.16 | 4.42 | 4.16 | 4.42 | 4.61 | 4.55 |
| Pinball, tight | 12.24 | 12.66 | 11.69 | 11.99 | 11.59 | 11.85 | 13.09 | 12.24 |
| Pinball, scarcity | 23.59 | 24.81 | 22.53 | 22.92 | 22.11 | 22.45 | 25.87 | 24.62 |
| Bias, tight | -8.8 | -13.8 | -8.2 | -12.9 | -7.7 | -11.8 | -33.4 | -23.7 |
| Coverage 5-95, all | 0.89 | 0.86 | 0.87 | 0.85 | 0.88 | 0.86 | 0.86 | 0.86 |

The own forecast costs 6 % in every arm (p < 0.001). The offset network
keeps its 4.5 % over t0 alone. With the own forecast, t0 plus the offset
network is still 3 % ahead of B3 and 4 % ahead of B0 (not significant),
although both network arms use the post-gate TSO forecast here. The path and
the weight add nothing overall on this span and a little on tight and
scarcity hours.

Open: the same comparison against networks on the own forecast.

## Result: block D (2026-12-11)

354 days, 2025-10-01 to 2026-09-24, own renewables forecast over the horizon.
One seed for D1 and D1w (20261103), three stored seeds for the fine-tune with
all rows. D1 and D1w both have their best step at 2200, the reference seeds between
500 and 1200.

Raw percentiles:

| | Zero-shot | Zero-shot + offset (G1b) | All rows, 3 seeds | D1 | D1w | B3 |
|---|---|---|---|---|---|---|
| Pinball, all | 4.63 | 4.42 | 4.25 to 4.29 | 4.31 | 4.31 | 4.48 |
| Pinball, tight (378 h) | 12.43 | 11.66 | 10.74 to 10.98 | 10.75 | 10.98 | 11.96 |
| Pinball, scarcity (240 h) | 24.71 | 22.42 | 21.18 to 22.41 | 20.82 | 21.38 | 24.55 |
| Bias, tight | -12.7 | -10.9 | -10.4 to -15.0 | -9.5 | -11.0 | -22.2 |
| Coverage 5-95, all | 0.86 | 0.85 | 0.81 to 0.85 | 0.78 | 0.78 | 0.86 |
| Coverage 5-95, tight | 0.86 | 0.83 | 0.80 to 0.87 | 0.78 | 0.66 | 0.80 |

After the production recalibration (365-day window, each arm on its own
history):

| | Zero-shot | All rows, 3 seeds | D1 | D1w |
|---|---|---|---|---|
| Pinball, all | 4.59 | 4.21 to 4.27 | 4.23 | 4.23 |
| Pinball, tight | 12.27 | 10.55 to 10.78 | 10.33 | 10.47 |
| Pinball, scarcity | 24.36 | 20.80 to 21.75 | 19.50 | 19.98 |
| Bias, tight | -13.4 | -9.6 to -15.6 | -6.6 | -8.6 |
| Coverage 5-95, all | 0.87 | 0.88 | 0.88 | 0.88 |
| Coverage 5-95, tight | 0.85 | 0.86 to 0.88 | 0.84 | 0.79 |

Offset network on the fine-tune. It can only train on days the fine-tune has
not seen, so it is fitted inside 2025-09-01 to 2026-09-24 and tested on the
286 days from 2025-12-01, with weekly refits. The same short fit on
zero-shot t0 is the control. Raw percentiles:

| | Zero-shot | + offset | + path, weight | D1 | + offset | + path, weight |
|---|---|---|---|---|---|---|
| Pinball, all | 4.80 | 4.65 | 4.64 | 4.47 | 4.43 | 4.43 |
| Pinball, tight (267 h) | 11.81 | 11.26 | 11.19 | 10.02 | 10.00 | 10.11 |
| Pinball, scarcity (174 h) | 26.75 | 24.33 | 23.94 | 21.79 | 21.67 | 21.68 |
| Coverage 5-95, all | 0.85 | 0.87 | 0.87 | 0.77 | 0.80 | 0.80 |

- **P95 holds.** Raw, D1 is 1.0 % worse than the mean of the three seeds with
  all rows (0.4 to 1.5 % per seed, p between 0.30 and 0.78). After
  recalibration the gap is zero (-0.9 to +0.3 %). The gas and carbon rows are
  not needed.
- **P96 holds on size.** D1 is 2.5 % better than zero-shot plus the offset
  network (p = 0.17) and 6.9 % better than zero-shot (p = 0.001). On the
  286-day span D1 is 3.8 % better than zero-shot plus offset (p = 0.05).
- **P97 fails.** The weight leaves the overall score unchanged (+0.03 %),
  makes the tight-hour bias 15 % larger and narrows the band on tight hours.
  D1w is dropped.
- **P98 holds.** The offset network adds 0.8 to 0.9 % on D1 (p above 0.2),
  against 3.1 to 3.2 % on zero-shot with the same short fit. Most of its gain
  on D1 is a wider band, which the recalibration gives as well.
- D1 raw is too narrow (coverage 0.78). The recalibration brings it to 0.88.
- On tight and scarcity hours D1 is level with or ahead of every other arm,
  raw and recalibrated.

Decision: the candidate is t0 fine-tuned without fuel rows, followed by the
production recalibration, with no offset network. Limits: one seed, and the
comparison against the networks uses their post-gate TSO forecast.

## Result: block E (2026-12-09)

Replay of the stored raw percentiles through the recalibration. It reproduces
the logged output to 0.0002 EUR on 4,680 live hours and on the replay year.
Scripts and tables: `_scratch/rework_E/` (local).

**P88 failed. P89 failed.** Live scarcity hours, 61 hours on 13 days:

| | Band width 5-95 / median | Coverage 5-95 | 99 % level above twice the price |
|---|---|---|---|
| Raw networks | 2.26 | 0.79 | 0.53 |
| Today | 2.80 | 0.93 | 0.75 |
| E1, cap 1.5 | 2.52 | 0.93 | 0.71 |
| E1, cap 1.25 | 2.29 | 0.93 | 0.64 |
| E2 | 2.80 | 0.93 | 0.67 |

- P88 asked for a width under 1.5 with E1. It is 2.52. A cap tied to the raw
  gaps cannot go below the raw width, and the raw width is already 2.26.
- P89 asked for E2 within 0.2 of E1. E2 moves only the 99 % level, so the
  5-95 band stays at 2.80.

What the replay showed instead:

1. **The blow-up is mostly in the raw networks.** They supply 81 % of the
   final width on live scarcity hours. On 12-03 the raw 99 % level is at the
   4,000 clip; on 12-04 the raw 95 % level is too.
2. **The recalibration is correcting a low median.** Over the live year 3.5 %
   of prices lay above the raw 99 % level, and the published median is the
   raw 64th percentile. That shift moves the whole upper half into the steep
   part of the raw distribution: it widens the 25-90 range, not the top.
3. **Editions matter.** 9 of 73 scored live days had no forecast from the
   morning run and published the evening edition, among them 12-04, which
   supplies 13 of the 61 scarcity hours. On days with a morning run the width
   is 1.72 today and 1.45 with E1 at cap 1.5.
4. **Cost of E1 at cap 1.5 on the replay year**: pinball +0.08 %, coverage
   unchanged. E2 and its variants push the share of prices above the 99 %
   level from 1.2 % to 2.5 % or more.
5. The live recalibration history matches the replay year on 15.5 % of hours.
   Checked the same day: this is by design and does not matter. The history
   before 2026-07-27 is a 16-network backtest, the last 55 days are the
   production-path replay, and those 55 days match the replay year exactly.
   With the replay year as history the live pinball moves by under 1 %.
   Scripts and tables: `_scratch/live_vs_replay/` (local).

Reading: the bands follow from the level error and from the raw tails. Blocks
A and B address both. A cap is at most a guard rail.
