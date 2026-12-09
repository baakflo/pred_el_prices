---
target: the website homepage
total_score: 25
max_score: 40
na_heuristics: 
p0_count: 0
p1_count: 2
timestamp: 2026-08-20T14-34-57Z
slug: src-pages-lang-index-astro
---
Method: dual-agent (A: a75b2e52543cd75a4 · B: a7ca27356caa0a09f)

Target: src/pages/[lang]/index.astro (localized homepage, /en/ and /de/)
Surface mode: Persuade/Read hybrid, leaning Read (daily-return value is checking tomorrow's prices + accuracy; first-visit value is trust-building).
Browser evidence: no browser automation tool exposed this session — Assessment A was source-based; detector CLI ran (src scan full-fidelity, dist scan degraded regex fallback).

## Design Health Score

| # | Heuristic | Score | Key Issue |
|---|-----------|-------|-----------|
| 1 | Visibility of System Status | 2 | `generated_utc` fetched but never rendered; no freshness signal |
| 2 | Match System / Real World | 2 | Chart axis is UTC-only for a CET/CEST German-market audience |
| 3 | User Control and Freedom | 3 | Pipeline stages select on `pointerenter` (hover churn) |
| 4 | Consistency and Standards | 3 | Untranslated fragments on /de/ (ThemeToggle aria-label, meta title, footer context) |
| 5 | Error Prevention | 2 | No stale-data guard when the daily bot push fails |
| 6 | Recognition Rather Than Recall | 3 | Model section asks reader to hold 247/391/175 + four rMAE values across two visualizations |
| 7 | Flexibility and Efficiency | 2 | `/data/latest.json` & `history.json` publicly served but never linked; no deep-linkable state |
| 8 | Aesthetic and Minimalist Design | 4 | Genuinely excellent; every element domain-meaningful |
| 9 | Error Recovery | 1 | "DATA UNAVAILABLE" — bare mono line, no explanation, no next step |
| 10 | Help and Documentation | 3 | Page is its own documentation; MAE/rMAE undefined at point of use in live section |
| **Total** | | **25/40** | **Acceptable** |

## Design Specificity Verdict

LLM assessment: authored for this product end-to-end — a rare top-grade pass. The background is literally a stepped day-ahead price curve, the 404 is "Out of sample," the results cards publish refuted pre-registered hypotheses, and the model explainer uses real per-hour LASSO sparsity counts. Not reskinnable for another product without rewriting everything.

Deterministic scan: 2 findings total. (1) `layout-transition` warning at src/scripts/model-viz.css:123 — `.mv-bar { transition: width }` with JS assigning percentage widths at runtime (model-viz.ts:119,132); confirmed real, caught by the detector and missed by the LLM review. (2) `flat-type-hierarchy` on dist/en/index.html (sizes 10.4–16px) — low confidence: produced by the degraded regex fallback (HTML parser deps unavailable), sizes likely belong to disjoint components (mono micro-labels vs body copy); did not reproduce in the parser-backed src scan. Contrast checks were NOT evaluated in the dist scan (degraded), so absence of contrast findings is not a clean bill of health.

Visual overlays: not available — no browser automation tool exposed; no user-visible overlay exists. Fallback signal: CLI-only evidence.

## Overall Impression

A genuinely distinctive, epistemically honest forecasting site with an instrument-panel typographic voice and resilience engineering (no-JS gates, reduced-motion, theme-reactive canvases) that most launches never reach. The gap: the honesty that is the brand isn't yet enforced where it counts — the forecast's freshness is invisible, the hero overclaims "probabilistic," and the chart speaks UTC to a Berlin-time audience. Biggest opportunity: make trust signals (generated-at, staleness, local time, accuracy-at-a-glance) first-class before launch week.

## What's Working

1. Domain authorship end-to-end — background price curve, "Out of sample" 404, "Two ideas, honestly buried" refuted-hypotheses card, real LASSO survival counts. The design language IS the subject matter; memorable and credible simultaneously.
2. Resilience engineering as design — `@media (scripting: enabled)` gate so scroll-reveal content never hides without JS; `prefers-reduced-motion` respected; no-FOUC theme bootstrap; MutationObserver-driven canvas re-theme; missing-`actual` gap handling in the stepped line.
3. Typographic voice — mono-uppercase-tracked label system (eyebrows, numbered sections 01–04, chart labels) + fluid clamp() scale = coherent instrument-panel register that fits a forecasting product exactly.

## Priority Issues

1. **[P1] No freshness/staleness signaling.** `generated_utc` is parsed but never displayed; nothing compares `delivery_day` to today. When the bot push fails (it already has once — commit "Restore accuracy history lost in the 2026-08-17 bot push"), yesterday's forecast renders as if current. Fix: render "generated HH:MM UTC" in the live header; in live-charts.ts compare `delivery_day` to now and show a styled "stale — last forecast for {date}" badge. Command: /impeccable harden
2. **[P1] "Probabilistic" claim vs point-forecast reality.** Hero, meta description, and DE copy lead with "Probabilistic day-ahead price forecasting," but the shipped chart is a point forecast and the site's own card calls probabilistic models future work. Overclaiming poisons the trust the rest of the page earns. Fix: reword hero/meta to what's live, or ship interval bands first. Command: /impeccable clarify
3. **[P2] UTC-only time axis for a CET-market audience.** live-charts.ts labels "0/6/12/18/24 UTC", tooltips "07–08h UTC". German delivery hours are defined in local time; peaks appear shifted 1–2h; actively misleading on /de/. Fix: render axis in Europe/Berlin via Intl.DateTimeFormat, UTC optionally in tooltip. Command: /impeccable harden
4. **[P2] Chart data has no non-visual or keyboard path.** Both canvases are `role="img"` with one-sentence labels; tooltips `aria-hidden` and pointer-only. Screen-reader users get zero numbers; keyboard users can't inspect any hour. Fix: visually-hidden table or text summary (min/max/peak hour/mean) from the same payload; optionally arrow-key hour stepping with a live region. Command: /impeccable harden
5. **[P3] Error state is a dead end.** "DATA UNAVAILABLE" explains nothing. Fix: one sentence ("The daily data push hasn't arrived yet — forecasts publish before 12:00 CET") + link to repo/data. Command: /impeccable clarify

## Persona Red Flags

**Alex (power user):** can't find when the forecast was generated; no link to /data/latest.json or history.json despite being publicly served; no per-hour numeric table; 30-day MAE has no naive-baseline companion in the live section; selected pipeline stage/hour not deep-linkable.

**Sam (accessibility):** both canvases opaque to AT — 24 hourly prices + 60 MAE values unreachable; tooltips aria-hidden, pointer-only; ThemeToggle announces English on /de/; pipeline stages flip on `pointerenter`, churning the detail panel under a magnifier user; fan-in "line thickness = surviving weights" encoding has no textual equivalent.

**Casey (distracted mobile):** tap pins the tooltip, dismissal requires tapping outside the canvas (undiscoverable); horizontal exploratory swipes fight `touch-action: pan-y` scrolling; 0.3em-tracked uppercase mono microcopy at legibility floor on small screens; 5-stage pipeline flow with "→" arrows wraps into an ambiguous stack on narrow viewports.

## Cognitive Load

Failed: ≤4 options per decision point (model-arch offers 24 selectable hour nodes; pipeline offers 5 stages — both mitigated by default selections); working memory (section 04: 247/391/175 features + four rMAE values across two stacked visualizations, not cross-referenced visually). Verdict: moderate — low for the casual scroller, moderate-to-high in the model section.

## Emotional Journey

Peak: the honest-science moment ("Two ideas, honestly buried") — a distinctive trust peak. End: quiet About + disclaimer close — appropriate. Valleys: (1) data-fetch failure collapses the product's whole point to a cold mono line at the highest-stakes moment; (2) probabilistic-claim vs point-forecast mismatch noticeable within one scroll; (3) accuracy reassurance sits below the forecast with no inline "how good is this usually?" cue.

## Minor Observations

- Detector: `.mv-bar` width transition (model-viz.css:123) animates a layout property — swap to transform scaleX or accept the cost knowingly.
- DE page `<title>` and footer context "DE-LU · DAY-AHEAD" stay English (BaseLayout.astro hardcodes the default); costs German SEO at launch.
- Main chart draws no emphasized zero line — negative-price days (common in DE-LU) only detectable via tick labels.
- History strip claims "last 60 days" but renders whatever history.json holds; if backfill shortens it, the label lies silently.
- No persistent nav to sections 02–04 despite the numbered-section conceit inviting one.
- 404 is English-only (documented Worker constraint) — acceptable; copy is a delight.
- Flat-type-hierarchy detector finding on dist: likely false positive (degraded regex mode, disjoint components).

## Questions to Consider

1. Who is the daily-return user? The most important number — tomorrow's peak price and its hour — is never stated in text; should the live section lead with a one-line headline the way a weather site leads with tomorrow's high?
2. Is honesty the brand, or just the content? If it's the brand, the unrendered `generated_utc` and the "probabilistic" overclaim are brand violations — launch blockers, not polish.
3. Did UTC purity (an engineering value) leak into the presentation layer, where the user's correct frame is Berlin time?
