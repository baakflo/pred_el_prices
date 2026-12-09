---
target: homepage, mobile-first
total_score: 26
max_score: 40
na_heuristics: 
p0_count: 2
p1_count: 3
timestamp: 2026-09-28T10-47-51Z
slug: src-pages-lang-index-astro
---
Method: dual-agent (A: design review, opus · B: detector + headless-Edge measurements, sonnet) + separate bilingual copy review (opus)

## Design Health Score
| # | Heuristic | Score | Key Issue |
|---|---|---|---|
| 1 | Visibility of System Status | 3 | Delivery day/generated/edition badges good; hero auto-rotates Forecast→History every 15 s with no cue |
| 2 | Match System / Real World | 2 | €/MWh only; "range 50·80·90·98%", MAE, pinball, LEAR in hero with no gloss |
| 3 | User Control and Freedom | 2 | The chart is taken away from a passive reader after 15 s |
| 4 | Consistency and Standards | 3 | Three toggle idioms stacked in the hero (underline tabs, segmented, checkboxes) |
| 5 | Error Prevention | 3 | Read-only surface; stale/unavailable states exist |
| 6 | Recognition Rather Than Recall | 2 | LEAR/JSU/pinball used in hero, explained two screens down; "ACTUAL" in legend on a future day |
| 7 | Flexibility and Efficiency | 3 | 15-min view, day detail, keyboard stepping, sr tables |
| 8 | Aesthetic and Minimalist Design | 3 | Beautiful palette; ~340 px of text + chrome above the chart on mobile |
| 9 | Error Recovery | 3 | Data-gap messaging exists |
| 10 | Help and Documentation | 2 | No inline "how to read this chart" |
| **Total** | | **26/40** | **Acceptable (upper end)** |

## Design Specificity Verdict
Authored, not generic: "p." mark, Plex Sans + JetBrains Mono, warm red neutrals, circuit-trace background, 4-band fan chart, pipeline replay, "what else was tried" receipts. But it's pitched at peers (lab-notebook register, uppercase mono micro-labels everywhere), not the LinkedIn audience. Detector: 0 findings across src/pages, src/layouts, src/components (verified .astro is scanned). No overlay (no persistent browser available).

## Priority Issues
- [P0] Hero auto-rotates to the History stat block after 15 s (live-charts.ts setupCycle ~1274-1389); stage height animates and content jumps. Measured: at 390x844 the first chart visible is the history MAE chart after 46-56 words. Fix: remove the rotation, land on Forecast, move History to its own section below.
- [P0/P1] Chart starts at y=434 px on 390x844 (EN and DE); ~40% of the first screen is H1 (3-4 lines), tabs, 3 metadata lines, badge, hourly/15-min toggle. Fix: shorter H1, one meta line under the chart, toggles below the chart, taller chart (~55% vh). Target chart top ≤180 px.
- [P1] Launch-blocking copy facts: "Since 1 October 2026" / "Seit dem 1. Oktober 2026" (site.ts:38/231) and past-tense LEAR handover (site.ts:482/554) before 1 Oct; EN "12:00 CET auction" wrong in summer (live-charts.ts:146); LEAR "best overall" MAE 15.2 (backtest) next to networks ≈17 (replay) invites a wrong comparison.
- [P1] Non-expert can't read the chart: no plain-language takeaway (cheapest/priciest hours), band legend is jargon, no ct/kWh. Fix: data-driven one-liner above the chart, direct band labels.
- [P1] No og:image; twitter:card=summary (BaseLayout.astro:48-59) — LinkedIn preview is a bare text card.
- [P2] German copy: calques and term clashes (Nachlauf→Nachrechnung, "neu kalibriert" for refit, "breite Ränder"→"schwere Ränder", "Chance über", "Naive" as noun, "Auktion wird geräumt", CEST/CET and "14–15h" in DE UI, no NBSP before %/€/MWh). Full table in session.
- [P2] 18 true tap targets <44 px (tabs 27 px, toggles 22 px, theme 32 px); mobile pipeline figure looks clipped with no swipe cue; dark secondary text ~4.3:1.

## Persona Red Flags
- Jordan: "likely ranges" but no band says which is likely; LEAR/Chance above/evening edition unexplained; €/MWh only.
- Casey: chart cut at fold in LinkedIn in-app browser; chart turns into a stat table after 15 s; page jumps; small targets; pipeline looks broken.
- Riley: "Since 1 October" predates reality; 30 vs 51 vs 60 days unexplained; "ACTUAL" on a future day; LEAR 15.2 vs networks 17.

## Minor Observations
H1 widow on desktop (text-wrap: balance); uppercase mono labels at 0.66-0.72rem everywhere; hyperparameter line should sit behind a disclosure; ending has no CTA ("updates daily ~23:50", follow, contact); DE aria-label "Legal" untranslated; CO2→CO₂.

## Questions to Consider
- Why is the most useful fact (when tomorrow is cheap vs expensive) never written in words?
- Who is the hero for: the 4-second recruiter or the 4-minute trader?
- Why are the receipts, the most distinctive idea, the last thing anyone reaches?
