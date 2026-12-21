/*
 * LIVE section (#live-root), the page hero: stepped hourly day-ahead
 * prices (forecast in accent, actuals in viz-blue) for the latest forecast
 * day PLUS the most recent scored day (usually today, provisional at 22/24
 * hours until the post-auction refresh) — so forecast-vs-actual is always
 * on screen. The hero reads top-down: a one-line takeaway (cheapest and
 * priciest hours), reading-critical badges only, the chart, the legend, a
 * quiet meta line (day · market · generated, informational badges, the
 * auction countdown) and one options row. The 60-day record lives in its
 * own section (#track → #live-history-root): the MAE strip next to a slot
 * that cycles through the scored days' full curves; selecting a bar pins
 * its day. Vanilla TS, no framework
 * islands — mounted from the page's hoisted script on astro:page-load,
 * data fetched at runtime from /data/latest.json and /data/history.json.
 *
 * Data contract v2 (go-live 2026-10-01): when latest.json carries
 * `schema: 2` + model blocks, the hero becomes a fan for the delivery day
 * (buildFanHero: 1–99 / 5–95 / 10–90 / 25–75 % bands, median, actual,
 * hourly ⇄ 15-min toggle). Up to three model blocks share one shape —
 * `mix`, `nets`, `t0` — and the day's `primary` names the default model.
 * One fan at a time: a segmented switch [mix | networks | t0] (only the
 * models the day carries; hidden when there is just one) picks the model
 * whose full fan is drawn. The choice is one visitor preference shared by
 * the hero, the history day detail and the scorecard (MAE bars, their
 * tooltips, the summary's range scores), all updating live; a day without
 * the chosen model falls back to its default fan, and shows an empty bar
 * slot in the strip. LEAR's top-level v1 fields are no longer drawn once
 * any model block exists; without those keys everything renders as v1.
 *
 * House canvas conventions (see ../../WAIFM/src/scripts/viz-core.ts):
 *  - devicePixelRatio-aware sizing via ResizeObserver (fitCanvas),
 *  - colors resolved from CSS custom properties on every draw, re-drawn on
 *    theme flips via one MutationObserver on html[data-theme],
 *  - charts are static apart from the hero fan's one-off draw-on reveal
 *    (a short rAF run on first paint, skipped under reduced motion);
 *    tooltips reposition without transitions,
 *  - DOM tooltips: surface bg, border, mono numbers, aria-hidden.
 */

import { liveLabels, siteConfig, type Lang } from "../content/site";

interface HourPoint {
  t: string;
  forecast: number;
  actual: number | null;
}

interface LatestPayload {
  generated_utc: string | null;
  delivery_day: string;
  model: string;
  note: string;
  /* Honesty flags published since 2026-08-27; absent in older payloads. */
  pre_gate?: boolean;
  weather_vintage?: string;
  /* Per-day files only: the weekly naive's MAE (see HistoryDay). */
  naive_mae?: number;
  /* Published since 2026-08-31: the evening edition (built the night
     before from the 12Z run + load surrogate, replaced by the morning
     run) and the load-surrogate fallback (ENTSO-E outage). */
  evening?: boolean;
  load_surrogate?: boolean;
  /* v1 forecast (LEAR). Since v2 it still ships but is only drawn when no
     model block exists (old or half-migrated payloads). */
  hours: HourPoint[];
  /* Data contract v2 (go-live 2026-10-01, research repo
     docs/production_v2.md): the networks' percentiles. Absent or
     schema < 2 → the v1 LEAR-only view renders. `sample` marks the
     design-review data built by scripts/make-sample-data.py. */
  schema?: number;
  sample?: boolean;
  levels?: number[];
  nets?: NetsLatest;
  /* Since 2026-10: t0-beta (zero-shot foundation model) and the
     equal-weight mix of networks + t0, same shape as `nets`. `primary`
     names the headline model; `primary_fallback` the intended headline
     that was missing that day. All optional. */
  t0?: NetsLatest;
  mix?: NetsLatest;
  primary?: ModelKey;
  primary_fallback?: ModelKey;
}

/** The forecast models a day can carry, in display order. */
type ModelKey = "mix" | "nets" | "t0";
const MODEL_KEYS: ModelKey[] = ["mix", "nets", "t0"];
/** First delivery day of the per-model MAE comparison: the networks ran
    with a broken fuel input (EUA = 0) before it. */
const COMPARE_FROM = "2026-10-17";
/** First delivery day whose `nets` block carries the fine-tuned t0 alone
    (the producer's --t0ft-from cut-over); earlier days hold the networks
    or, from 2026-11-12, their mix with t0. */
const T0FT_FROM = "2026-12-13";

/** One delivery hour or quarter-hour: percentiles `q` at `levels`. */
interface FanPoint {
  t: string;
  q: number[];
  actual: number | null;
}

interface NetsLatest {
  model: string;
  trained_through?: string;
  /* Produced after the fact by the production code (gate-available
     inputs only), not published live — the pre-go-live replay days. */
  replay?: boolean;
  hours: FanPoint[];
  quarters?: FanPoint[];
  /* per-model provenance flags (the block's own edition) */
  generated_utc?: string;
  evening?: boolean;
  load_surrogate?: boolean;
  /* mix only: its two halves came from different runs */
  mixed_editions?: boolean;
  nets_generated_utc?: string;
  t0_generated_utc?: string;
  /* quarters repeat the hourly value (no 15-minute shape for the day) */
  flat_quarters?: boolean;
}

/** Per-day model score (history v2); days before go-live have none. */
interface NetsDay {
  mae: number;
  pinball?: number;
  cov80?: number;
  /* share of hours inside [q01, q99] — added by the producer later */
  cov98?: number;
  mae_qh?: number;
  pinball_qh?: number;
  replay?: boolean;
  evening?: boolean;
  load_surrogate?: boolean;
  mixed_editions?: boolean;
  hours?: { t: string; q10: number; q50: number; q90: number; actual: number | null }[];
}

/** A fan-chart row: `qs` are the percentiles the chart's FanSpec names. */
interface FanRow {
  t: string;
  ms: number;
  /** Span in ms — 1 h or 15 min. */
  dur: number;
  qs: number[];
  actual: number | null;
}

interface FanSpec {
  /** Column labels for `qs` (screen-reader table). */
  qLabels: string[];
  /** Index into `qs` of the median. */
  med: number;
  /** Bands, outermost first: indices into `qs`, color token, label. */
  bands: { lo: number; hi: number; token: string; label: string; range: number }[];
}

interface HistoryDay {
  day: string;
  mae: number;
  /* MAE of the weekly naive (the price of the same hour a week before) on
     the day's cleared hours: the reference for rMAE. Absent on files
     written before it was published. */
  naive_mae?: number;
  /* Scored-hour count of a provisionally scored day (published since
     2026-08-28): under UTC delivery blocks the current day's last 1-2
     hours clear only in today's 12:00 auction, so all morning it sits at
     22/24 scored hours. Absent = fully scored. */
  partial?: number;
  /* Post-gate reconstruction (backfilled 2026-08-28): the curve was
     computed from archived inputs after the auction, not published
     pre-gate by the live workflow. Rendered in viz-orange with its own
     legend, and kept out of the headline 30-day mean. */
  post_gate?: boolean;
  /* The standing forecast was the evening edition / used the load
     surrogate (published since 2026-08-31). Both are honest pre-gate
     forecasts with measured extra cost — shown normally, labeled in
     tooltips, and kept out of the headline 30-day mean. */
  evening?: boolean;
  load_surrogate?: boolean;
  /* Full curve, published since 2026-08-27; absent for days scored before. */
  hours?: HourPoint[];
  /* v2: each model's score for this day (v1 fields above stay LEAR's and
     are no longer drawn in the v2 views). */
  nets?: NetsDay;
  t0?: NetsDay;
  mix?: NetsDay;
  primary?: ModelKey;
  primary_fallback?: ModelKey;
}

/** One day's worth of hours in the price chart; segments need not be adjacent. */
interface DaySegment {
  day: string;
  hours: HourPoint[];
}

/* The few strings that are NOT in liveLabels — hardcoded en/de per spec. */
const EXTRA = {
  en: {
    badge: "backtest preview",
    unavailable: "data unavailable",
    unavailableNote:
      "No data yet today. A new forecast appears every morning before the 12:00 auction (Berlin time).",
    unavailableLink: "Check the pipeline repository",
    generated: "generated",
    staleBadge: "stale forecast",
    staleNote: "No update yet today. Showing the most recent forecast.",
    postGateBadge: "after auction gate",
    badge12z: "older weather run",
    eveningBadge: "evening edition",
    noteEvening:
      "Published the evening before, from the midday weather run and our own demand estimate. The morning forecast replaces it. On past days this cost about 0.4\u00a0€/MWh of accuracy.",
    surrogateBadge: "load surrogate",
    noteSurrogate:
      "The official load forecast was late; our own estimate stood in. On past days this cost about 0.3\u00a0€/MWh of accuracy.",
    eveningLegend: "evening edition",
    surrogateLegend: "load surrogate",
    noteGateMissed: "Generated after the auction gate closed. Not comparable to regular days.",
    noteRes12:
      "Uses the 12-hour-older weather run; the morning run was late. On past days this cost about 0.2\u00a0€/MWh of accuracy.",
    // --- hero: takeaway, meta line, auction countdown, ct/kWh ---
    market: "Germany & Luxembourg",
    cheapest: "Cheapest around {h} ({v})",
    belowZero: "Below zero around {h} ({v})",
    priciest: "priciest around {h} ({v})",
    auctionIn: "Auction closes in {t}",
    auctionClosed: "Auction closed, results due around 12:45",
    actualsIn: "Actual prices are in",
    actualsNext: "Auction cleared; actual prices come with the next update",
    hr: "h",
    min: "min",
    ctKwh: "≈ {v} ct/kWh wholesale",
    ctNote: "10\u00a0€/MWh = 1 ct/kWh",
    likely: "80% range",
    otherRanges: "ranges",
    mean30: "30-day mean",
    provisional: "provisional",
    mainAria: "Hourly forecast and actual prices in euro per megawatt hour, latest and last scored day. Table follows.",
    dayAria: "Hourly price forecast and actual prices in euro per megawatt hour for one day. Table follows.",
    histAria: "Daily mean absolute error, last 60 days. Select a day for details. Table follows.",
    postGateLegend: "calculated after gate closed",
    noCurve: "no stored curve for this day",
    unpin: "unpin",
    mainTable: "Hourly day-ahead prices in euro per megawatt hour",
    histTable: "Daily mean absolute error in euro per megawatt hour",
    colHour: "hour",
    colDay: "day",
    // --- v2: model fans (mix, networks, t0) ---
    sampleBadge: "sample data",
    sampleNote:
      "Design preview. Network percentiles from a 60-day replay; the 15-minute ranges are synthetic.",
    fanAria:
      "Price forecast in euro per megawatt hour: median and 50, 80, 90 and 98 percent ranges of the selected model, and the actual price. Table follows.",
    slotFanAria: "One day's price forecast in euro per megawatt hour: median, ranges, actual price. Table follows.",
    fanTable: "Day-ahead price forecast percentiles in euro per megawatt hour",
    median: "median",
    rangeWord: "range",
    // the nets block carries the published forecast (networks, then their mix, now t0)
    models: { mix: "mix", nets: "forecast", t0: "t0" },
    // the nets block's name on days from T0FT_FROM on: the fine-tuned t0
    t0Live: "t0-beta",
    modelsAria: "Model shown",
    noModelDay: "no {m} forecast for this day",
    histAriaModel:
      "Daily mean absolute error of the {m} forecast, last 60 days. Select a day for details. Table follows.",
    hourly: "hourly",
    quarter: "15 min",
    resolution: "Time resolution",
    colTime: "time",
    beforeGoLive: "no model forecast for this day",
    histAriaV2:
      "Daily mean absolute error of the headline forecast, last 60 days. Select a day for details. Table follows.",
    histTableV2: "Daily mean absolute error per model, euro per megawatt hour",
    histAriaRel:
      "Daily error of the headline forecast relative to last week's prices (rMAE), last 60 days. Select a day for details. Table follows.",
    histTableRel: "Daily error relative to last week's prices (rMAE) per model; 1 is the level of last week's prices",
    naiveLine: "naive",
    headline: "headline",
    headlineBars: "headline forecast",
    since: "since",
    colHeadline: "headline",
    sumDays: "mean over {n} days where {all} ran normally",
    sumAll2: "both",
    sumAll3: "all three",
    sumDaysOne: "mean over {n} days with a regular forecast",
    sumReplayOf: "{r} of them replayed",
    sumHeadline: "headline forecast:",
    fallbackBadge: "{m} unavailable, showing {p}",
    fallbackNote: "No {m} forecast for this day, so the {p} forecast is shown instead.",
    mixedBadge: "mixed editions",
    mixedNote:
      "The mix averages two runs made at different times: networks {a}, t0 {b}. Both were published before the auction gate.",
    sumPinball: "pinball",
    sumPinballNote: "(range score, lower is better)",
    sumCov: "inside the 80% range",
    sumTarget: "target 80%",
    sumCov98: "inside the 98% range",
    sumTarget98: "target 98%",
    sumQh: "15-min MAE",
    // --- history day detail + replay provenance ---
    replayTag: "replayed",
    replayNote:
      "Replayed with the production code and pre-gate inputs; not published live. Live network forecasts since 27 September 2026.",
    replayLegend: "replayed, before go-live",
    viewOverview: "overview",
    viewDay: "day detail",
    viewAria: "History view",
    prevDay: "previous day",
    nextDay: "next day",
    openDay: "full view",
    loading: "loading…",
    reducedNote: "Full percentile file missing. Showing the ranges stored in the history.",
    dayScores: "MAE {list}\u00a0€/MWh",
    // --- chart options ---
    probToggle: "Chance above",
    probInput: "Price threshold in euro per megawatt hour",
    probTable: "Chance that the price is above {x}\u00a0€/MWh",
    probCol: "chance",
    probKey: "From the forecast percentiles. Dot: the actual price was above.",
  },
  de: {
    badge: "Backtest-Vorschau",
    unavailable: "Daten nicht verfügbar",
    unavailableNote:
      "Noch keine Daten für heute. Eine neue Prognose erscheint jeden Morgen vor der Auktion um 12:00 Uhr (deutsche Zeit).",
    unavailableLink: "Pipeline-Repository prüfen",
    generated: "erstellt",
    staleBadge: "veraltete Prognose",
    staleNote: "Die heutige Aktualisierung fehlt noch. Angezeigt wird die letzte Prognose.",
    postGateBadge: "nach Auktionsschluss",
    badge12z: "älterer Modelllauf",
    eveningBadge: "Abendausgabe",
    noteEvening:
      "Am Vorabend veröffentlicht, mit dem 12-UTC-Lauf des Wettermodells und eigener Lastschätzung. Die Morgenprognose ersetzt sie. Im Mittel lag der Fehler dadurch um etwa 0,4\u00a0€/MWh höher.",
    surrogateBadge: "Ersatz-Lastprognose",
    noteSurrogate:
      "Die offizielle Lastprognose kam zu spät, stattdessen wurde eine eigene Schätzung verwendet. Im Mittel lag der Fehler dadurch um etwa 0,3\u00a0€/MWh höher.",
    eveningLegend: "Abendausgabe",
    surrogateLegend: "Ersatz-Lastprognose",
    noteGateMissed: "Erst nach Auktionsschluss erstellt. Nicht mit regulären Tagen vergleichbar.",
    noteRes12:
      "Mit dem 12 Stunden älteren Lauf des Wettermodells gerechnet, weil der Morgenlauf zu spät kam. Im Mittel lag der Fehler dadurch um etwa 0,2\u00a0€/MWh höher.",
    // --- Hero: Kernaussage, Metazeile, Auktions-Countdown, ct/kWh ---
    market: "Deutschland & Luxemburg",
    cheapest: "Am günstigsten gegen {h} ({v})",
    belowZero: "Unter null gegen {h} ({v})",
    priciest: "am teuersten gegen {h} ({v})",
    auctionIn: "Auktion schließt in {t}",
    auctionClosed: "Auktion geschlossen, Ergebnis gegen 12:45",
    actualsIn: "Die tatsächlichen Preise sind da",
    actualsNext: "Auktion abgeschlossen; die tatsächlichen Preise kommen mit dem nächsten Update",
    hr: "Std.",
    min: "Min.",
    ctKwh: "≈ {v} ct/kWh Großhandel",
    ctNote: "10\u00a0€/MWh = 1 ct/kWh",
    likely: "80-%-Spanne",
    otherRanges: "Spannen",
    mean30: "Ø 30 Tage",
    provisional: "vorläufig",
    mainAria: "Stündliche Prognose und Ist-Preise in Euro pro Megawattstunde, aktueller und letzter bewerteter Tag. Tabelle folgt.",
    dayAria: "Stündliche Preisprognose und Ist-Preise in Euro pro Megawattstunde für einen Tag. Tabelle folgt.",
    histAria: "Mittlerer absoluter Fehler pro Tag, letzte 60 Tage. Tag wählen für Details. Tabelle folgt.",
    postGateLegend: "nach Auktionsschluss berechnet",
    noCurve: "keine gespeicherte Kurve für diesen Tag",
    unpin: "Auswahl aufheben",
    mainTable: "Stündliche Day-Ahead-Preise in Euro pro Megawattstunde",
    histTable: "Mittlerer absoluter Fehler pro Tag in Euro pro Megawattstunde",
    colHour: "Stunde",
    colDay: "Tag",
    // --- v2: Fächer der Modelle (Mix, Netze, t0) ---
    sampleBadge: "Beispieldaten",
    sampleNote:
      "Design-Vorschau. Perzentile der Netze aus einer 60-tägigen Nachrechnung, die 15-Minuten-Spannen sind synthetisch.",
    fanAria:
      "Preisprognose in Euro pro Megawattstunde: Median und 50-, 80-, 90- und 98-Prozent-Spannen des gewählten Modells, dazu der Ist-Preis. Tabelle folgt.",
    slotFanAria: "Preisprognose eines Tages in Euro pro Megawattstunde: Median, Spannen, Ist-Preis. Tabelle folgt.",
    fanTable: "Perzentile der Day-Ahead-Preisprognose in Euro pro Megawattstunde",
    median: "Median",
    rangeWord: "Spanne",
    models: { mix: "Mix", nets: "Prognose", t0: "t0" },
    t0Live: "t0-beta",
    modelsAria: "Gezeigtes Modell",
    noModelDay: "keine {m}-Prognose für diesen Tag",
    histAriaModel:
      "Mittlerer absoluter Fehler der {m}-Prognose pro Tag, letzte 60 Tage. Tag wählen für Details. Tabelle folgt.",
    hourly: "stündlich",
    quarter: "15 Min.",
    resolution: "Zeitauflösung",
    colTime: "Zeit",
    beforeGoLive: "keine Modellprognose für diesen Tag",
    histAriaV2:
      "Mittlerer absoluter Fehler der Hauptprognose pro Tag, letzte 60 Tage. Tag wählen für Details. Tabelle folgt.",
    histTableV2: "Mittlerer absoluter Fehler pro Tag und Modell, Euro pro Megawattstunde",
    histAriaRel:
      "Täglicher Fehler der Hauptprognose relativ zur Vorwochen-Prognose (rMAE), letzte 60 Tage. Tag auswählen für Details. Tabelle folgt.",
    histTableRel: "Täglicher Fehler relativ zur Vorwochen-Prognose (rMAE) pro Modell; 1 ist das Niveau der Vorwoche",
    naiveLine: "naiv",
    headline: "Hauptprognose",
    headlineBars: "Hauptprognose",
    since: "seit",
    colHeadline: "Hauptprognose",
    sumDays: "Mittel über {n} Tage, an denen {all} regulär liefen",
    sumAll2: "beide",
    sumAll3: "alle drei",
    sumDaysOne: "Mittel über {n} Tage mit regulärer Prognose",
    sumReplayOf: "davon {r} nachgerechnet",
    sumHeadline: "Hauptprognose:",
    fallbackBadge: "{m} fehlt, gezeigt: {p}",
    fallbackNote: "Für diesen Tag gibt es keine {m}-Prognose. Gezeigt wird stattdessen: {p}.",
    mixedBadge: "gemischte Ausgaben",
    mixedNote:
      "Der Mix mittelt zwei Läufe von verschiedenen Zeitpunkten: Netze {a}, t0 {b}. Beide wurden vor Auktionsschluss veröffentlicht.",
    sumPinball: "Pinball",
    sumPinballNote: "(Spannen-Score, kleiner ist besser)",
    sumCov: "in der 80-%-Spanne",
    sumTarget: "Ziel 80 %",
    sumCov98: "in der 98-%-Spanne",
    sumTarget98: "Ziel 98 %",
    sumQh: "MAE 15 Min.",
    // --- Tagesdetail der Historie + Herkunft nachgerechneter Tage ---
    replayTag: "nachgerechnet",
    replayNote:
      "Mit dem Produktionscode und Eingaben vor Auktionsschluss nachgerechnet, nicht live veröffentlicht. Live-Prognosen der Netze seit dem 27. September 2026.",
    replayLegend: "nachgerechnet (vor Livebetrieb)",
    viewOverview: "Überblick",
    viewDay: "Tagesdetail",
    viewAria: "Ansicht der Historie",
    prevDay: "Vortag",
    nextDay: "Folgetag",
    openDay: "Tagesansicht",
    loading: "wird geladen …",
    reducedNote: "Perzentil-Datei fehlt. Angezeigt werden die in der Historie gespeicherten Spannen.",
    dayScores: "MAE {list}\u00a0€/MWh",
    // --- Diagramm-Optionen ---
    probToggle: "Chance auf Preis über",
    probInput: "Preisschwelle in Euro pro Megawattstunde",
    probTable: "Wahrscheinlichkeit, dass der Preis über {x}\u00a0€/MWh liegt",
    probCol: "Wahrsch.",
    probKey: "Aus den Perzentilen der Prognose. Punkt: Der Ist-Preis lag darüber.",
  },
} as const;

/*
 * Per-visitor view preferences (models shown, exceedance strip, threshold).
 * localStorage can throw or be empty (private mode, blocked storage); the
 * charts then simply use the defaults.
 */
const PREF_PREFIX = "predict.";
function prefGet(key: string): string | null {
  try {
    return window.localStorage.getItem(PREF_PREFIX + key);
  } catch {
    return null;
  }
}
function prefSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(PREF_PREFIX + key, value);
  } catch {
    /* storage unavailable: the choice lasts for this page view only */
  }
}

/**
 * P(price > x) from percentiles `qs` at `levels` (in %, ascending), by
 * linear interpolation of the CDF between stored levels. Outside the
 * outermost levels nothing is extrapolated: the result is flagged as
 * below the lowest / above the highest tail probability instead.
 */
function exceedance(
  qs: number[],
  levels: number[],
  x: number,
): { p: number; clip: "lo" | "hi" | null } {
  const n = qs.length;
  if (x < qs[0]) return { p: 1 - levels[0] / 100, clip: "hi" };
  if (x >= qs[n - 1]) return { p: 1 - levels[n - 1] / 100, clip: "lo" };
  for (let i = 0; i < n - 1; i++) {
    if (x >= qs[i] && x < qs[i + 1]) {
      const span = qs[i + 1] - qs[i];
      const f = span > 0 ? (x - qs[i]) / span : 1;
      const cdf = (levels[i] + f * (levels[i + 1] - levels[i])) / 100;
      return { p: 1 - cdf, clip: null };
    }
  }
  return { p: 1 - levels[n - 1] / 100, clip: "lo" };
}

const MONO = '11px "JetBrains Mono Variable", "JetBrains Mono", monospace';
const HOUR_MS = 3_600_000;
const QUARTER_MS = 900_000;
const pad2 = (k: number): string => String(k).padStart(2, "0");
/** Percentile levels a fan can use (the v2 contract's `levels`). */
const FAN_LEVELS = [1, 5, 10, 25, 50, 75, 90, 95, 99];
/** Bands, outermost first: edges as levels, colour token, range in %. */
const FAN_BANDS = [
  { lo: 1, hi: 99, token: "--color-fan-98", range: 98 },
  { lo: 5, hi: 95, token: "--color-fan-outer", range: 90 },
  { lo: 10, hi: 90, token: "--color-fan-mid", range: 80 },
  { lo: 25, hi: 75, token: "--color-fan-inner", range: 50 },
];

/** Model blocks a day payload actually carries, in display order. */
function modelsOf(data: Partial<Record<ModelKey, { hours?: unknown[] } | undefined>>): ModelKey[] {
  return MODEL_KEYS.filter((k) => (data[k]?.hours?.length ?? 0) > 0);
}

/**
 * The headline model: the day's `primary` when its block is there, else
 * the networks (the long-standing headline), else whatever exists.
 */
function headlineOf(primary: ModelKey | undefined, avail: ModelKey[]): ModelKey | null {
  if (primary && avail.includes(primary)) return primary;
  if (avail.includes("nets")) return "nets";
  return avail[0] ?? null;
}

/** The visitor's stored model choice (one key for every view), if valid. */
function storedModel(): ModelKey | null {
  const v = prefGet("model");
  return MODEL_KEYS.find((k) => k === v) ?? null;
}

/*
 * The shared model selection. `null` = no explicit choice: every day shows
 * its own default (headlineOf). Views subscribe with an anchor element and
 * re-render on a change; entries are pruned once their anchor leaves the
 * DOM (rebuilt day detail, client-side navigation) — redrawOnTheme's
 * pattern. Module scope, so a later page view keeps the in-memory choice
 * even when storage is unavailable.
 */
let selModel: ModelKey | null = null;
let selLoaded = false;
const modelSubs: { anchor: Element; fn: () => void }[] = [];
function chosenModel(): ModelKey | null {
  if (!selLoaded) {
    selLoaded = true;
    selModel = storedModel();
  }
  return selModel;
}
function onModelChange(anchor: Element, fn: () => void): void {
  modelSubs.push({ anchor, fn });
}
function setModel(k: ModelKey): void {
  selLoaded = true;
  selModel = k;
  prefSet("model", k);
  for (let i = modelSubs.length - 1; i >= 0; i--) {
    if (!modelSubs[i].anchor.isConnected) modelSubs.splice(i, 1);
  }
  // in subscription order (hero first), on a copy: a callback may rebuild
  // a view and subscribe anew
  for (const s of [...modelSubs]) if (s.anchor.isConnected) s.fn();
}

/** The model a day's fan draws: the visitor's choice when the day has it,
    else the day's default. */
function pickModel(primary: ModelKey | undefined, avail: ModelKey[]): ModelKey | null {
  const c = chosenModel();
  return c && avail.includes(c) ? c : headlineOf(primary, avail);
}

/**
 * DPR-aware canvas sizing (viz-core pattern). Calls `onSize(cssW, cssH)`
 * after every real resize; context transform reset so drawing is in CSS px.
 * First callback comes async from ResizeObserver's initial notification.
 */
function fitCanvas(
  canvas: HTMLCanvasElement,
  onSize: (w: number, h: number) => void,
): CanvasRenderingContext2D {
  const ctx = canvas.getContext("2d")!;
  let w = 0;
  let h = 0;
  const apply = (): void => {
    const cw = canvas.clientWidth;
    const ch = canvas.clientHeight;
    if (!cw || !ch || (cw === w && ch === h)) return;
    w = cw;
    h = ch;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    onSize(cw, ch);
  };
  new ResizeObserver(apply).observe(canvas);
  return ctx;
}

/*
 * Theme reaction (viz-core pattern): one MutationObserver on <html
 * data-theme> fans out to every registered redraw; entries are pruned once
 * their canvas leaves the DOM (client-side navigation, closed detail panel).
 */
const themeRedraws: { anchor: Element; draw: () => void }[] = [];
let themeHookInstalled = false;
function redrawOnTheme(anchor: Element, draw: () => void): void {
  themeRedraws.push({ anchor, draw });
  if (!themeHookInstalled) {
    themeHookInstalled = true;
    new MutationObserver(() => {
      for (let i = themeRedraws.length - 1; i >= 0; i--) {
        if (!themeRedraws[i].anchor.isConnected) themeRedraws.splice(i, 1);
        else themeRedraws[i].draw();
      }
    }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }
}

/**
 * Monotone cubic (Fritsch–Carlson) curve through `pts`, appended to the
 * current path — smooth like the replay report's curves, but it never
 * overshoots between points, so a band edge can't cross the median and a
 * price curve can't invent a peak the data doesn't have. `move` starts a
 * new subpath at the first point; otherwise it lines to it (used to join
 * a band's upper and lower edge into one closed area).
 */
function monotonePath(ctx: CanvasRenderingContext2D, pts: [number, number][], move = true): void {
  const n = pts.length;
  if (n === 0) return;
  if (move) ctx.moveTo(pts[0][0], pts[0][1]);
  else ctx.lineTo(pts[0][0], pts[0][1]);
  if (n === 1) return;
  const d: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    const dx = pts[i + 1][0] - pts[i][0];
    d.push(dx === 0 ? 0 : (pts[i + 1][1] - pts[i][1]) / dx);
  }
  const m: number[] = [d[0]];
  for (let i = 1; i < n - 1; i++) m.push(d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2);
  m.push(d[n - 2]);
  for (let i = 0; i < n - 1; i++) {
    if (d[i] === 0) {
      m[i] = 0;
      m[i + 1] = 0;
      continue;
    }
    const a = m[i] / d[i];
    const b = m[i + 1] / d[i];
    const s = a * a + b * b;
    if (s > 9) {
      const t = 3 / Math.sqrt(s);
      m[i] = t * a * d[i];
      m[i + 1] = t * b * d[i];
    }
  }
  for (let i = 0; i < n - 1; i++) {
    const [x0, y0] = pts[i];
    const [x1, y1] = pts[i + 1];
    const h = (x1 - x0) / 3;
    ctx.bezierCurveTo(x0 + h, y0 + m[i] * h, x1 - h, y1 - m[i + 1] * h, x1, y1);
  }
}

/** Price dot with a ring in the page colour, so dots stay legible on bands. */
function priceDot(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  fill: string,
  ring: string,
): void {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.lineWidth = r > 3 ? 1.5 : 1;
  ctx.strokeStyle = ring;
  ctx.stroke();
}

/** Dashed vertical guide at the hovered point (replay-report crosshair). */
function crosshair(ctx: CanvasRenderingContext2D, x: number, top: number, bottom: number, c: string): void {
  ctx.save();
  ctx.strokeStyle = c;
  ctx.globalAlpha = 0.6;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(x, top);
  ctx.lineTo(x, bottom);
  ctx.stroke();
  ctx.restore();
}

/** Smallest 1/2/5·10ⁿ step giving at most `target` gridlines over `range`. */
function niceStep(range: number, target: number): number {
  const raw = range / Math.max(1, target);
  const pow = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 5]) if (m * pow >= raw) return m * pow;
  return 10 * pow;
}

/** Tiny DOM builder — inline styles use var() so elements track the theme. */
function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  css?: Partial<CSSStyleDeclaration>,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (css) Object.assign(node.style, css);
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Visually-hidden style for screen-reader-only content (sr-only pattern). */
const srOnly: Partial<CSSStyleDeclaration> = {
  position: "absolute",
  width: "1px",
  height: "1px",
  padding: "0",
  margin: "-1px",
  overflow: "hidden",
  clip: "rect(0 0 0 0)",
  whiteSpace: "nowrap",
  border: "0",
};

/**
 * Screen-reader data table mirroring a canvas chart — the canvases stay
 * role="img"; this carries the actual numbers for assistive tech. The table
 * is wrapped in the sr-only box rather than styled itself: a table treats
 * `width` as a minimum, so an unwrapped 1px sr-table still lays out at its
 * min-content width and silently widens the page's scroll area on phones.
 */
function dataTable(caption: string, headers: string[], rows: string[][]): HTMLDivElement {
  const table = document.createElement("table");
  const cap = document.createElement("caption");
  cap.textContent = caption;
  table.append(cap);
  const trh = document.createElement("tr");
  for (const h of headers) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = h;
    trh.append(th);
  }
  const thead = document.createElement("thead");
  thead.append(trh);
  table.append(thead);
  const tbody = document.createElement("tbody");
  for (const r of rows) {
    const tr = document.createElement("tr");
    r.forEach((cell, i) => {
      const c = document.createElement(i === 0 ? "th" : "td");
      if (i === 0) c.scope = "row";
      c.textContent = cell;
      tr.append(c);
    });
    tbody.append(tr);
  }
  table.append(tbody);
  const box = el("div", srOnly);
  box.append(table);
  return box;
}

/** House tooltip: surface bg, border, mono, decorative only (aria-hidden). */
function makeTooltip(): HTMLDivElement {
  const tip = el("div", {
    position: "absolute",
    display: "none",
    pointerEvents: "none",
    zIndex: "10",
    background: "var(--color-surface)",
    border: "1px solid var(--color-border)",
    boxShadow: "var(--shadow-card)",
    padding: "0.4rem 0.6rem",
    fontFamily: "var(--font-mono)",
    fontSize: "0.7rem",
    lineHeight: "1.7",
    color: "var(--color-text-primary)",
    whiteSpace: "nowrap",
  });
  tip.setAttribute("aria-hidden", "true");
  return tip;
}

function tipRow(tip: HTMLElement, text: string, swatch?: string, dim = false): void {
  const row = document.createElement("div");
  if (swatch) {
    row.append(
      el("span", {
        display: "inline-block",
        width: "10px",
        height: "3px",
        background: swatch,
        marginRight: "0.5rem",
        verticalAlign: "middle",
      }),
    );
  }
  if (dim) row.style.color = "var(--color-text-secondary)";
  row.append(document.createTextNode(text));
  tip.append(row);
}

/** Position the tooltip near the pointer, kept inside the chart wrapper. */
function placeTip(wrap: HTMLElement, tip: HTMLElement, clientX: number, clientY: number): void {
  tip.style.display = "block";
  const r = wrap.getBoundingClientRect();
  const tw = tip.offsetWidth;
  const th = tip.offsetHeight;
  let x = clientX - r.left + 14;
  if (x + tw > r.width - 4) x = clientX - r.left - tw - 14;
  let y = clientY - r.top - th - 12;
  if (y < 0) y = clientY - r.top + 18;
  tip.style.left = `${Math.max(0, x)}px`;
  tip.style.top = `${Math.min(Math.max(0, y), Math.max(0, r.height - th))}px`;
}

interface HoverChart {
  canvas: HTMLCanvasElement;
  wrap: HTMLElement;
  tip: HTMLElement;
  /** Number of hoverable indices (hours, days). */
  count: number;
  indexAt: (clientX: number) => number;
  /** Horizontal center of index i, in CSS px from the canvas left edge. */
  centerX: (i: number) => number;
  /** Announcement text for the aria-live region on keyboard stepping. */
  describe: (i: number) => string;
  /** i = −1 clears. Fills the tooltip content and redraws the canvas. */
  onHover: (i: number) => void;
  /** Click / Enter / Space on index i — used by the MAE strip's day select. */
  onActivate?: (i: number) => void;
}

/*
 * Pointer + keyboard plumbing shared by all charts. Mouse: hover + leave.
 * Touch: a tap pins the tooltip (pointerleave fires right after pointerup on
 * touch, so touch dismissal happens via tapping anywhere outside the canvas
 * instead). Keyboard: the canvas is focusable; arrow keys step through the
 * indices, Home/End jump, Escape clears, Enter/Space activates; values are
 * announced via a visually-hidden aria-live region.
 */
function bindHover(c: HoverChart): void {
  let cur = -1;
  const move = (e: PointerEvent): void => {
    const i = c.indexAt(e.clientX);
    if (i !== cur) {
      cur = i;
      c.onHover(i);
    }
    placeTip(c.wrap, c.tip, e.clientX, e.clientY);
  };
  const clear = (): void => {
    if (cur === -1) return;
    cur = -1;
    c.tip.style.display = "none";
    c.onHover(-1);
  };
  c.canvas.addEventListener("pointermove", move);
  c.canvas.addEventListener("pointerdown", move);
  c.canvas.addEventListener("pointerleave", (e) => {
    if (e.pointerType !== "touch") clear();
  });
  const dismiss = (e: PointerEvent): void => {
    if (!c.canvas.isConnected) {
      document.removeEventListener("pointerdown", dismiss);
      return;
    }
    if (e.target !== c.canvas) clear();
  };
  document.addEventListener("pointerdown", dismiss);
  if (c.onActivate) {
    c.canvas.addEventListener("click", (e) => c.onActivate!(c.indexAt(e.clientX)));
  }

  c.canvas.tabIndex = 0;
  const live = el("div", srOnly);
  live.setAttribute("aria-live", "polite");
  c.wrap.append(live);
  c.canvas.addEventListener("keydown", (e: KeyboardEvent) => {
    if ((e.key === "Enter" || e.key === " ") && c.onActivate) {
      if (cur >= 0) {
        e.preventDefault();
        c.onActivate(cur);
      }
      return;
    }
    let i = cur;
    if (e.key === "ArrowRight") i = cur < 0 ? 0 : Math.min(c.count - 1, cur + 1);
    else if (e.key === "ArrowLeft") i = cur < 0 ? c.count - 1 : Math.max(0, cur - 1);
    else if (e.key === "Home") i = 0;
    else if (e.key === "End") i = c.count - 1;
    else if (e.key === "Escape") i = -1;
    else return;
    e.preventDefault();
    cur = i;
    c.onHover(i);
    if (i >= 0) {
      const r = c.canvas.getBoundingClientRect();
      placeTip(c.wrap, c.tip, r.left + c.centerX(i), r.top + r.height * 0.4);
      live.textContent = c.describe(i);
    } else {
      c.tip.style.display = "none";
      live.textContent = "";
    }
  });
  c.canvas.addEventListener("blur", () => {
    live.textContent = "";
    clear();
  });
}

async function fetchJson<T>(url: string): Promise<T | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

/** Entry point — idempotent per mounted #live-root (data-live-ready guard). */
export function initLiveSection(): void {
  const root = document.querySelector<HTMLElement>("#live-root[data-lang]");
  if (!root || root.dataset.liveReady) return;
  root.dataset.liveReady = "1";
  // MAE strip + day detail mount in the #track section; fall back to one root
  const histRoot = document.querySelector<HTMLElement>("#live-history-root[data-lang]") ?? root;
  const lang: Lang = root.dataset.lang === "de" ? "de" : "en";
  void mount(root, histRoot, lang);
}

async function mount(root: HTMLElement, histRoot: HTMLElement, lang: Lang): Promise<void> {
  const L = liveLabels[lang];
  const X = EXTRA[lang];
  /** A model's name on one delivery day: the `nets` block is named t0-beta
      from the cut-over on, elsewhere the generic key names stand. */
  const modelName = (k: ModelKey, day: string): string =>
    k === "nets" && day >= T0FT_FROM ? X.t0Live : X.models[k];
  const locale = lang === "de" ? "de-DE" : "en-GB";
  const fmt2 = new Intl.NumberFormat(locale, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const fmt0 = new Intl.NumberFormat(locale, { maximumFractionDigits: 0 });
  const dayLong = new Intl.DateTimeFormat(locale, {
    timeZone: "UTC",
    weekday: "short",
    day: "numeric",
    month: "short",
    year: "numeric",
  });
  const dayMed = new Intl.DateTimeFormat(locale, {
    timeZone: "UTC",
    weekday: "short",
    day: "numeric",
    month: "short",
  });
  const dayShort = new Intl.DateTimeFormat(locale, {
    timeZone: "UTC",
    day: "numeric",
    month: "short",
  });
  /** "YYYY-MM-DD" → UTC-noon Date, immune to local-TZ day shifts. */
  const utcDay = (day: string): Date => new Date(`${day}T12:00:00Z`);

  /*
   * Display time is Europe/Berlin — delivery hours in the DE-LU market are
   * defined in local time and that is every reader's mental frame ("evening
   * peak ~19h"). Data stays UTC internally; only labels convert. Deriving
   * hours from the real timestamps keeps 23/25-hour DST days honest.
   */
  const berlinHourFmt = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Europe/Berlin",
    hour: "numeric",
    hourCycle: "h23",
  });
  const hourAt = (iso: string): number => Number(berlinHourFmt.format(new Date(iso)));
  const hourEnd = (iso: string): number => {
    const e = Number(berlinHourFmt.format(new Date(new Date(iso).getTime() + 3_600_000)));
    return e === 0 ? 24 : e;
  };
  // de-DE names the zones MEZ/MESZ, en-GB CET/CEST
  const tzFmt = new Intl.DateTimeFormat(locale, {
    timeZone: "Europe/Berlin",
    hour: "numeric",
    timeZoneName: "short",
  });
  const tzAbbr = (iso: string): string =>
    tzFmt.formatToParts(new Date(iso)).find((p) => p.type === "timeZoneName")?.value ??
    (lang === "de" ? "MEZ" : "CET");
  /** Today's date in Berlin as "YYYY-MM-DD" (en-CA gives ISO order). */
  const berlinToday = (): string =>
    new Intl.DateTimeFormat("en-CA", { timeZone: "Europe/Berlin" }).format(new Date());
  const berlinHM = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Europe/Berlin",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  /** Run time in Berlin, "24 Oct, 11:16" — for provenance notes. */
  const whenFmt = new Intl.DateTimeFormat(locale, {
    timeZone: "Europe/Berlin",
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  /** Hour span "14–15h" (EN) / "14–15 Uhr" (DE). */
  const hourSpan = (a: number, b: number): string =>
    `${pad2(a)}–${pad2(b)}${lang === "de" ? " Uhr" : "h"}`;
  /**
   * Fan-chart row label: "14–15h" for an hour, "14:15–14:30" for a quarter.
   * The end is wall-clock start + span, not the clock reading at the end:
   * on the October switch the repeated hour reads "02–03h" twice (told
   * apart by its zone, CEST/CET) instead of "02–02h".
   */
  const spanLabel = (r: FanRow): string => {
    const [h, m] = berlinHM.format(new Date(r.ms)).split(":").map(Number);
    const end = h * 60 + m + Math.round(r.dur / 60_000);
    const eh = Math.floor(end / 60);
    return r.dur >= HOUR_MS
      ? hourSpan(h, eh)
      : `${pad2(h)}:${pad2(m)}–${pad2(eh)}:${pad2(end % 60)}`;
  };
  // house style: "80%" in English, "80 %" (no-break space) in German
  const pctSuffix = lang === "de" ? " %" : "%";
  const pct = (p: number): string => `${fmt0.format(p)}${pctSuffix}`;
  /** "123,45 €/MWh" with a no-break space before the unit. */
  const EUR = " €/MWh";
  /** €/MWh → the secondary retail-scale reading, "≈ 10.5 ct/kWh". */
  const fmt1 = new Intl.NumberFormat(locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const ctKwh = (v: number): string => X.ctKwh.replace("{v}", fmt1.format(v / 10).replace("-", "−"));

  const [latest, history] = await Promise.all([
    fetchJson<LatestPayload>("/data/latest.json"),
    fetchJson<{ days: HistoryDay[] }>("/data/history.json"),
  ]);
  if (!root.isConnected) return; // navigated away while fetching

  /*
   * Token → absolute color, resolved through a live element so relative-color
   * tokens (--color-grid-line) come back as plain rgb() the canvas can parse.
   * Read per draw so every repaint tracks the current theme.
   */
  const probe = el("span", { position: "absolute", width: "0", height: "0", overflow: "hidden" });
  root.append(probe);
  const color = (token: string): string => {
    probe.style.color = `var(${token})`;
    return getComputedStyle(probe).color;
  };

  const monoLine: Partial<CSSStyleDeclaration> = {
    fontFamily: "var(--font-mono)",
    fontSize: "0.75rem",
    textTransform: "uppercase",
    letterSpacing: "0.12em",
    color: "var(--color-text-secondary)",
  };
  const days = history?.days ?? [];
  /* v2 payload (model fans) — anything else renders the v1 view, so an
     old or half-migrated latest.json never breaks the hero. */
  const heroModels = latest && (latest.schema ?? 1) >= 2 ? modelsOf(latest) : [];
  const heroHead = latest ? headlineOf(latest.primary, heroModels) : null;
  const hours = latest?.hours ?? [];
  const heroReady = heroHead !== null || hours.length > 0;
  /* Popover-id counter for infoBadge — declared up here because the hero
     builders run during the main flow below, before later declarations
     initialize. */
  let badgeSeq = 0;
  /* The hero's one-line reading; the fan view rewrites it when the
     visitor switches model. */
  let takeawayEl: HTMLElement | null = null;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!latest || !heroReady) {
    root.append(el("p", { ...monoLine, letterSpacing: "0.2em" }, X.unavailable));
    root.append(
      el(
        "p",
        {
          marginTop: "0.5rem",
          maxWidth: "36rem",
          fontSize: "0.8rem",
          lineHeight: "1.6",
          color: "var(--color-text-secondary)",
        },
        X.unavailableNote,
      ),
    );
    const repo = el(
      "a",
      {
        display: "inline-block",
        marginTop: "0.75rem",
        fontFamily: "var(--font-mono)",
        fontSize: "0.75rem",
        textTransform: "uppercase",
        letterSpacing: "0.2em",
        color: "var(--color-accent)",
      },
      `${X.unavailableLink} →`,
    );
    repo.href = siteConfig.repoUrl;
    repo.target = "_blank";
    repo.rel = "noopener noreferrer";
    root.append(repo);
  } else if (heroHead) {
    heroTop(latest, medianSeries(latest, pickModel(latest.primary, heroModels) ?? heroHead));
    buildFanHero(latest);
  } else {
    heroTop(latest, hours.map((h) => ({ t: h.t, v: h.forecast })));
    /*
     * Hero chart: the most recent scored day (forecast vs. actual) next to
     * the latest forecast day. Normally that is today, published
     * provisionally at 22/24 hours all morning — the actual line simply
     * stops where the unauctioned hours begin. The two days need not be
     * adjacent — scoring can lag — so each segment carries its own date
     * label and the renderer leaves a visible seam between them.
     */
    const scored = days.filter((d) => d.hours && d.day < latest.delivery_day);
    const prev = scored[scored.length - 1];
    const segs: DaySegment[] = prev
      ? [
          { day: prev.day, hours: prev.hours! },
          { day: latest.delivery_day, hours },
        ]
      : [{ day: latest.delivery_day, hours }];
    buildPriceChart(root, segs, {
      height: 320,
      heroClass: true,
      ariaLabel: segs.length > 1 ? X.mainAria : X.dayAria,
      caption: `${X.mainTable} — ${segs.map((s) => dayLong.format(utcDay(s.day))).join(" · ")} · ${X.ctNote}`,
    });
    root.append(legendRow(hours.some((h) => h.actual !== null) || segs.length > 1));
    root.append(metaLine(latest, hours.some((h) => h.actual !== null)));
  }
  if (days.length > 0) buildHistory(days);
  else if (history === null && latest !== null) {
    histRoot.append(el("p", { ...monoLine }, X.unavailable));
  }

  /* ---------------- hero: takeaway, warnings, meta line ---------------- */

  /* (function declarations, not const arrows: heroTop runs in the main
     flow above, before any const below would be initialized) */
  /** One hour: "13:00" (EN), "13 Uhr" (DE). */
  function hourText(h: number): string {
    const joined = lang === "de" ? String(h) : `${pad2(h)}:00`;
    return lang === "de" ? `${joined} Uhr` : joined;
  }
  /** Approximate price: nearest 5 above ±20 €/MWh, else nearest 1; true minus sign. */
  function approx(v: number): string {
    const r = Math.abs(v) >= 20 ? Math.round(v / 5) * 5 : Math.round(v);
    return `≈ ${fmt0.format(r || 0).replace("-", "−")}${EUR}`;
  }

  /**
   * The one-line reading of the day, from the hourly median: the cheapest
   * hour and the priciest one, one each. Always the same shape, so the
   * line keeps its length when the model switch changes the median.
   * Hours are Berlin wall clock.
   */
  function takeaway(series: { t: string; v: number }[]): string | null {
    if (series.length < 3) return null;
    const v = series.map((s) => s.v);
    let iMin = 0;
    let iMax = 0;
    v.forEach((x, i) => {
      if (x < v[iMin]) iMin = i;
      if (x > v[iMax]) iMax = i;
    });
    const lowTpl = v[iMin] < 0 ? X.belowZero : X.cheapest;
    const low = lowTpl.replace("{h}", whenFmt.format(new Date(series[iMin].t))).replace("{v}", approx(v[iMin]));
    const high = X.priciest.replace("{h}", whenFmt.format(new Date(series[iMax].t))).replace("{v}", approx(v[iMax]));
    return `${low}, ${high}.`;
  }

  /**
   * Above the chart: the takeaway, then ONLY the badges that change how
   * the chart must be read (stale, after the gate, sample data). The
   * informational ones live in the meta line under the legend.
   */
  /** A model block's hourly median, the takeaway's input. */
  function medianSeries(data: LatestPayload, k: ModelKey): { t: string; v: number }[] {
    const med = (data.levels ?? FAN_LEVELS).indexOf(50);
    return data[k]!.hours.map((h) => ({ t: h.t, v: h.q[med] }));
  }

  function heroTop(data: LatestPayload, series: { t: string; v: number }[]): void {
    if (series.length) {
      const first=series[0].t, end=new Date(Date.parse(series[series.length-1].t)+HOUR_MS).toISOString();
      const label=el("div"); label.className="forecast-window";
      // on a clock-change day the two ends are in different zones: name both
      const z0 = tzAbbr(first);
      const z1 = tzAbbr(end);
      const from = whenFmt.format(new Date(first)) + (z0 === z1 ? "" : " " + z0);
      label.append(
        el("span", {}, X.market),
        el("time", {}, from + " – " + whenFmt.format(new Date(end)) + " " + z1),
      );
      root.append(label);
    }
    const line = takeaway(series);
    if (line) {
      const p = el("p", {}, line);
      p.className = "sr-only";
      root.append(p);
      takeawayEl = p;
    }
    const warn: HTMLElement[] = [];
    if (data.pre_gate === false) {
      const note =
        data.weather_vintage === "12Z" ? `${X.noteGateMissed} ${X.noteRes12}` : X.noteGateMissed;
      warn.push(infoBadge(X.postGateBadge, note, true));
    }
    // sample (design-review) data is old by construction: its own badge
    // replaces the staleness one
    if (data.sample) warn.push(infoBadge(X.sampleBadge, X.sampleNote, true));
    else if (data.delivery_day < berlinToday()) warn.push(infoBadge(X.staleBadge, X.staleNote, true));
    if (warn.length) {
      const row = el("div", { display: "flex", flexWrap: "wrap", gap: "0.4rem", marginTop: "0.6rem" });
      row.append(...warn);
      root.append(row);
    }
  }

  /** Berlin wall-clock time on `day` ("YYYY-MM-DD") → epoch ms. */
  function berlinAt(day: string, hh: number, mm: number): number {
    const guess = Date.parse(`${day}T${pad2(hh)}:${pad2(mm)}:00Z`);
    const [bh, bm] = berlinHM.format(new Date(guess)).split(":").map(Number);
    // Berlin is ahead of UTC by the zone offset: shift back by it
    let off = (bh * 60 + bm - (hh * 60 + mm)) * 60_000;
    if (off < -12 * HOUR_MS) off += 24 * HOUR_MS;
    return guess - off;
  }

  /**
   * One quiet line under the legend: day · market · generated, then the
   * informational badges (still opening their notes), then the auction
   * countdown for the delivery day, updated once a minute.
   */
  function metaLine(data: LatestPayload, hasActuals: boolean, shown: ModelKey | null = null): HTMLElement {
    const box = el("div");
    box.className = "lc-meta";
    const line = el("p", {
      display: "flex",
      flexWrap: "wrap",
      alignItems: "center",
      justifyContent: "center",
      gap: "0.35rem 0.6rem",
    });
    const dayFmt = new Intl.DateTimeFormat(locale, {
      timeZone: "UTC",
      weekday: "short",
      day: "numeric",
      month: "short",
    });
    const parts: string[] = [];
    // name the model once the published block is the fine-tuned t0
    if (shown === "nets" && data.delivery_day >= T0FT_FROM) parts.push(modelName(shown, data.delivery_day));
    if (data.generated_utc) {
      const genFmt = new Intl.DateTimeFormat(locale, {
        timeZone: "Europe/Berlin",
        day: "numeric",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
        hourCycle: "h23",
      });
      parts.push(`${X.generated} ${genFmt.format(new Date(data.generated_utc))}`);
    }
    // each part stays whole; the line wraps between parts, not inside them
    parts.forEach((txt, i) =>
      line.append(el("span", { whiteSpace: "nowrap" }, i < parts.length - 1 ? `${txt} ·` : txt)),
    );
    const chips: HTMLElement[] = [];
    if (data.generated_utc === null) {
      chips.push(el("span", { border: "1px solid var(--color-border)", padding: "0 0.4rem" }, X.badge));
    }
    // edition flags follow the shown model's own block (each model
    // carries its edition); the top-level v1 flags only fill in for
    // payloads whose blocks don't say
    const head = shown;
    const hb = head ? data[head] : undefined;
    const evening = hb?.evening ?? data.evening;
    const surrogate = hb?.load_surrogate ?? data.load_surrogate;
    if (data.pre_gate !== false) {
      if (evening) {
        // evening edition implies 12Z weather + load surrogate: one badge
        // carries the whole story instead of three stacking
        chips.push(infoBadge(X.eveningBadge, X.noteEvening, false, true));
      } else if (data.weather_vintage === "12Z") {
        chips.push(infoBadge(X.badge12z, X.noteRes12, false, true));
      }
    }
    if (surrogate && !evening) {
      chips.push(infoBadge(X.surrogateBadge, X.noteSurrogate, false, true));
    }
    if (hb?.replay) chips.push(infoBadge(X.replayTag, X.replayNote, false, true));
    if (head) chips.push(...modelBadges(data, head, modelsOf(data), true));
    line.append(...chips);
    box.append(line);

    /*
     * Auction countdown, keyed to delivery day D: the day-ahead auction
     * closes 12:00 Berlin on D−1, results ~12:45. Omitted once D has
     * begun. aria-live off: a minute tick must not chatter.
     */
    if (data.delivery_day > berlinToday()) {
      const d = utcDay(data.delivery_day);
      d.setUTCDate(d.getUTCDate() - 1);
      const eve = d.toISOString().slice(0, 10);
      const close = berlinAt(eve, 12, 0);
      const results = berlinAt(eve, 12, 45);
      const cd = el("p", { marginTop: "0.25rem" });
      cd.setAttribute("aria-live", "off");
      const tick = (): void => {
        const now = Date.now();
        if (now < close) {
          const mins = Math.max(1, Math.ceil((close - now) / 60_000));
          const h = Math.floor(mins / 60);
          const t = h > 0 ? `${h} ${X.hr} ${mins % 60} ${X.min}` : `${mins} ${X.min}`;
          cd.textContent = X.auctionIn.replace("{t}", t);
        } else if (now < results) {
          cd.textContent = X.auctionClosed;
        } else {
          cd.textContent = hasActuals ? X.actualsIn : X.actualsNext;
        }
      };
      tick();
      box.append(cd);
      const iv = window.setInterval(() => {
        if (!cd.isConnected) stop();
        else tick();
      }, 60_000);
      const stop = (): void => {
        window.clearInterval(iv);
        document.removeEventListener("astro:before-swap", stop);
      };
      document.addEventListener("astro:before-swap", stop);
    }
    return box;
  }

  /* ---------------- badges ---------------- */

  /*
   * Provenance badge with a hover/click box: the honesty flag stays in the
   * header, its explanation appears on demand instead of as fine print
   * under the chart. Hover shows the box on hover-capable devices; click
   * (or Enter) pins it open; Escape or a tap outside closes it. Screen
   * readers get the note via aria-describedby without any interaction.
   * The box is anchored at the chip but clamped to the viewport on open —
   * a chip near the right edge used to push its box off-screen on phones.
   */
  function infoBadge(label: string, note: string, accent: boolean, quiet = false): HTMLSpanElement {
    const wrap = el("span", { position: "relative", display: "inline-block" });
    const btn = el(
      "button",
      quiet
        ? {
            // meta-line item: a dotted underline says "explained on demand"
            border: "none",
            borderBottom: "1px dotted currentColor",
            background: "none",
            padding: "0",
            fontFamily: "var(--font-mono)",
            fontSize: "0.62rem",
            textTransform: "uppercase",
            letterSpacing: "0.12em",
            color: "var(--color-text-secondary)",
            cursor: "help",
          }
        : {
            border: `1px solid ${accent ? "var(--color-accent)" : "var(--color-border)"}`,
            background: "none",
            padding: "0.15rem 0.5rem",
            fontFamily: "var(--font-mono)",
            fontSize: "0.65rem",
            textTransform: "uppercase",
            letterSpacing: "0.15em",
            color: accent ? "var(--color-accent)" : "var(--color-text-secondary)",
            cursor: "pointer",
          },
      label,
    );
    btn.type = "button";
    btn.dataset.badgeNote = "1";
    const pop = el(
      "div",
      {
        position: "absolute",
        top: "calc(100% + 0.5rem)",
        left: "0",
        zIndex: "20",
        display: "none",
        width: "min(17rem, calc(100vw - 24px))",
        padding: "0.75rem 0.9rem",
        background: "var(--color-surface)",
        border: "1px solid var(--color-border)",
        boxShadow: "var(--shadow-card)",
        fontFamily: "var(--font-sans)",
        fontSize: "0.8rem",
        lineHeight: "1.6",
        letterSpacing: "normal",
        textTransform: "none",
        textAlign: "left",
        color: "var(--color-text-secondary)",
      },
      note,
    );
    pop.id = `live-badge-note-${++badgeSeq}`;
    btn.setAttribute("aria-expanded", "false");
    btn.setAttribute("aria-describedby", pop.id);
    wrap.append(btn, pop);

    let pinnedOpen = false;
    const setOpen = (v: boolean): void => {
      pop.style.display = v ? "block" : "none";
      btn.setAttribute("aria-expanded", String(v));
      if (v) {
        // clamp into the viewport: shift left only as far as the left
        // edge allows, so the box never leaves the screen on either side
        pop.style.marginLeft = "0px";
        const r = pop.getBoundingClientRect();
        const overRight = r.right - (document.documentElement.clientWidth - 12);
        if (overRight > 0) pop.style.marginLeft = `${-Math.min(overRight, Math.max(0, r.left - 12))}px`;
      }
    };
    btn.addEventListener("click", () => {
      pinnedOpen = !pinnedOpen;
      setOpen(pinnedOpen);
    });
    if (window.matchMedia("(hover: hover)").matches) {
      wrap.addEventListener("pointerenter", () => setOpen(true));
      wrap.addEventListener("pointerleave", () => {
        if (!pinnedOpen) setOpen(false);
      });
    }
    btn.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        pinnedOpen = false;
        setOpen(false);
      }
    });
    const outside = (e: PointerEvent): void => {
      if (!wrap.isConnected) {
        document.removeEventListener("pointerdown", outside);
        return;
      }
      if (!wrap.contains(e.target as Node)) {
        pinnedOpen = false;
        setOpen(false);
      }
    };
    document.addEventListener("pointerdown", outside);
    return wrap;
  }

  /**
   * Model provenance notes for the model on display (`shown`, out of the
   * day's `avail`): the intended headline model was missing that day
   * (naming the one shown instead) — only while the day's default is on
   * display, since a visitor's own pick replaces nothing — and, with the
   * mix shown, a mix built from two runs made at different times.
   */
  function modelBadges(
    data: {
      primary?: ModelKey;
      primary_fallback?: ModelKey;
      mix?: { mixed_editions?: boolean; nets_generated_utc?: string; t0_generated_utc?: string };
    },
    shown: ModelKey,
    avail: ModelKey[],
    quiet: boolean,
  ): HTMLElement[] {
    const out: HTMLElement[] = [];
    const want =
      data.primary_fallback ?? (data.primary && !avail.includes(data.primary) ? data.primary : undefined);
    if (want && want !== shown && shown === headlineOf(data.primary, avail)) {
      const fill = (s: string): string => s.replace("{m}", X.models[want]).replace("{p}", X.models[shown]);
      out.push(infoBadge(fill(X.fallbackBadge), fill(X.fallbackNote), false, quiet));
    }
    const mix = data.mix;
    if (shown === "mix" && mix?.mixed_editions) {
      const at = (iso?: string): string => (iso ? whenFmt.format(new Date(iso)) : "—");
      out.push(
        infoBadge(
          X.mixedBadge,
          X.mixedNote.replace("{a}", at(mix.nets_generated_utc)).replace("{b}", at(mix.t0_generated_utc)),
          false,
          quiet,
        ),
      );
    }
    return out;
  }

  /** Line swatch (solid). */
  function lineSwatch(token: string, thin = false): HTMLSpanElement {
    return el("span", {
      display: "inline-block",
      width: "14px",
      height: thin ? "1.5px" : "3px",
      background: `var(${token})`,
      marginRight: "0.5rem",
      verticalAlign: "middle",
    });
  }

  /** Price-dot swatch (cleared prices are dots). */
  function dotSwatch(token: string): HTMLSpanElement {
    return el("span", {
      display: "inline-block",
      width: "8px",
      height: "8px",
      borderRadius: "50%",
      background: `var(${token})`,
      marginRight: "0.5rem",
      verticalAlign: "middle",
    });
  }

  /** Nested band swatch — a cross-section of the fan, outermost first. */
  function fanSwatch(tokens: string[]): HTMLSpanElement {
    const outer = el("span", {
      display: "inline-flex",
      alignItems: "center",
      width: "14px",
      height: "12px",
      marginRight: "0.5rem",
      verticalAlign: "middle",
    });
    let parent: HTMLElement = outer;
    tokens.forEach((t, i) => {
      const box = el("span", {
        display: "flex",
        alignItems: "center",
        width: "100%",
        height: i === 0 ? "100%" : `${Math.round(100 - 100 / (tokens.length + 1))}%`,
        background: `var(${t})`,
      });
      parent.append(box);
      parent = box;
    });
    return outer;
  }

  function legendOf(items: [Element, string][]): HTMLDivElement {
    const legend = el("div", {
      display: "flex",
      flexWrap: "wrap",
      justifyContent: "center",
      gap: "0.4rem 1.5rem",
      marginTop: "0.75rem",
      fontFamily: "var(--font-mono)",
      fontSize: "0.7rem",
      textTransform: "uppercase",
      letterSpacing: "0.15em",
      color: "var(--color-text-secondary)",
    });
    for (const [swatch, label] of items) {
      const item = el("span", { whiteSpace: "nowrap" });
      item.append(swatch, document.createTextNode(label));
      legend.append(item);
    }
    legend.className="fan-key"; return legend;
  }

  /** Small segmented control (the 15-min toggle's look); onPick(i) on
      change — with `repick`, also on a click on the lit item. */
  function segmented(
    labels: string[],
    aria: string,
    onPick: (i: number) => void,
    repick = false,
  ): { root: HTMLElement; set: (i: number) => void } {
    const group = el("div", { display: "inline-flex", border: "1px solid var(--color-border)" });
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", aria);
    let cur = 0;
    const btns = labels.map((label, i) => {
      const b = el(
        "button",
        {
          padding: "0.2rem 0.65rem",
          border: "none",
          background: "none",
          fontFamily: "var(--font-mono)",
          fontSize: "0.65rem",
          textTransform: "uppercase",
          letterSpacing: "0.15em",
          color: "var(--color-text-secondary)",
          cursor: "pointer",
        },
        label,
      );
      b.type = "button";
      b.className = "lc-tap";
      b.addEventListener("click", () => {
        if (cur === i && !repick) return;
        set(i);
        onPick(i);
      });
      group.append(b);
      return b;
    });
    const set = (i: number): void => {
      cur = i;
      btns.forEach((b, j) => {
        const on = j === i;
        b.setAttribute("aria-pressed", String(on));
        b.style.background = on ? "var(--color-accent)" : "none";
        b.style.color = on ? "var(--color-on-accent)" : "var(--color-text-secondary)";
      });
    };
    set(0);
    return { root: group, set };
  }

  /**
   * The model switch [mix | networks | t0]: one segment per model in
   * `avail`, lit on `current`. A click makes that model the visitor's
   * choice everywhere (setModel → every subscribed view re-renders) — also
   * on the lit segment while it only shows the day's default, so the
   * scorecard can be pinned to it.
   */
  function modelSwitch(avail: ModelKey[], current: ModelKey): { root: HTMLElement; set: (k: ModelKey) => void } {
    const seg = segmented(
      avail.map((k) => X.models[k]),
      X.modelsAria,
      (i) => {
        if (chosenModel() !== avail[i]) setModel(avail[i]);
      },
      true,
    );
    const set = (k: ModelKey): void => seg.set(Math.max(0, avail.indexOf(k)));
    set(current);
    return { root: seg.root, set };
  }

  /** v1 legend; the "actual" key only when there are cleared prices to show. */
  function legendRow(hasActual = true): HTMLDivElement {
    const items: [HTMLElement, string][] = [[lineSwatch("--color-accent"), L.forecast]];
    if (hasActual) items.push([dotSwatch("--color-viz-blue"), L.actual]);
    return legendOf(items);
  }

  /* -------- price chart: stepped hourly prices, 1..n day segments -------- */

  function buildPriceChart(
    parent: HTMLElement,
    segs: DaySegment[],
    opts: {
      height: number;
      /** Hero chart: height comes from the .lc-hero-chart CSS (taller on phones). */
      heroClass?: boolean;
      ariaLabel: string;
      caption: string;
      /** CSS token for the forecast series; post-gate reconstructions pass
       *  the orange so the curve never impersonates a pre-gate forecast. */
      forecastColor?: string;
    },
  ): void {
    const forecastToken = opts.forecastColor ?? "--color-accent";
    const wrap = el("div", { position: "relative", marginTop: opts.heroClass ? "0.5rem" : "1.5rem" });
    const canvas = el("canvas", {
      display: "block",
      width: "100%",
      touchAction: "pan-y",
      cursor: "crosshair",
    });
    if (opts.heroClass) canvas.className = "lc-hero-chart";
    else canvas.style.height = `${opts.height}px`;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", opts.ariaLabel);
    const tip = makeTooltip();
    wrap.append(canvas, tip);
    parent.append(wrap);

    const nSeg = segs.length;
    /* Global hour index → segment id; segStart[k] = first global index. */
    const segStart: number[] = [];
    const flat: { t: string; forecast: number; actual: number | null; seg: number }[] = [];
    segs.forEach((s, k) => {
      segStart.push(flat.length);
      for (const h of s.hours) flat.push({ ...h, seg: k });
    });
    const total = flat.length;
    const tz = tzAbbr(flat[0].t);
    /* Berlin-local hour ticks every 6 h, skipping each segment's first hour. */
    const hourTicks = flat
      .map((h, i) => ({ i, seg: h.seg, label: String(hourAt(h.t)) }))
      .filter((t) => !segStart.includes(t.i) && Number(t.label) % 6 === 0);

    const vals: number[] = [];
    for (const h of flat) {
      vals.push(h.forecast);
      if (h.actual !== null) vals.push(h.actual);
    }
    let lo = Math.min(...vals);
    let hi = Math.max(...vals);
    if (hi - lo < 1) {
      lo -= 1;
      hi += 1;
    }
    const pad = (hi - lo) * 0.08;
    lo -= pad;
    hi += pad;
    const step = niceStep(hi - lo, 4);

    /* Visible seam between day segments — the days may not be adjacent. */
    const GAP = nSeg > 1 ? 16 : 0;
    const PAD = { l: 48, r: 14, t: nSeg > 1 ? 34 : 16, b: 26 };
    let W = 0;
    let H = 0;
    let hover = -1;
    const ctx = fitCanvas(canvas, (w, h) => {
      W = w;
      H = h;
      draw();
    });
    const hourW = (): number => (W - PAD.l - PAD.r - GAP * (nSeg - 1)) / total;
    const px = (i: number, seg: number): number => PAD.l + hourW() * i + GAP * seg;
    const py = (v: number): number => H - PAD.b - ((H - PAD.t - PAD.b) * (v - lo)) / (hi - lo);

    function draw(): void {
      if (!W) return;
      const grid = color("--color-grid-line");
      const dim = color("--color-text-secondary");
      const accent = color(forecastToken);
      const blue = color("--color-viz-blue");
      const primary = color("--color-text-primary");
      ctx.clearRect(0, 0, W, H);
      ctx.font = MONO;
      ctx.lineWidth = 1;

      // sparse horizontal gridlines + € tick labels
      ctx.strokeStyle = grid;
      ctx.fillStyle = dim;
      ctx.textAlign = "right";
      for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
        ctx.beginPath();
        ctx.moveTo(PAD.l, py(v));
        ctx.lineTo(W - PAD.r, py(v));
        ctx.stroke();
        // `|| 0` normalizes the -0 that Math.ceil produces just below zero
        ctx.fillText(fmt0.format(v || 0), PAD.l - 8, py(v) + 3);
      }
      ctx.textAlign = "left";
      ctx.fillText("€/MWh", 2, 10);

      // per-segment date labels + seam between non-adjacent days
      if (nSeg > 1) {
        segs.forEach((s, k) => {
          const x0 = px(segStart[k], k);
          const x1 = px(segStart[k] + s.hours.length, k);
          ctx.textAlign = "center";
          ctx.fillStyle = k === nSeg - 1 ? primary : dim;
          ctx.fillText(dayMed.format(utcDay(s.day)), (x0 + x1) / 2, 12);
          if (k > 0) {
            ctx.strokeStyle = dim;
            ctx.globalAlpha = 0.3;
            ctx.beginPath();
            ctx.moveTo(x0 - GAP / 2, PAD.t);
            ctx.lineTo(x0 - GAP / 2, H - PAD.b);
            ctx.stroke();
            ctx.globalAlpha = 1;
          }
        });
      }

      // x axis: hour ticks + zone label at the right
      ctx.fillStyle = dim;
      ctx.textAlign = "center";
      for (const t of hourTicks) ctx.fillText(t.label, px(t.i, t.seg), H - 8);
      ctx.textAlign = "right";
      ctx.fillText(tz, W, H - 8);

      // the forecast as a smooth curve through the hour centres (the
      // replay-report look); the pen lifts between segments — the days
      // need not be contiguous. Cleared prices are dots.
      const mid = (gi: number, k: number): number => (px(gi, k) + px(gi + 1, k)) / 2;
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.strokeStyle = accent;
      ctx.beginPath();
      segs.forEach((s, k) => {
        monotonePath(
          ctx,
          s.hours.map((h, j): [number, number] => [mid(segStart[k] + j, k), py(h.forecast)]),
        );
      });
      ctx.stroke();

      if (hover >= 0) crosshair(ctx, mid(hover, flat[hover].seg), PAD.t, H - PAD.b, dim);

      const ground = color("--color-bg");
      const r0 = W < 480 ? 2.3 : 3.2;
      flat.forEach((h, gi) => {
        if (h.actual === null) return;
        priceDot(ctx, mid(gi, h.seg), py(h.actual), gi === hover ? r0 + 1.2 : r0, blue, ground);
      });
      ctx.lineWidth = 1;
      if (hover >= 0) {
        const h = flat[hover];
        priceDot(ctx, mid(hover, h.seg), py(h.forecast), 3, accent, ground);
      }
    }

    const hourLabel = (h: HourPoint): string => hourSpan(hourAt(h.t), hourEnd(h.t));
    const dayOf = (i: number): string => dayMed.format(utcDay(segs[flat[i].seg].day));

    parent.append(
      dataTable(
        opts.caption,
        nSeg > 1
          ? [X.colDay, `${X.colHour} (${tz})`, L.forecast, L.actual]
          : [`${X.colHour} (${tz})`, L.forecast, L.actual],
        flat.map((h, gi) => [
          ...(nSeg > 1 ? [dayOf(gi)] : []),
          hourLabel(h),
          fmt2.format(h.forecast),
          h.actual !== null ? fmt2.format(h.actual) : "—",
        ]),
      ),
    );

    bindHover({
      canvas,
      wrap,
      tip,
      count: total,
      indexAt: (clientX) => {
        const r = canvas.getBoundingClientRect();
        const x = clientX - r.left;
        let best = 0;
        let bestD = Infinity;
        for (let k = 0; k < nSeg; k++) {
          const s0 = segStart[k];
          const cnt = segs[k].hours.length;
          const x0 = px(s0, k);
          const x1 = px(s0 + cnt, k);
          const j = Math.max(0, Math.min(cnt - 1, Math.floor(((x - x0) / (x1 - x0)) * cnt)));
          const cx = (px(s0 + j, k) + px(s0 + j + 1, k)) / 2;
          const d = Math.abs(x - cx);
          if (d < bestD) {
            bestD = d;
            best = s0 + j;
          }
        }
        return best;
      },
      centerX: (i) => (px(i, flat[i].seg) + px(i + 1, flat[i].seg)) / 2,
      describe: (i) => {
        const h = flat[i];
        const day = nSeg > 1 ? `${dayOf(i)}, ` : "";
        const actual = h.actual !== null ? `, ${L.actual} ${fmt2.format(h.actual)}\u00a0€/MWh` : "";
        return `${day}${hourLabel(h)} ${tzAbbr(h.t)}: ${L.forecast} ${fmt2.format(h.forecast)}\u00a0€/MWh${actual}`;
      },
      onHover: (i) => {
        hover = i;
        if (i >= 0) {
          const h = flat[i];
          tip.replaceChildren();
          const dayPrefix = nSeg > 1 ? `${dayOf(i)} · ` : "";
          tipRow(tip, `${dayPrefix}${hourLabel(h)} ${tzAbbr(h.t)}`, undefined, true);
          tipRow(tip, `${L.forecast} ${fmt2.format(h.forecast)}\u00a0€/MWh`, `var(${forecastToken})`);
          tipRow(tip, ctKwh(h.forecast), undefined, true);
          if (h.actual !== null) {
            tipRow(tip, `${L.actual} ${fmt2.format(h.actual)}\u00a0€/MWh`, "var(--color-viz-blue)");
          }
        }
        draw();
      },
    });
    redrawOnTheme(canvas, draw);
  }

  /* ---------------- v2: the model fans ---------------- */

  /*
   * Hero, v2: the delivery day as one model's fan — 1–99, 5–95, 10–90 and
   * 25–75 % bands as smooth graded areas, the median as a smooth
   * deep-accent curve, cleared prices as viz-blue dots once the auction
   * has cleared. When the day carries more than one model (mix, networks,
   * t0), a segmented switch picks whose fan is drawn — the visitor's
   * shared choice, else the day's `primary`. The hourly / 15-min toggle
   * rebuilds the chart from the shown block's quarters; it only shows
   * when that block carries quarters. Percentile positions are looked up
   * in `levels`, so the contract can grow levels without breaking this.
   * The same view renders a past day in the History tab's day detail
   * (buildFanView with that day's file).
   */
  function buildFanHero(data: LatestPayload): void {
    buildFanView(root, data, 320, true);
  }

  /*
   * `hero`: the front-page forecast — CSS-sized chart (taller on phones),
   * the draw-on reveal on first paint, and the meta line (day, market,
   * generated, informational badges, auction countdown) under the legend.
   * Without it: a past day in the History day detail, same controls;
   * `badges` then names the element that carries the shown model's
   * provenance badges (replayed, fallback, mixed editions), and `replay`
   * fills in the replay flag where the day file's block doesn't say.
   */
  function buildFanView(
    parent: HTMLElement,
    data: LatestPayload,
    height: number,
    hero = false,
    badges?: { host: HTMLElement; replay?: (k: ModelKey) => boolean | undefined },
  ): void {
    const levels = data.levels ?? [1, 5, 10, 25, 50, 75, 90, 95, 99];
    const want = FAN_LEVELS.filter((p) => levels.includes(p));
    const at = want.map((p) => levels.indexOf(p));
    const spec = specFor(want);
    const avail = modelsOf(data);
    const def = headlineOf(data.primary, avail);
    if (!spec || spec.bands.length === 0 || !def) {
      // contract drift — fall back to the v1 view rather than guess
      buildPriceChart(parent, [{ day: data.delivery_day, hours: data.hours }], {
        height,
        ariaLabel: X.dayAria,
        caption: `${X.mainTable} — ${dayLong.format(utcDay(data.delivery_day))}`,
      });
      parent.append(legendRow((data.hours ?? []).some((h) => h.actual !== null)));
      if (hero) parent.append(metaLine(data, (data.hours ?? []).some((h) => h.actual !== null)));
      return;
    }
    const toRows = (pts: FanPoint[], dur: number): FanRow[] =>
      pts.map((p) => ({
        t: p.t,
        ms: Date.parse(p.t),
        dur,
        qs: at.map((i) => p.q[i]),
        actual: p.actual ?? null,
      }));
    /** Each model's rows at both resolutions (quarters only where it has them). */
    const byModel = {} as Record<ModelKey, { hours: FanRow[]; quarters: FanRow[] | null }>;
    for (const k of avail) {
      const b = data[k]!;
      byModel[k] = {
        hours: toRows(b.hours, HOUR_MS),
        quarters: b.quarters?.length ? toRows(b.quarters, QUARTER_MS) : null,
      };
    }
    /** The model on display: the visitor's choice when the day has it. */
    let cur: ModelKey = pickModel(data.primary, avail) ?? def;
    // name the models only when there is more than one to tell apart
    const multi = avail.length > 1;

    const chartBox = el("div");
    const legendBox = el("div");
    const metaBox = el("div");
    const probBox = el("div");
    let mode: "h" | "q" = "h";
    /* default threshold: the day's median price (median of the default
       model's hourly medians, rounded to 10 €/MWh) — it splits the day
       into likelier and unlikelier hours; a visitor's own value wins once
       set, and switching model never moves it */
    const meds = byModel[def].hours.map((r) => r.qs[spec.med]).sort((a, b) => a - b);
    const dayMedian = Math.round(meds[Math.floor(meds.length / 2)] / 10) * 10;
    const storedX = Number.parseFloat(prefGet("probX") ?? "");
    let threshold = Number.isFinite(storedX) ? storedX : dayMedian;
    /** A model's rows at the current resolution (hours where it has no quarters). */
    const rowsFor = (k: ModelKey): FanRow[] =>
      mode === "q" && byModel[k].quarters ? byModel[k].quarters! : byModel[k].hours;
    const rowsNow = (): FanRow[] => rowsFor(cur);
    const hasActual = avail.some((k) => byModel[k].hours.some((r) => r.actual !== null));
    let switchCtl: { root: HTMLElement; set: (k: ModelKey) => void } | null = null;
    let resCtl: { root: HTMLElement; set: (i: number) => void } | null = null;
    // the reveal plays once, on the hero's first paint — never on toggles
    let reveal = hero;
    let expanded = !hero;
    const central = spec.bands.find(b=>b.range===80);
    optsSetup();
    function optsSetup(){ chartBox.className="fan-plot";legendBox.className="fan-legend"; }
    const render = (): void => {
      // the y range covers every model the day carries (outer band,
      // median, prices), so switching model never rescales the chart
      const shownSpec = expanded || !central ? spec : {...spec,bands:[central]};
      const outer = shownSpec.bands[0];
      const yVals: number[] = [];
      for (const k of avail) {
        for (const r of rowsFor(k)) {
          yVals.push(r.qs[spec.med], r.qs[outer.lo], r.qs[outer.hi]);
          if (r.actual !== null) yVals.push(r.actual);
        }
      }
      const name = multi ? X.models[cur] : "";
      chartBox.replaceChildren();
      buildFanChart(chartBox, rowsNow(), shownSpec, name, yVals, {
        height,
        heroClass: hero,
        reveal,
        ariaLabel: X.fanAria,
        caption: `${X.fanTable} — ${dayLong.format(utcDay(data.delivery_day))}${
          multi ? ` · ${X.models[cur]}` : ""
        } · ${mode === "q" && byModel[cur].quarters ? X.quarter : X.hourly} · ${X.ctNote}`,
      });
      reveal = false;
      legendBox.replaceChildren(fanLegend(shownSpec, name, hasActual));
      if (hero) {
        metaBox.replaceChildren(
          metaLine(data, hasActual || (data.hours ?? []).some((h) => h.actual !== null), cur),
        );
        const line = takeaway(medianSeries(data, cur));
        if (takeawayEl && line) takeawayEl.textContent = line;
      }
      if (badges) {
        const replay = data[cur]!.replay ?? badges.replay?.(cur);
        badges.host.replaceChildren(
          ...(replay === true ? [infoBadge(X.replayTag, X.replayNote, false)] : []),
          ...modelBadges(data, cur, avail, false),
        );
      }
      switchCtl?.set(cur);
      // 15-min toggle: only while the shown model has quarters
      if (resCtl) resCtl.root.style.display = byModel[cur].quarters ? "inline-flex" : "none";
      renderProb();
    };

    /* options under the legend: the model switch, the hourly / 15-min
       toggle, exceedance strip on/off with its threshold — all remembered
       per visitor */
    const opts = el("div", {
      display: "flex",
      flexWrap: "wrap",
      justifyContent: "center",
      alignItems: "center",
      gap: "0.5rem 1.5rem",
      marginTop: "0.75rem",
      fontFamily: "var(--font-mono)",
      fontSize: "0.7rem",
      textTransform: "uppercase",
      letterSpacing: "0.15em",
      color: "var(--color-text-secondary)",
    });
    const check = (label: string, on: boolean, onChange: (v: boolean) => void): HTMLLabelElement => {
      // the whole label is the target (≥ 44 px tall on touch via .lc-tap)
      const lab = el("label", {
        display: "inline-flex",
        alignItems: "center",
        gap: "0.45rem",
        cursor: "pointer",
      });
      lab.className = "lc-tap";
      const box = el("input", { accentColor: "var(--color-accent)", margin: "0" });
      box.type = "checkbox";
      box.checked = on;
      box.addEventListener("change", () => onChange(box.checked));
      lab.append(box, document.createTextNode(label));
      return lab;
    };
    /* the two segmented controls sit together (and wrap together on
       phones): model switch — only when the day has more than one model;
       a lone model is simply the forecast — then hourly / 15-min, only
       when some model has quarters */
    const segs = el("span", {
      display: "inline-flex",
      flexWrap: "wrap",
      justifyContent: "center",
      alignItems: "center",
      gap: "0.5rem 0.75rem",
    });
    if (multi) {
      switchCtl = modelSwitch(avail, cur);
      segs.append(switchCtl.root);
      onModelChange(opts, () => {
        cur = pickModel(data.primary, avail) ?? def;
        render();
      });
    }
    if (avail.some((k) => byModel[k].quarters)) {
      resCtl = segmented([X.hourly, X.quarter], X.resolution, (i) => {
        mode = i === 0 ? "h" : "q";
        render();
      });
      segs.append(resCtl.root);
    }
    if (segs.childElementCount > 0) opts.append(segs);
    const xWrap = el("span", { display: "inline-flex", alignItems: "center", gap: "0.45rem" });
    const xIn = el("input", {
      width: "5.5rem",
      padding: "0.1rem 0.35rem",
      border: "1px solid var(--color-border)",
      background: "var(--color-surface)",
      color: "var(--color-text-primary)",
      fontFamily: "var(--font-mono)",
      fontSize: "0.75rem",
      textAlign: "right",
    });
    xIn.type = "number";
    xIn.step = "10";
    xIn.value = String(threshold);
    xIn.setAttribute("aria-label", X.probInput);
    xIn.addEventListener("input", () => {
      const v = Number.parseFloat(xIn.value);
      if (!Number.isFinite(v)) return;
      threshold = v;
      prefSet("probX", String(v));
      renderProb();
    });
    xWrap.append(xIn, document.createTextNode("€/MWh"));
    xIn.className = "lc-tap";
    const probCheck = check(X.probToggle, prefGet("prob") === "1", (v) => {
      prefSet("prob", v ? "1" : "0");
      xWrap.style.display = v ? "inline-flex" : "none";
      renderProb();
    });
    xWrap.style.display = prefGet("prob") === "1" ? "inline-flex" : "none";
    const probGroup = el("span", { display: "inline-flex", alignItems: "center", gap: "0.6rem" });
    probGroup.append(probCheck, xWrap);
    opts.className="fan-options";
    if(hero && central && spec.bands.length>1) opts.append(check(lang==="de"?"Alle Spannen":"All ranges",false,v=>{expanded=v;render()}));
    opts.append(probGroup);

    /*
     * Exceedance strip, in the replay report's manner: one cell per hour
     * (or quarter), shaded by P(price > X) from the percentiles, a dot
     * where the cleared price did exceed X. Inset like the chart's plot
     * area (48 px left, 14 px right) so cells sit under their hours.
     * Decorative for assistive tech; a table carries the numbers.
     */
    function renderProb(): void {
      probBox.replaceChildren();
      if (prefGet("prob") !== "1") return;
      const rows = rowsNow();
      const quarter = rows[0].dur < HOUR_MS;
      const pctTxt = (p: number): string => `${p}${pctSuffix}`;
      const label = (e: { p: number; clip: "lo" | "hi" | null }): string =>
        e.clip === "hi"
          ? `>${pctTxt(100 - want[0])}`
          : e.clip === "lo"
            ? `<${pctTxt(100 - want[want.length - 1])}`
            : pctTxt(Math.round(e.p * 100));
      const ex = rows.map((r) => exceedance(r.qs, want, threshold));

      const strip = el("div", {
        margin: "0.9rem 14px 0 48px",
        display: "grid",
        gridTemplateColumns: `repeat(${rows.length}, 1fr)`,
        gap: quarter ? "1px" : "2px",
      });
      strip.setAttribute("aria-hidden", "true");
      rows.forEach((r, i) => {
        const p = ex[i].p;
        const cell = el("div", {
          position: "relative",
          height: quarter ? "22px" : "30px",
          display: "grid",
          placeItems: "center",
          background: `color-mix(in srgb, var(--color-accent) ${Math.round(6 + 94 * p)}%, transparent)`,
          color: p >= 0.5 ? "var(--color-on-accent)" : "var(--color-text-secondary)",
          fontFamily: "var(--font-mono)",
          fontSize: "0.6rem",
        });
        cell.title = `${spanLabel(r)} ${tzAbbr(r.t)}: ${label(ex[i])}`;
        if (!quarter) {
          // tails are not extrapolated: "<1" / ">99" rather than a number
          const e = ex[i];
          const num = el(
            "span",
            {},
            e.clip === "hi"
              ? `>${100 - want[0]}`
              : e.clip === "lo"
                ? `<${100 - want[want.length - 1]}`
                : String(Math.round(p * 100)),
          );
          num.className = "px-heat-num";
          cell.append(num);
        }
        if (r.actual !== null && r.actual > threshold) {
          cell.append(
            el("span", {
              position: "absolute",
              bottom: quarter ? "2px" : "3px",
              left: "50%",
              width: quarter ? "3px" : "5px",
              height: quarter ? "3px" : "5px",
              marginLeft: quarter ? "-1.5px" : "-2.5px",
              borderRadius: "50%",
              background: "var(--color-text-primary)",
              boxShadow: "0 0 0 1.5px var(--color-bg)",
            }),
          );
        }
        strip.append(cell);
      });
      // hour labels under the strip: Berlin 00/03/06/... at hour starts
      const axis = el("div", {
        margin: "0.2rem 14px 0 48px",
        display: "grid",
        gridTemplateColumns: `repeat(${rows.length}, 1fr)`,
        fontFamily: "var(--font-mono)",
        fontSize: "0.6rem",
        color: "var(--color-text-secondary)",
      });
      axis.setAttribute("aria-hidden", "true");
      rows.forEach((r) => {
        const h = hourAt(r.t);
        const m = new Date(r.ms).getUTCMinutes();
        axis.append(el("span", { whiteSpace: "nowrap" }, m === 0 && h % 3 === 0 ? pad2(h) : ""));
      });
      const key = el("p", {
        margin: "0.35rem 14px 0 48px",
        fontFamily: "var(--font-mono)",
        fontSize: "0.62rem",
        letterSpacing: "0.04em",
        color: "var(--color-text-secondary)",
      }, X.probKey);
      const xTxt = fmt0.format(threshold);
      probBox.append(
        strip,
        axis,
        key,
        dataTable(
          X.probTable.replace("{x}", xTxt),
          [X.colTime, X.probCol, L.actual],
          rows.map((r, i) => [
            `${spanLabel(r)} ${tzAbbr(r.t)}`,
            label(ex[i]),
            r.actual !== null ? fmt2.format(r.actual) : "—",
          ]),
        ),
      );
    }

    parent.append(chartBox, legendBox);
    if(hero){
      const toolbar=el("div");toolbar.className="fan-toolbar";toolbar.append(legendBox,opts);parent.append(toolbar,probBox,metaBox);
      if (resCtl) {
        const note=el("p",{},data[cur]?.flat_quarters
          ?(lang==="de"?"Alle vier Viertelstunden entsprechen dem Stundenwert.":"Each quarter-hour uses the hourly forecast.")
          :(lang==="de"?"Die Viertelstunden sind eine Projektion aus der Stundenprognose.":"Quarter-hours are a projection from the hourly forecast."));
        note.className="quarter-note";parent.append(note);
        const update=()=>note.hidden=mode!=="q";update();resCtl.root.addEventListener("click",update);
      }
    } else parent.append(opts,probBox);
    render();
  }

  /*
   * Which bands a fan draws follows from the percentile levels it has:
   * 1–99 (98%, the faintest — rare spikes must visibly land inside the
   * tail), 5–95, 10–90 and 25–75, each only when both edges exist. A full
   * day file has all nine levels; a reduced history entry may have only
   * 10/50/90 and then draws just the 80% band. Tokens stay tied to the
   * range, so a band looks the same wherever it appears.
   */
  function specFor(levels: number[]): FanSpec | null {
    const med = levels.indexOf(50);
    if (med < 0) return null;
    const bands = FAN_BANDS.filter((b) => levels.includes(b.lo) && levels.includes(b.hi)).map(
      (b) => ({
        lo: levels.indexOf(b.lo),
        hi: levels.indexOf(b.hi),
        token: b.token,
        label: pct(b.range),
        range: b.range,
      }),
    );
    return { qLabels: levels.map((p) => (p === 50 ? X.median : pct(p))), med, bands };
  }

  /**
   * Legend in plain words: the median, the 80 % band named as the likely
   * range ("8 in 10 hours"), the other bands as one small nested swatch
   * ("ranges 50 · 90 · 98 %"), actual prices only when there are any.
   * `fanName`: the shown model's name ("" when it is the only model).
   */
  function fanLegend(spec: FanSpec, fanName: string, hasActual: boolean): HTMLDivElement {
    const likely = spec.bands.find((b) => b.range === 80);
    const others = spec.bands.filter((b) => b !== likely);
    const items: [Element, string][] = [];
    let iLikely = -1;
    let iOthers = -1;
    items.push([lineSwatch("--color-fan-median"), fanName ? `${fanName} · ${X.median}` : X.median]);
    if (likely) {
      iLikely = items.length;
      items.push([fanSwatch([likely.token]), X.likely]);
    }
    if (others.length) {
      iOthers = items.length;
      const ranges = [...others].reverse().map((b) => fmt0.format(b.range));
      items.push([fanSwatch(others.map((b) => b.token)), `${X.otherRanges} ${ranges.join(" · ")}${pctSuffix}`]);
    }
    if (hasActual) items.push([dotSwatch("--color-viz-blue"), L.actual]);
    const lg = legendOf(items);
    // the long "likely range" key (German especially) may wrap on phones
    // rather than push the page wider
    if (iLikely >= 0) (lg.children[iLikely] as HTMLElement).style.whiteSpace = "normal";
    // the secondary ranges read smaller than the likely one
    if (iLikely >= 0 && iOthers >= 0) {
      const small = lg.children[iOthers] as HTMLElement;
      small.style.fontSize = "0.6rem";
      small.style.opacity = "0.85";
    }
    return lg;
  }

  /** The headline model of a history entry (its `primary`, else networks). */
  function dayHead(d: HistoryDay): ModelKey | null {
    return headlineOf(
      d.primary,
      MODEL_KEYS.filter((k) => typeof d[k]?.mae === "number"),
    );
  }

  /** History entries' models with a stored curve, in display order. */
  function dayCurveModels(d: HistoryDay): ModelKey[] {
    return MODEL_KEYS.filter((k) => (d[k]?.hours?.length ?? 0) > 0);
  }

  /** A reduced history entry as fan rows: whatever percentile keys it carries. */
  function reducedFan(b: NetsDay | undefined): { rows: FanRow[]; spec: FanSpec } | null {
    const hours = b?.hours;
    if (!hours?.length) return null;
    const rec = (h: object): Record<string, unknown> => h as Record<string, unknown>;
    const have = FAN_LEVELS.filter((p) =>
      hours.every((h) => typeof rec(h)[`q${pad2(p)}`] === "number"),
    );
    const spec = specFor(have);
    if (!spec) return null;
    const rows = hours.map((h) => ({
      t: h.t,
      ms: Date.parse(h.t),
      dur: HOUR_MS,
      qs: have.map((p) => rec(h)[`q${pad2(p)}`] as number),
      actual: h.actual ?? null,
    }));
    return { rows, spec };
  }

  /*
   * Fan chart on a time axis: every row spans [ms, ms + dur), so hours and
   * quarters share one renderer, DST days (23/25 hours, 92/100 quarters)
   * need no special case. Values sit at row centres and are drawn as
   * monotone curves (no overshoot) with prices as dots — the replay
   * report's language. Same house conventions as buildPriceChart: dashed
   * hover guide, DOM tooltip, keyboard stepping, screen-reader table.
   */
  function buildFanChart(
    parent: HTMLElement,
    rows: FanRow[],
    spec: FanSpec,
    /** The shown model's name ("" = the day's only model). */
    fanName: string,
    /** Extra values the y range must cover (the day's other models), so
        switching model never rescales the chart. */
    yExtra: number[],
    opts: {
      height: number;
      /** Hero: height from the .lc-hero-chart CSS instead of `height`. */
      heroClass?: boolean;
      /** Play the draw-on reveal (hero, first paint only). */
      reveal?: boolean;
      ariaLabel: string;
      caption: string;
    },
  ): void {
    const wrap = el("div", { position: "relative", marginTop: opts.heroClass ? "0.5rem" : "1.5rem" });
    const canvas = el("canvas", {
      display: "block",
      width: "100%",
      touchAction: "pan-y",
      cursor: "crosshair",
    });
    if (opts.heroClass) canvas.className = "lc-hero-chart";
    else canvas.style.height = `${opts.height}px`;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", opts.ariaLabel);
    const tip = makeTooltip();
    wrap.append(canvas, tip);
    parent.append(wrap);

    const n = rows.length;
    const t0 = rows[0].ms;
    const t1 = rows[n - 1].ms + rows[n - 1].dur;
    const tz = tzAbbr(rows[0].t);
    const mixedTz = tzAbbr(rows[n - 1].t) !== tz;
    const outer = spec.bands[0];

    const vals: number[] = [...yExtra];
    for (const r of rows) {
      vals.push(r.qs[spec.med]);
      if (outer) vals.push(r.qs[outer.lo], r.qs[outer.hi]);
      if (r.actual !== null) vals.push(r.actual);
    }
    let lo = Math.min(...vals);
    let hi = Math.max(...vals);
    if (hi - lo < 1) {
      lo -= 1;
      hi += 1;
    }
    const padV = (hi - lo) * (opts.heroClass ? 0.16 : 0.08);
    lo -= padV;
    hi += padV;
    const step = niceStep(hi - lo, 4);
    /* Berlin 00/06/12/18h ticks, skipping the first row. */
    const ticks = rows
      .map((r, i) => ({ i, ms: r.ms, h: hourAt(r.t), m: new Date(r.ms).getUTCMinutes() }))
      .filter((k) => k.i > 0 && k.m === 0 && k.h % 6 === 0);

    const PAD = { l: 43, r: 16, t: 24, b: 30 };
    const medians=rows.map(r=>r.qs[spec.med]);
    const low=medians.indexOf(Math.min(...medians)), high=medians.indexOf(Math.max(...medians));
    let W = 0;
    let H = 0;
    let hover = -1;

    /*
     * Draw-on reveal (hero, first paint only): the median draws left →
     * right over 2.4 s with a cubic ease-out (steady, so the eye can follow
     * the pen) while the bands grow outward from it — every percentile eased
     * from the median to its value, from 0.8 s to 3.4 s with an exponential
     * ease-out; prices fade in with the bands.
     * rAF-driven; the chart is fully interactive throughout. Reduced
     * motion (or no reveal) → the final frame at once.
     */
    let pMed = 1;
    let pBand = 1;
    let animQueued = false;
    if (opts.reveal && !reduceMotion) {
      pMed = 0;
      pBand = 0;
    }
    const easeOut = (t: number): number => (t >= 1 ? 1 : 1 - 2 ** (-10 * t));
    const easeOutCubic = (t: number): number => 1 - (1 - t) ** 3;
    let animStart = -1;
    const animate = (now: number): void => {
      // stop when the chart was rebuilt or the fallback already finished it
      if (!canvas.isConnected || (pMed >= 1 && pBand >= 1)) return;
      if (animStart < 0) animStart = now;
      const t = (now - animStart) / 1000;
      pMed = easeOutCubic(Math.min(1, t / 2.4));
      pBand = easeOut(Math.max(0, Math.min(1, (t - 0.8) / 2.6)));
      if (t >= 3.4) pMed = pBand = 1;
      draw();
      if (pMed < 1 || pBand < 1) requestAnimationFrame(animate);
    };

    const ctx = fitCanvas(canvas, (w, h) => {
      W = w;
      H = h;
      draw();
      if ((pMed < 1 || pBand < 1) && !animQueued) {
        animQueued = true;
        requestAnimationFrame(animate);
        // rAF can be starved (background tab, throttled frames): never
        // leave the chart half-drawn — land on the final frame regardless
        window.setTimeout(() => {
          if (pMed < 1 || pBand < 1) {
            pMed = pBand = 1;
            draw();
          }
        }, 4000);
      }
    });
    const px = (ms: number): number => PAD.l + ((W - PAD.l - PAD.r) * (ms - t0)) / (t1 - t0);
    const py = (v: number): number => H - PAD.b - ((H - PAD.t - PAD.b) * (v - lo)) / (hi - lo);

    /* Every value sits at its row's centre: curves and bands run through
       the centres (the replay-report look), prices are dots on them. */
    const cx = (i: number): number => px(rows[i].ms + rows[i].dur / 2);

    function draw(): void {
      if (!W) return;
      const grid = color("--color-grid-line");
      const dim = color("--color-text-secondary");
      const median = color("--color-fan-median");
      const blue = color("--color-viz-blue");
      const ground = color("--color-bg");
      ctx.clearRect(0, 0, W, H);
      ctx.font = MONO;
      ctx.lineWidth = 1;

      ctx.strokeStyle = grid;
      ctx.fillStyle = dim;
      ctx.textAlign = "right";
      for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
        ctx.beginPath();
        ctx.moveTo(PAD.l, py(v));
        ctx.lineTo(W - PAD.r, py(v));
        ctx.stroke();
        ctx.fillText(fmt0.format(v || 0), PAD.l - 8, py(v) + 3);
      }
      ctx.textAlign = "left";
      ctx.fillText("€/MWh", 2, 10);

      ctx.textAlign = "center";
      const hh=(h:number)=>pad2(h)+(W>650?":00":"");
      if(opts.heroClass)ctx.fillText(hh(hourAt(rows[0].t)),px(t0),H-8);
      for (const k of ticks) ctx.fillText(hh(k.h), px(k.ms), H - 8);
      ctx.textAlign = "right";
      ctx.fillText(tz, W, 11);

      // bands, outermost first — opaque graded tints (the report's look),
      // each a smooth area: upper edge forward, lower edge back. During the
      // reveal each edge sits pBand of the way out from the median.
      const qAt = (r: FanRow, k: number): number =>
        pBand >= 1 ? r.qs[k] : r.qs[spec.med] + (r.qs[k] - r.qs[spec.med]) * pBand;
      if (pBand > 0) {
        for (const b of spec.bands) {
          ctx.fillStyle = color(b.token);
          ctx.beginPath();
          monotonePath(
            ctx,
            rows.map((r, i): [number, number] => [cx(i), py(qAt(r, b.hi))]),
          );
          monotonePath(
            ctx,
            rows.map((r, i): [number, number] => [cx(i), py(qAt(r, b.lo))]).reverse(),
            false,
          );
          ctx.closePath();
          ctx.fill();
        }
      }

      // the median: the forecast itself, a smooth solid curve — during the
      // reveal clipped to the part drawn so far
      ctx.save();
      if (pMed < 1) {
        ctx.beginPath();
        ctx.rect(0, 0, PAD.l + (W - PAD.l - PAD.r) * pMed, H);
        ctx.clip();
      }
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.strokeStyle = median;
      ctx.beginPath();
      monotonePath(
        ctx,
        rows.map((r, i): [number, number] => [cx(i), py(r.qs[spec.med])]),
      );
      ctx.stroke();
      ctx.restore();

      if (hover >= 0) crosshair(ctx, cx(hover), PAD.t, H - PAD.b, dim);

      // cleared prices as dots — smaller on the 96-quarter view
      const quarter = rows[0].dur < HOUR_MS;
      const r0 = quarter || W < 480 ? 2.3 : 3.6;
      ctx.globalAlpha = pBand;
      rows.forEach((r, i) => {
        if (r.actual === null) return;
        priceDot(ctx, cx(i), py(r.actual), i === hover ? r0 + 1.2 : r0, blue, ground);
      });
      ctx.globalAlpha = 1;
      ctx.lineWidth = 1;

      if(opts.heroClass && hover<0 && pMed>.96 && low!==high) {
        ctx.save();
        ctx.globalAlpha=Math.min(1,(pMed-.96)*25);
        ctx.font='600 '+(W<500?12:14)+'px "JetBrains Mono Variable",monospace';
        ctx.textBaseline="middle";
        for(const i of [low,high]){
          const x=cx(i),y=py(medians[i]),dir=i===low?1:-1;
          const time=berlinHM.format(new Date(rows[i].ms));
          const label=time+"   "+fmt2.format(medians[i])+" €/MWh";
          const half=ctx.measureText(label).width/2+7;
          const tx=Math.max(PAD.l+half,Math.min(W-half-2,x));
          const edge=outer && py(rows[i].qs[dir===1 ? outer.lo : outer.hi]);
          const reach=Math.max(40,Math.abs((edge??y)-y)+19);
          const ty=Math.max(27,Math.min(H-41,y+dir*reach));
          ctx.strokeStyle=median;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,ty-dir*10);ctx.stroke();
          ctx.fillStyle=ground;ctx.beginPath();ctx.roundRect(tx-half,ty-13,2*half,26,4);ctx.fill();
          ctx.fillStyle=median;ctx.textAlign="center";ctx.fillText(label,tx,ty);
          priceDot(ctx,x,y,4.4,median,ground);
        }
        ctx.restore();
      }
      if (hover >= 0) priceDot(ctx, cx(hover), py(rows[hover].qs[spec.med]), 3, median, ground);
    }

    const eur = (v: number): string => `${fmt2.format(v)}\u00a0€/MWh`;
    const fanTag = fanName ? `${fanName} ` : "";
    parent.append(
      dataTable(
        opts.caption,
        [
          mixedTz ? X.colTime : `${X.colTime} (${tz})`,
          ...spec.qLabels.map((q) => `${fanTag}${q}`),
          L.actual,
        ],
        rows.map((r) => [
          // clock-change days: each row carries its zone (CEST/CET)
          mixedTz ? `${spanLabel(r)} ${tzAbbr(r.t)}` : spanLabel(r),
          ...r.qs.map((v) => fmt2.format(v)),
          r.actual !== null ? fmt2.format(r.actual) : "—",
        ]),
      ),
    );

    /* inner band first in tooltips and announcements — the likeliest range */
    const bandsIn = [...spec.bands].reverse();
    bindHover({
      canvas,
      wrap,
      tip,
      count: n,
      indexAt: (clientX) => {
        const rect = canvas.getBoundingClientRect();
        const ms = t0 + ((clientX - rect.left - PAD.l) / (rect.width - PAD.l - PAD.r)) * (t1 - t0);
        let i = 0;
        while (i < n - 1 && rows[i + 1].ms <= ms) i++;
        return i;
      },
      centerX: (i) => (px(rows[i].ms) + px(rows[i].ms + rows[i].dur)) / 2,
      describe: (i) => {
        const r = rows[i];
        const parts: string[] = [];
        parts.push(`${fanTag}${X.median} ${eur(r.qs[spec.med])}`);
        for (const b of bandsIn) {
          parts.push(`${b.label}: ${fmt2.format(r.qs[b.lo])} – ${fmt2.format(r.qs[b.hi])}`);
        }
        if (r.actual !== null) parts.push(`${L.actual} ${eur(r.actual)}`);
        return `${spanLabel(r)} ${tzAbbr(r.t)}: ${parts.join(", ")}`;
      },
      onHover: (i) => {
        hover = i;
        if (i >= 0) {
          const r = rows[i];
          tip.replaceChildren();
          tipRow(tip, `${spanLabel(r)} ${tzAbbr(r.t)}`, undefined, true);
          tipRow(tip, `${fanTag}${X.median} ${eur(r.qs[spec.med])}`, "var(--color-fan-median)");
          tipRow(tip, ctKwh(r.qs[spec.med]), undefined, true);
          for (const b of bandsIn) {
            tipRow(
              tip,
              `${b.label}  ${fmt2.format(r.qs[b.lo])} – ${fmt2.format(r.qs[b.hi])}`,
              `var(${b.token})`,
            );
          }
          if (r.actual !== null) tipRow(tip, `${L.actual} ${eur(r.actual)}`, "var(--color-viz-blue)");
        }
        draw();
      },
    });
    redrawOnTheme(canvas, draw);
  }

  /* ---- history: hero-level band — 60-day MAE strip + iterating day slot ---- */

  function buildHistory(list: HistoryDay[]): void {
    /* v2: any day scored for a model (mix, networks, t0) switches the strip
       to one model's daily MAE — the visitor's chosen model (the shared
       switch), else each day's default — with per-model scores in the
       summary, tooltips and table. Days without that model's block (before
       go-live, the two LEAR-only days in September, or a model that did
       not run) have no bar. LEAR's top-level v1 fields — including
       `post_gate`, which flagged LEAR backtest seeds — are not drawn in v2.
       A history with no model block anywhere renders exactly as v1. */
    const v2 = list.some((d) => MODEL_KEYS.some((k) => d[k]));
    /* rMAE (the day's MAE over the weekly naive's) replaces the MAE in €/MWh
       when every scored day carries its reference; one unit per chart. An
       older data file without it keeps the plain MAE. */
    const rel =
      v2 &&
      list.every(
        (d) =>
          !MODEL_KEYS.some((k) => d[k]) || (typeof d.naive_mae === "number" && d.naive_mae > 0),
      );
    /** A day's score on the strip's scale: rMAE when `rel`, else the MAE. */
    const rv = (d: HistoryDay, mae: number): number => (rel ? mae / d.naive_mae! : mae);
    /** Score text: "rMAE 0.31" (+ the MAE as secondary) or "MAE 9.26 €/MWh". */
    const scoreText = (d: HistoryDay, mae: number, withMae = true): string =>
      rel
        ? `rMAE ${fmt2.format(rv(d, mae))}${withMae ? ` · MAE ${fmt2.format(mae)} €/MWh` : ""}`
        : `MAE ${fmt2.format(mae)} €/MWh`;
    /** The models the 60 days carry at all, in display order. */
    const present = MODEL_KEYS.filter((k) => list.some((d) => d[k]));
    const multiList = present.length > 1;
    /** The scorecard's model: the visitor's choice when the 60 days carry
        it at all; null = each day's default. */
    const histSel = (): ModelKey | null => {
      const c = chosenModel();
      return c && present.includes(c) ? c : null;
    };
    /** The model a day is scored by in the strip: the chosen one (none
        when the day lacks it — an empty slot), else the day's default. */
    const barKey = (d: HistoryDay): ModelKey | null => {
      const s = histSel();
      return s ? (d[s] ? s : null) : dayHead(d);
    };
    const barBlock = (d: HistoryDay): NetsDay | undefined => {
      const k = barKey(d);
      return k ? d[k] : undefined;
    };
    // provisional days (partial actuals, MAE still moving) and fallback
    // editions stay out of the headline mean — it scores only regular
    // pre-gate forecasts. v1 also drops post-gate reconstructions.
    const final = list.filter(
      (d) => d.partial === undefined && !d.post_gate && !d.evening && !d.load_surrogate,
    );
    /** Tooltip/label text for a day whose standing forecast was a fallback
        edition — in v2 the scored model's own flags. */
    const fallbackLabel = (d: HistoryDay): string | null => {
      const f = v2 ? barBlock(d) : d;
      return f?.evening ? X.eveningLegend : f?.load_surrogate ? X.surrogateLegend : null;
    };
    const last30 = (final.length > 0 ? final : list).slice(-30);
    const mean30 = last30.reduce((s, d) => s + d.mae, 0) / last30.length;
    const hasCurve = (d: HistoryDay): boolean =>
      v2 ? dayCurveModels(d).length > 0 : Boolean(d.hours);

    /* Days published with an hourly curve — only these can fill the slot. */
    const curveIdx: number[] = [];
    list.forEach((d, i) => {
      if (hasCurve(d)) curveIdx.push(i);
    });
    const hasSlot = curveIdx.length > 0;

    /*
     * Two hero-level columns: the MAE strip and, next to it, a slot showing
     * one day's full curve against the real prices. The slot cycles through
     * the scored days on its own; selecting a bar pins one. auto-fit keeps
     * the columns side by side on wide screens and stacks them on phones
     * without media queries.
     */
    const band = el("div", {
      display: "grid",
      gap: "1.5rem 2.5rem",
      gridTemplateColumns: hasSlot ? "repeat(auto-fit, minmax(min(21rem, 100%), 1fr))" : "1fr",
      alignItems: "start",
    });
    /* v2: overview (strip + slot) ⇄ day detail (the full front-page view
       of one past day). The detail box is filled lazily by openDetail. */
    const detail = el("div", { display: "none", minWidth: "0" });
    let viewSeg: { root: HTMLElement; set: (i: number) => void } | null = null;
    /* the scorecard's model switch (the day detail carries its own, in
       its options row): lit on the chosen model, else on the latest
       day's default */
    let histSwitch: { root: HTMLElement; set: (k: ModelKey) => void } | null = null;
    const litModel = (): ModelKey =>
      histSel() ?? [...list].reverse().map(dayHead).find((k) => k !== null) ?? present[0];
    if (v2) {
      viewSeg = segmented([X.viewOverview, X.viewDay], X.viewAria, (i) => {
        if (i === 1) openDetail(shown >= 0 ? shown : curveIdx[curveIdx.length - 1]);
        else showOverview();
      });
      const bar = el("div", {
        display: "flex",
        flexWrap: "wrap",
        justifyContent: "flex-end",
        alignItems: "center",
        gap: "0.5rem 0.75rem",
        marginBottom: "1rem",
      });
      if (multiList) {
        histSwitch = modelSwitch(present, litModel());
        bar.append(histSwitch.root);
      }
      bar.append(viewSeg.root);
      histRoot.append(bar);
    }
    histRoot.append(band, detail);
    const stripCol = el("div", { minWidth: "0" });
    band.append(stripCol);

    const modelFinal = list.filter((d) => dayHead(d) !== null && d.partial === undefined);
    /* v2 parts that follow the model switch, re-rendered by refreshModel */
    const summaryBox = el("div");
    const keyBox = el("div");
    if (v2 && modelFinal.length > 0) {
      summaryBox.append(summaryBlock(modelFinal));
      stripCol.append(summaryBox);
    } else {
      const stat = el("p", { ...monoLine });
      stat.append(
        el("span", {}, `${L.last60Days} · ${L.meanAbsoluteError} · `),
        el(
          "span",
          { color: "var(--color-text-primary)", fontWeight: "600", whiteSpace: "nowrap" },
          `${X.mean30} ${fmt2.format(mean30)} €/MWh`,
        ),
      );
      stripCol.append(stat);
    }

    // what the bars show, when it is not the plain MAE the summary names
    if (rel) {
      stripCol.append(
        el("p", { ...monoLine, marginTop: "0.75rem" }, `${L.last60Days} · ${L.relativeError}`),
      );
    }
    const wrap = el("div", { position: "relative", marginTop: "0.75rem" });
    const canvas = el("canvas", {
      display: "block",
      width: "100%",
      height: "150px",
      touchAction: "pan-y",
      cursor: "crosshair",
    });
    canvas.setAttribute("role", "img");
    const stripAria = (): string => {
      const s = histSel();
      if (rel) return X.histAriaRel;
      return !v2 ? X.histAria : s && multiList ? X.histAriaModel.replace("{m}", X.models[s]) : X.histAriaV2;
    };
    canvas.setAttribute("aria-label", stripAria());
    const tip = makeTooltip();
    wrap.append(canvas, tip);
    stripCol.append(wrap);

    /** Bar key: the chosen model; without a choice the headline model,
        naming since when it leads when the headline changed within the 60
        days ("headline · mix since 17 Oct"). */
    function headlineKey(): string {
      if (!multiList) return X.models[present[0]];
      const s = histSel();
      if (s) return X.models[s];
      const heads = list.map((d) => dayHead(d));
      const lastK = [...heads].reverse().find((k) => k !== null) ?? null;
      if (!lastK) return X.headlineBars;
      let from = heads.lastIndexOf(lastK);
      while (from > 0 && (heads[from - 1] === lastK || heads[from - 1] === null)) from--;
      while (heads[from] === null) from++;
      const changed = heads.some((k) => k !== null && k !== lastK);
      return changed
        ? `${X.headlineBars} · ${X.models[lastK]} ${X.since} ${dayMed.format(utcDay(list[from].day))}`
        : `${X.headlineBars} · ${X.models[lastK]}`;
    }

    /** The strip's key: the bars' model, plus the replayed-day mark when
        any of its bars is a replay. */
    function stripKey(): HTMLElement {
      const items: [Element, string][] = [[lineSwatch("--color-accent"), headlineKey()]];
      if (list.some((d) => barBlock(d)?.replay)) {
        const hollow = el("span", {
          display: "inline-block",
          width: "8px",
          height: "11px",
          border: "1px solid var(--color-accent)",
          background: "hsl(from var(--color-accent) h s l / 0.25)",
          marginRight: "0.5rem",
          verticalAlign: "middle",
        });
        items.push([hollow, X.replayLegend]);
      }
      const lg = legendOf(items);
      lg.style.marginTop = "0.5rem";
      // the headline key can be long (German especially): let it wrap
      (lg.children[0] as HTMLElement).style.whiteSpace = "normal";
      return lg;
    }
    if (v2) {
      keyBox.append(stripKey());
      stripCol.append(keyBox);
    } else if (list.some((d) => d.post_gate)) {
      // recovered days need their color explained; live days need no legend
      const legend = el("p", {
        marginTop: "0.5rem",
        fontFamily: "var(--font-mono)",
        fontSize: "0.7rem",
        textTransform: "uppercase",
        letterSpacing: "0.15em",
        color: "var(--color-text-secondary)",
      });
      legend.append(
        el("span", {
          display: "inline-block",
          width: "14px",
          height: "3px",
          background: "var(--color-viz-orange)",
          marginRight: "0.5rem",
          verticalAlign: "middle",
        }),
        document.createTextNode(X.postGateLegend),
      );
      stripCol.append(legend);
    }

    /** v1: the day's MAE plus its flags, as table/label text. */
    const v1Mae = (d: HistoryDay): string =>
      `${fmt2.format(d.mae)}${
        d.partial !== undefined ? ` (${X.provisional}, ${d.partial}/24 h)` : ""
      }${d.post_gate ? ` (${X.postGateLegend})` : ""}${
        fallbackLabel(d) ? ` (${fallbackLabel(d)})` : ""
      }`;
    /** v2: one model's MAE on a day, with its provenance flags. */
    const modelMae = (b: NetsDay | undefined, d: HistoryDay): string =>
      b
        ? `${fmt2.format(rv(d, b.mae))}${b.replay ? ` (${X.replayTag})` : ""}${
            b.evening ? ` (${X.eveningLegend})` : b.load_surrogate ? ` (${X.surrogateLegend})` : ""
          }`
        : "—";
    const provTag = (d: HistoryDay): string =>
      d.partial !== undefined ? ` (${X.provisional}, ${d.partial}/24 h)` : "";
    stripCol.append(
      v2
        ? dataTable(
            rel ? X.histTableRel : X.histTableV2,
            [
              X.colDay,
              ...(multiList ? [X.colHeadline] : []),
              ...present.map((k) => `${rel ? "rMAE" : "MAE"} ${X.models[k]}`),
              ...(rel ? ["MAE €/MWh"] : []),
            ],
            list.map((d) => {
              const k = dayHead(d);
              return [
                dayLong.format(utcDay(d.day)),
                ...(multiList
                  ? [k ? `${X.models[k]} ${fmt2.format(rv(d, d[k]!.mae))}${provTag(d)}` : X.beforeGoLive]
                  : []),
                ...present.map((m) =>
                  !k && !multiList
                    ? X.beforeGoLive
                    : `${modelMae(d[m], d)}${!multiList ? provTag(d) : ""}`,
                ),
                ...(rel ? [k ? fmt2.format(d[k]!.mae) : "—"] : []),
              ];
            }),
          )
        : dataTable(
            X.histTable,
            [X.colDay, "MAE"],
            list.map((d) => [dayLong.format(utcDay(d.day)), v1Mae(d)]),
          ),
    );

    /*
     * The slot. `shown` is the day on display (starts at the most recent
     * scored day); `pinned` stops the cycle after an explicit selection —
     * clicking a bar is how a reader holds a day, a resting mouse doesn't.
     * Each change rebuilds the slot chart — cheap at one small canvas —
     * and the cycle pauses while focused so keyboard reading isn't yanked.
     */
    let shown = hasSlot ? curveIdx[curveIdx.length - 1] : -1;
    let pinned = false;
    let paused = false;
    let inView = true;

    const slotCol = el("div", {
      minWidth: "0",
      border: "1px solid var(--color-border)",
      background: "var(--color-surface)",
      boxShadow: "var(--shadow-card)",
      padding: "1rem 1.25rem 1.25rem",
    });
    const slotHead = el("div", {
      display: "flex",
      flexWrap: "wrap",
      alignItems: "baseline",
      columnGap: "1.25rem",
      rowGap: "0.4rem",
      fontFamily: "var(--font-mono)",
      fontSize: "0.75rem",
      textTransform: "uppercase",
      letterSpacing: "0.12em",
    });
    const slotBody = el("div");
    if (hasSlot) {
      slotCol.append(slotHead, slotBody);
      band.append(slotCol);
    }

    /** The model a history entry's stored curve is drawn for: the chosen
        one when the day stored its curve, else the day's default. */
    const slotModel = (d: HistoryDay): ModelKey | null => pickModel(d.primary, dayCurveModels(d));

    /**
     * A history entry's reduced fan: the shown model's stored bands
     * (usually 10–90) + median and the price dots; the y range also covers
     * the day's other stored curves, so switching never rescales it.
     * False when the entry has no usable model curve.
     */
    function reducedDayChart(parent: HTMLElement, d: HistoryDay, height: number, small: boolean): boolean {
      const k = slotModel(d);
      const fan = k ? reducedFan(d[k]) : null;
      if (!k || !fan) return false;
      const curves = dayCurveModels(d);
      const multi = curves.length > 1;
      const yExtra: number[] = [];
      for (const m of curves) {
        const f = m === k ? null : reducedFan(d[m]);
        if (!f) continue;
        const o = f.spec.bands[0];
        for (const r of f.rows) {
          yExtra.push(r.qs[f.spec.med]);
          if (o) yExtra.push(r.qs[o.lo], r.qs[o.hi]);
        }
      }
      const name = multi ? X.models[k] : "";
      buildFanChart(parent, fan.rows, fan.spec, name, yExtra, {
        height,
        ariaLabel: X.slotFanAria,
        caption: `${X.fanTable} — ${dayLong.format(utcDay(d.day))}${multi ? ` · ${X.models[k]}` : ""}`,
      });
      const lg = fanLegend(fan.spec, name, fan.rows.some((r) => r.actual !== null));
      if (small) {
        lg.style.fontSize = "0.62rem";
        lg.style.gap = "0.3rem 1rem";
      }
      parent.append(lg);
      return true;
    }

    function renderSlot(): void {
      if (shown < 0) return;
      const d = list[shown];
      const sm = v2 ? slotModel(d) : null;
      const slotReplay = sm ? d[sm]?.replay : false;
      slotHead.replaceChildren(
        el(
          "span",
          { color: "var(--color-text-primary)", fontWeight: "600" },
          dayLong.format(utcDay(d.day)),
        ),
        el(
          "span",
          { color: "var(--color-text-secondary)" },
          `${dayScoreText(d)}${slotReplay ? ` · ${X.replayTag}` : ""}`,
        ),
      );
      if (v2) {
        const open = el(
          "button",
          {
            border: "1px solid var(--color-border)",
            background: "none",
            padding: "0.15rem 0.5rem",
            fontFamily: "var(--font-mono)",
            fontSize: "0.65rem",
            textTransform: "uppercase",
            letterSpacing: "0.15em",
            color: "var(--color-accent)",
            cursor: "pointer",
          },
          `${X.openDay} →`,
        );
        open.type = "button";
        open.className = "lc-tap";
        open.addEventListener("click", () => openDetail(shown));
        slotHead.append(open);
      }
      if (pinned) {
        const unpin = el(
          "button",
          {
            marginLeft: "auto",
            border: "1px solid var(--color-border)",
            background: "none",
            padding: "0.15rem 0.5rem",
            fontFamily: "var(--font-mono)",
            fontSize: "0.65rem",
            textTransform: "uppercase",
            letterSpacing: "0.15em",
            color: "var(--color-text-secondary)",
            cursor: "pointer",
          },
          X.unpin,
        );
        unpin.type = "button";
        unpin.addEventListener("click", () => {
          pinned = false;
          renderSlot();
          draw();
          canvas.focus({ preventScroll: true });
        });
        slotHead.append(unpin);
      }
      slotBody.replaceChildren();
      if (v2) {
        if (!reducedDayChart(slotBody, d, 190, true)) {
          slotBody.append(el("p", { ...monoLine, marginTop: "1rem" }, X.noCurve));
        }
      } else {
        buildPriceChart(slotBody, [{ day: d.day, hours: d.hours! }], {
          height: 190,
          ariaLabel: X.dayAria,
          caption: `${X.mainTable} — ${dayLong.format(utcDay(d.day))}`,
          ...(d.post_gate ? { forecastColor: "--color-viz-orange" } : {}),
        });
      }
    }

    /** Bar select (click / Enter): pin the day; selecting it again unpins. */
    const activate = (i: number): void => {
      if (i < 0 || !hasCurve(list[i])) return;
      if (pinned && shown === i) {
        pinned = false;
      } else {
        pinned = true;
        shown = i;
      }
      renderSlot();
      draw();
    };

    /** Score line of a day: every model's MAE (v2) or the single MAE (v1),
        plus provisional / fallback-edition flags. */
    function dayScoreText(d: HistoryDay): string {
      let base: string;
      if (v2) {
        const ms = MODEL_KEYS.filter((k) => d[k]);
        base = !ms.length
          ? X.beforeGoLive
          : rel
            ? ms
                .map((k) => `${modelName(k, d.day)} ${scoreText(d, d[k]!.mae)}`)
                .join(" · ")
            : X.dayScores.replace(
                "{list}",
                ms.map((k) => `${modelName(k, d.day)} ${fmt2.format(d[k]!.mae)}`).join(" · "),
              );
      } else {
        base = `MAE ${fmt2.format(d.mae)} €/MWh`;
      }
      return `${base}${d.partial !== undefined ? ` · ${X.provisional} ${d.partial}/24 h` : ""}${
        !v2 && d.post_gate ? ` · ${X.postGateLegend}` : ""
      }${fallbackLabel(d) ? ` · ${fallbackLabel(d)}` : ""}`;
    }

    /*
     * Day detail: one past day in the same view as the front-page forecast
     * — full fan, model switch, 15-min toggle, price dots — from its per-day
     * file public/data/days/YYYY-MM-DD.json (same shape as a v2
     * latest.json), fetched when the day is opened and cached. A missing
     * or pre-v2 file falls back to the history entry's reduced fan (with a
     * note). Opening a day pins it in the overview too, and stops both
     * rotations — the reader is exploring now.
     */
    const dayFiles = new Map<string, Promise<LatestPayload | null>>();
    const dayFile = (day: string): Promise<LatestPayload | null> => {
      let p = dayFiles.get(day);
      if (!p) {
        p = fetchJson<LatestPayload>(`/data/days/${day}.json`);
        dayFiles.set(day, p);
      }
      return p;
    };
    let detailSeq = 0;
    /** The open day detail is the reduced fallback (no fan view of its own
        to follow the model switch). */
    let detailReduced = false;

    function showOverview(): void {
      detail.style.display = "none";
      band.style.display = "grid";
      viewSeg?.set(0);
      // the day detail carries its own model switch in its options row
      if (histSwitch) histSwitch.root.style.display = "inline-flex";
      renderSlot();
      draw();
    }

    function openDetail(i: number): void {
      if (i < 0 || !hasCurve(list[i])) return;
      pinned = true;
      shown = i;
      band.style.display = "none";
      detail.style.display = "block";
      viewSeg?.set(1);
      if (histSwitch) histSwitch.root.style.display = "none";
      const d = list[i];
      const seq = ++detailSeq;

      const pos = curveIdx.indexOf(i);
      const navBtn = (label: string, arrow: string, to: number | undefined): HTMLButtonElement => {
        const b = el(
          "button",
          {
            border: "1px solid var(--color-border)",
            background: "none",
            padding: "0.15rem 0.55rem",
            fontFamily: "var(--font-mono)",
            fontSize: "0.75rem",
            color: to === undefined ? "var(--color-border)" : "var(--color-text-secondary)",
            cursor: to === undefined ? "default" : "pointer",
          },
          arrow,
        );
        b.type = "button";
        b.className = "lc-tap lc-tap-sq";
        b.setAttribute("aria-label", label);
        if (to === undefined) b.disabled = true;
        else b.addEventListener("click", () => openDetail(to));
        return b;
      };
      const head = el("div", {
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        columnGap: "1rem",
        rowGap: "0.4rem",
        fontFamily: "var(--font-mono)",
        fontSize: "0.75rem",
        textTransform: "uppercase",
        letterSpacing: "0.12em",
      });
      const title = el(
        "span",
        { color: "var(--color-text-primary)", fontWeight: "600" },
        dayLong.format(utcDay(d.day)),
      );
      head.append(
        navBtn(X.prevDay, "←", pos > 0 ? curveIdx[pos - 1] : undefined),
        title,
        navBtn(X.nextDay, "→", pos >= 0 && pos < curveIdx.length - 1 ? curveIdx[pos + 1] : undefined),
        el("span", { color: "var(--color-text-secondary)" }, dayScoreText(d)),
      );
      const body = el("div", { minHeight: "360px" });
      body.append(el("p", { ...monoLine, marginTop: "1.5rem" }, X.loading));
      detail.replaceChildren(head, body);

      void dayFile(d.day).then((file) => {
        if (seq !== detailSeq || !detail.isConnected) return; // another day opened meanwhile
        body.replaceChildren();
        const fileModels = file && (file.schema ?? 1) >= 2 ? modelsOf(file) : [];
        // the shown model's badges (replayed, fallback, mixed editions);
        // the fan view keeps them in step with its model switch
        const badgeHost = el("span", { display: "contents" });
        head.append(badgeHost);
        if (file && fileModels.length > 0) {
          detailReduced = false;
          buildFanView(body, { ...file, delivery_day: file.delivery_day ?? d.day }, 300, false, {
            host: badgeHost,
            replay: (k) => d[k]?.replay,
          });
          return;
        }
        detailReduced = true;
        if (histSwitch) histSwitch.root.style.display = "inline-flex";
        const k = slotModel(d);
        if (k) {
          if (d[k]?.replay) badgeHost.append(infoBadge(X.replayTag, X.replayNote, false));
          badgeHost.append(
            ...modelBadges(
              { primary: d.primary, primary_fallback: d.primary_fallback },
              k,
              dayCurveModels(d),
              false,
            ),
          );
        }
        body.append(el("p", { ...monoLine, marginTop: "1rem", textTransform: "none" }, X.reducedNote));
        if (reducedDayChart(body, d, 300, false)) return;
        body.replaceChildren(el("p", { ...monoLine, marginTop: "1.5rem" }, X.noCurve));
      });
    }

    /*
     * Auto-cycle: advance every 5 s while unpinned, on screen, and not
     * keyboard-read (focus anywhere in the band pauses; a mouse never
     * does — clicking a bar pins instead). Reduced motion disables the
     * cycling entirely — the slot then just shows the latest scored day
     * until a bar is selected.
     */
    if (curveIdx.length > 1 && !reduceMotion) {
      const iv = window.setInterval(() => {
        if (!slotCol.isConnected) {
          window.clearInterval(iv);
          return;
        }
        if (pinned || paused || !inView || document.hidden) return;
        shown = curveIdx[(curveIdx.indexOf(shown) + 1) % curveIdx.length];
        renderSlot();
        draw();
      }, 5000);
      new IntersectionObserver(
        (entries) => {
          inView = entries.some((e) => e.isIntersecting);
        },
        { threshold: 0.25 },
      ).observe(slotCol);
      band.addEventListener("focusin", () => {
        paused = true;
      });
      band.addEventListener("focusout", () => {
        paused = false;
      });
    }

    const n = list.length;
    // v2: the scale covers every model's MAE, so switching never rescales
    const barMax = (d: HistoryDay): number =>
      v2 ? Math.max(0, ...MODEL_KEYS.map((k) => (d[k] ? rv(d, d[k]!.mae) : 0))) : d.mae;
    const top = (Math.max(...list.map(barMax)) || 1) * 1.15;
    // rMAE: a day the naive happened to hit can run to 2 and more and would
    // flatten every other bar; the scale stops at 1.25, a taller bar is cut
    // there and its label carries the value
    const hi = rel ? Math.min(top, 1.25) : top;
    const step = niceStep(hi, 3);
    // rMAE ticks are fractions (0.5, 1, 1.5), the MAE's whole euros
    const tickFmt = rel ? new Intl.NumberFormat(locale, { maximumFractionDigits: 2 }) : fmt0;
    const PAD = { l: 48, r: 14, t: 12, b: 22 };
    let W = 0;
    let H = 0;
    let hover = -1;
    const ctx = fitCanvas(canvas, (w, h) => {
      W = w;
      H = h;
      draw();
    });
    const px = (i: number): number => PAD.l + ((W - PAD.l - PAD.r) * (i + 0.5)) / n;
    const py = (v: number): number => H - PAD.b - ((H - PAD.t - PAD.b) * Math.min(v, hi)) / hi;

    /*
     * v2 headline: each model's mean MAE on the SAME days — days every
     * model was scored on with its regular edition (evening /
     * load-surrogate fallbacks sit out); with several models only from
     * COMPARE_FROM on, when the networks' input bug was fixed — then the
     * strip's model's own probabilistic scores over all its final days
     * (the chosen model, else each day's default): pinball (mean over the
     * 99 percentiles), the share of hours inside the 10–90 band (target
     * 80%), the 98% coverage and the quarter-hour MAE.
     */
    function summaryBlock(days: HistoryDay[]): HTMLElement {
      const mean = (a: number[]): number =>
        a.length ? a.reduce((s, v) => s + v, 0) / a.length : Number.NaN;
      const num = (v: number, text: string): HTMLSpanElement =>
        el(
          "span",
          { color: "var(--color-text-primary)", fontWeight: "600", whiteSpace: "nowrap" },
          Number.isFinite(v) ? text : "—",
        );
      const multiDays = MODEL_KEYS.filter((k) => days.some((d) => d[k])).length > 1;
      const cmpDays = multiDays ? days.filter((d) => d.day >= COMPARE_FROM) : days;
      const models = MODEL_KEYS.filter((k) => cmpDays.some((d) => d[k]));
      const regular = (d: HistoryDay, k: ModelKey): boolean => {
        const b = d[k];
        return Boolean(b) && !b!.evening && !b!.load_surrogate;
      };
      const both = cmpDays.filter((d) => models.every((k) => regular(d, k)));
      const comp = both.length > 0 ? both : cmpDays.filter((d) => models.every((k) => d[k]));
      const vals = (k: keyof NetsDay): number[] =>
        days.map((d) => barBlock(d)?.[k]).filter((v): v is number => typeof v === "number");
      const sel = histSel();

      const box = el("div");
      box.append(el("p", { ...monoLine }, `${L.last60Days} · ${L.meanAbsoluteError}`));
      const row = (): HTMLParagraphElement =>
        el("p", {
          ...monoLine,
          marginTop: "0.35rem",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "baseline",
          gap: "0.2rem 0.9rem",
          textTransform: "none",
          letterSpacing: "0.04em",
        });
      const pair = (label: string, value: HTMLElement, swatch?: Element): HTMLSpanElement => {
        const s = el("span", { whiteSpace: "nowrap" });
        if (swatch) s.append(swatch);
        s.append(document.createTextNode(`${label} `), value);
        return s;
      };
      const r1 = row();
      models.forEach((k, i) => {
        const m = mean(comp.map((d) => d[k]!.mae));
        const last = i === models.length - 1;
        r1.append(
          pair(
            X.models[k],
            num(m, `${fmt2.format(m)}${last ? " €/MWh" : ""}`),
            // the bars' accent key marks the model the strip shows: a lone
            // model, or the chosen one among several
            models.length === 1 || k === sel ? lineSwatch("--color-accent") : undefined,
          ),
        );
      });
      // plain-words provenance: which days the means cover, how many of
      // those were replayed rather than published live
      const nReplay = comp.filter((d) => models.some((k) => d[k]!.replay)).length;
      const r1b = row();
      r1b.style.marginTop = "0.15rem";
      const daysText =
        models.length > 1
          ? X.sumDays
              .replace("{n}", String(comp.length))
              .replace("{all}", models.length > 2 ? X.sumAll3 : X.sumAll2)
          : X.sumDaysOne.replace("{n}", String(comp.length));
      r1b.append(
        el(
          "span",
          {},
          `${daysText}${nReplay > 0 ? ` · ${X.sumReplayOf.replace("{r}", String(nReplay))}` : ""}`,
        ),
      );
      // why the comparison starts late: the networks' inputs were fixed
      if (multiDays) r1b.append(el("span", {}, L.compareSince));
      const pb = mean(vals("pinball"));
      const cov = mean(vals("cov80"));
      const qh = mean(vals("mae_qh"));
      const r2 = row();
      if (multiDays) {
        r2.append(el("span", { whiteSpace: "nowrap" }, sel ? `${X.models[sel]}:` : X.sumHeadline));
      }
      // pinball + its plain-words gloss; the gloss wraps as its own item
      const pbPair = pair(X.sumPinball, num(pb, fmt2.format(pb)));
      pbPair.style.whiteSpace = "normal";
      pbPair.append(document.createTextNode(" "), el("span", {}, X.sumPinballNote));
      r2.append(
        pbPair,
        pair(X.sumCov, num(cov, pct(cov * 100))),
        el("span", {}, `(${X.sumTarget})`),
      );
      // 98% coverage: only once the producer publishes cov98; one decimal,
      // since near the target a rounded "98%" would hide the gap
      const cov98s = vals("cov98");
      if (cov98s.length > 0) {
        const c98 = mean(cov98s);
        const f1 = new Intl.NumberFormat(locale, { maximumFractionDigits: 1 });
        r2.append(
          pair(X.sumCov98, num(c98, `${f1.format(c98 * 100)}${pctSuffix}`)),
          el("span", {}, `(${X.sumTarget98})`),
        );
      }
      r2.append(pair(X.sumQh, num(qh, `${fmt2.format(qh)} €/MWh`)));
      if (!multiDays && models.length===1 && comp.length){
        const score=el("div");score.className="score";
        const metric=(value:string,title:string,caption:string)=>{
          const item=el("div");item.append(el("span",{},title),el("strong",{},value),el("small",{},caption));return item;
        };
        const maeText=fmt2.format(mean(comp.map(d=>d[models[0]]!.mae)))+" €/MWh";
        // rMAE: the model's error over the weekly naive's on the same days
        // (ratio of the two means); the MAE in €/MWh moves below it
        const ref=comp.filter(d=>typeof d.naive_mae==="number");
        const rmae=mean(ref.map(d=>d[models[0]]!.mae))/mean(ref.map(d=>d.naive_mae!));
        const dayNote=lang==="de"?comp.length+" reguläre Tage":comp.length+" regular days";
        score.append(Number.isFinite(rmae)
            ?metric(fmt2.format(rmae),lang==="de"?"Fehler relativ zur Vorwochen-Prognose (rMAE)":"Error relative to last week's prices (rMAE)",dayNote+" · MAE "+maeText)
            :metric(maeText,lang==="de"?"Mittlerer absoluter Fehler":"Mean absolute error",dayNote),
          metric(pct(cov*100),X.sumCov,lang==="de"?vals("cov80").length+" vollständige Tage":vals("cov80").length+" complete days"));
        const extra=el("details");extra.className="score-more";
        extra.append(el("summary",{},lang==="de"?"Weitere Kennzahlen":"More metrics"),r1b,r2);
        box.replaceChildren(score,extra);
      }else box.append(r1,r1b,r2);
      return box;
    }

    /*
     * v2 strip: one model's daily MAE as accent bars — the chosen model,
     * else each day's default (the day in the slot and the hovered day at
     * full strength, provisional days hollow, replayed days hollow with a
     * faint fill). A day without that model's forecast has no bar; when it
     * is selected or hovered, a faint neutral column marks it. The other
     * models' scores live in the tooltip, the summary and the table —
     * three series over 60 thin bars would bury the bars.
     */
    function drawV2(accent: string, barW: number): void {
      const dim = color("--color-text-secondary");
      list.forEach((d, i) => {
        const x = px(i) - barW / 2;
        const active = i === hover || i === shown;
        const b = barBlock(d);
        if (!b) {
          if (active) {
            ctx.fillStyle = dim;
            ctx.globalAlpha = 0.15;
            ctx.fillRect(x, PAD.t, barW, py(0) - PAD.t);
          }
          return;
        }
        ctx.fillStyle = accent;
        ctx.strokeStyle = accent;
        ctx.globalAlpha = i === shown ? (pinned ? 1 : 0.9) : i === hover ? 0.9 : 0.4;
        const y = py(rv(d, b.mae));
        if (d.partial !== undefined) {
          ctx.strokeRect(x + 0.5, y + 0.5, Math.max(1, barW - 1), py(0) - y - 1);
        } else if (b.replay) {
          // replayed (not published live): hollow bar with a faint fill
          const a = ctx.globalAlpha;
          ctx.globalAlpha = a * 0.3;
          ctx.fillRect(x, y, barW, py(0) - y);
          ctx.globalAlpha = Math.min(1, a + 0.3);
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 0.5, y + 0.5, Math.max(1, barW - 1), py(0) - y - 1);
        } else {
          ctx.fillRect(x, y, barW, py(0) - y);
        }
      });
      ctx.globalAlpha = 1;
    }

    function draw(): void {
      if (!W) return;
      const grid = color("--color-grid-line");
      const dim = color("--color-text-secondary");
      const accent = color("--color-accent");
      ctx.clearRect(0, 0, W, H);
      ctx.font = MONO;
      ctx.lineWidth = 1;

      // gridlines (incl. the zero baseline) + tick labels
      ctx.strokeStyle = grid;
      ctx.fillStyle = dim;
      ctx.textAlign = "right";
      for (let v = 0; v <= hi + 1e-9; v += step) {
        ctx.beginPath();
        ctx.moveTo(PAD.l, py(v));
        ctx.lineTo(W - PAD.r, py(v));
        ctx.stroke();
        ctx.fillText(tickFmt.format(v), PAD.l - 8, py(v) + 3);
      }
      ctx.textAlign = "left";
      ctx.fillText(rel ? "rMAE" : "€/MWh", 2, 10);

      // thin bars; the day on display in the slot (and the hovered day) in
      // accent — the accent bar visibly walks the strip while it cycles.
      // v1: post-gate reconstructions rest in orange so the strip itself
      // shows which scores the live workflow earned and which were backfilled.
      const orange = color("--color-viz-orange");
      const barW = Math.max(1.5, ((W - PAD.l - PAD.r) / n) * 0.55);
      if (v2) {
        drawV2(accent, barW);
        const scores=list.map(d=>{const b=barBlock(d);return b?rv(d,b.mae):-1;});
        const i=scores.indexOf(Math.max(...scores));
        if(i>=0 && scores[i]>0 && hover<0){
          ctx.textAlign=px(i)>W/2?"right":"left";
          ctx.fillStyle=color("--color-text-primary");
          const text=new Intl.DateTimeFormat(locale,{day:"numeric",month:"short",timeZone:"UTC"}).format(utcDay(list[i].day))+"   "+fmt2.format(scores[i])+(rel?(scores[i]>hi?" ↑":""):" €");
          ctx.fillText(text,px(i)+(px(i)>W/2?-8:8),Math.max(14,py(scores[i])+3));
        }
      } else list.forEach((d, i) => {
        const active = i === hover || i === shown;
        ctx.fillStyle = active ? accent : d.post_gate ? orange : dim;
        ctx.strokeStyle = ctx.fillStyle;
        ctx.globalAlpha = i === shown ? (pinned ? 1 : 0.9) : i === hover ? 0.9 : 0.55;
        const x = px(i) - barW / 2;
        // solid bars are final scores; a provisional day (last hours still
        // unauctioned) draws hollow until the post-auction refresh fills it
        if (d.partial !== undefined) {
          ctx.strokeRect(x + 0.5, py(d.mae) + 0.5, Math.max(1, barW - 1), py(0) - py(d.mae) - 1);
        } else {
          ctx.fillRect(x, py(d.mae), barW, py(0) - py(d.mae));
        }
      });
      ctx.globalAlpha = 1;

      // rMAE 1: the weekly naive's own level, a thin dashed line
      if (rel && hi >= 1) {
        ctx.save();
        ctx.strokeStyle = dim;
        ctx.fillStyle = dim;
        ctx.globalAlpha = 0.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(PAD.l, py(1));
        ctx.lineTo(W - PAD.r, py(1));
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.textAlign = "right";
        ctx.fillText(X.naiveLine, W - PAD.r, py(1) - 3);
        ctx.restore();
      }

      // sparse x labels: first, middle, last day
      ctx.globalAlpha = 1;
      ctx.lineWidth = 1;
      ctx.fillStyle = dim;
      ctx.textAlign = "center";
      for (const i of [0, Math.floor((n - 1) / 2), n - 1]) {
        const x = Math.min(Math.max(px(i), PAD.l + 16), W - 28);
        ctx.fillText(dayShort.format(utcDay(list[i].day)), x, H - 6);
      }
    }

    /** A day's models for the tooltip, the bars' model first; `missing`
        names the chosen model when the day lacks it. */
    const tipModels = (d: HistoryDay): { order: ModelKey[]; bar: ModelKey | null; missing: ModelKey | null } => {
      const k = barKey(d);
      const ms = MODEL_KEYS.filter((m) => d[m]);
      return {
        order: k ? [k, ...ms.filter((m) => m !== k)] : ms,
        bar: k,
        missing: k ? null : histSel(),
      };
    };
    /** v2 hover/announcement: every model's MAE, the bars' model first. */
    const v2Describe = (d: HistoryDay): string => {
      const head = dayHead(d);
      if (!head) return X.beforeGoLive;
      const t = tipModels(d);
      const parts = t.order
        .map(
          (m) =>
            `${modelName(m, d.day)} ${scoreText(d, d[m]!.mae)}${
              t.order.length > 1 && m === head ? ` (${X.headline})` : ""
            }${d[m]!.replay ? ` (${X.replayTag})` : ""}`,
        );
      if (t.missing) parts.unshift(X.noModelDay.replace("{m}", X.models[t.missing]));
      return parts.join(", ");
    };

    bindHover({
      canvas,
      wrap,
      tip,
      count: n,
      indexAt: (clientX) => {
        const r = canvas.getBoundingClientRect();
        const f = (clientX - r.left - PAD.l) / (r.width - PAD.l - PAD.r);
        return Math.max(0, Math.min(n - 1, Math.floor(f * n)));
      },
      centerX: (i) => px(i),
      describe: (i) =>
        `${dayLong.format(utcDay(list[i].day))}: ${
          v2 ? v2Describe(list[i]) : `MAE ${fmt2.format(list[i].mae)} €/MWh`
        }${list[i].partial !== undefined ? `, ${X.provisional} ${list[i].partial}/24 h` : ""}${
          !v2 && list[i].post_gate ? `, ${X.postGateLegend}` : ""
        }${fallbackLabel(list[i]) ? `, ${fallbackLabel(list[i])}` : ""}`,
      onHover: (i) => {
        hover = i;
        canvas.style.cursor = i >= 0 && hasCurve(list[i]) ? "pointer" : "crosshair";
        if (i >= 0) {
          const d = list[i];
          tip.replaceChildren();
          tipRow(tip, dayLong.format(utcDay(d.day)), undefined, true);
          if (v2) {
            const head = dayHead(d);
            if (head) {
              const t = tipModels(d);
              // the bars' model first, in their accent; the others dim
              if (t.missing) tipRow(tip, X.noModelDay.replace("{m}", X.models[t.missing]));
              for (const m of t.order) {
                const tag = t.order.length > 1 && m === head ? ` · ${X.headline}` : "";
                tipRow(
                  tip,
                  `${modelName(m, d.day)} ${scoreText(d, d[m]!.mae)}${tag}`,
                  m === t.bar ? "var(--color-accent)" : undefined,
                  m !== t.bar,
                );
              }
              const b = t.bar ? d[t.bar] : undefined;
              if (b?.cov80 !== undefined) {
                tipRow(tip, `${X.sumCov} ${pct(b.cov80 * 100)}`, undefined, true);
              }
              if (b?.replay) tipRow(tip, X.replayLegend, undefined, true);
            } else {
              tipRow(tip, X.beforeGoLive, undefined, true);
            }
          } else {
            tipRow(tip, `MAE ${fmt2.format(d.mae)} €/MWh`);
          }
          if (d.partial !== undefined) {
            tipRow(tip, `${X.provisional} · ${d.partial}/24 h`, undefined, true);
          }
          if (!v2 && d.post_gate) {
            tipRow(tip, X.postGateLegend, "var(--color-viz-orange)", true);
          }
          if (fallbackLabel(d)) {
            tipRow(tip, fallbackLabel(d)!, undefined, true);
          }
          if (hasSlot && !hasCurve(d)) {
            tipRow(tip, X.noCurve, undefined, true);
          }
        }
        draw();
      },
      onActivate: activate,
    });
    redrawOnTheme(canvas, draw);
    renderSlot();

    /* the shared model switch (here, in the hero or in a day detail):
       bars, key, summary, slot and a reduced day detail follow it; a full
       day detail follows through its own fan view */
    if (v2 && multiList) {
      onModelChange(band, () => {
        histSwitch?.set(litModel());
        canvas.setAttribute("aria-label", stripAria());
        if (modelFinal.length > 0) summaryBox.replaceChildren(summaryBlock(modelFinal));
        keyBox.replaceChildren(stripKey());
        renderSlot();
        draw();
        if (detail.style.display !== "none" && detailReduced) openDetail(shown);
      });
    }
  }
}
