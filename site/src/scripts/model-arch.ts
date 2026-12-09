/*
 * NOT MOUNTED since the three-model switch (mix / networks / t0): the
 * model explainer's LEAR tab became the t0 tab, so index.astro no longer
 * renders #model-arch-root or imports this script. Kept for reference.
 *
 * #model-arch-root — the benchmark model (LEAR; the production model until
 * the networks took over on 2026-10-01) as the pipeline's matrix motif,
 * zoomed in. LEAR is linear — no hidden layers — so the figure shows what
 * a linear model actually is: a weight matrix per delivery hour. Columns
 * are the 11 input blocks (24 candidate lags each, 7 weekday dummies =
 * 247); lit cells are the weights that survive the daily LASSO refit,
 * scattered across each column — the real fit (Wed 2024-06-12, 364-day
 * window) only records how many survive per block, not which.
 *
 * Three beats, then the interactive end state: (1) all 247 candidates
 * glow — the price is their weighted sum; (2) the LASSO prunes down to
 * the survivors; (3) the sheet turns out to be a deck of 24 — one matrix
 * per delivery hour — fanning out to 24 hour dots. The replay then steps
 * through the hours so the lit pattern visibly shifts; selecting an hour
 * pins its matrix. A play/pause button sits above the figure; the loop
 * only runs on screen. Under prefers-reduced-motion the finished figure
 * mounts at hour 19 and the dots step it manually.
 *
 * All choreography is CSS keyed off data-beat on the SVG plus an .on
 * class per cell (model-arch.css); the script only toggles state. The
 * viewBox is 360 wide so the whole figure fits a phone with no sideways
 * scroll. initModelArch() runs on astro:page-load (registered in
 * index.astro); strings come from vizLabels keyed by data-lang.
 */
import { siteConfig, vizLabels, type Lang } from "../content/site";
import "./model-arch.css";

/** One row per input block; per-hour counts index SPARSITY rows positionally. */
type HourCounts = [
  number, // priceD1
  number, // priceD2
  number, // priceD3
  number, // priceD7
  number, // loadD
  number, // loadD1
  number, // loadD7
  number, // resD
  number, // resD1
  number, // resD7
  number, // dummies
];

/*
 * Surviving (nonzero) LASSO weights per block, per delivery hour 00–23, from
 * a real fit of the production model: academic variant, 247 candidates,
 * window 364 days, delivery day 2024-06-12 (research repo,
 * _scratch/arch_sparsity.json). Mean 71.4 of 247 survive; min 36, max 112.
 */
const SPARSITY: HourCounts[] = [
  [11, 8, 9, 10, 2, 3, 3, 7, 4, 2, 3], // 00 · 62
  [13, 16, 16, 11, 7, 6, 5, 6, 6, 4, 5], // 01 · 95
  [8, 8, 7, 7, 2, 4, 1, 4, 5, 2, 3], // 02 · 51
  [10, 9, 10, 10, 4, 3, 1, 4, 4, 2, 2], // 03 · 59
  [13, 13, 14, 10, 6, 8, 7, 8, 6, 4, 1], // 04 · 90
  [13, 12, 13, 13, 6, 6, 6, 6, 4, 5, 3], // 05 · 87
  [9, 7, 7, 8, 5, 4, 2, 4, 3, 4, 3], // 06 · 56
  [8, 5, 5, 4, 6, 5, 2, 4, 3, 3, 1], // 07 · 46
  [12, 13, 16, 13, 7, 2, 9, 6, 6, 4, 4], // 08 · 92
  [12, 11, 12, 10, 4, 4, 6, 6, 5, 4, 4], // 09 · 78
  [12, 7, 10, 8, 5, 3, 4, 5, 4, 3, 5], // 10 · 66
  [9, 4, 9, 8, 5, 4, 4, 6, 6, 4, 5], // 11 · 64
  [10, 7, 11, 11, 8, 2, 6, 5, 6, 5, 5], // 12 · 76
  [10, 5, 7, 4, 5, 2, 4, 5, 5, 6, 3], // 13 · 56
  [9, 8, 10, 6, 5, 2, 5, 6, 5, 5, 2], // 14 · 63
  [9, 3, 6, 5, 4, 4, 2, 6, 2, 2, 4], // 15 · 47
  [10, 12, 8, 8, 7, 3, 5, 6, 4, 2, 4], // 16 · 69
  [7, 6, 8, 7, 5, 3, 4, 2, 4, 2, 3], // 17 · 51
  [15, 13, 15, 16, 6, 6, 6, 7, 7, 4, 4], // 18 · 99
  [17, 13, 17, 17, 7, 10, 7, 8, 6, 6, 4], // 19 · 112
  [8, 9, 8, 7, 3, 6, 3, 8, 4, 3, 5], // 20 · 64
  [16, 14, 14, 14, 8, 7, 5, 9, 6, 7, 3], // 21 · 103
  [11, 13, 15, 12, 9, 8, 5, 7, 4, 6, 2], // 22 · 92
  [4, 5, 4, 5, 3, 1, 2, 4, 1, 4, 3], // 23 · 36
];

/* The 11 matrix columns, left to right; cls maps to --mv-c-* via CSS. */
const COLS: { cls: string; candidates: number }[] = [
  { cls: "b-p1", candidates: 24 },
  { cls: "b-p2", candidates: 24 },
  { cls: "b-p3", candidates: 24 },
  { cls: "b-p7", candidates: 24 },
  { cls: "b-load", candidates: 24 },
  { cls: "b-load", candidates: 24 },
  { cls: "b-load", candidates: 24 },
  { cls: "b-res", candidates: 24 },
  { cls: "b-res", candidates: 24 },
  { cls: "b-res", candidates: 24 },
  { cls: "b-dum", candidates: 7 },
];

/* Column groups sharing one label. */
const GROUPS: { key: string; c0: number; c1: number }[] = [
  { key: "archGrpPrice", c0: 0, c1: 3 },
  { key: "archGrpLoad", c0: 4, c1: 6 },
  { key: "archGrpRes", c0: 7, c1: 9 },
  { key: "archGrpCal", c0: 10, c1: 10 },
];

const TOTALS = SPARSITY.map((row) => row.reduce((s, c) => s + c, 0));

/* --- SVG geometry — 360 wide: the whole figure fits a phone --- */
const VB_W = 360;
const VB_H = 292;
/* matrix: 11 columns × 24 rows of cells, row 0 at the bottom */
const MAT_X = 94; // left edge of column 0
const COL_PITCH = 16;
const CELL_W = 12;
const MAT_BOT = 170; // bottom edge of row 0
const ROW_PITCH = 5.5;
const CELL_H = 4;
/* the front sheet framing the matrix, plus two ghost sheets behind it */
const SHEET = { x: 87, y: 32, w: 186, h: 145 };
const SHEET_OFF = 7;
/* the 24 hour dots */
const DOT_Y = 246;
const DOT_X0 = 24;
const DOT_PITCH = (336 - DOT_X0) / 23;
const R_MIN = 2.2;
const R_MAX = 6;

const STEP_MS = 900; // one tick; intro beats hold for a few ticks each
const BEAT_TICKS = 3;

const SVG_NS = "http://www.w3.org/2000/svg";

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string>,
  text?: string,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

const pad2 = (h: number): string => String(h).padStart(2, "0");
const dotX = (h: number): number => DOT_X0 + h * DOT_PITCH;
const fill = (template: string, h: number, n: number): string =>
  template.replace("{h}", String(h)).replace("{n}", String(n));

export function initModelArch(): void {
  const root = document.getElementById("model-arch-root");
  if (!(root instanceof HTMLElement) || root.dataset.archInit) return;
  root.dataset.archInit = "1";
  const lang: Lang = root.dataset.lang === "de" ? "de" : "en";
  const L = vizLabels[lang];
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // --- headline · lede · citation --------------------------------------
  const headline = el("h3", "ma-headline", L.archHeadline);
  const lede = el("p", "ma-lede", L.archLede);
  // the study the model is taken from — the borrowed-model claim, checkable
  const src = el("p", "ma-src");
  const srcLink = el("a", "", L.archSrc);
  srcLink.href = siteConfig.learPaperUrl;
  srcLink.target = "_blank";
  srcLink.rel = "noopener noreferrer";
  src.appendChild(srcLink);

  // --- controls row: play/pause -----------------------------------------
  const controls = el("div", "ma-controls");

  // --- figure ------------------------------------------------------------
  const figwrap = el("div", "ma-figwrap");
  const figure = svg("svg", { viewBox: `0 0 ${VB_W} ${VB_H}`, class: "ma-svg" });
  figure.setAttribute("role", "group");
  figure.setAttribute("aria-label", L.archAria);
  figwrap.appendChild(figure);
  const caption = el("div", "ma-caption");

  // the deck: two ghost sheets behind the front one — 24 matrices deep
  for (let i = 2; i >= 1; i--) {
    figure.appendChild(
      svg("rect", {
        class: "ma-sheet ma-deckpart",
        style: `--d: ${(0.12 * i).toFixed(2)}s`,
        x: String(SHEET.x + SHEET_OFF * i),
        y: String(SHEET.y - SHEET_OFF * i),
        width: String(SHEET.w),
        height: String(SHEET.h),
      }),
    );
  }
  figure.appendChild(
    svg("rect", {
      class: "ma-sheet ma-sheet-front",
      x: String(SHEET.x),
      y: String(SHEET.y),
      width: String(SHEET.w),
      height: String(SHEET.h),
    }),
  );
  figure.appendChild(
    svg(
      "text",
      {
        class: "ma-times ma-deckpart",
        style: "--d: 0.3s",
        x: String(SHEET.x + SHEET.w + SHEET_OFF * 2 + 4),
        y: String(SHEET.y - SHEET_OFF * 2 + 8),
      },
      "× 24",
    ),
  );

  // the matrix cells, per column, row 0 at the bottom
  const cells: SVGRectElement[][] = [];
  let cellIndex = 0;
  COLS.forEach((c, ci) => {
    const col: SVGRectElement[] = [];
    for (let r = 0; r < c.candidates; r++) {
      const cell = svg("rect", {
        class: `ma-cell ${c.cls}`,
        style: `--d: ${(cellIndex * 0.004).toFixed(3)}s`,
        x: String(MAT_X + ci * COL_PITCH),
        y: (MAT_BOT - CELL_H - r * ROW_PITCH).toFixed(1),
        width: String(CELL_W),
        height: String(CELL_H),
      });
      col.push(cell);
      figure.appendChild(cell);
      cellIndex++;
    }
    cells.push(col);
  });

  // group labels in the sheet's upper region — the scatter never reaches it
  // (rows 20+ stay dark, see scatterRows), and the labels only appear once
  // the prune has made it dark up there, so the fan below stays label-free.
  // The weekday label belongs to the single rightmost column: centered it
  // would hang outside the sheet ("Wochentag" especially), so it sits one
  // line lower, right-aligned to the sheet's inner edge.
  for (const g of GROUPS) {
    const single = g.c0 === g.c1;
    const mid = MAT_X + ((g.c0 + g.c1) / 2) * COL_PITCH + CELL_W / 2;
    figure.appendChild(
      svg(
        "text",
        single
          ? { class: "ma-grp ma-grp-end", x: String(MAT_X + g.c1 * COL_PITCH + CELL_W), y: "59" }
          : { class: "ma-grp", x: mid.toFixed(1), y: "48" },
        L[g.key],
      ),
    );
  }

  // fan-out from the deck to the 24 hour dots
  const minT = Math.min(...TOTALS);
  const maxT = Math.max(...TOTALS);
  const radius = (h: number): number =>
    R_MIN + ((R_MAX - R_MIN) * (TOTALS[h] - minT)) / (maxT - minT);
  const fanG = svg("g", { class: "ma-fan ma-deckpart", style: "--d: 0.25s" });
  figure.appendChild(fanG);
  const originX = SHEET.x + SHEET.w / 2;
  const originY = SHEET.y + SHEET.h + 4;
  const fanPaths: SVGPathElement[] = [];
  for (let h = 0; h < 24; h++) {
    const x = dotX(h);
    const yEnd = DOT_Y - radius(h) - 2;
    const p = svg("path", {
      class: "ma-fanline",
      d: `M ${originX} ${originY} C ${originX} ${originY + 26}, ${x.toFixed(1)} ${DOT_Y - 34}, ${x.toFixed(1)} ${yEnd.toFixed(1)}`,
    });
    fanPaths.push(p);
    fanG.appendChild(p);
  }

  // the 24 hour dots — radius encodes total survivors, so "evening hours
  // keep more weights" is visible before any interaction
  const hoursG = svg("g", { class: "ma-hours ma-deckpart", style: "--d: 0.4s" });
  figure.appendChild(hoursG);
  const hourGs: SVGGElement[] = [];
  for (let h = 0; h < 24; h++) {
    const g = svg("g", { class: "ma-hour", tabindex: "0", role: "button" });
    g.setAttribute("aria-label", fill(L.archHourAria, h, TOTALS[h]));
    g.setAttribute("aria-pressed", "false");
    g.appendChild(
      svg("rect", {
        class: "ma-hit",
        x: (dotX(h) - DOT_PITCH / 2).toFixed(1),
        y: String(DOT_Y - 20),
        width: DOT_PITCH.toFixed(1),
        height: "40",
      }),
    );
    g.appendChild(
      svg("circle", { cx: dotX(h).toFixed(1), cy: String(DOT_Y), r: radius(h).toFixed(1) }),
    );
    hourGs.push(g);
    hoursG.appendChild(g);
  }
  // sparse tick labels — 24 numbers don't fit a phone
  for (const h of [0, 6, 12, 18, 23]) {
    hoursG.appendChild(
      svg("text", { class: "ma-tick", x: dotX(h).toFixed(1), y: String(DOT_Y + 20) }, pad2(h)),
    );
  }

  // --- state: beat + selected hour --------------------------------------
  let beat = 0;
  let selected = -1;
  let playing = !reduced;
  let touchPaused = false;
  let inView = false;

  /* Beat order tells the story in causal order: (1) one sheet, every
     candidate glows — the price is their weighted sum; (2) the OUTPUTS
     arrive — the deck of 24 fans out to the hour dots — before any matrix
     changes; (3) only then the LASSO prunes. */
  function setBeat(b: number): void {
    beat = b;
    figure.setAttribute("data-beat", String(b));
    if (b === 1) caption.textContent = L.archBeatSum;
    if (b === 2) caption.textContent = L.archBeatDeck;
    if (b === 3) caption.textContent = L.archBeatPrune;
  }

  /* WHICH cells light is presentational — the fit only records how many
     weights survive per block, and the survivors are scattered across the
     lags, not the first n (a bottom-fill would claim "the model always
     keeps the earliest hours", which is false). A shuffle seeded per
     (hour, column) scatters them repeatably: an hour always shows the same
     pattern, and different hours show visibly different ones. Rows 20+
     never light so the group labels above keep their dark backdrop (the
     real max is 17 survivors in a column, so nothing is ever clipped). */
  const SCATTER_ROWS = 20;
  function scatterRows(h: number, ci: number, n: number, candidates: number): Set<number> {
    const rows = Math.min(candidates, SCATTER_ROWS);
    let s = (h * 24 + ci + 1) * 2654435761;
    const rand = (): number => {
      s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const order = Array.from({ length: rows }, (_, i) => i);
    for (let i = rows - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    return new Set(order.slice(0, n));
  }

  function select(h: number): void {
    selected = h;
    cells.forEach((col, ci) => {
      const lit = scatterRows(h, ci, SPARSITY[h][ci], col.length);
      col.forEach((cell, r) => cell.classList.toggle("on", lit.has(r)));
    });
    hourGs.forEach((g, i) => {
      g.classList.toggle("is-active", i === h);
      g.setAttribute("aria-pressed", String(i === h));
    });
    fanPaths.forEach((p, i) => p.classList.toggle("is-active", i === h));
    if (beat === 3) caption.textContent = fill(L.archCaption, h, TOTALS[h]);
  }

  const playBtn = el("button", "ma-play");
  playBtn.type = "button";
  function setPlaying(p: boolean): void {
    playing = p;
    playBtn.dataset.playing = p ? "1" : "0";
    playBtn.setAttribute("aria-label", p ? L.archPause : L.archPlay);
  }

  // one driver: intro beats hold for a few ticks, then the hours cycle
  let ticksInBeat = 0;
  const advance = (): void => {
    ticksInBeat++;
    if (beat < 3) {
      if (ticksInBeat >= BEAT_TICKS) {
        ticksInBeat = 0;
        setBeat(beat + 1);
      }
      return;
    }
    // let the prune land and be read before the hour tour starts
    if (ticksInBeat < BEAT_TICKS) return;
    select((selected + 1) % 24);
  };

  if (!reduced) {
    playBtn.dataset.playing = "1";
    playBtn.setAttribute("aria-label", L.archPause);
    playBtn.appendChild(
      svg("svg", { class: "ma-ic ma-ic-play", viewBox: "0 0 12 12", "aria-hidden": "true" }),
    );
    playBtn.appendChild(
      svg("svg", { class: "ma-ic ma-ic-pause", viewBox: "0 0 12 12", "aria-hidden": "true" }),
    );
    playBtn
      .querySelector(".ma-ic-play")!
      .appendChild(svg("path", { d: "M 2.5 1.5 L 10.5 6 L 2.5 10.5 Z", fill: "currentColor" }));
    const pauseIc = playBtn.querySelector(".ma-ic-pause")!;
    pauseIc.appendChild(
      svg("rect", { x: "2.5", y: "1.5", width: "2.6", height: "9", fill: "currentColor" }),
    );
    pauseIc.appendChild(
      svg("rect", { x: "6.9", y: "1.5", width: "2.6", height: "9", fill: "currentColor" }),
    );
    playBtn.addEventListener("click", () => {
      setPlaying(!playing);
      if (playing) advance(); // immediate feedback, not a 0.9 s wait
    });
    controls.appendChild(playBtn);

    const timer = window.setInterval(() => {
      if (!root.isConnected) {
        window.clearInterval(timer);
        return;
      }
      if (!playing || touchPaused || !inView || document.hidden) return;
      advance();
    }, STEP_MS);
  }

  // selecting an hour pins it: the replay stops, the matrix is yours —
  // an explicit click or focus, never a passing pointer
  hourGs.forEach((g, h) => {
    const pick = (): void => {
      setPlaying(false);
      if (beat < 3) setBeat(3);
      select(h);
    };
    g.addEventListener("click", pick);
    g.addEventListener("focus", pick);
  });

  // a mouse never pauses the replay — the dots and the play button are the
  // explicit controls; a tap (no controls in reach mid-read) still holds
  // the figure until the next tap lands outside. A scroll flick that starts
  // on the figure is NOT a tap: the browser fires pointercancel when it
  // claims the gesture for scrolling, and that lifts the hold — else a
  // phone pauses the replay just by scrolling here.
  for (const zone of [figwrap, caption]) {
    zone.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "touch") touchPaused = true;
    });
    zone.addEventListener("pointercancel", () => {
      touchPaused = false;
    });
  }
  document.addEventListener("pointerdown", function release(e) {
    if (!root.isConnected) {
      document.removeEventListener("pointerdown", release);
      return;
    }
    if (!(e.target instanceof Node) || !root.contains(e.target)) touchPaused = false;
  });

  new IntersectionObserver(
    (entries) => {
      inView = entries.some((x) => x.isIntersecting);
    },
    { threshold: 0.25 },
  ).observe(root);

  root.append(headline, lede, src, controls, figwrap, caption);

  // hour 19, the evening peak, is where the most weights survive
  select(19);
  if (reduced) {
    setBeat(3);
    select(19); // beat is 3 now — re-run for the hour caption
  } else {
    setBeat(1);
  }
}
