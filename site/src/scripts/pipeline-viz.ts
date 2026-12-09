/*
 * #pipeline-root — the pipeline as a replay of one forecast day (D−1)
 * instead of a static flowchart. Five chronological beats on one SVG
 * stage: (1) morning — three source streams converge into the hourly
 * table; (2) late morning — the networks turn it into tomorrow's stepped price
 * curve, published while the auction is open; (3) 12:00 — the gate wall
 * closes like jaws around the band that already passed; (4) 12:45 — the
 * auction clears and the ACTUAL price draws in blue over the forecast,
 * deliberately delayed: the answer exists only after we committed;
 * (5) 18:00 — the official renewables forecast arrives from the right —
 * later in time — and dies at the closed gate.
 *
 * A row of time chips above the figure is the control surface: each chip
 * is a button that stops the autoplay and pins its moment (details render
 * in the panel below); a play/pause button sits at the row's end. The
 * replay auto-advances every few seconds (touch: a tap inside holds it)
 * and only runs while the section is on screen. Under prefers-reduced-motion
 * there is no autoplay: the figure mounts fully assembled and the chips
 * step through the states instantly.
 *
 * All reveal/draw animation is CSS driven by two bits of state the script
 * sets: data-step="N" on the SVG (emphasis + chip styling) and a .pl-on
 * class on each chapter group (cumulative reveal, so paused = everything
 * that has happened so far). Colors are theme tokens plus the --pl-*
 * palette in pipeline-viz.css; the actual-price curve uses the same
 * viz-blue the live charts use for actuals.
 *
 * initPipelineViz() runs on astro:page-load (registered in index.astro);
 * a data flag on the root guards double-init; strings come from vizLabels
 * keyed by the container's data-lang.
 */
import { vizLabels, type Lang } from "../content/site";
import "./pipeline-viz.css";

const SVG_NS = "http://www.w3.org/2000/svg";
const VB_W = 760;
const VB_H = 300;

/* Source streams: vertical anchor, stroke width (≈ data volume), palette,
   a small icon (24-box path(s), drawn scaled next to the label), and the
   explicit stream path. Prices and fuels run flat past the model card and
   only then swoop into the merge; the weather stops AT the card — raw
   weather never reaches the table, its forecasts do. */
const SOURCES = [
  {
    y: 58,
    w: 5,
    c: "--pl-market",
    a: "pipeSrc1a",
    b: "pipeSrc1b",
    // stepped price curve in miniature — the market's own shape
    ic: ["M3 17 h4 v-6 h5 v-5 h5 v8 h4"],
    d: "M 150 58 C 300 58, 315 150, 368 150",
  },
  {
    y: 150,
    w: 4,
    c: "--pl-weather",
    a: "pipeSrc2a",
    b: "pipeSrc2b",
    // cloud
    ic: ["M18 10 h-1.26 A8 8 0 1 0 9 20 h9 a4 4 0 0 0 0-8 z"],
    d: "M 150 150 H 186",
  },
  {
    y: 242,
    w: 2.5,
    c: "--pl-fuel",
    a: "pipeSrc3a",
    b: "pipeSrc3b",
    // flame, outer tongue + inner core
    ic: [
      "M12 3 C 15.5 8, 18 10.5, 18 14.5 A 6 6 0 0 1 6 14.5 C 6 10.5, 8.5 8, 12 3 Z",
      "M12 10.5 C 13.6 12.5, 14.6 13.4, 14.6 15 A 2.6 2.6 0 0 1 9.4 15 C 9.4 13.4, 10.4 12.5, 12 10.5",
    ],
    d: "M 150 242 C 300 242, 315 150, 368 150",
  },
] as const;

const MERGE = { x: 368, y: 150 };
/* The right half of the stage (gate gap, matrix, output curve) rides the
   y=140 lane; the merged band bends up into it after the merge node. */
const LANE = 140;
/* The in-house model card the weather feeds: two tree models (drawn as
   trees) whose outputs — wind, solar and demand forecasts — are what the
   hourly table actually receives, in place of the official feeds. */
const CARD = { x: 188, y: 120, w: 112, h: 60 };
const TREE = "M12 4 v5 M12 9 l-6 8 M12 9 l6 8";
/* Gate wall with a gap the merged band passes through. */
const GATE = { x: 456, w: 8, top: 32, gapTop: 126, gapBot: 154, bot: 266 };
/* The model as a weight matrix — most cells dark, a few lit: LASSO keeps
   only the weights that survive. Name and meta sit below the glyph. */
const MAT = { cx: 568, cy: 134, cols: 5, rows: 4, cell: 7, gap: 3.5 };
const MAT_ON = [1, 5, 8, 12, 14, 19];
const OUT_X0 = 636;
const OUT_X1 = 752;
/* Stepped output curve — a plausible daily shape (two peaks, midday dip) —
   and the "actual" that the auction clears at 12:45, deviating a little. */
const OUT_YS = [148, 140, 124, 110, 120, 136, 114, 128];
const ACT_YS = [153, 146, 119, 105, 125, 140, 108, 133];

const STEP_MS = 4200;
const CHAPTERS = 5;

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

/* Stepped price curve path (24 hourly prices as 8 illustrative steps). */
function steppedPath(ys: readonly number[]): string {
  const stepW = (OUT_X1 - OUT_X0) / ys.length;
  let d = `M ${OUT_X0} ${ys[0]}`;
  ys.forEach((_y, i) => {
    d += ` H ${(OUT_X0 + stepW * (i + 1)).toFixed(1)}`;
    if (i < ys.length - 1) d += ` V ${ys[i + 1]}`;
  });
  return d;
}

export function initPipelineViz(): void {
  const root = document.getElementById("pipeline-root");
  if (!(root instanceof HTMLElement) || root.dataset.vizInit) return;
  root.dataset.vizInit = "1";
  const lang: Lang = root.dataset.lang === "de" ? "de" : "en";
  const L = vizLabels[lang];
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const figbox = el("div", "pl-figbox");
  const figwrap = el("div", "pl-figwrap");
  const fig = svg("svg", { viewBox: `0 0 ${VB_W} ${VB_H}`, class: "pl-svg" });
  fig.setAttribute("role", "group");
  fig.setAttribute("aria-label", L.pipeAria);
  figwrap.appendChild(fig);
  figbox.appendChild(figwrap);

  // one-time swipe hint: text comes from a local lang ternary rather than a
  // new vizLabels key (this affordance is unrelated to the replay's own
  // strings). Purely decorative, hence aria-hidden — the figure's content is
  // reachable without swiping via the chip buttons.
  const swipeHint = el("div", "pl-swipe-hint");
  swipeHint.setAttribute("aria-hidden", "true");
  swipeHint.appendChild(el("span", "pl-swipe-text", lang === "de" ? "Wischen" : "Swipe"));
  swipeHint.appendChild(el("span", "pl-swipe-chevron", "›"));
  figbox.appendChild(swipeHint);

  /* Chapter groups — .pl-on accumulates as the day advances. */
  const chapters: SVGGElement[] = [];
  const chapter = (n: number): SVGGElement => {
    const g = svg("g", { class: `pl-part pl-c${n}` });
    fig.appendChild(g);
    chapters.push(g);
    return g;
  };

  // --- chapter 1 · morning: sources converge into one hourly table -------
  const c1 = chapter(1);
  for (const s of SOURCES) {
    // icon left of the label pair, vertically centered on the text block;
    // 24-box paths scaled to ~14px, stroke width compensated for the scale
    const ic = svg("g", {
      class: "pl-src-ic pl-fade",
      style: `stroke: var(${s.c}); --d: 0.1s`,
      transform: `translate(8 ${s.y - 7}) scale(0.583)`,
    });
    for (const d of s.ic) ic.appendChild(svg("path", { d }));
    c1.appendChild(ic);
    c1.appendChild(
      svg("text", { class: "pl-name pl-fade", x: "30", y: String(s.y - 3) }, L[s.a]),
    );
    c1.appendChild(
      svg("text", { class: "pl-meta pl-fade", x: "30", y: String(s.y + 11) }, L[s.b]),
    );
    c1.appendChild(
      svg("path", {
        class: "pl-stream pl-draw",
        d: s.d,
        pathLength: "1",
        style: `stroke: var(${s.c})`,
        "stroke-width": String(s.w),
      }),
    );
    c1.appendChild(
      svg("path", {
        class: "pl-dash pl-fade",
        d: s.d,
        style: "--d: 0.5s",
        "stroke-width": String(Math.max(1, s.w - 1.5)),
      }),
    );
  }
  // the model card: two tree models with their outputs listed beside them;
  // the card's forecast-colored output stream feeds the merge in place of
  // the official renewables/load feeds
  c1.appendChild(
    svg("rect", {
      class: "pl-srcbox pl-fade",
      style: "--d: 0.25s",
      x: String(CARD.x),
      y: String(CARD.y),
      width: String(CARD.w),
      height: String(CARD.h),
    }),
  );
  const cardCx = CARD.x + CARD.w / 2;
  c1.appendChild(
    svg(
      "text",
      { class: "pl-name pl-center pl-fade", style: "--d: 0.3s", x: String(cardCx), y: "112" },
      L.pipeSurrName,
    ),
  );
  const rows = [
    { ty: 131, base: 143, label: L.pipeSurrRes },
    { ty: 157, base: 169, label: L.pipeSurrLoad },
  ];
  for (const r of rows) {
    const tree = svg("g", {
      class: "pl-srcbox-ic pl-fade",
      style: "--d: 0.4s",
      transform: `translate(198 ${r.ty}) scale(0.7)`,
    });
    tree.appendChild(svg("path", { d: TREE }));
    c1.appendChild(tree);
    c1.appendChild(
      svg(
        "text",
        { class: "pl-srcrow pl-fade", style: "--d: 0.45s", x: "222", y: String(r.base) },
        r.label,
      ),
    );
  }
  // the card's output: our own forecasts, in the forecast color
  const ownD = `M ${CARD.x + CARD.w} 150 H ${MERGE.x}`;
  c1.appendChild(
    svg("path", { class: "pl-own pl-draw", d: ownD, pathLength: "1", style: "--d: 0.4s" }),
  );
  c1.appendChild(
    svg("path", { class: "pl-dash pl-fade", d: ownD, style: "--d: 0.65s", "stroke-width": "2.5" }),
  );
  const bandD = `M ${MERGE.x} ${MERGE.y} C 405 ${MERGE.y}, 425 ${LANE}, ${GATE.x - 4} ${LANE}`;
  c1.appendChild(
    svg("path", { class: "pl-band pl-draw", d: bandD, pathLength: "1", style: "--d: 0.45s" }),
  );
  c1.appendChild(
    svg("path", { class: "pl-dash pl-fade", d: bandD, style: "--d: 0.8s", "stroke-width": "3" }),
  );
  c1.appendChild(
    svg("circle", {
      class: "pl-node pl-fade",
      style: "--d: 0.4s",
      cx: String(MERGE.x),
      cy: String(MERGE.y),
      r: "5",
    }),
  );
  c1.appendChild(
    svg(
      "text",
      { class: "pl-name pl-center pl-fade", style: "--d: 0.5s", x: String(MERGE.x), y: "200" },
      L.pipeMerge,
    ),
  );

  // --- chapter 2 · late morning: the models publish tomorrow's curve -----
  const c2 = chapter(2);
  const matW = MAT.cols * MAT.cell + (MAT.cols - 1) * MAT.gap;
  const matH = MAT.rows * MAT.cell + (MAT.rows - 1) * MAT.gap;
  const matL = MAT.cx - matW / 2;
  const matT = MAT.cy - matH / 2;
  const postD = `M ${GATE.x + GATE.w} ${LANE} H ${(matL - 6).toFixed(1)}`;
  c2.appendChild(svg("path", { class: "pl-band pl-draw", d: postD, pathLength: "1" }));
  c2.appendChild(
    svg("path", { class: "pl-dash pl-fade", d: postD, style: "--d: 0.3s", "stroke-width": "3" }),
  );
  // the weight matrix, cell by cell — the lit ones are the survivors
  for (let r = 0; r < MAT.rows; r++) {
    for (let c = 0; c < MAT.cols; c++) {
      const i = r * MAT.cols + c;
      const on = MAT_ON.includes(i);
      c2.appendChild(
        svg("rect", {
          class: `pl-cell pl-fade${on ? " pl-cell-on" : ""}`,
          style: `--d: ${(0.15 + i * 0.025).toFixed(3)}s`,
          x: (matL + c * (MAT.cell + MAT.gap)).toFixed(1),
          y: (matT + r * (MAT.cell + MAT.gap)).toFixed(1),
          width: String(MAT.cell),
          height: String(MAT.cell),
        }),
      );
    }
  }
  const cx = MAT.cx;
  c2.appendChild(
    svg(
      "text",
      { class: "pl-model-name pl-fade", style: "--d: 0.35s", x: String(cx), y: "172" },
      L.pipeModelName,
    ),
  );
  c2.appendChild(
    svg(
      "text",
      { class: "pl-meta pl-center pl-fade", style: "--d: 0.4s", x: String(cx), y: "185" },
      L.pipeModelMeta1,
    ),
  );
  c2.appendChild(
    svg(
      "text",
      { class: "pl-meta pl-center pl-fade", style: "--d: 0.4s", x: String(cx), y: "196" },
      L.pipeModelMeta2,
    ),
  );
  const leadD = `M ${(matL + matW + 6).toFixed(1)} ${LANE} H ${OUT_X0}`;
  c2.appendChild(
    svg("path", { class: "pl-band pl-draw", d: leadD, pathLength: "1", style: "--d: 0.35s" }),
  );
  c2.appendChild(
    svg("path", {
      class: "pl-out pl-draw",
      d: steppedPath(OUT_YS),
      pathLength: "1",
      style: "--d: 0.5s",
    }),
  );
  // forecast labels ABOVE the curve: the centered model text below the
  // matrix and these end-anchored lines must never share a row — the German
  // strings are long enough to collide when both sit under their subjects
  // (the blue actual keeps its label BELOW the curve, chapter 4)
  c2.appendChild(
    svg(
      "text",
      { class: "pl-name pl-end pl-fade", style: "--d: 0.6s", x: String(OUT_X1), y: "76" },
      L.pipeOutName,
    ),
  );
  c2.appendChild(
    svg(
      "text",
      { class: "pl-meta pl-end pl-fade", style: "--d: 0.6s", x: String(OUT_X1), y: "89" },
      L.pipeOutMeta,
    ),
  );

  // --- chapter 3 · 12:00: the gate closes like jaws around the band ------
  const c3 = chapter(3);
  c3.appendChild(
    svg("rect", {
      class: "pl-wall pl-wall-t",
      x: String(GATE.x),
      y: String(GATE.top),
      width: String(GATE.w),
      height: String(GATE.gapTop - GATE.top),
    }),
  );
  c3.appendChild(
    svg("rect", {
      class: "pl-wall pl-wall-b",
      x: String(GATE.x),
      y: String(GATE.gapBot),
      width: String(GATE.w),
      height: String(GATE.bot - GATE.gapBot),
    }),
  );
  c3.appendChild(
    svg("text", { class: "pl-name pl-center pl-fade", x: "460", y: "20" }, L.pipeGateTime),
  );
  c3.appendChild(
    svg(
      "text",
      { class: "pl-meta pl-center pl-fade", style: "--d: 0.2s", x: "460", y: "284" },
      L.pipeGateName,
    ),
  );

  // --- chapter 4 · 12:45: the auction clears — the actual price in blue --
  const c4 = chapter(4);
  c4.appendChild(
    svg("path", {
      class: "pl-act pl-draw",
      d: steppedPath(ACT_YS),
      pathLength: "1",
      style: "--d: 0.45s", // deliberately late: the answer arrives after the fact
    }),
  );
  c4.appendChild(
    svg(
      "text",
      { class: "pl-meta pl-end pl-act-label pl-fade", style: "--d: 0.9s", x: String(OUT_X1), y: "211" },
      L.pipeActual,
    ),
  );

  // --- chapter 5 · 18:00: late data arrives from the right, locked out ---
  const c5 = chapter(5);
  c5.appendChild(
    svg(
      "text",
      { class: "pl-meta pl-end pl-fade", x: String(OUT_X1), y: "280" },
      L.pipeLate1,
    ),
  );
  c5.appendChild(
    svg(
      "text",
      { class: "pl-meta pl-end pl-fade", x: String(OUT_X1), y: "292" },
      L.pipeLate2,
    ),
  );
  // travels right-to-left — back in time — and stops dead at the wall
  c5.appendChild(
    svg("path", { class: "pl-late pl-slide", d: "M 750 262 C 645 262, 560 248, 470 236" }),
  );
  c5.appendChild(
    svg("circle", {
      class: "pl-late-end pl-fade",
      style: "--d: 0.55s",
      cx: "470",
      cy: "236",
      r: "2.5",
    }),
  );

  // --- controls: time chips + play/pause ---------------------------------
  const chipsRow = el("div", "pl-chips");
  chipsRow.setAttribute("role", "group");
  chipsRow.setAttribute("aria-label", L.pipeChipsAria);

  const chipBtns: HTMLButtonElement[] = [];
  for (let i = 1; i <= CHAPTERS; i++) {
    const b = el("button", "pl-chip");
    b.type = "button";
    b.setAttribute("aria-pressed", "false");
    b.append(
      el("span", "pl-chip-time", L[`pipeCh${i}Time`]),
      el("span", "pl-chip-name", L[`pipeCh${i}Name`]),
    );
    chipBtns.push(b);
    chipsRow.appendChild(b);
  }

  // --- detail panel -------------------------------------------------------
  const detail = el("div", "pv-detail");
  const detailTitle = el("h3", "pv-detail-title");
  const detailBody = el("p", "pv-detail-body");
  detail.append(detailTitle, detailBody);

  // --- state machine ------------------------------------------------------
  let step = 0;
  let playing = !reduced;
  let touchPaused = false;
  let inView = false;
  let programmaticScroll = false;
  let fadeTicking = false;
  let hintDismissed = false;

  /* Where each chapter happens (viewBox x): on narrow screens the figure
     scrolls sideways, so the replay pans to keep the current beat on
     screen instead of playing off to the right. */
  const FOCUS_X = [230, 640, 456, 695, 610]; // ch1 centers on the model card

  /* Edge fade: mask-image on the scroll container, toward whichever side(s)
     still have unscrolled content. Recomputed on scroll (rAF-throttled) and
     resize; layout thresholds are generous (4px) since scrollLeft can land
     on fractional values. */
  function updateEdgeFade(): void {
    const max = figwrap.scrollWidth - figwrap.clientWidth;
    if (max <= 4) {
      figwrap.removeAttribute("data-fade");
      return;
    }
    const x = figwrap.scrollLeft;
    if (x <= 4) figwrap.setAttribute("data-fade", "right");
    else if (x >= max - 4) figwrap.setAttribute("data-fade", "left");
    else figwrap.setAttribute("data-fade", "both");
  }

  function updateHintEligibility(): void {
    figbox.classList.toggle("pl-hint-eligible", figwrap.scrollWidth - figwrap.clientWidth > 4);
  }

  function dismissHint(): void {
    if (hintDismissed) return;
    hintDismissed = true;
    swipeHint.classList.add("pl-hint-hidden");
  }

  /* Scrolls the figure and flags the move as programmatic so the listener
     below doesn't mistake the autoplay's own panning for a user swipe and
     dismiss the hint before anyone has actually swiped. The flag clears once
     scrollLeft stops moving — covers both "auto" and "smooth" behavior
     without relying on the not-yet-universal `scrollend` event. */
  function scrollFigTo(target: number): void {
    programmaticScroll = true;
    figwrap.scrollTo({ left: target, behavior: reduced ? "auto" : "smooth" });
    let last = figwrap.scrollLeft;
    let stable = 0;
    const settle = (): void => {
      const cur = figwrap.scrollLeft;
      if (Math.abs(cur - last) < 0.5) {
        if (++stable >= 3) {
          programmaticScroll = false;
          return;
        }
      } else {
        stable = 0;
        last = cur;
      }
      requestAnimationFrame(settle);
    };
    requestAnimationFrame(settle);
  }

  figwrap.addEventListener(
    "scroll",
    () => {
      if (!programmaticScroll) dismissHint();
      if (!fadeTicking) {
        fadeTicking = true;
        requestAnimationFrame(() => {
          updateEdgeFade();
          fadeTicking = false;
        });
      }
    },
    { passive: true },
  );

  window.addEventListener("resize", () => {
    updateEdgeFade();
    updateHintEligibility();
  });

  /* n = 0 is a brief visual reset between loops: chapters clear, but the
     chips and detail text keep the last chapter so nothing flickers. */
  function setStep(n: number): void {
    step = n;
    fig.setAttribute("data-step", String(n));
    chapters.forEach((g, i) => g.classList.toggle("pl-on", i + 1 <= n));
    if (n < 1) return;
    if (figwrap.scrollWidth > figwrap.clientWidth + 8) {
      const scale = figwrap.scrollWidth / VB_W;
      const target = Math.max(
        0,
        Math.min(
          FOCUS_X[n - 1] * scale - figwrap.clientWidth / 2,
          figwrap.scrollWidth - figwrap.clientWidth,
        ),
      );
      scrollFigTo(target);
    }
    chipBtns.forEach((b, i) => {
      b.setAttribute("aria-pressed", String(i + 1 === n));
      b.classList.toggle("is-now", i + 1 === n);
      b.classList.toggle("is-past", i + 1 < n);
    });
    detailTitle.textContent = L[`pipeStage${n}Title`];
    detailBody.textContent = L[`pipeStage${n}Detail`];
  }

  const playBtn = el("button", "pl-play");
  playBtn.type = "button";

  function setPlaying(p: boolean): void {
    playing = p;
    playBtn.dataset.playing = p ? "1" : "0";
    playBtn.setAttribute("aria-label", p ? L.pipePause : L.pipePlay);
  }

  // arrow, not a declaration: keeps the non-null narrowing on `root`
  const advance = (): void => {
    if (step >= CHAPTERS) {
      // wrap: clear the stage, then replay the day from the morning
      setStep(0);
      window.setTimeout(() => {
        if (playing && root.isConnected) setStep(1);
      }, 350);
    } else {
      setStep(step + 1);
    }
  };

  if (!reduced) {
    playBtn.dataset.playing = "1";
    playBtn.setAttribute("aria-label", L.pipePause);
    playBtn.appendChild(
      svg("svg", { class: "pl-ic pl-ic-play", viewBox: "0 0 12 12", "aria-hidden": "true" }),
    );
    playBtn.appendChild(
      svg("svg", { class: "pl-ic pl-ic-pause", viewBox: "0 0 12 12", "aria-hidden": "true" }),
    );
    playBtn.querySelector(".pl-ic-play")!.appendChild(
      svg("path", { d: "M 2.5 1.5 L 10.5 6 L 2.5 10.5 Z", fill: "currentColor" }),
    );
    const pauseIc = playBtn.querySelector(".pl-ic-pause")!;
    pauseIc.appendChild(svg("rect", { x: "2.5", y: "1.5", width: "2.6", height: "9", fill: "currentColor" }));
    pauseIc.appendChild(svg("rect", { x: "6.9", y: "1.5", width: "2.6", height: "9", fill: "currentColor" }));
    playBtn.addEventListener("click", () => {
      setPlaying(!playing);
      if (playing) advance(); // immediate feedback, not a 4 s wait
    });
    chipsRow.appendChild(playBtn);
  }

  for (let i = 0; i < chipBtns.length; i++) {
    chipBtns[i].addEventListener("click", () => {
      setPlaying(false);
      setStep(i + 1);
    });
  }

  /* A mouse never pauses the replay — the chips and the play button are the
     explicit controls. Touch has no such controls in reach mid-read, so a
     tap inside still holds the figure until the next tap lands outside.
     A scroll flick that starts on the figure is NOT a tap: the browser
     fires pointercancel when it claims the gesture for scrolling, and that
     lifts the hold — else a phone pauses the replay just by scrolling here. */
  for (const zone of [figwrap, detail]) {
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

  if (!reduced) {
    const timer = window.setInterval(() => {
      if (!root.isConnected) {
        window.clearInterval(timer);
        return;
      }
      if (!playing || touchPaused || !inView || document.hidden) return;
      advance();
    }, STEP_MS);
  }

  root.append(chipsRow, figbox, detail);
  updateHintEligibility();
  updateEdgeFade();
  // reduced motion: mount the finished day; otherwise open on the morning
  setStep(reduced ? CHAPTERS : 1);
}
