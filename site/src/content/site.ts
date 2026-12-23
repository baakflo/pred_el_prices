export type Lang = "en" | "de";
export const languages: Lang[] = ["en", "de"];

export const siteConfig = {
  name: "predict",
  url: "https://predict.baakes-systems-modeling.eu",
  mainSiteUrl: "https://baakes-systems-modeling.eu",
  repoUrl: "https://github.com/baakflo/pred_el_prices",
  /** The study the model is taken from (open access). */
  learPaperUrl: "https://doi.org/10.1016/j.apenergy.2021.116983",
  /** The original model and its authors (model card). */
  t0Url: "https://huggingface.co/theforecastingcompany/t0-beta",
  author: "Florian Baakes",
  brand: "BAAKES · SYSTEMS MODELING",
} as const;

export const content = {
  en: {
    meta: {
      title: "predict · day-ahead price forecast",
      description:
        "Probabilistic day-ahead electricity price forecasts for DE-LU: price ranges for every hour from t0-beta by The Forecasting Company, averaged with our version fine-tuned for this market. Published daily before the auction closes.",
      ogLocale: "en_US",
    },
    /* One plain line saying what the chart shows. The chart carries the rest. */
    hero: {
      title: "Day-ahead electricity prices",
      /* credit line under the title: before + link + after */
      model: { before: "Average of ", link: "t0-beta by The Forecasting Company", after: " and our fine-tuned version of it" },
      nudge: "Walk through one day",
    },
    sections: {
      pipeline: { heading: "Before and after the auction" },
      model: { heading: "How t0-beta works" },
      track: {
        heading: "Forecast accuracy",
        lede: "Published forecasts versus auction prices over 60 days. Since 13 December the forecast comes from our fine-tuned t0-beta, and since 23 December from its average with the original.",
      },
    },
    /*
     * Facts: research repo docs/production_v2.md, models/qnn.py,
     * production/nets.py (BODY, N_SEEDS 12, WINDOW_DAYS 1460, PIT 365 d,
     * PRICE_BOUNDS), experiments/qnn_de.py (fuel_cost), models/qh_shape.py.
     */
    netsModel: {
      lede: "The forecast averages two versions of t0-beta: the original by The Forecasting Company and ours, fine-tuned on German day-ahead prices. Each estimates a range of prices for every hour. We adjust the averaged ranges using past forecast errors.",
      tabsAria: "Model",
      tabs: { t0: "t0-beta", quantile: "Earlier quantile network", jsu: "Earlier JSU network" },
      /* Facts: from delivery day 2026-12-23 the published forecast is the
         average of the fine-tuned and the zero-shot t0 (production/mix.py
         ft_share, blend_t0); 2026-12-13..22 the fine-tuned t0 alone; the fine-tuned weights are the t0-nofuel
         release of the code repo. Second fit from delivery day 2026-12-17
         (docs/production_v2.md); test numbers: its replayed forecasts for
         72 days, 2026-09-30..2026-12-11, against the zero-shot log. Named as a third-party model; no
         endorsement implied. */
      t0: {
        points: [
          "A transformer for time series by The Forecasting Company, with 256 million parameters and open weights (Apache-2.0). Its authors pretrained it on many series.",
          "It reads the past of the price and of the input rows in patches and outputs percentiles for the next hours.",
          "Fine-tuned on German day-ahead prices: all weights, 1,801 days from October 2021 to September 2026, pinball loss. The number of training steps was set on a separate validation year. The weights are public on GitHub.",
          "Test on 72 days it never saw, from 30 September to 11 December 2026: pinball loss 7.52 €/MWh after recalibration, against 8.27 for the original. Both were tested alone, before we averaged them.",
        ],
        inputs: [
          "Hourly prices of the past 8,192 hours, about 341 days",
          "German load and residual-load forecast",
          "Own onshore wind, offshore wind and solar forecast",
          "Neighbours' load forecasts, summed",
          "Holiday share and flags for Saturday, Sunday, Monday and bridge days",
        ],
        inputsNote:
          "Our version reads eleven input rows besides the price, the original only residual load and a holiday flag. All are known before the auction closes at 12:00 the day before.",
        stepsTitle: "From t0 to the forecast",
        steps: [
          "Each version gives 21 percentile levels for each hour of the delivery day.",
          "They are averaged level by level: 80% fine-tuned, 20% original. On Sundays and federal holidays from October to March, half each.",
          "The average is put on the site's 99-level grid.",
          "Recalibrated on its own errors since autumn 2026, at most 365 days.",
          "Quarter-hours shift each hour by a within-hour shape learned from past 15-minute prices.",
        ],
        learNote:
          "LEAR, the linear model that made the forecast until 26 September 2026, still runs in the background as a fallback.",
        diagram: {
          aria: "t0-beta: past prices and eleven input rows, read in patches by a transformer in two versions, original and fine-tuned. 21 percentiles per hour, averaged and recalibrated.",
          inputs: [
            "price · 8,192 h",
            "load + residual load",
            "own wind + solar",
            "neighbours' load",
            "holiday + weekday",
          ],
          patches: "patches",
          block: "t0-beta",
          blockSub: "original + fine-tuned",
          out: "21 percentiles",
          outSub: "→ 99 · recalibrated",
          perHour: "per hour",
        },
      },
      earlier:
        "Earlier model. The 24 networks made the forecast until 12 December 2026. From 12 November 2026 their percentiles were averaged with t0's at equal weight. Days up to then show their forecasts in the record.",
      inputsTitle: "Inputs",
      inputs: [
        "Prices 1, 2, 3 and 7 days earlier, hourly",
        "German load forecast: delivery day, day before, week before",
        "Own wind and solar forecast from the morning weather run",
        "Neighbours' load forecasts, summed: FR, NL, BE, AT, PL, CZ, CH, DK",
        "Gas and carbon prices from two-day-old settlements",
        "Weekday",
      ],
      // 313 = 94 price lags + 3 × 70 exogenous + 2 fuels + 7 weekdays; confirmed
      // against a production bundle (n_features 313, first layer 256 × 313).
      inputsNote:
        "Prices are divided by the day's gas-plant cost (2 × gas + 0.37 × carbon, at least 20 €/MWh), so patterns carry over between cheap and expensive gas. 313 inputs per day.",
      heads: {
        quantile: {
          points: [
            "Output: 99 percentiles for each of the 24 hours.",
            "Network: three layers of 256 neurons, all hours in one pass.",
            "Percentiles are built outward from the median, so they never cross.",
            "Trained with pinball loss.",
          ],
        },
        jsu: {
          points: [
            "Output: four parameters per hour of a Johnson's SU curve. The 99 percentiles are read off it.",
            "Network: same as the quantile network.",
            "The curve can be skewed and heavy-tailed, which suits price spikes.",
            "Trained on the likelihood of the actual price.",
          ],
        },
      },
      stepsTitle: "From 24 networks to one forecast",
      steps: [
        "Twelve networks per kind, from different random starts, retrained every Saturday on the last 1,460 days.",
        "Percentiles averaged level by level.",
        "Recalibrated on the last 365 days, so an 80% range holds the price about 80% of the time.",
        "Clipped to the exchange limits, −500 and 4,000 €/MWh.",
        "Quarter-hours: a gradient-boosting model adds the within-hour shape from 15-minute load and wind and solar ramps. Hourly means stay unchanged.",
      ],
      techNote:
        "ELU · dropout 0.28 · AdamW, lr 0.0005 · batches of 32 days · median/MAD + asinh scaling · 85/15 split, early stop after 30 epochs",
      diagram: {
        ariaQ:
          "Quantile network: six input groups, three layers of 256 neurons, 99 ordered percentiles per hour.",
        ariaJ:
          "JSU network: six input groups, three layers of 256 neurons, four curve parameters per hour.",
        inputs: [
          "price lags d−1,2,3,7",
          "load forecast DE",
          "own wind + solar",
          "neighbours' load",
          "gas + CO₂ cost",
          "weekday",
        ],
        fuelTag: "prices ÷ gas-plant cost",
        hidden: "3 layers × 256",
        outQ: "99 percentiles",
        outJ: "4 parameters",
        perHour: "× 24 hours",
        params: ["location", "scale", "skew", "tail"],
        curve: "→ 99 percentiles",
      },
    },
    about: {
      repoLink: "Repository",
      disclaimer:
        "Open research project by Florian Baakes; code and experiments are public. Not trading advice.",
    },
    /*
     * Every alternative that was tried, scored against the naives. Numbers
     * from the research repo's committed reports (lear_feature_ablation,
     * lear_same_horizon, lear_reproduction, spread_vs_error_retest);
     * backtest 2019–2026, 67,704 hours, daily refit. Re-stated 2026-09-23
     * with gate-safe runs (runs lear-de-20260923-13*).
     */
    receipts: {
      heading: "What else was tried",
      note: "networks: 60-day replay, Jul–Sep 2026 · LEAR and naives: backtest 2019–2026, 67,704 hours, refit daily · MAE in €/MWh",
      rows: [
        {
          name: "24 networks, production replay",
          result: "MAE ≈17 vs LEAR live ≈28",
          verdict: "bench",
          verdictLabel: "until 12 Dec",
          detail:
            "Production code replayed from 20 July to 22 September 2026 with pre-gate inputs only. Compared on the 37 days with a regular published LEAR forecast.",
        },
        {
          name: "15-minute shape layer",
          result: "pinball −15% vs hourly repeat",
          verdict: "bench",
          verdictLabel: "until 12 Dec",
          detail:
            "Hourly percentiles plus a learned within-hour shape, against repeating the hourly value. Same replay.",
        },
        {
          name: "reproduction of the study",
          result: "MAE 4.59 · rMAE 0.50",
          verdict: "confirmed",
          verdictLabel: "confirmed",
          detail:
            "LEAR rerun on the study's own data (2016–2017) matches its Table 2 at all four windows (56 days: MAE 4.59 vs 4.62). On this pipeline's data: on par to 1% better, not the 4–6% claimed earlier (see the leak below).",
        },
        {
          name: "LEAR, 1-year window, aggregate RES",
          result: "MAE 15.2 · rMAE 0.44",
          verdict: "bench",
          verdictLabel: "benchmark",
          detail:
            "364 days of history, load plus aggregate renewables, refit every morning. Best of the LEAR variants, overall and in nearly every year. Corrected on 23 September 2026 (was MAE 13.9 · rMAE 0.41): counting days in UTC let the backtest see two prices from the auction it was forecasting.",
        },
        {
          name: "weekly naive (same hour last week)",
          result: "MAE 34.4 · rMAE 1.00",
          verdict: "ref",
          verdictLabel: "reference",
          detail: "The standard reference. Every rMAE here is relative to it.",
        },
        {
          name: "mixed naive (yesterday or last week)",
          result: "MAE 27.9 · rMAE 0.81",
          verdict: "ref",
          verdictLabel: "reference",
          detail: "From the benchmark study: yesterday on Tuesday to Friday, last week otherwise.",
        },
        {
          name: "shorter windows (56 / 84 days)",
          result: "MAE 17.6 / 17.1 · rMAE 0.51 / 0.50",
          verdict: "refuted",
          verdictLabel: "refuted",
          detail: "One year of history was better in every period; the short windows chase recent swings.",
        },
        {
          name: "more features (wind split, solar)",
          result: "MAE 18.1 · rMAE 0.53",
          verdict: "refuted",
          verdictLabel: "refuted",
          detail:
            "Splitting renewables into onshore, offshore and solar hurt at every window. The extra candidates mostly added noise for the LASSO to fit.",
        },
        {
          name: "weather uncertainty flags bad days",
          result: "partial ρ −0.00",
          verdict: "refuted",
          verdictLabel: "refuted ×2",
          detail: "Pre-registered: disagreement in the weather ensemble should predict bad days.",
          stages: [
            {
              tab: "interim · 441 days",
              text: "Spearman +0.164, p = 0.00055.",
            },
            {
              tab: "full sample · 862 days",
              text: "Partial ρ = −0.002, p = 0.95.",
            },
          ],
          lesson:
            "The interim result was noise. The sample size was fixed in advance, so it could not end the test.",
        },
      ],
    },
    footer: {
      legalNotice: "Imprint",
      privacyPolicy: "Privacy",
      data: "Data",
    },
    ui: {
      skipToContent: "Skip to content",
      mainNav: "Main navigation",
      languageSwitcher: "Language",
      switchTo: "Switch to",
      mainSiteAria: "BAAKES · Systems Modeling main site",
      themeToggle: "Toggle color theme",
    },
  },
  de: {
    meta: {
      title: "predict · Day-Ahead-Preisprognose",
      description:
        "Probabilistische Day-Ahead-Strompreisprognosen für DE-LU: Preisspannen für jede Stunde aus t0-beta von The Forecasting Company, gemittelt mit unserer für diesen Markt nachtrainierten Version. Täglich vor Auktionsschluss veröffentlicht.",
      ogLocale: "de_DE",
    },
    hero: {
      title: "Day-Ahead-Strompreise",
      model: { before: "Mittelwert aus ", link: "t0-beta von The Forecasting Company", after: " und unserer nachtrainierten Version" },
      nudge: "Einen Tag durchgehen",
    },
    sections: {
      pipeline: { heading: "Vor und nach der Auktion" },
      model: { heading: "So funktioniert t0-beta" },
      track: {
        heading: "Prognosegenauigkeit",
        lede: "Die veröffentlichten Prognosen der letzten 60 Tage im Vergleich zu den Auktionspreisen. Seit dem 13. Dezember stammt die Prognose von unserem nachtrainierten t0-beta, seit dem 23. Dezember ist sie der Mittelwert aus ihm und dem Original.",
      },
    },
    netsModel: {
      lede: "Die Prognose mittelt zwei Versionen von t0-beta: das Original von The Forecasting Company und unsere, nachtrainiert mit deutschen Day-Ahead-Preisen. Jede schätzt für jede Stunde eine Preisspanne. Die gemittelten Spannen kalibrieren wir anhand früherer Prognosefehler.",
      tabsAria: "Modell",
      tabs: { t0: "t0-beta", quantile: "Früheres Quantil-Netz", jsu: "Früheres JSU-Netz" },
      t0: {
        points: [
          "Ein Transformer für Zeitreihen von The Forecasting Company, mit 256 Millionen Parametern und offenen Gewichten (Apache-2.0). Seine Autoren haben ihn auf vielen Zeitreihen vortrainiert.",
          "Er liest die Vergangenheit des Preises und der Eingabezeilen in Abschnitten (Patches) und gibt Perzentile für die nächsten Stunden aus.",
          "Nachtrainiert auf deutsche Day-Ahead-Preise: alle Gewichte, 1.801 Tage von Oktober 2021 bis September 2026, Pinball-Verlust. Die Zahl der Trainingsschritte wurde an einem separaten Validierungsjahr festgelegt. Die Gewichte sind auf GitHub öffentlich.",
          "Test auf 72 Tagen, die das Modell nie gesehen hat, vom 30. September bis 11. Dezember 2026: Pinball-Verlust 7,52 €/MWh nach der Kalibrierung, gegenüber 8,27 für das Original. Beide wurden einzeln getestet, noch ohne Mittelung.",
        ],
        inputs: [
          "Stündliche Preise der letzten 8.192 Stunden, etwa 341 Tage",
          "Deutsche Last- und Residuallastprognose",
          "Eigene Prognose für Wind an Land, Wind auf See und Solar",
          "Summe der Lastprognosen der Nachbarländer",
          "Feiertagsanteil und Merker für Samstag, Sonntag, Montag und Brückentage",
        ],
        inputsNote:
          "Unsere Version liest neben dem Preis elf Eingabezeilen, das Original nur die Residuallast und einen Feiertagsmerker. Alle sind vor Auktionsschluss um 12:00 am Vortag bekannt.",
        stepsTitle: "Von t0 zur Prognose",
        steps: [
          "Jede Version gibt 21 Perzentilstufen für jede Stunde des Liefertags aus.",
          "Sie werden Stufe für Stufe gemittelt: 80 % nachtrainiert, 20 % Original. An Sonntagen und bundesweiten Feiertagen von Oktober bis März je zur Hälfte.",
          "Das Mittel wird auf das 99-Stufen-Raster der Seite gelegt.",
          "Nachkalibriert auf den eigenen Fehlern seit Herbst 2026, höchstens 365 Tage.",
          "Viertelstunden verschieben jede Stunde um einen Verlauf, gelernt aus vergangenen Viertelstundenpreisen.",
        ],
        learNote:
          "LEAR, das lineare Modell, das die Prognose bis zum 26. September 2026 erstellt hat, läuft im Hintergrund als Rückfallebene weiter.",
        diagram: {
          aria: "t0-beta: frühere Preise und elf Eingabezeilen, in Abschnitten von einem Transformer in zwei Versionen gelesen, Original und nachtrainiert. 21 Perzentile pro Stunde, gemittelt und kalibriert.",
          inputs: [
            "Preis · 8.192 h",
            "Last + Residuallast",
            "eigene Wind + PV",
            "Last Nachbarländer",
            "Feiertag, Wochentag",
          ],
          patches: "Patches",
          block: "t0-beta",
          blockSub: "Original + nachtrainiert",
          out: "21 Perzentile",
          outSub: "→ 99 · kalibriert",
          perHour: "pro Stunde",
        },
      },
      earlier:
        "Früheres Modell. Die 24 Netze erstellten die Prognose bis zum 12. Dezember 2026. Ab dem 12. November 2026 wurden ihre Perzentile zu gleichen Teilen mit denen von t0 gemittelt. Für Tage bis dahin zeigt der Verlauf ihre Prognosen.",
      inputsTitle: "Eingaben",
      inputs: [
        "Preise von vor 1, 2, 3 und 7 Tagen, stündlich",
        "Deutsche Lastprognose für Liefertag, Vortag und Vorwoche",
        "Eigene Wind- und Solarprognose aus dem Morgenlauf des Wettermodells",
        "Summe der Lastprognosen der Nachbarländer: FR, NL, BE, AT, PL, CZ, CH, DK",
        "Gas- und CO₂-Preise: Settlementpreise von vor zwei Tagen",
        "Wochentag",
      ],
      inputsNote:
        "Alle Preise werden durch die Tageskosten eines Gaskraftwerks geteilt (2 × Gas + 0,37 × CO₂, mindestens 20 €/MWh). So lassen sich Muster aus Phasen mit billigem und teurem Gas übertragen. 313 Eingaben pro Tag.",
      heads: {
        quantile: {
          points: [
            "Ausgabe: 99 Perzentile für jede der 24 Stunden.",
            "Netz: drei Schichten mit je 256 Neuronen, alle Stunden in einem Durchlauf.",
            "Die Perzentile werden vom Median aus aufgebaut und überkreuzen sich daher nie.",
            "Trainiert mit dem Pinball-Verlust.",
          ],
        },
        jsu: {
          points: [
            "Ausgabe: vier Parameter pro Stunde für eine Johnson-SU-Kurve. An ihr werden die 99 Perzentile abgelesen.",
            "Netz: wie beim Quantil-Netz.",
            "Die Kurve kann schief sein und schwere Ränder haben, also auch Preisspitzen abbilden.",
            "Trainiert per Maximum-Likelihood auf den tatsächlichen Preis.",
          ],
        },
      },
      stepsTitle: "Von 24 Netzen zur Prognose",
      steps: [
        "Zwölf Netze je Bauart mit unterschiedlichen Startwerten (Seeds), jeden Samstag auf den letzten 1.460 Tagen neu trainiert.",
        "Perzentile Stufe für Stufe gemittelt.",
        "Nachkalibriert auf den letzten 365 Tagen, damit eine 80-%-Spanne den Preis in etwa 80 % der Fälle enthält.",
        "Begrenzt auf die Preisgrenzen der Auktion (−500 und 4.000 €/MWh).",
        "Viertelstunden: Ein Gradient-Boosting-Modell ergänzt den Verlauf innerhalb jeder Stunde, anhand der viertelstündlichen Last und der Wind- und PV-Rampen. Die Stundenmittel bleiben unverändert.",
      ],
      techNote:
        "ELU · Dropout 0,28 · AdamW, Lernrate 0,0005 · Batches aus 32 Tagen · Skalierung Median/MAD + asinh · Aufteilung 85/15, Early Stopping nach 30 Epochen",
      diagram: {
        ariaQ:
          "Quantil-Netz: sechs Eingabegruppen, drei Schichten mit je 256 Neuronen, 99 geordnete Perzentile pro Stunde.",
        ariaJ:
          "JSU-Netz: sechs Eingabegruppen, drei Schichten mit je 256 Neuronen, vier Kurvenparameter pro Stunde.",
        inputs: [
          "Preise D−1, 2, 3, 7",
          "Lastprognose DE",
          "eigene Wind-/PV-Prognose",
          "Last Nachbarländer",
          "Gas- + CO₂-Preis",
          "Wochentag",
        ],
        fuelTag: "Preise ÷ Gaskraftwerkskosten",
        hidden: "3 Schichten × 256",
        outQ: "99 Perzentile",
        outJ: "4 Parameter",
        perHour: "× 24 Stunden",
        params: ["Lage", "Streuung", "Schiefe", "Wölbung"],
        curve: "→ 99 Perzentile",
      },
    },
    about: {
      repoLink: "Repository",
      disclaimer:
        "Offenes Forschungsprojekt von Florian Baakes, Code und Experimente sind öffentlich. Keine Handelsempfehlung.",
    },
    receipts: {
      heading: "Was sonst getestet wurde",
      note: "Netze: 60-tägige Nachrechnung, Juli–Sept. 2026 · LEAR und naive Prognosen: Backtest 2019–2026, 67.704 Stunden, täglich neu geschätzt · MAE in €/MWh",
      rows: [
        {
          name: "24 Netze, Nachrechnung mit Produktionscode",
          result: "MAE ≈ 17 ggü. LEAR live ≈ 28",
          verdict: "bench",
          verdictLabel: "bis 12. Dez.",
          detail:
            "Nachrechnung des Produktionscodes vom 20. Juli bis 22. September 2026, nur mit Eingaben vor Auktionsschluss. Verglichen an den 37 Tagen mit regulär veröffentlichter LEAR-Prognose.",
        },
        {
          name: "15-Minuten-Profil",
          result: "Pinball −15 % ggü. Stundenwert",
          verdict: "bench",
          verdictLabel: "bis 12. Dez.",
          detail:
            "Stündliche Perzentile plus gelerntes Profil innerhalb der Stunde, verglichen mit dem wiederholten Stundenwert. Dieselbe Nachrechnung.",
        },
        {
          name: "Reproduktion der Studie",
          result: "MAE 4,59 · rMAE 0,50",
          verdict: "confirmed",
          verdictLabel: "bestätigt",
          detail:
            "LEAR, nachgerechnet auf den Daten der Studie (2016–2017), trifft ihre Tabelle 2 an allen vier Fenstern (56 Tage: MAE 4,59 statt 4,62). Mit den Daten dieser Pipeline gleichauf bis 1 % besser, nicht 4–6 % wie früher angegeben (siehe Leck unten).",
        },
        {
          name: "LEAR, 1-Jahres-Fenster, EE gesamt",
          result: "MAE 15,2 · rMAE 0,44",
          verdict: "bench",
          verdictLabel: "Vergleich",
          detail:
            "364 Tage Historie, Last plus Prognose der gesamten EE-Einspeisung, jeden Morgen neu geschätzt. Beste LEAR-Variante, insgesamt und in fast jedem Jahr. Am 23. September 2026 korrigiert (vorher MAE 13,9 · rMAE 0,41): Weil das Modell Tage in UTC zählt, sah der Backtest zwei Preise aus der Auktion, die er vorhersagen sollte.",
        },
        {
          name: "Naive Prognose: Vorwoche (gleiche Stunde)",
          result: "MAE 34,4 · rMAE 1,00",
          verdict: "ref",
          verdictLabel: "Referenz",
          detail: "Die Standardreferenz. Jeder rMAE hier bezieht sich auf sie.",
        },
        {
          name: "Naive Prognose, gemischt (Vortag oder Vorwoche)",
          result: "MAE 27,9 · rMAE 0,81",
          verdict: "ref",
          verdictLabel: "Referenz",
          detail: "Aus der Benchmark-Studie: von Dienstag bis Freitag der Vortag, sonst die Vorwoche.",
        },
        {
          name: "kürzere Fenster (56 / 84 Tage)",
          result: "MAE 17,6 / 17,1 · rMAE 0,51 / 0,50",
          verdict: "refuted",
          verdictLabel: "widerlegt",
          detail: "Ein Jahr Historie war in jedem Zeitraum besser, kurze Fenster laufen jüngsten Ausschlägen hinterher.",
        },
        {
          name: "mehr Features (Wind getrennt, Solar)",
          result: "MAE 18,1 · rMAE 0,53",
          verdict: "refuted",
          verdictLabel: "widerlegt",
          detail:
            "Onshore, Offshore und Solar getrennt zu führen schadete bei jedem Fenster. Die zusätzlichen Kandidaten brachten dem LASSO vor allem Rauschen, an das es sich anpasste.",
        },
        {
          name: "Wetterunsicherheit kündigt schlechte Tage an",
          result: "partielles ρ −0,00",
          verdict: "refuted",
          verdictLabel: "widerlegt ×2",
          detail: "Präregistriert: Eine große Streuung im Wetterensemble sollte schlechte Tage ankündigen.",
          stages: [
            {
              tab: "Zwischenstand · 441 Tage",
              text: "Spearman +0,164, p = 0,00055.",
            },
            {
              tab: "volle Stichprobe · 862 Tage",
              text: "Partielles ρ = −0,002, p = 0,95.",
            },
          ],
          lesson:
            "Der Zwischenstand war Rauschen. Die Stichprobengröße stand vorab fest, daher konnte er den Test nicht beenden.",
        },
      ],
    },
    footer: {
      legalNotice: "Impressum",
      privacyPolicy: "Datenschutz",
      data: "Daten",
    },
    ui: {
      skipToContent: "Zum Inhalt springen",
      mainNav: "Hauptnavigation",
      languageSwitcher: "Sprache",
      switchTo: "Wechseln zu",
      mainSiteAria: "Hauptseite BAAKES · Systems Modeling",
      themeToggle: "Farbschema wechseln",
    },
  },
} as const;

/**
 * Labels for the live-forecast section (#live-root), consumed by the chart
 * scripts that later agents add. Keyed by language like `content`.
 */
export const liveLabels = {
  en: {
    forecast: "forecast",
    actual: "actual",
    deliveryDay: "delivery day",
    meanAbsoluteError: "mean absolute error",
    last60Days: "last 60 days",
    relativeError: "error relative to last week's prices (rMAE)",
    /* footnote to the per-model MAE comparison in the scorecard */
    compareSince: "since 17 Oct",
  },
  de: {
    forecast: "Prognose",
    actual: "Ist-Preis",
    deliveryDay: "Liefertag",
    meanAbsoluteError: "mittlerer absoluter Fehler",
    last60Days: "letzte 60 Tage",
    relativeError: "Fehler relativ zur Vorwochen-Prognose (rMAE)",
    compareSince: "seit 17. Okt.",
  },
} as const;

/**
 * Labels for the explainer visualizations (#pipeline-root, #model-arch-root).
 */
export const vizLabels: Record<Lang, Record<string, string>> = {
  en: {
    // --- pipeline day-replay (#pipeline-root) ---
    pipeAria:
      "Timeline of one forecast day, from the morning data to the 18:00 official renewables forecast.",
    pipeChipsAria: "Moments of the forecast day",
    pipePlay: "Play the day",
    pipePause: "Pause the replay",
    pipeCh1Time: "morning",
    pipeCh1Name: "data",
    pipeCh2Time: "late morning",
    pipeCh2Name: "forecast",
    pipeCh3Time: "12:00",
    pipeCh3Name: "gate closes",
    pipeCh4Time: "12:45",
    pipeCh4Name: "auction clears",
    pipeCh5Time: "18:00",
    pipeCh5Name: "too late",
    pipeSrc1a: "prices · load",
    pipeSrc1b: "DE + neighbours",
    pipeSrc2a: "weather",
    pipeSrc2b: "ECMWF ensemble",
    pipeSrc3a: "calendar",
    pipeSrc3b: "holidays · weekdays",
    pipeMerge: "one hourly table",
    pipeSurrName: "own models",
    pipeSurrRes: "wind · solar",
    pipeSurrLoad: "demand",
    pipeGateTime: "12:00 D−1",
    pipeGateName: "auction gate",
    pipeLate1: "official renewables forecast",
    pipeLate2: "18:00, 6 h after the gate",
    pipeActual: "actual from 12:45",
    pipeModelName: "t0-beta",
    pipeModelMeta1: "original + fine-tuned",
    pipeModelMeta2: "averaged, recalibrated",
    pipeOutName: "hourly ranges",
    pipeOutMeta: "published before the auction",
    pipeStage1Title: "Data arrives",
    pipeStage1Detail: "We combine prices, demand forecasts and calendar data with our own wind and solar estimates.",
    pipeStage2Title: "Forecast published",
    pipeStage2Detail: "We publish hourly price ranges before the auction closes. Quarter-hours are a projection from them.",
    pipeStage3Title: "Gate closes",
    pipeStage3Detail: "Only data available by noon on the day before delivery can enter the forecast.",
    pipeStage4Title: "Prices are set",
    pipeStage4Detail: "The blue line shows the auction prices we use to score the forecast.",
    pipeStage5Title: "Too late to use",
    pipeStage5Detail: "The official wind and solar forecast arrives six hours after the auction closes. That’s why we use our own weather models.",

    // --- LEAR weight-matrix explainer (#model-arch-root; not mounted since
    //     the three-model switch, kept for reference) ---
    archHeadline: "LEAR (LASSO-Estimated AutoRegressive)",
    archLede:
      "LEAR made this forecast until 26 September 2026 and still runs in the background as a fallback. It is the linear model from the open benchmark study by Lago et al. (2021), where it comes close to the best deep-learning models.",
    archSrc: "Lago, Marcjasz, De Schutter & Weron (2021) · Applied Energy · open access",
    archAria:
      "One weight matrix per delivery hour; lit cells are kept weights. Select an hour to see its matrix.",
    archPlay: "Play the explainer",
    archPause: "Pause the explainer",
    archBeatSum: "each hour's price is a weighted sum of 247 candidate inputs",
    archBeatDeck: "24 matrices, one model per delivery hour",
    archBeatPrune: "refit daily, the LASSO drops about 70% of the weights",
    archCaption: "hour {h}: {n} of 247 weights kept",
    archHourAria: "delivery hour {h}: {n} of 247 weights kept",
    archGrpPrice: "price",
    archGrpLoad: "load",
    archGrpRes: "RES",
    archGrpCal: "weekday",
  },
  de: {
    // --- Pipeline-Tagesablauf (#pipeline-root) ---
    pipeAria:
      "Ablauf eines Prognosetags, von den Daten am Morgen bis zur offiziellen EE-Prognose um 18:00.",
    pipeChipsAria: "Momente des Prognosetags",
    pipePlay: "Tag abspielen",
    pipePause: "Wiedergabe anhalten",
    pipeCh1Time: "morgens",
    pipeCh1Name: "Daten",
    pipeCh2Time: "Vormittag",
    pipeCh2Name: "Prognose",
    pipeCh3Time: "12:00",
    pipeCh3Name: "Auktionsschluss",
    pipeCh4Time: "12:45",
    pipeCh4Name: "Ergebnis",
    pipeCh5Time: "18:00",
    pipeCh5Name: "zu spät",
    pipeSrc1a: "Preise · Last",
    pipeSrc1b: "DE + Nachbarn",
    pipeSrc2a: "Wetter",
    pipeSrc2b: "ECMWF-Ensemble",
    pipeSrc3a: "Kalender",
    pipeSrc3b: "Feiertage · Wochentage",
    pipeMerge: "eine Stundentabelle",
    pipeSurrName: "eigene Modelle",
    pipeSurrRes: "Wind · Solar",
    pipeSurrLoad: "Last",
    pipeGateTime: "12:00 D−1",
    pipeGateName: "Auktionsschluss",
    pipeLate1: "offizielle EE-Prognose",
    pipeLate2: "18:00, 6 h nach Auktionsschluss",
    pipeActual: "Ist-Preis ab 12:45",
    pipeModelName: "t0-beta",
    pipeModelMeta1: "Original + nachtrainiert",
    pipeModelMeta2: "gemittelt, kalibriert",
    pipeOutName: "Spannen pro Stunde",
    pipeOutMeta: "veröffentlicht vor Auktionsschluss",
    pipeStage1Title: "Daten treffen ein",
    pipeStage1Detail: "Wir kombinieren Preise, Lastprognosen und Kalenderdaten mit eigenen Wind- und Solarprognosen.",
    pipeStage2Title: "Prognose veröffentlicht",
    pipeStage2Detail: "Wir veröffentlichen die stündlichen Preisspannen vor Auktionsschluss. Die Viertelstunden sind eine Projektion daraus.",
    pipeStage3Title: "Auktionsschluss",
    pipeStage3Detail: "Nur Daten, die bis Mittag am Vortag vorliegen, fließen in die Prognose ein.",
    pipeStage4Title: "Preise stehen fest",
    pipeStage4Detail: "Die blaue Linie zeigt die Auktionspreise, mit denen wir die Prognose vergleichen.",
    pipeStage5Title: "Zu spät veröffentlicht",
    pipeStage5Detail: "Die offizielle Wind- und Solarprognose kommt sechs Stunden nach Auktionsschluss. Daher nutzen wir eigene Wettermodelle.",

    // --- LEAR-Gewichtsmatrix-Explainer (#model-arch-root; seit dem Wechsel
    //     auf drei Modelle nicht eingebunden, zum Nachschlagen behalten) ---
    archHeadline: "LEAR (LASSO-Estimated AutoRegressive)",
    archLede:
      "LEAR hat diese Prognose bis zum 26. September 2026 erstellt und läuft im Hintergrund als Rückfallebene weiter. Es ist das lineare Modell aus der frei zugänglichen Vergleichsstudie von Lago et al. (2021) und kommt dort nah an die besten Deep-Learning-Modelle heran.",
    archSrc: "Lago, Marcjasz, De Schutter & Weron (2021) · Applied Energy · Open Access",
    archAria:
      "Eine Gewichtsmatrix pro Lieferstunde. Hervorgehobene Zellen: verbleibende Gewichte. Stunde wählen, um ihre Matrix zu sehen.",
    archPlay: "Erklärung abspielen",
    archPause: "Erklärung anhalten",
    archBeatSum: "jeder Stundenpreis ist eine gewichtete Summe aus 247 Kandidaten",
    archBeatDeck: "24 Matrizen, ein Modell pro Lieferstunde",
    archBeatPrune: "täglich neu geschätzt, streicht das LASSO rund 70 % der Gewichte",
    archCaption: "Stunde {h}: {n} von 247 Gewichten bleiben",
    archHourAria: "Lieferstunde {h}: {n} von 247 Gewichten bleiben",
    archGrpPrice: "Preis",
    archGrpLoad: "Last",
    archGrpRes: "EE",
    archGrpCal: "Wochentag",
  },
};
