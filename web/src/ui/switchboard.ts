import { h } from "./dom";
import { fmt, signed } from "./format";
import { stat } from "./playground";
import {
  emptyAblation,
  formatNeurons,
  hasAblation,
  isHeadOff,
  parseNeurons,
  toggleHead,
} from "./state";
import type { HeadRef } from "../engine/index";
import { compareTip, deltaStyle, legend, lossStyle, tokenRow, tokenTip } from "./tokens";
import type { Ctx, View } from "./context";

type Shade = "none" | "previous_token" | "induction" | "duplicate_token" | "sweep";

const SHADE_LABELS: Record<Shade, string> = {
  none: "Nothing",
  previous_token: "Previous-token score",
  induction: "Induction score",
  duplicate_token: "Duplicate-token score",
  sweep: "Effect on this prompt",
};

export function createSwitchboard(ctx: Ctx): View {
  const { store, session, results } = ctx;
  const cfg = session.config;
  const scores = results?.head_scores ?? {};
  const shades: Shade[] = ["none", ...(Object.keys(SHADE_LABELS) as Shade[]).filter((s) => s !== "none" && s !== "sweep" && scores[s]), "sweep"];
  let shade: Shade = scores.induction ? "induction" : "none";
  let sweep: { key: string; deltas: number[][] } | null = null;
  let sweeping = false;

  const grid = h("div", { class: "board" });
  const shadeSelect = h("select", { id: "shade", "aria-label": "Shade heads by" });
  for (const s of shades) shadeSelect.append(h("option", { value: s }, SHADE_LABELS[s]));
  shadeSelect.value = shade;
  shadeSelect.addEventListener("change", () => {
    shade = shadeSelect.value as Shade;
    if (shade === "sweep") void runSweep();
    renderGrid();
  });
  const shadeNote = h("p", { class: "fine" });

  const modeButtons = (["mean", "zero"] as const).map((mode) =>
    h(
      "button",
      { class: "seg-btn", "data-mode": mode, onclick: () => store.setAblation({ mode }) },
      mode === "mean" ? "Mean" : "Zero",
    ),
  );

  const neuronInput = h("input", {
    type: "text",
    id: "neurons",
    placeholder: "e.g. 2:145, 3:17",
    autocomplete: "off",
    spellcheck: "false",
  });
  const neuronError = h("p", { class: "field-error", "aria-live": "polite" });
  const applyNeurons = () => {
    const { neurons, errors } = parseNeurons(neuronInput.value, cfg);
    neuronError.textContent = errors.join("; ");
    if (!errors.length) store.setAblation({ neurons });
  };
  neuronInput.addEventListener("keydown", (e) => e.key === "Enter" && applyNeurons());
  neuronInput.addEventListener("change", applyNeurons);

  const controls = h(
    "div",
    { class: "board-panel" },
    h("div", { class: "board-head" }, h("h3", null, "Components"), h("button", { class: "btn btn-quiet btn-small", onclick: () => store.set({ ablation: emptyAblation() }) }, "Reset")),
    h("p", { class: "fine" }, `Click a head to switch it off. ${cfg.nLayers} layers, ${cfg.nHeads} heads each; MLP switches off all ${cfg.dMlp} neurons of that layer.`),
    grid,
    h("div", { class: "field" }, h("label", { for: "shade" }, "Shade heads by"), shadeSelect),
    shadeNote,
    h(
      "div",
      { class: "field" },
      h("span", { class: "field-label", id: "mode-label" }, "Replace with"),
      h("div", { class: "seg", role: "group", "aria-labelledby": "mode-label" }, ...modeButtons),
    ),
    h("p", { class: "fine" }, "Mean replaces a head's output with its average over the training text, which removes the information without knocking the model off balance. Zero sets it to nothing."),
    h(
      "div",
      { class: "field field-col" },
      h("label", { for: "neurons" }, "Neurons (layer:index)"),
      h("div", { class: "input-row" }, neuronInput, h("button", { class: "btn btn-small", onclick: applyNeurons }, "Apply")),
      neuronError,
    ),
  );

  const compare = h("div", { class: "compare" });
  const el = h(
    "section",
    { class: "view", id: "view-switchboard", "aria-labelledby": "tab-switchboard" },
    h(
      "p",
      { class: "lede" },
      "Switch parts of the model off and watch what breaks. The intact model and the ablated one read the same text; ",
      "the bottom row shows where the change helped or hurt.",
    ),
    h("div", { class: "switchboard" }, controls, compare),
  );

  function scoreGrid(): { values: number[][]; max: number; diverging: boolean } | null {
    if (shade === "none") return null;
    if (shade === "sweep") {
      if (!sweep) return null;
      const max = Math.max(1e-6, ...sweep.deltas.flat().map(Math.abs));
      return { values: sweep.deltas, max, diverging: true };
    }
    const values = scores[shade];
    if (!values) return null;
    return { values, max: Math.max(1e-6, ...values.flat()), diverging: false };
  }

  function renderGrid() {
    const { ablation } = store.state;
    const sg = scoreGrid();
    grid.replaceChildren();
    grid.style.setProperty("--cols", String(cfg.nHeads));
    grid.append(h("span", { class: "board-corner" }));
    for (let hd = 0; hd < cfg.nHeads; hd++) grid.append(h("span", { class: "board-col" }, `H${hd}`));
    grid.append(h("span", { class: "board-col board-col-mlp" }, "MLP"));
    for (let l = 0; l < cfg.nLayers; l++) {
      grid.append(h("span", { class: "board-row" }, `L${l}`));
      for (let hd = 0; hd < cfg.nHeads; hd++) {
        const off = isHeadOff(ablation, l, hd);
        const v = sg?.values[l]?.[hd];
        const cell = h(
          "button",
          {
            class: "cell",
            "aria-pressed": off ? "true" : "false",
            "aria-label": `Layer ${l} head ${hd}${off ? ", off" : ""}`,
            title: v !== undefined ? `L${l} H${hd}: ${sg!.diverging ? signed(v) + " nats" : fmt(v)}` : `L${l} H${hd}`,
            onclick: () => store.setAblation({ heads: toggleHead(ablation, l, hd) }),
          },
          v !== undefined ? h("span", { class: "cell-val" }, sg!.diverging ? signed(v, 2) : fmt(v, 2)) : null,
        );
        if (v !== undefined && sg) {
          cell.dataset.tone = sg.diverging ? (v >= 0 ? "worse" : "better") : "score";
          const w = Math.min(1, Math.abs(v) / sg.max);
          cell.style.setProperty("--w", `${Math.round(w * 100)}%`);
          if (w > 0.6) cell.classList.add("strong");
        }
        grid.append(cell);
      }
      const mlpOff = ablation.mlpLayers.includes(l);
      grid.append(
        h(
          "button",
          {
            class: "cell cell-mlp",
            "aria-pressed": mlpOff ? "true" : "false",
            "aria-label": `Layer ${l} MLP${mlpOff ? ", off" : ""}`,
            onclick: () =>
              store.setAblation({
                mlpLayers: mlpOff ? ablation.mlpLayers.filter((x) => x !== l) : [...ablation.mlpLayers, l].sort(),
              }),
          },
          "MLP",
        ),
      );
    }
    for (const b of modeButtons) b.setAttribute("aria-pressed", String(b.dataset.mode === ablation.mode));
    if (document.activeElement !== neuronInput) neuronInput.value = formatNeurons(ablation.neurons);

    if (shade === "sweep") {
      shadeNote.textContent = sweeping
        ? "Measuring: switching off each head on its own..."
        : sweep
          ? "Change in mean loss on the current prompt when that head alone is switched off. Red hurts, blue helps."
          : "";
    } else if (shade !== "none") {
      shadeNote.textContent = "From the analysis run on held-out text. Darker means a higher score.";
    } else {
      shadeNote.textContent = "";
    }
  }

  async function runSweep() {
    const a = session.analysis;
    if (!a || sweeping) return;
    const mode = store.state.ablation.mode;
    const key = `${a.ids.join(",")}|${mode}`;
    if (sweep?.key === key) return;
    sweeping = true;
    renderGrid();
    const deltas: number[][] = [];
    try {
      for (let l = 0; l < cfg.nLayers; l++) {
        const row: number[] = [];
        for (let hd = 0; hd < cfg.nHeads; hd++) {
          const loss = await session.meanLossWithHeads(a.ids, [[l, hd] as HeadRef], mode);
          row.push(loss - a.intact.meanLoss);
        }
        deltas.push(row);
      }
      sweep = { key, deltas };
    } finally {
      sweeping = false;
      renderGrid();
    }
  }

  function renderCompare() {
    const a = session.analysis;
    compare.replaceChildren();
    if (!a) {
      compare.append(h("p", { class: "empty" }, "Type at least two tokens of text to compare."));
      return;
    }
    const vocab = cfg.vocabSize;
    const tk = session.tokenizer;
    const intactRow = tokenRow({
      ids: a.ids,
      tokenizer: tk,
      style: (i) => lossStyle(i > 0 ? a.intact.losses[i - 1] : undefined),
      tooltip: (i) => tokenTip(tk, a.ids, a.intact, i, vocab),
      className: "tokens-compact",
      label: "intact model",
    });

    if (!hasAblation(store.state.ablation) || !a.ablated) {
      compare.append(
        h("div", { class: "stats" }, stat("Intact mean loss", `${fmt(a.intact.meanLoss)} nats`), legend("loss")),
        h("div", { class: "pane" }, h("h4", null, "Intact model"), intactRow),
        h("p", { class: "empty" }, "Nothing is switched off yet. Pick a head or an MLP on the left."),
      );
      return;
    }
    const ab = a.ablated;
    const delta = ab.meanLoss - a.intact.meanLoss;
    compare.append(
      h(
        "div",
        { class: "stats" },
        stat("Intact", `${fmt(a.intact.meanLoss)} nats`),
        stat("Ablated", `${fmt(ab.meanLoss)} nats`),
        stat(
          "Change",
          signed(delta),
          Math.abs(delta) < 0.005
            ? h("span", { class: "stat-tag" }, "no change")
            : h("span", { class: `stat-tag ${delta > 0 ? "worse" : "better"}` }, delta > 0 ? "worse" : "better"),
        ),
      ),
      h(
        "div",
        { class: "panes" },
        h("div", { class: "pane" }, h("h4", null, "Intact"), intactRow),
        h(
          "div",
          { class: "pane" },
          h("h4", null, "Ablated"),
          tokenRow({
            ids: a.ids,
            tokenizer: tk,
            style: (i) => lossStyle(i > 0 ? ab.losses[i - 1] : undefined),
            tooltip: (i) => tokenTip(tk, a.ids, ab, i, vocab),
            className: "tokens-compact",
            label: "ablated model",
          }),
        ),
      ),
      h("div", { class: "pane-legend" }, legend("loss")),
      h(
        "div",
        { class: "pane pane-diff" },
        h("div", { class: "pane-title" }, h("h4", null, "Change in loss per token"), legend("delta")),
        tokenRow({
          ids: a.ids,
          tokenizer: tk,
          style: (i) => deltaStyle(i > 0 ? ab.losses[i - 1] - a.intact.losses[i - 1] : undefined),
          tooltip: (i) => compareTip(tk, a.ids, a.intact, ab, i, vocab),
          label: "change in loss",
        }),
      ),
    );
  }

  function update() {
    if (shade === "sweep" && !sweeping) {
      const a = session.analysis;
      if (a && sweep?.key !== `${a.ids.join(",")}|${store.state.ablation.mode}`) void runSweep();
    }
    renderGrid();
    renderCompare();
  }

  return { el, update };
}
