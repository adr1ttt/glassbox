import { softmaxRow, topK, type Tokenizer } from "../engine/index";
import { h } from "./dom";
import { fmt, pct, signed, visibleToken } from "./format";
import { attachTooltip } from "./tooltip";
import type { Pass } from "./state";

/** Losses above this many nats get the strongest colour. ln(1024) is about 6.9. */
export const LOSS_SCALE = 7;
export const DELTA_SCALE = 3;

export type Tone = "heat" | "worse" | "better";

export interface ChipStyle {
  tone: Tone;
  weight: number; // 0..1
}

export function lossStyle(loss: number | undefined): ChipStyle | null {
  if (loss === undefined) return null;
  return { tone: "heat", weight: Math.min(1, Math.max(0, loss / LOSS_SCALE)) };
}

export function deltaStyle(delta: number | undefined): ChipStyle | null {
  if (delta === undefined) return null;
  return { tone: delta >= 0 ? "worse" : "better", weight: Math.min(1, Math.abs(delta) / DELTA_SCALE) };
}

export interface TokenRowOptions {
  ids: number[];
  tokenizer: Tokenizer;
  style: (i: number) => ChipStyle | null;
  tooltip: (i: number) => Node;
  className?: string;
  label?: string;
}

/** Render a prompt as a run of chips, keeping its line breaks. */
export function tokenRow(opts: TokenRowOptions): HTMLElement {
  const row = h("div", { class: `tokens ${opts.className ?? ""}`, role: "list", "aria-label": opts.label ?? "tokens" });
  opts.ids.forEach((id, i) => {
    const raw = opts.tokenizer.tokenStr(id);
    const chip = h("span", { class: "tok", role: "listitem", tabindex: 0, "data-i": i });
    const shown = raw.replace(/\n/g, "\u21b5");
    chip.textContent = shown.length ? shown : "\u00a0";
    if (raw.startsWith(" ")) chip.classList.add("lead-space");
    const st = opts.style(i);
    if (st) {
      chip.dataset.tone = st.tone;
      chip.style.setProperty("--w", `${Math.round(st.weight * 100)}%`);
      if (st.weight > 0.62) chip.classList.add("strong");
    }
    attachTooltip(chip, () => opts.tooltip(i));
    row.append(chip);
    const breaks = (raw.match(/\n/g) ?? []).length;
    for (let b = 0; b < Math.min(breaks, 2); b++) row.append(h("span", { class: "tok-break" }));
  });
  return row;
}

export interface Prediction {
  id: number;
  p: number;
}

export function predictions(pass: Pass, t: number, vocab: number, k = 5): { top: Prediction[]; probs: Float32Array } {
  const probs = softmaxRow(pass.run.logits, t, vocab);
  return { top: topK(probs, k), probs };
}

function rankOf(probs: Float32Array, id: number): number {
  const p = probs[id];
  let rank = 1;
  for (let i = 0; i < probs.length; i++) if (probs[i] > p) rank++;
  return rank;
}

/** A list of the top next-token guesses as small bars, marking the token that actually came next. */
export function predictionList(
  tokenizer: Tokenizer,
  top: Prediction[],
  probs: Float32Array,
  actual: number | undefined,
): HTMLElement {
  const list = h("ol", { class: "preds" });
  for (const { id, p } of top) {
    list.append(
      h(
        "li",
        { class: id === actual ? "hit" : null },
        h("code", { class: "pred-tok" }, visibleToken(tokenizer.tokenStr(id))),
        h("span", { class: "pred-bar" }, h("span", { style: `width:${Math.max(1, p * 100).toFixed(1)}%` })),
        h("span", { class: "pred-p" }, pct(p)),
      ),
    );
  }
  const wrap = h("div", null, list);
  if (actual !== undefined && !top.some((x) => x.id === actual)) {
    wrap.append(
      h(
        "p",
        { class: "pred-actual" },
        "Actual next: ",
        h("code", null, visibleToken(tokenizer.tokenStr(actual))),
        ` ${pct(probs[actual])}, rank ${rankOf(probs, actual)}`,
      ),
    );
  }
  return wrap;
}

/** Tooltip body for one token in one model: its own loss, then what the model expects next. */
export function tokenTip(tokenizer: Tokenizer, ids: number[], pass: Pass, i: number, vocab: number): HTMLElement {
  const next = ids[i + 1];
  const { top, probs } = predictions(pass, i, vocab);
  return h(
    "div",
    { class: "tip" },
    tipHeader(tokenizer, ids, i),
    i > 0 ? h("p", { class: "tip-loss" }, `Loss on this token: ${fmt(pass.losses[i - 1])} nats`) : null,
    h("p", { class: "tip-sub" }, "Most likely next tokens"),
    predictionList(tokenizer, top, probs, next),
  );
}

/** Tooltip body comparing the intact and ablated model at one position. */
export function compareTip(
  tokenizer: Tokenizer,
  ids: number[],
  intact: Pass,
  ablated: Pass,
  i: number,
  vocab: number,
): HTMLElement {
  const next = ids[i + 1];
  const a = predictions(intact, i, vocab);
  const b = predictions(ablated, i, vocab);
  const delta = i > 0 ? ablated.losses[i - 1] - intact.losses[i - 1] : undefined;
  return h(
    "div",
    { class: "tip tip-wide" },
    tipHeader(tokenizer, ids, i),
    delta !== undefined
      ? h(
          "p",
          { class: "tip-loss" },
          `Loss ${fmt(intact.losses[i - 1])} \u2192 ${fmt(ablated.losses[i - 1])} nats `,
          h("span", { class: delta > 0 ? "worse" : "better" }, `(${signed(delta)})`),
        )
      : null,
    h(
      "div",
      { class: "tip-cols" },
      h("div", null, h("p", { class: "tip-sub" }, "Intact"), predictionList(tokenizer, a.top, a.probs, next)),
      h("div", null, h("p", { class: "tip-sub" }, "Ablated"), predictionList(tokenizer, b.top, b.probs, next)),
    ),
  );
}

function tipHeader(tokenizer: Tokenizer, ids: number[], i: number): HTMLElement {
  return h(
    "div",
    { class: "tip-head" },
    h("code", null, visibleToken(tokenizer.tokenStr(ids[i]))),
    h("span", null, `token ${i + 1} of ${ids.length}`),
  );
}

/** Colour key for the chip shading. */
export function legend(kind: "loss" | "delta"): HTMLElement {
  if (kind === "loss") {
    return h(
      "div",
      { class: "legend" },
      h("span", null, "low loss"),
      h("span", { class: "legend-ramp heat" }),
      h("span", null, `${LOSS_SCALE}+ nats`),
    );
  }
  return h(
    "div",
    { class: "legend" },
    h("span", null, `${DELTA_SCALE} nats better`),
    h("span", { class: "legend-ramp diverging" }),
    h("span", null, `${DELTA_SCALE} nats worse`),
  );
}
