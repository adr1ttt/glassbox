import { h } from "./dom";
import { fmt } from "./format";
import { describeAblation, emptyAblation, hasAblation } from "./state";
import { legend, lossStyle, tokenRow, tokenTip } from "./tokens";
import type { Ctx, View } from "./context";

export function createPlayground(ctx: Ctx): View {
  const { store, session } = ctx;
  const body = h("div", { class: "panel-body" });
  const el = h(
    "section",
    { class: "view", id: "view-playground", "aria-labelledby": "tab-playground" },
    h(
      "p",
      { class: "lede" },
      "Each chip is one token. The darker it is, the more the model was surprised by it: that is its loss, ",
      "the negative log of the probability the model gave it. Hover or tap a token to see what the model expected to come next.",
    ),
    body,
  );

  function update() {
    const a = session.analysis;
    const { ablation } = store.state;
    body.replaceChildren();
    if (!a) {
      body.append(h("p", { class: "empty" }, "Type at least two tokens of text to see predictions."));
      return;
    }
    const pass = a.ablated ?? a.intact;
    const vocab = session.config.vocabSize;

    if (hasAblation(ablation) && a.ablated) {
      body.append(
        h(
          "div",
          { class: "notice", role: "status" },
          h("p", null, h("strong", null, `${describeAblation(ablation)} switched off. `), "These predictions come from the ablated model."),
          h(
            "div",
            { class: "notice-actions" },
            h("button", { class: "btn", onclick: () => store.set({ view: "switchboard" }) }, "Compare with intact"),
            h("button", { class: "btn btn-quiet", onclick: () => store.set({ ablation: emptyAblation() }) }, "Switch everything back on"),
          ),
        ),
      );
    }

    body.append(
      h(
        "div",
        { class: "stats" },
        stat("Tokens", String(a.ids.length)),
        stat("Mean loss", `${fmt(pass.meanLoss)} nats`),
        stat("Perplexity", fmt(Math.exp(pass.meanLoss), 1)),
        legend("loss"),
      ),
      tokenRow({
        ids: a.ids,
        tokenizer: session.tokenizer,
        style: (i) => lossStyle(i > 0 ? pass.losses[i - 1] : undefined),
        tooltip: (i) => tokenTip(session.tokenizer, a.ids, pass, i, vocab),
        label: "prompt tokens",
      }),
    );
    if (a.truncated) {
      body.append(h("p", { class: "fine" }, `Only the first ${session.config.nCtx} tokens fit in the model's context; the rest is ignored.`));
    }
  }

  return { el, update };
}

export function stat(label: string, value: string, extra?: Node): HTMLElement {
  return h("div", { class: "stat" }, h("span", { class: "stat-label" }, label), h("span", { class: "stat-value" }, value, extra ?? null));
}
