import { h } from "./dom";
import { fmt, pct, visibleToken } from "./format";
import { hasAblation, isHeadOff } from "./state";
import { tooltip } from "./tooltip";
import type { Ctx, View } from "./context";

const LABEL_MIN_CELL = 13;

export function createAttention(ctx: Ctx): View {
  const { store, session, results } = ctx;
  const cfg = session.config;
  const tip = tooltip();
  let source: "intact" | "ablated" = "intact";
  let query: number | null = null;
  let hoverQuery: number | null = null;

  const layerSelect = h("select", { id: "attn-layer" });
  for (let l = 0; l < cfg.nLayers; l++) layerSelect.append(h("option", { value: l }, `Layer ${l}`));
  const headButtons = h("div", { class: "seg seg-heads", role: "group", "aria-label": "Head" });
  for (let hd = 0; hd < cfg.nHeads; hd++) {
    headButtons.append(h("button", { class: "seg-btn", "data-head": hd, onclick: () => store.set({ attnHead: hd }) }, `H${hd}`));
  }
  layerSelect.addEventListener("change", () => store.set({ attnLayer: Number(layerSelect.value) }));

  const sourceSeg = h(
    "div",
    { class: "seg", role: "group", "aria-label": "Model" },
    ...(["intact", "ablated"] as const).map((s) =>
      h("button", { class: "seg-btn", "data-src": s, onclick: () => ((source = s), update()) }, s === "intact" ? "Intact" : "Ablated"),
    ),
  );
  const sourceField = h("div", { class: "field" }, h("span", { class: "field-label" }, "Model"), sourceSeg);

  const facts = h("p", { class: "fine head-facts" });
  const strip = h("div", { class: "tokens attn-strip", "aria-label": "Tokens; pick one to see where it looks" });
  const stripNote = h("p", { class: "fine" });
  const canvas = h("canvas", { class: "attn-canvas", "aria-label": "Attention pattern heatmap" });
  const canvasWrap = h(
    "div",
    { class: "attn-matrix" },
    canvas,
    h("p", { class: "fine" }, "Each row is a token looking back; each column is an earlier token it can see. Darker means more weight. The grey triangle is the future, which the model is not allowed to see."),
  );
  const body = h("div", { class: "attn-body" });

  const el = h(
    "section",
    { class: "view", id: "view-attention", "aria-labelledby": "tab-attention" },
    h(
      "p",
      { class: "lede" },
      "An attention head lets each token pull in information from earlier tokens. Pick a head to see, for every token, ",
      "how much weight it puts on each token before it. Rows are the token doing the looking; columns are where it looks.",
    ),
    h(
      "div",
      { class: "toolbar" },
      h("div", { class: "field" }, h("label", { for: "attn-layer" }, "Layer"), layerSelect),
      h("div", { class: "field" }, h("span", { class: "field-label" }, "Head"), headButtons),
      sourceField,
    ),
    facts,
    body,
  );

  function pattern(): { p: Float32Array; T: number } | null {
    const a = session.analysis;
    if (!a) return null;
    const pass = source === "ablated" && a.ablated ? a.ablated : a.intact;
    const pats = pass.run.patterns;
    if (!pats) return null;
    const T = pass.run.T;
    const { attnLayer: l, attnHead: hd } = store.state;
    return { p: pats[l].subarray(hd * T * T, (hd + 1) * T * T), T };
  }

  function colours() {
    const cs = getComputedStyle(el);
    return {
      ink: cs.getPropertyValue("--attn-ink").trim() || "35, 112, 205",
      masked: cs.getPropertyValue("--surface-2").trim() || "#f3f2ef",
      grid: cs.getPropertyValue("--rule").trim() || "#ddd",
      text: cs.getPropertyValue("--text-2").trim() || "#666",
      surface: cs.getPropertyValue("--surface").trim() || "#fff",
      font: cs.getPropertyValue("--font-mono").trim() || "monospace",
    };
  }

  let layout = { cell: 0, margin: 0 };

  function draw() {
    const pat = pattern();
    const a = session.analysis;
    if (!pat || !a) return;
    const { p, T } = pat;
    const width = Math.min(canvasWrap.clientWidth || 600, 760);
    let cell = Math.floor(width / T);
    const labels = cell >= LABEL_MIN_CELL + 4 || (T <= 40 && width / T >= LABEL_MIN_CELL);
    const margin = labels ? 84 : 0;
    cell = Math.max(1, Math.min(26, Math.floor((width - margin) / T)));
    const size = margin + cell * T;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    canvas.style.width = `${size}px`;
    canvas.style.height = `${size}px`;
    layout = { cell, margin };
    const g = canvas.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const c = colours();
    g.clearRect(0, 0, size, size);
    g.fillStyle = c.masked;
    g.fillRect(margin, margin, cell * T, cell * T);
    const focus = hoverQuery ?? query;
    for (let i = 0; i < T; i++) {
      for (let j = 0; j <= i; j++) {
        const w = p[i * T + j];
        g.fillStyle = c.surface;
        g.fillRect(margin + j * cell, margin + i * cell, cell, cell);
        g.fillStyle = `rgba(${c.ink}, ${Math.min(1, Math.sqrt(w)).toFixed(3)})`;
        g.fillRect(margin + j * cell, margin + i * cell, cell, cell);
      }
    }
    if (cell >= 6) {
      g.strokeStyle = c.grid;
      g.lineWidth = 0.5;
      g.globalAlpha = 0.6;
      for (let k = 0; k <= T; k++) {
        g.beginPath();
        g.moveTo(margin + k * cell, margin);
        g.lineTo(margin + k * cell, margin + T * cell);
        g.moveTo(margin, margin + k * cell);
        g.lineTo(margin + T * cell, margin + k * cell);
        g.stroke();
      }
      g.globalAlpha = 1;
    }
    if (focus !== null && focus < T) {
      g.strokeStyle = `rgb(${c.ink})`;
      g.lineWidth = 1.5;
      g.strokeRect(margin + 0.75, margin + focus * cell + 0.75, cell * (focus + 1) - 1.5, cell - 1.5);
    }
    if (labels) {
      g.fillStyle = c.text;
      g.font = `${Math.min(12, cell - 3)}px ${c.font}`;
      g.textBaseline = "middle";
      for (let i = 0; i < T; i++) {
        const s = clip(visibleToken(session.tokenizer.tokenStr(a.ids[i])), 9);
        g.textAlign = "right";
        g.fillText(s, margin - 6, margin + i * cell + cell / 2);
        g.save();
        g.translate(margin + i * cell + cell / 2, margin - 6);
        g.rotate(-Math.PI / 2);
        g.textAlign = "left";
        g.fillText(s, 0, 0);
        g.restore();
      }
    }
  }

  canvas.addEventListener("pointermove", (e) => {
    const pat = pattern();
    const a = session.analysis;
    if (!pat || !a) return;
    const r = canvas.getBoundingClientRect();
    const i = Math.floor((e.clientY - r.top - layout.margin) / layout.cell);
    const j = Math.floor((e.clientX - r.left - layout.margin) / layout.cell);
    if (i < 0 || j < 0 || i >= pat.T || j >= pat.T || j > i) {
      tip.hide(true);
      return;
    }
    const tk = session.tokenizer;
    tip.show(
      canvas,
      h(
        "div",
        { class: "tip" },
        h("div", { class: "tip-head" }, h("code", null, visibleToken(tk.tokenStr(a.ids[i]))), h("span", null, `looks at`), h("code", null, visibleToken(tk.tokenStr(a.ids[j])))),
        h("p", { class: "tip-loss" }, `Attention weight ${pct(pat.p[i * pat.T + j])}`),
        h("p", { class: "tip-sub" }, `query token ${i + 1}, key token ${j + 1}`),
      ),
      { at: { x: e.clientX, y: e.clientY + 6 }, pin: true },
    );
  });
  canvas.addEventListener("pointerleave", () => tip.hide(true));

  function renderStrip() {
    const pat = pattern();
    const a = session.analysis;
    strip.replaceChildren();
    if (!pat || !a) return;
    const { p, T } = pat;
    const focus = hoverQuery ?? query ?? T - 1;
    const tk = session.tokenizer;
    for (let i = 0; i < T; i++) {
      const raw = tk.tokenStr(a.ids[i]);
      const chip = h("span", { class: "tok", tabindex: 0, role: "button" }, raw.replace(/\n/g, "\u21b5") || "\u00a0");
      if (i === focus) chip.classList.add("is-query");
      else if (i < focus) {
        const w = p[focus * T + i];
        chip.dataset.tone = "attn";
        chip.style.setProperty("--w", `${Math.round(Math.min(1, Math.sqrt(w)) * 100)}%`);
        if (w > 0.4) chip.classList.add("strong");
      } else chip.classList.add("is-future");
      chip.addEventListener("pointerenter", (e) => {
        if (e.pointerType === "mouse") {
          hoverQuery = i;
          refreshFocus();
        }
      });
      chip.addEventListener("click", () => {
        query = i;
        hoverQuery = null;
        refreshFocus();
      });
      chip.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          query = i;
          refreshFocus();
        }
      });
      strip.append(chip);
      const breaks = (raw.match(/\n/g) ?? []).length;
      for (let b = 0; b < Math.min(breaks, 2); b++) strip.append(h("span", { class: "tok-break" }));
    }
    let best = 0;
    for (let j = 1; j <= focus; j++) if (p[focus * T + j] > p[focus * T + best]) best = j;
    stripNote.replaceChildren(
      "Token ",
      h("code", null, visibleToken(tk.tokenStr(a.ids[focus]))),
      ` (outlined) puts most weight on `,
      h("code", null, visibleToken(tk.tokenStr(a.ids[best]))),
      ` at ${pct(p[focus * T + best])}. Hover or tap a token to make it the one looking.`,
    );
  }

  strip.addEventListener("pointerleave", () => {
    if (hoverQuery !== null) {
      hoverQuery = null;
      refreshFocus();
    }
  });

  function refreshFocus() {
    renderStrip();
    draw();
  }

  function renderFacts() {
    const { attnLayer: l, attnHead: hd, ablation } = store.state;
    const parts: string[] = [];
    const sc = results?.head_scores;
    if (sc?.previous_token) parts.push(`previous-token score ${fmt(sc.previous_token[l][hd])}`);
    if (sc?.induction) parts.push(`induction score ${fmt(sc.induction[l][hd])}`);
    if (sc?.duplicate_token) parts.push(`duplicate-token score ${fmt(sc.duplicate_token[l][hd])}`);
    const off = isHeadOff(ablation, l, hd) ? " This head is switched off in the switchboard, so in the ablated model its output is replaced, though its pattern is still computed." : "";
    facts.textContent = parts.length ? `Layer ${l}, head ${hd}: ${parts.join(", ")}.${off}` : off.trim();
  }

  let lastIds = "";
  function update() {
    const a = session.analysis;
    const { attnLayer, attnHead, ablation } = store.state;
    layerSelect.value = String(attnLayer);
    for (const b of headButtons.children) b.setAttribute("aria-pressed", String(Number((b as HTMLElement).dataset.head) === attnHead));
    const canAblate = hasAblation(ablation) && !!a?.ablated;
    if (!canAblate) source = "intact";
    sourceField.hidden = !canAblate;
    for (const b of sourceSeg.children) b.setAttribute("aria-pressed", String((b as HTMLElement).dataset.src === source));
    renderFacts();

    if (!a) {
      body.replaceChildren(h("p", { class: "empty" }, "Type at least two tokens of text to see attention."));
      return;
    }
    const key = a.ids.join(",");
    if (key !== lastIds) {
      lastIds = key;
      query = null;
    }
    if (body.firstChild !== strip.parentElement) {
      body.replaceChildren(h("div", { class: "attn-tokens" }, strip, stripNote), canvasWrap);
    }
    renderStrip();
    requestAnimationFrame(draw);
  }

  new ResizeObserver(() => el.isConnected && !el.hidden && draw()).observe(canvasWrap);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => draw());
  document.addEventListener("themechange", () => draw());

  return { el, update };
}

function clip(s: string, n: number): string {
  return s.length > n ? `${s.slice(0, n - 1)}\u2026` : s;
}
