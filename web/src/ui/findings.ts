import { h } from "./dom";
import { compact, fmt, signed } from "./format";
import { attachTooltip } from "./tooltip";
import type { Ctx, View } from "./context";
import type { AblationRow, Behaviour } from "./results";

const TOP_ROWS = 10;

export function createFindings(ctx: Ctx, onLoad: () => void): View {
  const { store, results } = ctx;
  const el = h("section", { class: "view", id: "view-findings", "aria-labelledby": "tab-findings" });

  if (!results) {
    el.append(
      h(
        "div",
        { class: "empty-block" },
        h("h3", null, "No analysis results yet"),
        h("p", null, "The findings come from a separate analysis script. Once its results file is published, this tab lists each behaviour it measured. Everything else on the page works without it."),
      ),
    );
    return { el, update() {} };
  }

  const t = results.train;
  el.append(
    h(
      "p",
      { class: "lede" },
      "These are measured, not hand-picked. For each behaviour the analysis script switched off every head one at a time, ",
      "then the whole circuit it found, then the same number of random heads and neurons for comparison.",
      t ? ` The model was trained for ${t.steps ?? "?"} steps, has ${t.params ? compact(t.params) : "?"} parameters and reaches ${t.val_loss !== undefined ? fmt(t.val_loss) : "?"} nats of validation loss.` : "",
    ),
  );

  for (const b of results.behaviours) el.append(behaviourCard(b));

  function behaviourCard(b: Behaviour): HTMLElement {
    const unit = b.metric.unit;
    const exampleSelect = h("select", { "aria-label": "Example" });
    b.examples.forEach((ex, i) => exampleSelect.append(h("option", { value: i }, `Example ${i + 1}: ${clip(ex.replace(/\s+/g, " "), 42)}`)));
    const load = (ablate: boolean) => {
      const text = b.examples[Number(exampleSelect.value) || 0];
      if (text === undefined) return;
      store.set({
        text,
        view: "playground",
        ablation: ablate
          ? { heads: b.circuit.heads.map(([l, hd]) => [l, hd]), mlpLayers: [], neurons: b.circuit.neurons.map(([l, n]) => [l, n]), mode: "mean" }
          : { heads: [], mlpLayers: [], neurons: [], mode: store.state.ablation.mode },
      });
      onLoad();
    };

    const circuitLabel = [
      ...b.circuit.heads.map(([l, hd]) => `L${l} H${hd}`),
      ...b.circuit.neurons.map(([l, n]) => `neuron ${l}:${n}`),
    ];

    return h(
      "article",
      { class: "finding", id: `finding-${b.id}` },
      h("h3", null, b.title),
      h("p", { class: "finding-summary" }, b.summary),
      h(
        "div",
        { class: "finding-grid" },
        h(
          "div",
          null,
          h("h4", null, `Metric: ${b.metric.name}`),
          metricTable(b),
          metricLine(b),
          h("p", { class: "fine" }, "Circuit: ", circuitLabel.length ? circuitLabel.join(", ") : "none found"),
        ),
        h("div", null, h("h4", null, `Switching off one head at a time (${unit})`), barChart(b)),
      ),
      b.examples.length
        ? h(
            "div",
            { class: "finding-actions" },
            exampleSelect,
            h("button", { class: "btn btn-primary", onclick: () => load(true) }, "Load example with circuit off"),
            h("button", { class: "btn btn-quiet", onclick: () => load(false) }, "Load intact"),
          )
        : null,
    );
  }

  return { el, update() {} };
}

function metricTable(b: Behaviour): HTMLElement {
  const { metric, circuit } = b;
  const rb = circuit.random_baseline;
  const row = (label: string, value: string, note?: string) =>
    h("tr", null, h("th", { scope: "row" }, label), h("td", null, value), h("td", { class: "fine" }, note ?? ""));
  return h(
    "table",
    { class: "metric-table" },
    h(
      "tbody",
      null,
      row("Intact model", fmt(metric.clean), metric.unit),
      row("Circuit switched off", fmt(circuit.metric), `${signed(circuit.metric - metric.clean)} vs intact`),
      rb ? row("Random parts switched off", `${fmt(rb.metric_mean)} \u00b1 ${fmt(rb.metric_std)}`, `mean \u00b1 std over ${rb.n} draws of the same size`) : null,
      metric.random !== undefined ? row(refLabel(metric), fmt(metric.random), "reference point") : null,
    ),
  );
}

function refLabel(metric: Behaviour["metric"]): string {
  const label = (metric as { random_label?: string }).random_label;
  return label ? label.charAt(0).toUpperCase() + label.slice(1) : "Reference";
}

/** One axis with the reference points of a behaviour, so their spacing is visible at a glance. */
function metricLine(b: Behaviour): HTMLElement {
  const rb = b.circuit.random_baseline;
  const pts: { label: string; v: number; cls: string }[] = [
    { label: "intact", v: b.metric.clean, cls: "pt-clean" },
    { label: "circuit off", v: b.circuit.metric, cls: "pt-circuit" },
  ];
  if (rb) pts.push({ label: "random off", v: rb.metric_mean, cls: "pt-random" });
  if (b.metric.random !== undefined) pts.push({ label: "reference", v: b.metric.random, cls: "pt-chance" });
  const vals = pts.map((p) => p.v);
  if (rb) vals.push(rb.metric_mean - rb.metric_std, rb.metric_mean + rb.metric_std);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const span = hi - lo || 1;
  const x = (v: number) => `${(((v - lo) / span) * 100).toFixed(2)}%`;
  const track = h("div", { class: "numline-track" });
  if (rb) {
    track.append(h("span", { class: "numline-band", style: `left:${x(rb.metric_mean - rb.metric_std)};right:calc(100% - ${x(rb.metric_mean + rb.metric_std)})` }));
  }
  // Greedy lane assignment so labels of nearby points do not overlap: lanes alternate
  // above and below the axis and move further out as they fill up.
  const LANE_STEP = 17;
  const laneEnds: number[] = [];
  const sorted = [...pts].sort((a, c) => a.v - c.v);
  let maxAbove = 0;
  let maxBelow = 0;
  for (const p of sorted) {
    const pos = ((p.v - lo) / span) * 100;
    const width = (`${p.label} ${fmt(p.v)}`.length * 6.6 * 100) / 380;
    const flip = pos + width > 100;
    const [start, end] = flip ? [pos - width, pos] : [pos, pos + width];
    let lane = 0;
    while (laneEnds[lane] !== undefined && laneEnds[lane] > start - 2) lane++;
    laneEnds[lane] = end;
    const above = lane % 2 === 0;
    const level = Math.floor(lane / 2);
    const offset = 9 + level * LANE_STEP;
    if (above) maxAbove = Math.max(maxAbove, level);
    else maxBelow = Math.max(maxBelow, level);
    track.append(
      h(
        "span",
        { class: `numline-pt ${p.cls}`, style: `left:${x(p.v)}` },
        h(
          "span",
          {
            class: `numline-label ${flip ? "flip" : ""} ${above ? "above" : "below"}`,
            style: `${above ? "bottom" : "top"}:${offset}px;--lead:${offset - 7}px`,
          },
          `${p.label} ${fmt(p.v)}`,
        ),
      ),
    );
  }
  const el = h("div", { class: "numline", role: "img", "aria-label": pts.map((p) => `${p.label} ${fmt(p.v)}`).join(", ") }, track);
  el.style.setProperty("--above", `${26 + maxAbove * LANE_STEP}px`);
  el.style.setProperty("--below", `${26 + maxBelow * LANE_STEP}px`);
  return el;
}

function barChart(b: Behaviour): HTMLElement {
  const clean = b.metric.clean;
  const circuitKeys = new Set(b.circuit.heads.map(([l, hd]) => `${l}:${hd}`));
  const inCircuit = (r: AblationRow) => r.heads.length > 0 && r.neurons.length === 0 && r.heads.every(([l, hd]) => circuitKeys.has(`${l}:${hd}`));
  const rows = [...b.ablations].sort((a, c) => Math.abs(c.metric - clean) - Math.abs(a.metric - clean));
  if (!rows.length) return h("p", { class: "fine" }, "No single-head ablations recorded.");

  const vals = [clean, ...rows.map((r) => r.metric)];
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const span = hi - lo || 1;
  const pos = (v: number) => ((v - lo) / span) * 100;
  const zero = pos(clean);

  const list = h("div", { class: "bars", role: "table", "aria-label": `Effect of switching off each head on ${b.metric.name}` });
  const header = h(
    "div",
    { class: "bars-row bars-header", role: "row" },
    h("span", { role: "columnheader" }, "Ablated"),
    h("span", { class: "bars-axis", role: "columnheader" }, h("span", { style: `left:${zero.toFixed(2)}%` }, `intact ${fmt(clean)}`)),
    h("span", { class: "bars-num", role: "columnheader" }, b.metric.unit),
  );
  list.append(header);

  rows.forEach((r, i) => {
    const p = pos(r.metric);
    const left = Math.min(p, zero);
    const width = Math.max(0.6, Math.abs(p - zero));
    const row = h(
      "div",
      { class: `bars-row ${i >= TOP_ROWS ? "is-extra" : ""}`, role: "row", tabindex: 0 },
      h("span", { class: "bars-label", role: "cell" }, r.label),
      h(
        "span",
        { class: "bars-track", role: "cell" },
        h("span", { class: "bars-zero", style: `left:${zero.toFixed(2)}%` }),
        h("span", { class: `bars-bar ${inCircuit(r) ? "is-circuit" : ""}`, style: `left:${left.toFixed(2)}%;width:${width.toFixed(2)}%` }),
      ),
      h("span", { class: "bars-num", role: "cell" }, fmt(r.metric)),
    );
    attachTooltip(row, () =>
      h(
        "div",
        { class: "tip" },
        h("div", { class: "tip-head" }, h("strong", null, r.label), inCircuit(r) ? h("span", null, "in circuit") : null),
        h("p", { class: "tip-loss" }, `${b.metric.name}: ${fmt(r.metric)} ${b.metric.unit}`),
        h("p", { class: "tip-sub" }, `${signed(r.metric - clean)} vs intact`),
      ),
    );
    list.append(row);
  });

  const wrap = h(
    "div",
    { class: "bars-wrap" },
    list,
    h("p", { class: "fine bars-key" }, h("span", { class: "key-swatch is-circuit" }), "in the circuit", h("span", { class: "key-swatch" }), "other"),
  );
  if (rows.length > TOP_ROWS) {
    const more = h("button", { class: "btn btn-quiet btn-small" }, `Show all ${rows.length}`);
    more.addEventListener("click", () => {
      const open = list.classList.toggle("show-all");
      more.textContent = open ? `Show top ${TOP_ROWS}` : `Show all ${rows.length}`;
    });
    wrap.append(more);
  }
  return wrap;
}

function clip(s: string, n: number): string {
  return s.length > n ? `${s.slice(0, n - 1)}\u2026` : s;
}
