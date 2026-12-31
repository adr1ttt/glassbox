import "./styles/main.css";
import { EngineClient } from "./engine/client";
import { createAttention } from "./ui/attention";
import { h } from "./ui/dom";
import { createFindings } from "./ui/findings";
import { compact } from "./ui/format";
import { fetchWithProgress } from "./ui/loader";
import { createPlayground } from "./ui/playground";
import { loadResults, type Results } from "./ui/results";
import { Session } from "./ui/session";
import { emptyAblation, Store, type ViewId } from "./ui/state";
import { tabBar, TABS } from "./ui/tabs";
import { createSwitchboard } from "./ui/switchboard";
import { initTheme } from "./ui/theme";
import { tooltip } from "./ui/tooltip";
import type { Ctx, View } from "./ui/context";

const DEFAULT_PROMPT = `ROMEO:
But soft, what light through yonder window breaks?
It is the east, and Juliet is the sun.

JULIET:
O Romeo, Romeo, wherefore art thou Romeo?
Deny thy father and refuse thy name.

ROMEO:
Shall I hear more, or shall I speak at this?`;

const params = new URLSearchParams(location.search);
const modelName = (params.get("model") ?? "tiny").replace(/[^\w-]/g, "");
const base = import.meta.env.BASE_URL;
const MODEL_URL = `${base}models/${modelName}.gbx`;
const RESULTS_URL = `${base}results/${modelName}.json`;

const app = document.getElementById("app")!;
initTheme(document.getElementById("theme-toggle"));

function isView(v: string): v is ViewId {
  return TABS.some((t) => t.id === v);
}

async function boot() {
  const bar = h("span", { class: "progress-bar" });
  const progressText = h("span", { class: "progress-text" }, "Downloading the model\u2026");
  const loading = h(
    "div",
    { class: "loading", role: "status", "aria-live": "polite" },
    h("div", { class: "progress", "data-indeterminate": "true" }, bar),
    progressText,
  );
  app.replaceChildren(loading);

  const resultsPromise = loadResults(RESULTS_URL);
  let client: EngineClient;
  try {
    const buffer = await fetchWithProgress(MODEL_URL, (loaded, total) => {
      const mb = (loaded / 1e6).toFixed(1);
      if (total) {
        loading.querySelector(".progress")!.removeAttribute("data-indeterminate");
        bar.style.width = `${((loaded / total) * 100).toFixed(1)}%`;
        progressText.textContent = `Downloading the model: ${mb} of ${(total / 1e6).toFixed(1)} MB`;
      } else {
        progressText.textContent = `Downloading the model: ${mb} MB`;
      }
    });
    progressText.textContent = "Starting the model in a background thread\u2026";
    loading.querySelector(".progress")!.setAttribute("data-indeterminate", "true");
    client = await EngineClient.fromBuffer(buffer);
  } catch (err) {
    showError(err);
    return;
  }
  start(client, await resultsPromise);
}

function showError(err: unknown) {
  const message = err instanceof Error ? err.message : String(err);
  app.replaceChildren(
    h(
      "div",
      { class: "error-block", role: "alert" },
      h("h2", null, "The model did not load"),
      h("p", null, message),
      h("p", { class: "fine" }, "It runs entirely in your browser, which needs Web Workers and a few MB of memory. Reloading usually helps if the download was interrupted."),
      h("button", { class: "btn btn-primary", onclick: () => void boot() }, "Try again"),
    ),
  );
}

function start(client: EngineClient, results: Results | null) {
  const hashView = location.hash.slice(1);
  const store = new Store({
    text: DEFAULT_PROMPT,
    ablation: emptyAblation(),
    view: isView(hashView) ? hashView : "playground",
    attnLayer: 0,
    attnHead: 0,
  });
  if (results?.head_scores?.induction) {
    // open the attention view on the head with the strongest induction score
    const grid = results.head_scores.induction;
    let best: [number, number] = [0, 0];
    grid.forEach((row, l) => row.forEach((v, hd) => v > grid[best[0]][best[1]] && (best = [l, hd])));
    store.state.attnLayer = best[0];
    store.state.attnHead = best[1];
  }
  const session = new Session(client, store);
  const ctx: Ctx = { store, session, results };

  fillModelFacts(client, results);

  const workbench = h("div", { class: "workbench" });
  const views: Record<ViewId, View> = {
    playground: createPlayground(ctx),
    switchboard: createSwitchboard(ctx),
    attention: createAttention(ctx),
    findings: createFindings(ctx, () => workbench.scrollIntoView({ behavior: "smooth", block: "start" })),
  };

  const textarea = h("textarea", { id: "prompt", rows: 6, spellcheck: "false", "aria-label": "Prompt text" });
  textarea.value = store.state.text;
  textarea.addEventListener("input", () => store.set({ text: textarea.value }));
  const status = h("span", { class: "run-status", "aria-live": "polite" });
  const counter = h("span", { class: "fine" });
  const editor = h(
    "div",
    { class: "editor" },
    h("div", { class: "editor-head" }, h("label", { for: "prompt" }, "Text"), counter, status),
    textarea,
    h(
      "div",
      { class: "editor-foot" },
      h("button", { class: "btn btn-quiet btn-small", onclick: () => store.set({ text: DEFAULT_PROMPT }) }, "Reset text"),
      h("span", { class: "fine" }, "Edits re-run the model as you type."),
    ),
  );

  const tabs = tabBar((id) => store.set({ view: id }));
  const viewHost = h("div", { class: "views" });
  for (const v of Object.values(views)) viewHost.append(v.el);
  workbench.append(tabs.el, editor, viewHost);
  app.replaceChildren(workbench);

  function render() {
    const { view, text } = store.state;
    tabs.select(view);
    editor.hidden = view === "findings";
    if (textarea.value !== text) textarea.value = text;
    for (const [id, v] of Object.entries(views)) {
      v.el.hidden = id !== view;
      v.el.setAttribute("role", "tabpanel");
    }
    views[view].update();
    const a = session.analysis;
    counter.textContent = a ? `${a.ids.length} tokens` : "";
  }

  function renderStatus() {
    const s = session.status;
    status.className = `run-status ${s.running ? "is-running" : ""} ${s.error ? "is-error" : ""}`;
    status.textContent = s.error ? `Error: ${s.error}` : s.running ? "Running" : "";
  }

  store.on((s, prev) => {
    if (s.view !== prev.view) {
      tooltip().hide(true);
      history.replaceState(null, "", `#${s.view}`);
    }
    render();
  });
  session.onUpdate(() => {
    renderStatus();
    if (!session.status.running) render();
  });
  window.addEventListener("hashchange", () => {
    const v = location.hash.slice(1);
    if (isView(v) && v !== store.state.view) store.set({ view: v });
  });
  render();
}

function fillModelFacts(client: EngineClient, results: Results | null) {
  const el = document.getElementById("model-facts");
  if (!el) return;
  const c = client.config;
  const params = results?.train?.params;
  const items: [string, string][] = [
    ["layers", String(c.nLayers)],
    ["heads per layer", String(c.nHeads)],
    ["width", String(c.dModel)],
    ["context", `${c.nCtx} tokens`],
  ];
  if (params) items.unshift(["parameters", compact(params)]);
  el.replaceChildren(...items.map(([k, v]) => h("div", null, h("dt", null, k), h("dd", null, v))));
  el.hidden = false;
}

void boot();
