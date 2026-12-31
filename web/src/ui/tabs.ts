import { h } from "./dom";
import type { ViewId } from "./state";

export const TABS: { id: ViewId; label: string }[] = [
  { id: "playground", label: "Playground" },
  { id: "switchboard", label: "Switchboard" },
  { id: "attention", label: "Attention" },
  { id: "findings", label: "Findings" },
];

export function tabBar(onSelect: (id: ViewId) => void): { el: HTMLElement; select(id: ViewId): void } {
  const buttons = TABS.map((t) =>
    h(
      "button",
      { class: "tab", role: "tab", id: `tab-${t.id}`, "aria-controls": `view-${t.id}`, "data-view": t.id, onclick: () => onSelect(t.id) },
      t.label,
    ),
  );
  const el = h("div", { class: "tabs", role: "tablist", "aria-label": "Views" }, ...buttons);
  el.addEventListener("keydown", (e) => {
    const i = buttons.findIndex((b) => b === document.activeElement);
    if (i < 0) return;
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const next = buttons[(i + step + buttons.length) % buttons.length];
    next.focus();
    onSelect(next.dataset.view as ViewId);
  });
  return {
    el,
    select(id) {
      for (const b of buttons) {
        const on = b.dataset.view === id;
        b.setAttribute("aria-selected", String(on));
        b.tabIndex = on ? 0 : -1;
      }
    },
  };
}
