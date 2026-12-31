/** One floating panel shared by every view. Hover shows it, tap pins it on touch screens. */
class Tooltip {
  private el: HTMLDivElement;
  private anchor: Element | null = null;
  private pinned = false;

  constructor() {
    this.el = document.createElement("div");
    this.el.className = "tooltip";
    this.el.setAttribute("role", "tooltip");
    this.el.hidden = true;
    document.body.append(this.el);
    document.addEventListener("pointerdown", (e) => {
      if (!this.pinned) return;
      const t = e.target as Node;
      if (!this.el.contains(t) && !(this.anchor && this.anchor.contains(t))) this.hide(true);
    });
    window.addEventListener("scroll", () => this.anchor && this.place(), { passive: true });
    window.addEventListener("resize", () => this.hide(true));
    document.addEventListener("keydown", (e) => e.key === "Escape" && this.hide(true));
  }

  show(anchor: Element, content: Node, opts: { pin?: boolean; at?: { x: number; y: number } } = {}) {
    if (this.pinned && !opts.pin && anchor !== this.anchor) return;
    this.anchor = anchor;
    this.pinned = !!opts.pin;
    this.el.replaceChildren(content);
    this.el.hidden = false;
    this.place(opts.at);
  }

  hide(force = false) {
    if (this.pinned && !force) return;
    this.pinned = false;
    this.anchor = null;
    this.el.hidden = true;
  }

  isPinnedTo(el: Element) {
    return this.pinned && this.anchor === el;
  }

  private place(at?: { x: number; y: number }) {
    if (!this.anchor) return;
    const gap = 8;
    const r = at ? new DOMRect(at.x, at.y, 1, 1) : this.anchor.getBoundingClientRect();
    const tw = this.el.offsetWidth;
    const th = this.el.offsetHeight;
    const vw = document.documentElement.clientWidth;
    const vh = window.innerHeight;
    let left = r.left + r.width / 2 - tw / 2;
    left = Math.max(8, Math.min(vw - tw - 8, left));
    let top = r.bottom + gap;
    if (top + th > vh - 8 && r.top - gap - th > 8) top = r.top - gap - th;
    this.el.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }
}

let instance: Tooltip | null = null;

export function tooltip(): Tooltip {
  instance ??= new Tooltip();
  return instance;
}

/** Wire hover + tap behaviour for an element whose tooltip content is built lazily. */
export function attachTooltip(el: Element, build: () => Node) {
  const tip = tooltip();
  el.addEventListener("pointerenter", (e) => {
    if ((e as PointerEvent).pointerType === "mouse") tip.show(el, build());
  });
  el.addEventListener("pointerleave", (e) => {
    if ((e as PointerEvent).pointerType === "mouse") tip.hide();
  });
  el.addEventListener("click", () => {
    if (tip.isPinnedTo(el)) tip.hide(true);
    else tip.show(el, build(), { pin: true });
  });
  el.addEventListener("focus", () => tip.show(el, build()));
  el.addEventListener("blur", () => tip.hide());
}
