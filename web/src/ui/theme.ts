const KEY = "glassbox-theme";

type Theme = "light" | "dark";

function systemTheme(): Theme {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function currentTheme(): Theme {
  const t = document.documentElement.dataset.theme;
  return t === "dark" || t === "light" ? t : systemTheme();
}

/** The stored choice is applied by an inline script in index.html before paint; this wires the button. */
export function initTheme(button: HTMLElement | null) {
  if (!button) return;
  const sync = () => {
    const t = currentTheme();
    button.setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
    button.dataset.current = t;
  };
  button.addEventListener("click", () => {
    const next: Theme = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(KEY, next);
    } catch {
      // storage can be unavailable in private windows; the toggle still works for this visit
    }
    sync();
    document.dispatchEvent(new Event("themechange"));
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", sync);
  sync();
}
