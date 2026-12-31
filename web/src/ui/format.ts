export function fmt(x: number, digits = 2): string {
  if (!Number.isFinite(x)) return "–";
  return x.toFixed(digits);
}

export function signed(x: number, digits = 2): string {
  if (!Number.isFinite(x)) return "–";
  const s = x.toFixed(digits);
  return x > 0 ? `+${s}` : x < 0 ? `\u2212${s.slice(1)}` : s;
}

export function pct(p: number): string {
  if (p >= 0.995) return "100%";
  if (p < 0.001) return "<0.1%";
  if (p < 0.1) return `${(p * 100).toFixed(1)}%`;
  return `${Math.round(p * 100)}%`;
}

export function compact(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}k`;
  return String(n);
}

/** Make a token readable on its own: show spaces, newlines and tabs. */
export function visibleToken(s: string): string {
  return s.replace(/\n/g, "\u21b5").replace(/\t/g, "\u21e5").replace(/ /g, "\u2423");
}
