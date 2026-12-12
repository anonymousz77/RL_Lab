// Geometry shared by the build-time chart renderer and the browser's read-out.

export interface Geom {
  w: number;
  h: number;
  ml: number;
  mr: number;
  mt: number;
  mb: number;
  narrow: boolean;
}

export const WIDE: Geom = { w: 880, h: 420, ml: 46, mr: 150, mt: 40, mb: 44, narrow: false };
export const NARROW: Geom = { w: 360, h: 330, ml: 34, mr: 14, mt: 40, mb: 40, narrow: true };

export function scales(g: Geom, xmax: number): { x: (v: number) => number; y: (v: number) => number } {
  return {
    x: (v) => g.ml + (v / xmax) * (g.w - g.ml - g.mr),
    y: (v) => g.mt + (1 - v) * (g.h - g.mt - g.mb),
  };
}

/** Vertical positions for end labels, pushed apart so none overlap (min gap in viewBox units). */
export function spreadLabels(ys: number[], gap: number, lo: number, hi: number): number[] {
  const idx = ys.map((y, i) => ({ y, i })).sort((a, b) => a.y - b.y);
  const out = idx.map((p) => p.y);
  for (let k = 1; k < out.length; k++) out[k] = Math.max(out[k] ?? 0, (out[k - 1] ?? 0) + gap);
  const overflow = (out[out.length - 1] ?? 0) - hi;
  if (overflow > 0) for (let k = 0; k < out.length; k++) out[k] = (out[k] ?? 0) - overflow;
  for (let k = out.length - 2; k >= 0; k--) out[k] = Math.min(out[k] ?? 0, (out[k + 1] ?? 0) - gap);
  const under = lo - (out[0] ?? lo);
  if (under > 0) for (let k = 0; k < out.length; k++) out[k] = (out[k] ?? 0) + under;
  const res = new Array<number>(ys.length);
  idx.forEach((p, k) => (res[p.i] = out[k] ?? p.y));
  return res;
}

export function fmtSteps(x: number | null | undefined): string {
  if (x === null || x === undefined) return "–";
  if (x >= 1e6) return `${(x / 1e6).toFixed(x % 1e6 === 0 ? 0 : 2)}M`;
  return `${Math.round(x / 1e3)}k`;
}

export interface CurvePayload {
  task: string;
  xmax: number;
  series: Record<string, { steps: number[]; iqm: number[]; lo: number[]; hi: number[]; seeds: number }>;
}
