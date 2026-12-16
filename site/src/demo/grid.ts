// Draws one DoorKey state as SVG markup. Used at build time (first frame, no JavaScript needed)
// and in the browser on every step, so both render identically.
import type { DoorKeyEnv } from "../env/doorkey.ts";
import { COLOR_NAMES } from "../env/constants.ts";

export interface GridOptions {
  /** Method id: the agent and its trail take that line's colour. */
  method: string;
  /** Visited cell centres, oldest first. */
  trail: Array<[number, number]>;
  /** Accessible name for the drawing. */
  title: string;
  /** Unique prefix for pattern ids within the page. */
  idPrefix: string;
}

const KEY_PATH =
  "M0.30 0.50a0.14 0.14 0 1 0 0.0001 0zM0.44 0.50h0.36M0.70 0.50v0.12M0.79 0.50v0.09";

function colorName(code: number): string {
  return COLOR_NAMES[code] ?? "grey";
}

function agentPath(x: number, y: number, dir: number): string {
  // Triangle pointing along DIR_TO_VEC[dir]: 0 east, 1 south, 2 west, 3 north.
  const cx = x + 0.5;
  const cy = y + 0.5;
  const r = 0.34;
  const angle = (dir * Math.PI) / 2;
  const pts = [0, (2 * Math.PI) / 3, (4 * Math.PI) / 3].map((a, i) => {
    const rr = i === 0 ? r : r * 0.86;
    return `${(cx + rr * Math.cos(angle + a)).toFixed(3)} ${(cy + rr * Math.sin(angle + a)).toFixed(3)}`;
  });
  return `M${pts[0]}L${pts[1]}L${pts[2]}Z`;
}

/**
 * The room's extent. Rooms in the 5-10 variants are smaller than the grid and anchored at the
 * origin; the cells beyond their outer wall can never be reached or seen, so they are not drawn.
 */
export function roomExtent(env: DoorKeyEnv): { w: number; h: number } {
  let w = 0;
  let h = 0;
  for (let x = 0; x < env.width; x++)
    for (let y = 0; y < env.height; y++)
      if (env.get(x, y)?.kind === "wall") {
        w = Math.max(w, x + 1);
        h = Math.max(h, y + 1);
      }
  return w > 0 && h > 0 ? { w, h } : { w: env.width, h: env.height };
}

export function gridSvg(env: DoorKeyEnv, opt: GridOptions): string {
  const { w, h } = roomExtent(env);
  const mh = env.height;
  const hatch = `${opt.idPrefix}-unseen`;
  const lava = `${opt.idPrefix}-lava`;
  const parts: string[] = [];
  parts.push(
    `<svg class="grid" viewBox="-0.05 -0.05 ${w + 0.1} ${h + 0.1}" role="img" aria-label="${opt.title}" data-line="${opt.method}">`,
    `<defs><pattern id="${hatch}" width="0.25" height="0.25" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="0.25" class="g-hatch"/></pattern>`,
    `<pattern id="${lava}" width="0.5" height="0.5" patternUnits="userSpaceOnUse"><path d="M0 0.25q0.125 -0.12 0.25 0t0.25 0" class="g-lava-wave"/></pattern></defs>`,
  );
  // Cells: seen floor, unseen hatch, walls and lava.
  for (let x = 0; x < w; x++)
    for (let y = 0; y < h; y++) {
      const seen = env.mask[x * mh + y] === 1;
      const c = env.get(x, y);
      if (c !== null && c.kind === "wall")
        parts.push(`<rect x="${x}" y="${y}" width="1" height="1" class="g-wall"/>`);
      else if (c !== null && c.kind === "lava")
        parts.push(
          `<rect x="${x}" y="${y}" width="1" height="1" class="g-lava"/><rect x="${x}" y="${y}" width="1" height="1" fill="url(#${lava})"/>`,
        );
      else if (!seen)
        parts.push(`<rect x="${x}" y="${y}" width="1" height="1" fill="url(#${hatch})"/>`);
    }
  // Hairline cell grid.
  const lines: string[] = [];
  for (let x = 0; x <= w; x++) lines.push(`M${x} 0V${h}`);
  for (let y = 0; y <= h; y++) lines.push(`M0 ${y}H${w}`);
  parts.push(`<path d="${lines.join("")}" class="g-rule"/>`);
  // Objects.
  for (const { x, y, cell } of env.objects()) {
    if (cell.kind === "key")
      parts.push(
        `<path transform="translate(${x} ${y})" d="${KEY_PATH}" class="g-key" data-obj-color="${colorName(cell.color)}"/>`,
      );
    else if (cell.kind === "door") {
      const state = cell.open ? "open" : cell.locked ? "locked" : "closed";
      parts.push(
        `<rect x="${x + 0.12}" y="${y + 0.12}" width="0.76" height="0.76" class="g-door g-door-${state}" data-obj-color="${colorName(cell.color)}"/>`,
      );
      if (cell.locked)
        parts.push(
          `<path d="M${x + 0.5} ${y + 0.36}v0.28" class="g-lock" data-obj-color="${colorName(cell.color)}"/>`,
        );
    }
  }
  // Trail (the route the agent has driven) and the agent.
  if (opt.trail.length > 1) {
    const d = opt.trail
      .map(([x, y], i) => `${i ? "L" : "M"}${x + 0.5} ${y + 0.5}`)
      .join("");
    parts.push(`<path d="${d}" class="g-trail"/>`);
  }
  const [ax, ay] = env.agentPos;
  parts.push(`<path d="${agentPath(ax, ay, env.agentDir)}" class="g-agent"/>`);
  const held = env.carrying;
  if (held !== null && held.kind === "key")
    parts.push(
      `<path transform="translate(${ax + 0.46} ${ay - 0.08}) scale(0.55)" d="${KEY_PATH}" class="g-key g-held" data-obj-color="${colorName(held.color)}"/>`,
    );
  parts.push("</svg>");
  return parts.join("");
}

/** One-line plain description of the state, for the panel's status and screen readers. */
export function stateText(env: DoorKeyEnv): string {
  const held = env.carrying;
  const holding = held !== null && held.kind === "key" ? `holding the ${colorName(held.color)} key` : "empty-handed";
  const door = env.objects().find((o) => o.cell.kind === "door");
  const doorState =
    door && door.cell.kind === "door"
      ? `${colorName(door.cell.color)} door ${door.cell.open ? "open" : door.cell.locked ? "locked" : "closed"}`
      : "no door";
  return `${holding}, ${doorState}`;
}
