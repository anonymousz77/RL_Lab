/**
 * TypeScript port of the DoorKey dynamics and LLM4Teach's historical observation.
 *
 * Mirrors minigrid.MiniGridEnv.step, the DoorKey reward/termination rule and
 * rl_lab.envs.historical (world-frame 3x3 view, line-of-sight propagation, a mask of
 * every tile seen so far). Episodes start from a recorded layout, so no RNG parity with
 * NumPy is needed; parity with Python is checked tile-for-tile by tests/parity.test.ts.
 */
import {
  Action,
  DIR_TO_VEC,
  DOOR_CLOSED,
  DOOR_LOCKED,
  DOOR_OPEN,
  NO_AGENT,
  OBJECT,
  COLOR_INDEX,
} from "./constants.ts";

export type Cell =
  | { kind: "wall"; color: number }
  | { kind: "key"; color: number }
  | { kind: "door"; color: number; open: boolean; locked: boolean }
  | { kind: "lava" }
  | null;

export interface Layout {
  width: number;
  height: number;
  /** Full grid encoding, indexed [x][y] -> [object, colour, state] (Grid.encode()). */
  grid: number[][][];
  agent_pos: [number, number];
  agent_dir: number;
  max_steps: number;
}

export interface StepResult {
  obs: Uint8Array;
  reward: number;
  terminated: boolean;
  truncated: boolean;
}

const VIEW = 3;

function dirVec(dir: number): readonly [number, number] {
  const vec = DIR_TO_VEC[dir];
  if (!vec) throw new Error(`invalid agent direction ${dir}`);
  return vec;
}

function decode(code: readonly number[]): Cell {
  const obj = code[0] ?? OBJECT.empty;
  const color = code[1] ?? 0;
  const state = code[2] ?? 0;
  switch (obj) {
    case OBJECT.wall:
      return { kind: "wall", color };
    case OBJECT.key:
      return { kind: "key", color };
    case OBJECT.door:
      return { kind: "door", color, open: state === DOOR_OPEN, locked: state === DOOR_LOCKED };
    case OBJECT.lava:
      return { kind: "lava" };
    default:
      return null; // empty / floor-less cell
  }
}

function encodeCell(c: Cell): [number, number, number] {
  if (c === null) return [OBJECT.empty, 0, 0];
  switch (c.kind) {
    case "wall":
      return [OBJECT.wall, c.color, 0];
    case "key":
      return [OBJECT.key, c.color, 0];
    case "door":
      return [OBJECT.door, c.color, c.open ? DOOR_OPEN : c.locked ? DOOR_LOCKED : DOOR_CLOSED];
    case "lava":
      return [OBJECT.lava, COLOR_INDEX.red, 0];
  }
}

/** MiniGrid see_behind(): walls and closed doors block sight; everything else does not. */
function blocksSight(c: Cell): boolean {
  if (c === null) return false;
  if (c.kind === "wall") return true;
  if (c.kind === "door") return !c.open;
  return false;
}

function canOverlap(c: Cell): boolean {
  if (c === null) return true;
  if (c.kind === "door") return c.open;
  return c.kind === "lava";
}

export class DoorKeyEnv {
  readonly width: number;
  readonly height: number;
  readonly maxSteps: number;
  cells: Cell[]; // index x * height + y
  agentPos: [number, number];
  agentDir: number;
  carrying: Cell = null;
  stepCount = 0;
  mask: Uint8Array; // 1 = seen, index x * height + y
  done = false;

  constructor(layout: Layout) {
    this.width = layout.width;
    this.height = layout.height;
    this.maxSteps = layout.max_steps;
    this.cells = [];
    for (let x = 0; x < this.width; x++)
      for (let y = 0; y < this.height; y++) {
        const code = layout.grid[x]?.[y];
        if (!code) throw new Error(`layout grid is missing cell (${x}, ${y})`);
        this.cells.push(decode(code));
      }
    this.agentPos = [layout.agent_pos[0], layout.agent_pos[1]];
    this.agentDir = layout.agent_dir;
    this.mask = new Uint8Array(this.width * this.height);
    this.accumulateView();
  }

  get(x: number, y: number): Cell {
    return this.cells[x * this.height + y] ?? null;
  }

  set(x: number, y: number, c: Cell): void {
    this.cells[x * this.height + y] = c;
  }

  get front(): [number, number] {
    const [dx, dy] = dirVec(this.agentDir);
    return [this.agentPos[0] + dx, this.agentPos[1] + dy];
  }

  /** minigrid get_view_exts for agent_view_size = 3, clipped to the grid. */
  private viewExtents(): [number, number, number, number] {
    const [ax, ay] = this.agentPos;
    const half = Math.floor(VIEW / 2);
    let tx: number, ty: number;
    if (this.agentDir === 0) [tx, ty] = [ax, ay - half];
    else if (this.agentDir === 1) [tx, ty] = [ax - half, ay];
    else if (this.agentDir === 2) [tx, ty] = [ax - VIEW + 1, ay - half];
    else [tx, ty] = [ax - half, ay - VIEW + 1];
    const bx = tx + VIEW;
    const by = ty + VIEW;
    return [Math.max(0, tx), Math.max(0, ty), Math.min(bx, this.width), Math.min(by, this.height)];
  }

  /** LLM4Teach FlexibleGrid.process_vis on the clipped view slice. */
  private accumulateView(): void {
    const [tx, ty, bx, by] = this.viewExtents();
    const w = bx - tx;
    const h = by - ty;
    const sub = (i: number, j: number): Cell => this.get(tx + i, ty + j);
    const vis = new Uint8Array(w * h);
    const at = (i: number, j: number) => i * h + j;
    const blocked = (i: number, j: number) => blocksSight(sub(i, j));
    const lookVertical = (i: number, d: number, oob: boolean) => {
      for (let j = 0; j < h - 1; j++) {
        if (!vis[at(i, j)] || blocked(i, j)) continue;
        vis[at(i, j + 1)] = 1;
        if (!oob) {
          vis[at(i + d, j)] = 1;
          vis[at(i + d, j + 1)] = 1;
        }
      }
      for (let j = h - 1; j >= 1; j--) {
        if (!vis[at(i, j)] || blocked(i, j)) continue;
        vis[at(i, j - 1)] = 1;
        if (!oob) {
          vis[at(i + d, j)] = 1;
          vis[at(i + d, j - 1)] = 1;
        }
      }
    };
    const lookHorizontal = (j: number, d: number, oob: boolean) => {
      for (let i = 0; i < w - 1; i++) {
        if (!vis[at(i, j)] || blocked(i, j)) continue;
        vis[at(i + 1, j)] = 1;
        if (!oob) {
          vis[at(i, j + d)] = 1;
          vis[at(i + 1, j + d)] = 1;
        }
      }
      for (let i = w - 1; i >= 1; i--) {
        if (!vis[at(i, j)] || blocked(i, j)) continue;
        vis[at(i - 1, j)] = 1;
        if (!oob) {
          vis[at(i, j + d)] = 1;
          vis[at(i - 1, j + d)] = 1;
        }
      }
    };
    vis[at(this.agentPos[0] - tx, this.agentPos[1] - ty)] = 1;
    if (this.agentDir === 0) for (let i = 0; i < w; i++) lookVertical(i, 1, i === w - 1);
    else if (this.agentDir === 2) for (let i = w - 1; i >= 0; i--) lookVertical(i, -1, i === 0);
    else if (this.agentDir === 1) for (let j = 0; j < h; j++) lookHorizontal(j, 1, j === h - 1);
    else for (let j = h - 1; j >= 0; j--) lookHorizontal(j, -1, j === 0);
    for (let i = 0; i < w; i++)
      for (let j = 0; j < h; j++) if (vis[at(i, j)]) this.mask[(tx + i) * this.height + ty + j] = 1;
  }

  /** Historical observation, flattened (W, H, 4) in C order, exactly like the Python env. */
  observation(): Uint8Array {
    this.accumulateView();
    const out = new Uint8Array(this.width * this.height * 4);
    const [ax, ay] = this.agentPos;
    for (let x = 0; x < this.width; x++) {
      for (let y = 0; y < this.height; y++) {
        const base = (x * this.height + y) * 4;
        if (this.mask[x * this.height + y]) {
          const cell = x === ax && y === ay ? this.carrying : this.get(x, y);
          const [o, c, s] = encodeCell(cell);
          out[base] = o;
          out[base + 1] = c;
          out[base + 2] = s;
        }
        out[base + 3] = x === ax && y === ay ? this.agentDir : NO_AGENT;
      }
    }
    return out;
  }

  step(action: number): StepResult {
    this.stepCount += 1;
    let reward = 0;
    let terminated = false;
    const [fx, fy] = this.front;
    const inside = fx >= 0 && fy >= 0 && fx < this.width && fy < this.height;
    const fwd = inside ? this.get(fx, fy) : ({ kind: "wall", color: COLOR_INDEX.grey } as Cell);
    if (action === Action.left) this.agentDir = (this.agentDir + 3) % 4;
    else if (action === Action.right) this.agentDir = (this.agentDir + 1) % 4;
    else if (action === Action.forward) {
      if (canOverlap(fwd)) this.agentPos = [fx, fy];
      if (fwd !== null && fwd.kind === "lava") terminated = true;
    } else if (action === Action.pickup) {
      if (fwd !== null && fwd.kind === "key" && this.carrying === null) {
        this.carrying = fwd;
        this.set(fx, fy, null);
      }
    } else if (action === Action.drop) {
      if (fwd === null && this.carrying !== null) {
        this.set(fx, fy, this.carrying);
        this.carrying = null;
      }
    } else if (action === Action.toggle) {
      if (fwd !== null && fwd.kind === "door") {
        if (fwd.locked) {
          const held = this.carrying;
          if (held !== null && held.kind === "key" && held.color === fwd.color) {
            fwd.locked = false;
            fwd.open = true;
          }
        } else {
          fwd.open = !fwd.open;
        }
      }
    }
    // DoorKey rule: opening the door ends the episode with the success reward.
    if (action === Action.toggle && this.doorOpen()) {
      reward = 1 - (0.9 * this.stepCount) / this.maxSteps;
      terminated = true;
    }
    const truncated = this.stepCount >= this.maxSteps;
    this.done = terminated || truncated;
    return { obs: this.observation(), reward, terminated, truncated };
  }

  doorOpen(): boolean {
    return this.cells.some((c) => c !== null && c.kind === "door" && c.open);
  }

  /** The cell the agent stands on is never an object in DoorKey; expose objects for rendering. */
  objects(): Array<{ x: number; y: number; cell: Exclude<Cell, null> }> {
    const out: Array<{ x: number; y: number; cell: Exclude<Cell, null> }> = [];
    for (let x = 0; x < this.width; x++)
      for (let y = 0; y < this.height; y++) {
        const c = this.get(x, y);
        if (c !== null) out.push({ x, y, cell: c });
      }
    return out;
  }
}
