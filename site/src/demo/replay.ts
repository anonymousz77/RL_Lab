// Replays a recorded action sequence on the TypeScript DoorKey port. Seeking re-simulates from
// the layout (episodes are at most 196 steps), so every frame is exact, never interpolated.
import { DoorKeyEnv, type Layout, type StepResult } from "../env/doorkey.ts";

export class Replay {
  private env: DoorKeyEnv;
  private t = 0;
  private trailPts: Array<[number, number]>;
  private last: StepResult | null = null;
  private total = 0;

  constructor(
    private readonly layout: Layout,
    readonly actions: readonly number[],
  ) {
    this.env = new DoorKeyEnv(layout);
    this.trailPts = [[...this.env.agentPos]];
  }

  get length(): number {
    return this.actions.length;
  }

  get step(): number {
    return this.t;
  }

  get state(): DoorKeyEnv {
    return this.env;
  }

  get trail(): Array<[number, number]> {
    return this.trailPts;
  }

  /** Reward collected so far (only the final, successful step pays in DoorKey). */
  get returnSoFar(): number {
    return this.total;
  }

  get lastResult(): StepResult | null {
    return this.last;
  }

  seek(target: number): DoorKeyEnv {
    const goal = Math.max(0, Math.min(target, this.actions.length));
    if (goal < this.t) {
      this.env = new DoorKeyEnv(this.layout);
      this.trailPts = [[...this.env.agentPos]];
      this.t = 0;
      this.total = 0;
      this.last = null;
    }
    while (this.t < goal) {
      const a = this.actions[this.t];
      if (a === undefined) break;
      this.last = this.env.step(a);
      this.total += this.last.reward;
      this.t += 1;
      const [x, y] = this.env.agentPos;
      const prev = this.trailPts[this.trailPts.length - 1];
      if (!prev || prev[0] !== x || prev[1] !== y) this.trailPts.push([x, y]);
    }
    return this.env;
  }
}
