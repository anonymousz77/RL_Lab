// One entry per method line. Colours follow the entity everywhere on the site and in the
// paper's dark figures (rl_lab.report.figures.DARK); the order is the legend order, which is
// the order the categorical palette was validated in (adjacent CVD ΔE ≥ 8 on --ink).

export interface MethodLine {
  id: string;
  label: string;
  /** Short name for tight places: tabs, panel headers, end labels. */
  short: string;
  /** CSS custom property carrying the line colour. */
  color: string;
  /** Plain description used in tooltips and table captions. */
  about: string;
}

export const METHODS: readonly MethodLine[] = [
  {
    id: "teacher_llm_reflexion",
    label: "LLM teacher + Reflexion",
    short: "+ Reflexion",
    color: "--line-reflexion",
    about: "LLM teacher whose planner also reads lessons distilled from failed episodes",
  },
  {
    id: "teacher_llm",
    label: "LLM teacher",
    short: "LLM teacher",
    color: "--line-llm",
    about: "PPO distilled towards an LLM planner's option policy, annealed to zero",
  },
  {
    id: "teacher_oracle",
    label: "Oracle teacher",
    short: "Oracle",
    color: "--line-oracle",
    about: "Same distillation with a scripted planner that always knows the right plan",
  },
  {
    id: "ppo_rnd",
    label: "PPO + RND",
    short: "PPO + RND",
    color: "--line-rnd",
    about: "PPO with a random-network-distillation novelty bonus",
  },
  {
    id: "ppo_count",
    label: "PPO + count bonus",
    short: "PPO + count",
    color: "--line-count",
    about: "PPO with a β/√N visit-count bonus over pose, carried key and door state",
  },
  {
    id: "ppo",
    label: "PPO",
    short: "PPO",
    color: "--line-ppo",
    about: "Proximal policy optimisation with no exploration help",
  },
];

export const METHOD_BY_ID: ReadonlyMap<string, MethodLine> = new Map(METHODS.map((m) => [m.id, m]));

export interface TaskInfo {
  id: string;
  label: string;
  short: string;
  about: string;
}

export const TASKS: readonly TaskInfo[] = [
  {
    id: "simple",
    label: "SimpleDoorKey 5-10",
    short: "Simple",
    about: "A locked door in the room wall and its key; rooms 5 to 10 cells a side",
  },
  {
    id: "lava",
    label: "LavaDoorKey 5-10",
    short: "Lava",
    about: "As Simple, plus one lava cell that ends the episode on contact",
  },
  {
    id: "colored",
    label: "ColoredDoorKey 5-10",
    short: "Colored",
    about: "Two keys; only the one matching the door's colour opens it",
  },
  {
    id: "8x8",
    label: "DoorKey 8x8",
    short: "8x8",
    about: "A fixed 8x8 room",
  },
  {
    id: "12-14",
    label: "DoorKey 12-14",
    short: "12-14",
    about: "Rooms 12 to 14 cells a side; 196-step episodes, trained for 2M steps",
  },
];

export const TASK_BY_ID: ReadonlyMap<string, TaskInfo> = new Map(TASKS.map((t) => [t.id, t]));

/** The three students the demo runs side by side, in panel order. */
export const DEMO_METHODS = ["ppo", "teacher_llm", "teacher_llm_reflexion"] as const;

/** What each ablation changes relative to the main-sweep configuration (configs/sweeps/ablations.yaml). */
export const ABLATION_CHANGES: Readonly<Record<string, string>> = {
  reference: "Main-sweep configuration (Qwen2.5 7B, linear λ, 4 lessons, shared cache)",
  "sched-exponential": "λ decays geometrically, then switches off at half of training",
  "sched-constant": "λ held at 1 for the whole run",
  "sched-adaptive": "λ falls faster once the student succeeds (LLM4Teach's rule)",
  "qwen-3b": "Qwen2.5 3B instead of 7B",
  "qwen-1.5b": "Qwen2.5 1.5B instead of 7B",
  "memory-1": "Reflexion memory keeps 1 lesson instead of 4",
  "memory-8": "Reflexion memory keeps 8 lessons instead of 4",
  "cache-off": "Shared response cache off: each run asks the LLM about every new situation itself",
};

/** Methods drawn in colour in the learning curves until the reader changes the selection. */
export const DEFAULT_SELECTED: readonly string[] = ["ppo", "teacher_llm", "teacher_llm_reflexion"];
