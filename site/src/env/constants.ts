// MiniGrid encodings (minigrid.core.constants) used by the DoorKey family.
export const OBJECT = {
  unseen: 0,
  empty: 1,
  wall: 2,
  floor: 3,
  door: 4,
  key: 5,
  ball: 6,
  box: 7,
  goal: 8,
  lava: 9,
  agent: 10,
} as const;

export const COLOR_NAMES = ["red", "green", "blue", "purple", "yellow", "grey"] as const;
export type ColorName = (typeof COLOR_NAMES)[number];
export const COLOR_INDEX: Record<ColorName, number> = {
  red: 0,
  green: 1,
  blue: 2,
  purple: 3,
  yellow: 4,
  grey: 5,
};

export const DOOR_OPEN = 0;
export const DOOR_CLOSED = 1;
export const DOOR_LOCKED = 2;
export const NO_AGENT = 4;

/** Direction vectors: 0 east, 1 south, 2 west, 3 north. */
export const DIR_TO_VEC: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];

export const Action = {
  left: 0,
  right: 1,
  forward: 2,
  pickup: 3,
  drop: 4,
  toggle: 5,
  done: 6,
} as const;
export type ActionId = (typeof Action)[keyof typeof Action];
export const ACTION_NAMES = ["left", "right", "forward", "pick up", "drop", "toggle", "done"] as const;
