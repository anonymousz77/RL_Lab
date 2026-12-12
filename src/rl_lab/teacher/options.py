"""Option policies: deterministic shortest-path controllers over (x, y, direction).

Each option turns one plan step into primitive MiniGrid actions using only the
observation. Paths are computed by reverse breadth-first search from the set of goal
poses; the resulting distance field is cached per (walkable map, goal set), so it is
recomputed only when the agent reveals new tiles or the target changes. Options return
*every* action on a shortest path, so the teacher can spread probability over ties.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from rl_lab.envs.symbolic import (
    DIR_TO_VEC,
    EMPTY,
    KEY,
    LAVA,
    UNSEEN,
    SymbolicState,
    walkable_map,
)
from rl_lab.teacher.grammar import ObjectRef, Plan, Step, Verb

LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE, DONE = range(7)
INF = 1 << 30
Pose = tuple[int, int, int]
# Objects the agent cannot walk on but can see past (MiniGrid see_behind() is True).
SEE_THROUGH_BLOCKERS = (KEY, LAVA)


def distance_field(walk: npt.NDArray[np.bool_], goals: Iterable[Pose]) -> list[int]:
    """Steps-to-goal for every pose, flat index ``(x * H + y) * 4 + d``."""
    W, H = walk.shape
    w = walk.tolist()
    dist = [INF] * (W * H * 4)
    queue: deque[Pose] = deque()
    for x, y, d in goals:
        if 0 <= x < W and 0 <= y < H and w[x][y]:
            i = (x * H + y) * 4 + d
            if dist[i] == INF:
                dist[i] = 0
                queue.append((x, y, d))
    while queue:
        x, y, d = queue.popleft()
        nd = dist[(x * H + y) * 4 + d] + 1
        base = (x * H + y) * 4
        for pd in ((d + 1) % 4, (d - 1) % 4):  # came here by turning left / right
            if dist[base + pd] == INF:
                dist[base + pd] = nd
                queue.append((x, y, pd))
        dx, dy = DIR_TO_VEC[d]
        px, py = x - dx, y - dy  # came here by moving forward from (px, py)
        if 0 <= px < W and 0 <= py < H and w[px][py]:
            j = (px * H + py) * 4 + d
            if dist[j] == INF:
                dist[j] = nd
                queue.append((px, py, d))
    return dist


def optimal_actions(
    dist: list[int], walk: npt.NDArray[np.bool_], pose: Pose
) -> tuple[tuple[int, ...], int]:
    """(every action on a shortest path, remaining distance).

    About a fifth of navigation states have ties (e.g. a target directly behind the agent
    can be reached by turning either way); returning all of them gives the student a
    consistent target instead of an arbitrary tie-break. Empty if at goal or unreachable.
    """
    W, H = walk.shape
    x, y, d = pose
    here = dist[(x * H + y) * 4 + d]
    if here in (0, INF):
        return (), here
    dx, dy = DIR_TO_VEC[d]
    fx, fy = x + dx, y + dy
    options: list[tuple[int, int]] = []
    if 0 <= fx < W and 0 <= fy < H and walk[fx, fy]:
        options.append((dist[(fx * H + fy) * 4 + d], FORWARD))
    options.append((dist[(x * H + y) * 4 + (d - 1) % 4], LEFT))
    options.append((dist[(x * H + y) * 4 + (d + 1) % 4], RIGHT))
    best = min(v for v, _ in options)
    if best >= here:
        return (), here
    return tuple(a for v, a in options if v == best), here


def best_action(dist: list[int], walk: npt.NDArray[np.bool_], pose: Pose) -> tuple[int | None, int]:
    """(one shortest-path action preferring forward, left, right; remaining distance)."""
    actions, here = optimal_actions(dist, walk, pose)
    return (actions[0] if actions else None), here


def face_goals(targets: Iterable[tuple[int, int]]) -> list[Pose]:
    """Poses adjacent to a target and facing it."""
    out = []
    for tx, ty in targets:
        for d, (dx, dy) in enumerate(DIR_TO_VEC):
            out.append((tx - dx, ty - dy, d))
    return out


def explore_goals(image: npt.NDArray[np.uint8], walk: npt.NDArray[np.bool_]) -> list[Pose]:
    """Poses from which the 3x3 forward view must reveal an unseen tile.

    Either the tile in front is unseen, or it is a see-through blocker (key, lava) with
    an unseen tile directly behind it.
    """
    W, H = walk.shape
    obj = image[:, :, 0]
    out: list[Pose] = []
    xs, ys = np.nonzero(walk)
    for x, y in zip(xs.tolist(), ys.tolist(), strict=True):
        for d, (dx, dy) in enumerate(DIR_TO_VEC):
            fx, fy = x + dx, y + dy
            if not (0 <= fx < W and 0 <= fy < H):
                continue
            front = int(obj[fx, fy])
            if front == UNSEEN:
                out.append((x, y, d))
            elif front in SEE_THROUGH_BLOCKERS:
                bx, by = fx + dx, fy + dy
                if 0 <= bx < W and 0 <= by < H and int(obj[bx, by]) == UNSEEN:
                    out.append((x, y, d))
    return out


class OptionRunner:
    """Turns (plan, observation) into primitive actions, with a distance-field cache."""

    def __init__(self, cache_size: int = 256) -> None:
        self._cache: OrderedDict[tuple[bytes, tuple[Pose, ...]], list[int]] = OrderedDict()
        self._cache_size = cache_size
        self.bfs_runs = 0
        self.bfs_hits = 0

    def _field(self, walk: npt.NDArray[np.bool_], goals: list[Pose]) -> list[int]:
        key = (walk.tobytes() + bytes(walk.shape), tuple(sorted(goals)))
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.bfs_hits += 1
            return hit
        self.bfs_runs += 1
        field = distance_field(walk, goals)
        self._cache[key] = field
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return field

    def navigate(
        self, walk: npt.NDArray[np.bool_], goals: list[Pose], state: SymbolicState
    ) -> tuple[int, ...]:
        if not goals:
            return ()
        pose = (*state.agent_pos, state.agent_dir)
        actions, _ = optimal_actions(self._field(walk, goals), walk, pose)
        return actions

    def explore(
        self, image: npt.NDArray[np.uint8], walk: npt.NDArray[np.bool_], state: SymbolicState
    ) -> tuple[int, ...]:
        """Head for the nearest unseen tile; spin left when nothing reachable is unseen."""
        return self.navigate(walk, explore_goals(image, walk), state) or (LEFT,)

    def act_set(
        self, plan: Plan, image: npt.NDArray[np.uint8], state: SymbolicState
    ) -> tuple[int, ...] | None:
        """Equally good actions for the first unfinished step; None if all steps are done."""
        walk = walkable_map(image)
        for i, step in enumerate(plan):
            if step_done(step, plan[i + 1 :], state, image):
                continue
            return self._execute(step, image, walk, state)
        return None

    def act(self, plan: Plan, image: npt.NDArray[np.uint8], state: SymbolicState) -> int | None:
        """One action (forward, then left, then right preferred among ties)."""
        actions = self.act_set(plan, image, state)
        return None if actions is None else actions[0]

    def _execute(  # noqa: PLR0911 - one return per option kind
        self,
        step: Step,
        image: npt.NDArray[np.uint8],
        walk: npt.NDArray[np.bool_],
        state: SymbolicState,
    ) -> tuple[int, ...]:
        if step.verb is Verb.EXPLORE:
            return self.explore(image, walk, state)
        assert step.obj is not None
        if step.verb is Verb.DROP:
            if facing_kind(state, image) == EMPTY:
                return (DROP,)
            fronts = np.argwhere(image[:, :, 0] == EMPTY).tolist()
            goals = face_goals((int(a), int(b)) for a, b in fronts)
            return self.navigate(walk, goals, state) or (LEFT,)
        targets = positions(step.obj, state)
        if not targets:  # the object has not been seen: look for it
            return self.explore(image, walk, state)
        if state.front in targets:
            if step.verb is Verb.PICK_UP:
                return (PICKUP,)
            if step.verb is Verb.OPEN:
                return (TOGGLE,)
        return self.navigate(walk, face_goals(targets), state) or self.explore(image, walk, state)


def positions(ref: ObjectRef, state: SymbolicState) -> list[tuple[int, int]]:
    pool = state.keys if ref.kind == "key" else state.doors
    return [o.pos for o in pool if ref.matches(o.kind, o.color)]


def known(ref: ObjectRef, state: SymbolicState) -> bool:
    carried = state.carrying is not None and ref.matches(state.carrying.kind, state.carrying.color)
    return carried or bool(positions(ref, state))


def facing_kind(state: SymbolicState, image: npt.NDArray[np.uint8]) -> int:
    fx, fy = state.front
    if 0 <= fx < state.width and 0 <= fy < state.height:
        return int(image[fx, fy, 0])
    return UNSEEN


def step_done(
    step: Step, rest: tuple[Step, ...], state: SymbolicState, image: npt.NDArray[np.uint8]
) -> bool:
    """Stateless completion test used to find the first unfinished plan step."""
    if step.verb is Verb.EXPLORE:
        return any(s.obj is not None and known(s.obj, state) for s in rest)
    assert step.obj is not None
    carried = state.carrying is not None and step.obj.matches(
        state.carrying.kind, state.carrying.color
    )
    if step.verb is Verb.GO_TO:
        return state.front in positions(step.obj, state)
    if step.verb is Verb.PICK_UP:
        return carried
    if step.verb is Verb.DROP:
        return not carried
    # OPEN: an opened door ends the episode, so the step is never observed as finished.
    return False
