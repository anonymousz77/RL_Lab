"""Factory: experiment config -> teacher plug-in."""

from __future__ import annotations

from rl_lab.config import ExperimentConfig
from rl_lab.envs.registry import variant
from rl_lab.llm.backends.base import Backend
from rl_lab.llm.gateway import Gateway
from rl_lab.reflexion.memory import LessonMemory
from rl_lab.reflexion.reflector import Reflector
from rl_lab.teacher.planners import LLMPlanner, OraclePlanner, Planner
from rl_lab.teacher.teacher import DoorKeyTeacher
from rl_lab.train.trainer import EventLog


def uses_colors(cfg: ExperimentConfig) -> bool:
    mode = cfg.teacher.planner.colors
    return mode == "always" or (mode == "auto" and variant(cfg.env.name).name == "colored")


def build_teacher(
    cfg: ExperimentConfig, events: EventLog, backend: Backend | None = None
) -> DoorKeyTeacher:
    v = variant(cfg.env.name)
    with_colors = uses_colors(cfg)
    memory: LessonMemory | None = None
    reflector: Reflector | None = None
    planner: Planner
    if cfg.teacher.kind == "oracle":
        # The oracle may use the variant's fixed rule (ColoredDoorKey's door is always blue).
        planner = OraclePlanner(with_colors, "blue" if v.name == "colored" else None)
    elif cfg.teacher.kind == "llm":
        gateway = Gateway(cfg.llm, backend=backend)
        if cfg.reflexion.enabled:
            memory = LessonMemory(cfg.reflexion.capacity, cfg.reflexion.similarity)
            reflector = Reflector(gateway, cfg.reflexion, memory, with_colors)
        planner = LLMPlanner(gateway, cfg.teacher.planner, with_colors, memory=memory)
    else:
        raise ValueError("teacher.kind is none")
    return DoorKeyTeacher(
        planner,
        with_colors,
        cfg.teacher.eps,
        cfg.env.num_envs,
        events,
        reflector=reflector,
        memory=memory,
        reflexion_cfg=cfg.reflexion if cfg.reflexion.enabled else None,
    )
