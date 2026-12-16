# Product

<!-- impeccable:product-schema 1 -->

Facts below come from the project brief and the repository. The owner was unavailable for an interview during this build, so entries marked *(inferred)* were derived from the brief and should be confirmed.

## Platform

web

## Stack

delegated: static Vite + TypeScript, no UI framework. The page is a long-form article with a few interactive figures, so a pre-rendered document with small progressively-enhanced modules keeps Lighthouse ≥ 95 and LCP < 2.5 s realistic. Deployed on Vercel.

## Users

- Engineers and researchers reviewing the project: they arrive from a resume, a repository link or a shared URL, usually on a laptop, and want to know within a minute what was tested, what was found, and whether the numbers can be trusted *(inferred)*.
- Reinforcement-learning practitioners checking the method: they read the method section, the learning curves and the ablations, and open the paper PDF or the code *(inferred)*.
- A smaller group opens the link on a phone first and returns on a laptop *(inferred)*.

## Product Purpose

RL_Lab tests whether LLM-guided exploration helps a PPO agent on sparse-reward MiniGrid DoorKey tasks. Two plug-in modules are compared against a PPO baseline: an LLM teacher (LLM4Teach-style: symbolic observation → LLM plan → option policies → KL distillation into the student, teacher switched off for evaluation) and a Reflexion module that writes lessons after failed episodes into a bounded memory read by the planner. The site explains the method, lets visitors watch the trained policies act, and reports every result with uncertainty. Success: a visitor can state the finding, its uncertainty, and its limits after one read, and can reproduce it from the links.

## Positioning

- Every number on the page comes from executed runs whose raw outputs are committed; negative results are reported as they came out.
- The policies run live in the browser: ONNX exports of the trained students, executed by onnxruntime-web on a TypeScript port of the environment that is tested step-by-step against the Python original.
- The LLM plans and reflections shown are the ones recorded during training, not re-generated for the page.

## Operating Context

Visitors arrive from a GitHub README, a resume or a direct link. They cross-check against the repository (configs, run manifests with git SHA and config hash, results tables) and the paper PDF built from the same results. Reading happens on laptops in normal office light and on phones in passing *(inferred)*.

## Capabilities and Constraints

- Environments: five DoorKey variants (simple, lava, colored, 8x8, 12-14) from LLM4Teach (Apache-2.0); success = the door is opened.
- Methods: PPO, PPO + count bonus, PPO + RND, PPO + oracle teacher (upper bound), PPO + LLM teacher, PPO + LLM teacher + Reflexion; local LLMs served by Ollama (qwen2.5 1.5B/3B/7B instruct).
- Statistics: IQM with 95% stratified bootstrap confidence intervals over seeds; teacher-off final evaluation.
- The site must reach WCAG 2.2 AA, full keyboard operation, Lighthouse ≥ 95 in every category, LCP < 2.5 s, and work at 375, 768 and 1440 px; it ships OG/Twitter cards and a custom 404.
- Terminology: "teacher" (the LLM-planned policy used only during training), "student" (the PPO policy that is evaluated), "plan", "option", "lesson", "distillation coefficient λ".

## Brand Commitments

- Name: RL_Lab.
- Owner direction (binding): dark, precise, engineering-tool feel with restraint; long-form explanations at the standard of distill.pub; its own identity rather than a template.
- Credit LLM4Teach (ZJLAB-AMMI) for the environments and the teacher design.
- No mention of how the site or code was produced; no AI attribution anywhere.

## Evidence on Hand

- Run registry and results tables produced by `rl-lab report` (`results/`), learning-curve data (`site/public/data/curves.json`, `runs.json`).
- Recorded episodes, layouts, LLM plans and Reflexion lessons (`site/public/data/episodes.json`), ONNX policies (`site/public/models/*.onnx`).
- Paper PDF (`paper/report.pdf`).
- Earlier sensitivity sweep (learning rate 2.5e-4) and the legacy baseline results under `legacy/results/`.
- Absent and not to be fabricated: user quotes, adoption numbers, benchmarks beyond the executed runs.

## Product Principles

1. Evidence before claims: every figure links to the file it came from.
2. Show the mechanism working, including where it fails.
3. Uncertainty is part of the result, never a footnote.
4. Reproducible from the page: commands, configs and hashes are one click away.

## Accessibility & Inclusion

WCAG 2.2 AA; keyboard-complete interactive figures with text equivalents (tables behind every chart, step-by-step transcripts for the agent replays); respects `prefers-reduced-motion`.
