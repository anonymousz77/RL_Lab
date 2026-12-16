# Reruns of committed runs

Each directory here is a rerun of one committed run under `results/runs/`, kept as evidence
of how far the results reproduce. [`reruns.json`](reruns.json) lists each rerun with the run
it repeats, who ran it, the command and the environment. Every directory holds the rerun's
`manifest.json`, `events.jsonl` (every plan and lesson), `metrics.parquet` and
`eval_final.json` where the run finished, `llm_accounting.json` where it was written, and the
command's output as `train.log`. The run's `config.yaml` is left out because it records
machine paths; the manifest's `config_hash` identifies the configuration. The from-scratch
rerun's equals the committed run's; a replay's is the committed configuration's with
`llm.cache.mode: replay`, the one setting `--replay` changes.

`rl-lab report` compares each rerun with its committed run and writes the result to
[`summary.json`](summary.json); the report's reproducibility and limitations sections take
their numbers from it, and `tests/test_repro.py` checks it.

| Rerun | Answers | Environment | Plans as committed | Lessons as committed | Final success (committed) | Metrics and final evaluation |
|:--|:--|:--|:--|:--|:--|:--|
| `from-scratch/teacher_llm-colored-s1` | live model, empty cache | CPU, torch 2.15.0+cpu | 9 of 18 situations | – | 0.02 (0.11) | differ |
| `replay-cuda/teacher_llm-colored-s1` | replay table | GPU, torch 2.14.1+cu126 | 18 of 18 | – | 0.11 (0.11) | identical |
| `replay-cuda/teacher_llm_reflexion-colored-s1` | replay table | GPU, torch 2.14.1+cu126 | 747 of 747 | 49 of 49 | 0.18 (0.18) | identical |
| `replay-cpu/teacher_llm-colored-s1` | replay table | CPU, torch 2.15.0+cpu | 18 of 18 | – | 0.08 (0.11) | differ |
| `replay-cpu/teacher_llm_reflexion-colored-s1` | replay table | CPU, torch 2.15.0+cpu | 19 of the 34 situations both met | 0 of 1 | stopped in update 10 of 489 | – |

**From scratch.** An independent reviewer ran
`uv run rl-lab train --config configs/methods/teacher_llm.yaml --env colored` at commit
`9792648` with an empty response cache, on the environment `uv sync --locked` gives (CPU
build of PyTorch 2.15.0), against the same Ollama 0.32.5 server and `qwen2.5:7b-instruct`
Q4_K_M build the committed runs used. The model answered 9 of the run's 18 situations
differently, and the run ended at 0.02 success, against 0.04 to 0.18 for the five committed
seeds. The CPU build alone also changes the numerics (below), so the two causes are not
separated in this run; the cache-off ablation separates them, and there the live model gave
the stored answer in only 45 of 90 situations on the training environment.

**Replayed on the training environment.** `--replay` on torch 2.14.1+cu126 and the RTX 4060
Laptop GPU the runs trained on reproduced both committed runs bit for bit: every metric
except timings and LLM accounting, every plan event, every lesson, and the final
evaluation. They took 288 s and 311 s; the committed runs took 378 s and 4,562 s with the
live model and other runs sharing the machine.

**Replayed on the locked CPU environment.** The LLM-teacher run met the same 18 situations
and got the same plans, at different steps, and ended at 0.08 instead of 0.11. The Reflexion
run failed a different first episode at update 5 (one the committed seed-5 Reflexion run had
also failed, so the table held the lesson) and at its second reflection, in update 10, asked
for a lesson on an episode no committed run had failed. Replay stopped it with the error in
its `train.log` and `manifest.json`; that is the intended behaviour, since a lesson the
committed runs never received could only come from the live model.
