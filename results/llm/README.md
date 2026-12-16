# Replay table

`replay.jsonl.gz` holds every answer the language model gave to the committed LLM-teacher
runs: 49,928 planner and reflector replies, keyed exactly like the response cache (sha256
over the request's backend, model, system prompt, user message, JSON schema, temperature,
token limit, seed and sample index). With it, `--replay` reruns those runs without Ollama
and with the committed answers instead of new ones.

```bash
uv run rl-lab train --config configs/methods/teacher_llm.yaml --env colored --seed 1 --replay
uv run rl-lab sweep configs/sweeps/main.yaml --replay
uv run rl-lab replay verify     # the table reproduces every committed plan and lesson
```

## How it was made

`rl-lab replay export --cache <response cache>` re-drives the planner and reflector of all
100 committed LLM runs (`results/runs/**/manifest.json` with an LLM backend) from their
event logs, reading the answers from the SQLite response cache the sweeps shared, and writes
the answers it was served. Export stops if any run that read the cache is not reproduced
exactly. The table is deterministic: exporting again gives the same bytes
(sha256 `a2b28ac7616c28432988e5b0e00658a6a518ad5aa31cd18577f6900a3182690b`). The cache
itself (177 MB, every request with its full prompt) is not committed.

## What it reproduces

| Runs | Plans reproduced | Lessons reproduced |
|:--|:--|:--|
| 95 runs that read the cache (main sweep and every ablation but cache-off) | 13,851 of 13,851 | 2,209 of 2,209 |
| 5 cache-off ablation runs | 45 of 90 | — |

The cache-off runs asked the live model for every situation and stored nothing, so their own
answers are not recoverable. Their plan distributions equal the stored answers to the same
requests (same prompt, seed, model build and server version) in only 45 of 90 cases: the
model does not give the same answer twice. `tests/test_replay.py` checks both rows.

## What served the answers

The committed manifests predate provenance recording, so the server version was recovered
from Ollama's own logs on the training machine: every server start from 2026-08-05 onwards
logs version 0.32.5 (the updater's last install, on 2026-08-05, was 0.32.5); the server
process that served the sweeps was started on 2026-12-12 at 22:57 IST and still reported
0.32.5 on 2026-12-16; the answers cached before it started (from 11:50 that day) came from
an earlier server of the same installation. The models were pulled on 2026-12-11, before the
first cached answer, and not changed afterwards:

| Model | Digest | Quantisation |
|:--|:--|:--|
| `qwen2.5:7b-instruct` | `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e` | Q4_K_M |
| `qwen2.5:3b-instruct` | `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` | Q4_K_M |
| `qwen2.5:1.5b-instruct` | `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b` | Q4_K_M |

New runs record this in their manifest (`llm_provenance`): the server version and the
model's digest and quantisation for a live Ollama model, or the table's path, sha256 and
size for a replayed run.

## Format

Gzip-compressed JSON Lines. The first line is a header,
`{"entries": 49928, "format": "rl-lab-replay", "version": 1}`; each further line is one
answer, sorted by key:

```json
{"completion_tokens": 24, "key": "0045db402d2ceab13a2d0d7a586031ec69e3ce702d65b0819e81b9bf5d1fd81c",
 "model": "qwen2.5:7b-instruct", "prompt_tokens": 253, "purpose": "planner",
 "response": "{\"reasoning\": \"Need to find the blue door to use the key.\", \"plan\": [\"explore\"]}",
 "sample_idx": 0, "user": "Situation: Agent sees <blue key>, holds <nothing>."}
```

47,968 entries are planner answers and 1,960 reflector answers for the 2,209 reflections (an
identical prompt recurs within a run, or across ablation runs that share their first
updates with a main run); 45,661 come from the 7B model, 2,998 from the 3B and 1,269
from the 1.5B. The system prompt is not stored: it is rebuilt from the configuration and the
lesson memory, and the key covers it.
