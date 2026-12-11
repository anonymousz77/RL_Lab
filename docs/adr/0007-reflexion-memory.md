# ADR-0007: Bounded Reflexion memory with Jaccard de-duplication and throttled reflection

- Status: Accepted
- Date: 2026-12-11

## Context
Reflexion turns failures into short verbal lessons that are fed back into the planner
prompt. Unbounded memory grows the prompt and invalidates the planner's per-description
plan table on every change, which multiplies LLM calls. Lessons from an LLM are often
paraphrases of each other.

## Decision
- Reflect only after unsuccessful episodes, at most once every `reflect_every` updates
  and at most `max_reflections` per run.
- Summaries are symbolic (descriptions, plans, events, outcome) so recurring failures
  produce identical prompts and hit the cache.
- Memory holds at most K lessons; a lesson with token-set Jaccard ≥ 0.6 to a stored one is
  a duplicate (refreshes recency); otherwise it is added and the least-recently-confirmed
  lesson is evicted when full. `memory_version` changes only when the stored set changes.

## Alternatives considered
- **Unbounded list (original Reflexion).** Fine for a few trials of a language task; here
  there are thousands of episodes, so the prompt would grow without limit.
- **Embedding-similarity dedup.** Better paraphrase detection, but needs an embedding
  model in the loop for ≤30-word texts; Jaccard is deterministic and dependency-free.
- **Summarise memory with the LLM.** Extra calls and drift; harder to test.

## Consequences
- Memory size K is an ablation axis. Reflexion's added LLM cost is bounded and reported.
