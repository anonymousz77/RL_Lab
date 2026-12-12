# ADR-0002: LLM plans over options; option policies produce the teacher distribution

- Status: Accepted
- Date: 2026-12-11

## Context
The LLM must help a PPO student explore DoorKey. LLMs reason well about "key before
door" but poorly about grid geometry, take 0.3–3 s per call on local hardware, and
sometimes return malformed text. A run takes ~10⁶ environment steps.

## Decision
Follow LLM4Teach. Convert the observation into a short symbolic description; ask the LLM
for a plan over a fixed option vocabulary (`explore`, `go to <o>`, `pick up <o>`,
`open <o>`, `drop <o>`); validate it with a grammar; execute the first unfinished option
with a deterministic shortest-path policy; mix several sampled plans into a soft action
distribution π_T(a|s). The LLM is consulted only when the description (or Reflexion
memory) changes, which happens a handful of times per episode and, after caching, a
few hundred times per run. An `OraclePlanner` with hand-written rules uses the same
pipeline as the upper bound.

## Alternatives considered
- **LLM chooses primitive actions every step.** ~10⁶ calls per run (days of GPU time),
  and LLMs are unreliable at "turn left vs forward" geometry. Rejected on cost and quality.
- **LLM writes a shaped reward function.** Cheap at runtime, but changes the optimised
  objective (reward hacking risk) and cannot be "switched off" at evaluation in the same
  clean way a teacher can.
- **LLM writes a code policy executed in the loop.** Powerful but executes untrusted code
  and fails silently on edge cases; contrary to the threat model.
- **Hard (single-plan) teacher.** Simpler, but discards the LLM's uncertainty; LLM4Teach
  reports the soft teacher is more robust. `n_samples=1` remains available as config.

## Consequences
- Teacher quality is bounded by option-policy quality; the oracle run measures that
  bound separately from LLM errors.
- Per-step teacher cost is a BFS on ≤14×14×4 states; measured overhead is reported.
- The option vocabulary cannot express "avoid lava"; avoidance lives in the option
  policies (lava is not walkable), which is stated as a limitation.
