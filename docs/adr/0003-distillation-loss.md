# ADR-0003: Student learns from the teacher through an annealed KL term

- Status: Accepted
- Date: 2026-12-11

## Context
The teacher outputs π_T(a|s). The student is on-policy PPO. The final student must work
with the teacher switched off.

## Decision
Add `λ(t) · KL(π_T ‖ π_θ)` to the PPO loss. π_T is computed during rollout collection and
stored. λ follows a schedule (`linear` default: 1 → 0 by half of the budget; also
`exponential`, `constant`, `adaptive`). π_T is mixed with 1% uniform so the KL is finite.
The student always acts; the teacher never selects actions. Once λ reaches 0 the
teacher is no longer queried.

## Alternatives considered
- **Teacher acts (action replacement / DAgger-style mixing).** Gives faster early
  success but makes rollouts off-policy for PPO (importance ratios against a policy that
  did not act), and the student can look good only because the teacher drives.
- **Reward bonus for agreeing with the teacher.** Leaks into returns and the critic,
  biasing the value function; switching it off changes the MDP mid-training.
- **Constant coefficient (kickstarting without annealing).** The student imitates
  forever and can be no better than the teacher; kept as the `constant` ablation.
- **Cross-entropy instead of KL.** Same gradient w.r.t. θ; KL is reported because it is
  zero when the student matches the teacher, which makes the logged value interpretable.

## Consequences
- Headline metrics are teacher-off by construction.
- The schedule is a real hyper-parameter; the ablation sweep reports its effect.
