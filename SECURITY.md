# Security policy

## Reporting a vulnerability
Please open a private advisory via GitHub ("Security" tab → "Report a vulnerability")
rather than a public issue. You can expect an acknowledgement within 7 days.

## Scope and threat model
The full threat model is in [docs/DESIGN.md §8](docs/DESIGN.md#8-threat-model). In short:

- **LLM output is untrusted data.** Plans and lessons are parsed as JSON and checked
  against a fixed grammar; nothing an LLM returns is executed or `eval`-ed.
- **Credentials** (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) are read from the environment
  only and are never written to configs, manifests, caches, logs or event files.
- **Checkpoints** (`checkpoints/latest.pt`) contain pickled environment state for exact
  resume and must only be loaded from your own run directories. Shareable policies are
  saved separately (`policy.pt`) and load with `torch.load(weights_only=True)`.
- **Configs** are loaded with `yaml.safe_load` and validated (unknown keys rejected).
- **The research site** is static, makes no third-party requests and ships a strict
  Content-Security-Policy.

## Supply chain
Dependencies are locked (`uv.lock`, `site/package-lock.json`); CI runs `pip-audit`,
`npm audit` and a gitleaks secret scan on every pull request.
