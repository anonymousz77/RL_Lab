# Common tasks. Requires uv (https://docs.astral.sh/uv/).
.PHONY: install lint typecheck test test-perf test-slow test-ollama test-all audit smoke sweep-main sweep-ablations sweep-baselines report export paper site readme-media docker docker-smoke clean

PY := uv run

install:            ## create .venv with all dependencies (CPU torch on Linux)
	uv sync --locked

lint:
	$(PY) ruff check .
	$(PY) ruff format --check .

typecheck:
	$(PY) mypy

test:               ## fast test suite (CI runs it)
	$(PY) pytest -q -m "not slow and not ollama and not perf"

test-perf:          ## throughput budgets for env stepping and rollouts (CI runs it)
	$(PY) pytest -q -s -m perf

test-slow:          ## the README quick start reaches its stated success (~4 min, local only)
	$(PY) pytest -q -s -m slow

test-ollama:        ## live round trips through a local Ollama server (local only)
	$(PY) pytest -q -s -m ollama

test-all:           ## everything: fast, perf, slow and live-Ollama tests
	$(PY) pytest -q

audit:              ## vulnerability audit of the exact locked dependency set
	uv export --frozen --no-hashes --no-emit-project --all-groups --all-extras \
	  --format requirements-txt | sed -E 's/\+cpu//' > .audit-requirements.txt
	$(PY) pip-audit --strict --disable-pip --no-deps -r .audit-requirements.txt
	rm -f .audit-requirements.txt

smoke:              ## three methods x four tiny updates
	$(PY) rl-lab sweep configs/sweeps/smoke.yaml --workers 2

sweep-main:         ## the 150-run main comparison (hours; resumable; workers admitted by free memory)
	$(PY) rl-lab sweep configs/sweeps/main.yaml --workers 8 --llm-workers 3

sweep-ablations:
	$(PY) rl-lab sweep configs/sweeps/ablations.yaml --workers 8 --llm-workers 3

sweep-baselines:    ## learning-rate sensitivity runs (report Appendix B)
	$(PY) rl-lab sweep configs/sweeps/baselines.yaml --workers 8

report:             ## collect finished runs and rebuild every figure and table
	$(PY) rl-lab report --collect

export:             ## ONNX policies + recorded episodes for the site
	$(PY) rl-lab export all

paper:              ## build paper/report.pdf (needs tectonic on PATH)
	cd paper && tectonic report.tex

site:
	cd site && npm ci && npm run build

readme-media:       ## capture the README screenshot and demo GIF from the live site (Playwright)
	cd site && node scripts/capture-readme.mjs https://rllab.vercel.app test-results/readme-media
	cd site && $(PY) python scripts/readme_media.py test-results/readme-media ../docs/media

docker:
	docker build -t rl-lab .

docker-smoke: docker
	docker run --rm rl-lab train --config configs/methods/ppo.yaml --env simple --steps 4096 --set run.final_eval_episodes=4 --set run.eval_episodes=2
	docker run --rm rl-lab train --config configs/methods/teacher_llm.yaml --env colored --steps 4096 --replay --set run.final_eval_episodes=4 --set run.eval_episodes=2

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .ci-runs
