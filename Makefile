IMAGE ?= yubi-bond
DOCKER ?= docker
PYTHON ?= python3
PORT ?= 8000
BASE_DIGEST ?=
REQUIRE_HASHES ?= false
BUILD_ARGS := --build-arg BASE_DIGEST=$(BASE_DIGEST) --build-arg REQUIRE_HASHES=$(REQUIRE_HASHES)

.PHONY: run build test test-local bench serve lint freeze-check selfcheck clean

build:
	$(DOCKER) build $(BUILD_ARGS) -t $(IMAGE) .

run:
	@start=$$(date +%s); \
	$(DOCKER) build $(BUILD_ARGS) -t $(IMAGE) . && \
	$(DOCKER) run --rm $(IMAGE); \
	rc=$$?; \
	end=$$(date +%s); \
	elapsed=$$((end - start)); \
	echo "Total build+run elapsed: $${elapsed}s (budget: 180s)"; \
	if [ $$rc -ne 0 ]; then exit $$rc; fi; \
	if [ $$elapsed -gt 180 ]; then \
		echo "FAIL: build+run exceeded 180s budget ($${elapsed}s)" >&2; \
		exit 1; \
	fi

test:
	$(DOCKER) build --build-arg WITH_DEV=1 -t $(IMAGE)-test .
	$(DOCKER) run --rm $(IMAGE)-test python -m pytest -q -p no:cacheprovider --maxfail=5 --cov=bondengine --cov-report=term

test-local:
	$(PYTHON) -m pytest -q --maxfail=1

bench: build
	$(DOCKER) run --rm $(IMAGE) python -m bondengine bench

serve: build
	$(DOCKER) run --rm -p $(PORT):8000 $(IMAGE) python -m bondengine serve --host 0.0.0.0 --port 8000

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src tests

freeze-check:
	@$(PYTHON) -c 'import re, sys; from pathlib import Path; \
p = Path("requirements.lock"); \
assert p.is_file(), "requirements.lock not found"; \
pin_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])?==[A-Za-z0-9.+_-]+$$"); \
bad = []; seen = 0; \
[bad.append((i, s)) if (s and not s.startswith("#") and not s.startswith("--hash=") and not pin_re.match(s.rstrip("\\").strip().split()[0])) else None for i, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) for s in [raw.strip()]]; \
[bad.append((i, s)) for i, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) for s in [raw.strip()] if s and not s.startswith("#") and any(tok in s.split()[0] for tok in (">=", "<=", "~=", "!=", "^", "*", "@", "git+", "http://", "https://")) and not s.startswith("--hash=")]; \
seen = sum(1 for raw in p.read_text(encoding="utf-8").splitlines() if raw.strip() and not raw.strip().startswith(("#", "--hash="))); \
assert seen > 0, "requirements.lock contains no pinned packages"; \
assert not bad, f"Invalid/unpinned lines in requirements.lock: {bad}"; \
print(f"freeze-check PASS: {seen} exact == pins verified in requirements.lock")'

selfcheck:
	$(PYTHON) -m bondengine selfcheck --lock requirements.lock

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
	find src tests -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true