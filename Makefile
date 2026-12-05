# One command: `make run` builds the pinned image and runs the full pipeline end-to-end
# (generate seeded data -> train/calibrate -> audit -> evaluate -> benchmark -> report).
IMAGE ?= voxguard:1.0.0
OUT   ?= $(CURDIR)/reports
PORT  ?= 8080

.PHONY: run build test docker-test local-run serve lint typecheck clean help

run: build ## build image + end-to-end run; outputs land in ./reports
	@mkdir -p "$(OUT)"
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(OUT):/app/out" $(IMAGE)

build: ## build the production image
	docker build --target runtime -t $(IMAGE) .

docker-test: ## run the full test-suite inside the pinned container
	docker build --target test -t $(IMAGE)-test .
	docker run --rm $(IMAGE)-test

serve: build ## streaming audit API on :$(PORT) (bootstraps a demo ledger + model)
	docker run --rm -p $(PORT):8080 $(IMAGE) serve --host 0.0.0.0 --port 8080

test: ## local test-suite (needs uv)
	uv run --frozen pytest -q

local-run: ## end-to-end run without Docker (needs uv)
	uv run --frozen voxguard demo --out reports

lint: ## ruff
	uv run --frozen ruff check src tests

typecheck: ## mypy
	uv run --frozen mypy

clean:
	rm -rf reports artifacts .pytest_cache .ruff_cache .mypy_cache

help:
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'
