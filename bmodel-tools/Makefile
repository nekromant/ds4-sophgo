PYTHON ?= python3
VENV ?= .venv
VPY := $(VENV)/bin/python
VPIP := $(VENV)/bin/pip

SOURCE ?=
OUT ?= ./out/qwen2.5-1.5b-instruct_w4bf16_bm1684x
REFERENCE ?=
REFERENCE_URL ?= open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen2.5-1.5b_int4_seq2048_1dev.bmodel
DS4 ?=

.PHONY: venv install install-dev install-tpu test lint info convert reference docker-build clean

venv:
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(VPIP) install --upgrade pip

install: venv
	$(VPIP) install -r requirements.txt
	$(VPIP) install --no-deps -e .

install-dev: venv
	$(VPIP) install -r requirements-dev.txt
	$(VPIP) install --no-deps -e .

install-tpu: venv
	$(VPIP) install -r requirements-tpu.txt
	$(VPIP) install --no-deps -e .

test:
	$(VPY) -m pytest

lint:
	$(VPY) -m ruff check src tests
	$(VPY) -m black --check src tests

info:
	@test -n "$(SOURCE)" || (echo "usage: make info SOURCE=<model-id-or-path>" >&2; exit 2)
	$(VPY) -m bmodel_tools --info "$(SOURCE)"

convert:
	@test -n "$(SOURCE)" || (echo "usage: make convert SOURCE=<hf-dir-or-id> [REFERENCE=<bmodel>] [DS4=<path>]" >&2; exit 2)
	$(VPY) -m bmodel_tools "$(SOURCE)" --out "$(OUT)" --workers 1 \
		$(if $(REFERENCE),--reference "$(REFERENCE)",) \
		$(if $(DS4),--ds4 "$(DS4)",)

reference:
	@test -n "$(REFERENCE)" || (echo "usage: make reference REFERENCE=./ref.bmodel" >&2; exit 2)
	mkdir -p "$(dir $(REFERENCE))"
	cd "$(dir $(REFERENCE))" && python3 -m dfss --url="$(REFERENCE_URL)" && mv "$$(basename "$(REFERENCE_URL)")" "$(notdir $(REFERENCE))"

docker-build:
	docker build -t bmodel-tools:dev .

clean:
	rm -rf out dist build .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
