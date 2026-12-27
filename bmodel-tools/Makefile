PYTHON ?= python3
VENV ?= .venv
VPY := $(VENV)/bin/python
VPIP := $(VENV)/bin/pip

.PHONY: venv install install-dev install-tpu test lint info docker-build clean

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

docker-build:
	docker build -t bmodel-tools:dev .

clean:
	rm -rf out dist build .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
