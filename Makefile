PYTHON := .venv/bin/python
PIP := .venv/bin/pip
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
FAKE_PORT ?= 8099
PIXEL_SERIAL ?= 3A231FDJG0008A

.PHONY: help install fake-start fake-stop fake-status fake-logs fake-open doctor adb-devices visor-status lint test check

help:
	@echo "Mnesis EgoWear Lab — Dual-Mode Commands:"
	@echo "  make install      Install dev & visor_kit[network] dependencies into .venv"
	@echo "  make fake-start   Start persistent FakeVisor PTY daemon on :$(FAKE_PORT)"
	@echo "  make fake-stop    Stop FakeVisor daemon"
	@echo "  make fake-status  Check FakeVisor daemon & HTTP /display status"
	@echo "  make fake-logs    Tail FakeVisor PTY logs"
	@echo "  make doctor       Run hardware, ADB, Pixel/Meta BT, USB/MIDI/FLOW8/BRIO & Ollama diagnostics"
	@echo "  make adb-devices  Show attached Android/Pixel devices"
	@echo "  make visor-status Check Visor connection status on Pixel $(PIXEL_SERIAL)"
	@echo "  make lint         Run ruff check on tools/ and apps/shared/"
	@echo "  make test         Run pytest suite"
	@echo "  make check        Run doctor + lint + test"

install:
	$(PIP) install -r requirements-dev.txt

fake-start:
	$(PYTHON) tools/fake_visor_daemon.py start --port $(FAKE_PORT)

fake-stop:
	$(PYTHON) tools/fake_visor_daemon.py stop --port $(FAKE_PORT)

fake-status:
	$(PYTHON) tools/fake_visor_daemon.py status --port $(FAKE_PORT)

fake-logs:
	tail -n 60 /tmp/mnesis_fake_visor.log

fake-open:
	open http://127.0.0.1:$(FAKE_PORT)/display

doctor:
	$(PYTHON) tools/doctor.py

adb-devices:
	adb devices -l

visor-status:
	JAVA_HOME=/opt/homebrew/opt/openjdk@17 repos/visor-kit/tools/cli/build/install/visor/bin/visor -s $(PIXEL_SERIAL) status

lint:
	$(RUFF) check tools/fake_visor_daemon.py tools/doctor.py apps/__init__.py apps/shared/

test:
	$(PYTEST) -q

check: doctor lint test
