PY ?= python3
GPU_HOST ?= user@a10-host
GPU_DIR ?= ~/pcb_vlm

.PHONY: help setup data-dryrun data sync-gpu train-gpu fetch-gguf infer check clean

help:
	@echo "make setup        create .venv for the Mac scripts"
	@echo "make data-dryrun  print the question mix, no downloads or API calls"
	@echo "make data         build SFT, RL and val data with Grok (needs XAI_API_KEY)"
	@echo "make sync-gpu     copy config, scripts and data to the A10 host"
	@echo "make train-gpu    run training on the A10 host (run on that host, or ssh into it)"
	@echo "make fetch-gguf   copy runs/gguf back from the A10 host"
	@echo "make infer IMG=... Q='...'   ask the exported model one question on the Mac"
	@echo "make check        byte-compile the Python scripts"

setup:
	$(PY) -m venv .venv
	.venv/bin/pip install -q pillow

data-dryrun:
	$(PY) 01_make_data.py --dry-run

data:
	@test -n "$$XAI_API_KEY" || (echo "Set XAI_API_KEY first" && exit 1)
	$(PY) 01_make_data.py

sync-gpu:
	ssh $(GPU_HOST) "mkdir -p $(GPU_DIR)"
	rsync -av --exclude '.venv' --exclude 'runs' ./ $(GPU_HOST):$(GPU_DIR)/

train-gpu:
	ssh $(GPU_HOST) "cd $(GPU_DIR) && python3 02_train_a10.py"

fetch-gguf:
	mkdir -p runs
	rsync -av $(GPU_HOST):$(GPU_DIR)/runs/gguf ./runs/

infer:
	@test -n "$(IMG)" -a -n "$(Q)" || (echo 'usage: make infer IMG=path.jpg Q="question"' && exit 1)
	./03_mac_infer.sh "$(IMG)" "$(Q)"

check:
	$(PY) -m py_compile config.py 01_make_data.py 02_train_a10.py
	@echo "syntax ok"

clean:
	rm -rf __pycache__ .venv
