PY ?= python3
GPU_HOST ?= user@a10-host
GPU_DIR ?= ~/pcb_vlm
MAC_GGUF ?= runs/gguf

.PHONY: help setup test data-dryrun data sync-gpu train-gpu fetch-gguf serve-mac infer check clean

help:
	@echo "make setup         create .venv with Pillow for the Mac scripts"
	@echo "make test          offline unit tests for zoom geometry and parsing"
	@echo "make data-dryrun   print the question mix, no downloads or API calls"
	@echo "make data          build zoom traces with Grok (needs XAI_API_KEY)"
	@echo "make sync-gpu      copy code and data to the A10 host (GPU_HOST=user@host)"
	@echo "make train-gpu     run training on the A10 host"
	@echo "make fetch-gguf    copy runs/gguf back from the A10 host"
	@echo "make serve-mac     start llama-server on the Mac (port 8080)"
	@echo "make infer IMG=... Q='...'   run the zoom loop on the Mac"
	@echo "make check         byte-compile the Python scripts"

setup:
	$(PY) -m venv .venv
	.venv/bin/pip install -q pillow

test:
	$(PY) -m unittest discover -s tests -v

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

serve-mac:
	llama-server -m $$(find $(MAC_GGUF) -name '*.gguf' ! -name 'mmproj*' | head -1) \
	  --mmproj $$(find $(MAC_GGUF) -name 'mmproj*.gguf' | head -1) --port 8080 -ngl 99

infer:
	@test -n "$(IMG)" -a -n "$(Q)" || (echo 'usage: make infer IMG=path.jpg Q="question"' && exit 1)
	$(PY) 03_zoom_infer.py "$(IMG)" "$(Q)"

check:
	$(PY) -m py_compile config.py common.py 01_make_data.py 02_train_a10.py 03_zoom_infer.py
	@echo "syntax ok"

clean:
	rm -rf __pycache__ tests/__pycache__ .venv
