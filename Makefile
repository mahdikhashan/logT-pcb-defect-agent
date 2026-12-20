PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
GPU_HOST ?= user@a10-host
GPU_DIR ?= ~/pcb_vlm
HF_DATASET ?= nanoman1/pcb-logt-large-data
HF_TINY ?= nanoman1/pcb-logt-tiny-data   # 100 train traces, 33 validation questions
RUN_GGUF ?= runs/gguf

.PHONY: help setup test data check-api report push-data pull-data pull-tiny train-tiny \
        sync-gpu train-gpu eval-gpu fetch-gguf serve infer app check clean

help:
	@echo "Data (Mac)"
	@echo "  make check-api           test image calls and box coordinates first (3 calls)"
	@echo "  make data                build the 100 tiny-dataset traces (needs .TOKEN); rerun to continue"
	@echo "  make report              counts for the traces built so far"
	@echo "  make push-data           upload data/ to the Hugging Face dataset $(HF_DATASET)"
	@echo "  make pull-data           download the dataset into ./data"
	@echo "  make pull-tiny           download the tiny dataset (100 train, 33 val) into ./data"
	@echo "Train and evaluate (A10)"
	@echo "  make sync-gpu            copy code to the A10 host (GPU_HOST=user@host)"
	@echo "  make train-gpu           train.py: baseline, SFT, RL, export"
	@echo "  make eval-gpu            evaluate.py on the trained adapter"
	@echo "  make fetch-gguf          copy runs/gguf back to the Mac"
	@echo "Inference (Mac)"
	@echo "  make serve               llama-server with the exported model"
	@echo "  make infer IMG=... Q=... inference.py: one question, every turn in the terminal"
	@echo "  make app                 Gradio demo at http://127.0.0.1:7860"
	@echo "Other"
	@echo "  make setup test check clean"

setup:
	python3 -m venv .venv
	.venv/bin/pip install -q pillow gradio huggingface_hub

test:
	$(PY) -m unittest discover -s tests -v

data:
	.venv/bin/python build_data.py

check-api:
	.venv/bin/python build_data.py --check

report:
	.venv/bin/python build_data.py --report

push-data:
	hf repos create $(HF_DATASET) --repo-type dataset --private --exist-ok
	hf upload $(HF_DATASET) data data --repo-type dataset \
	  --commit-message "Zoom traces and validation set"

pull-data:
	hf download $(HF_DATASET) --repo-type dataset --include "data/*" --local-dir .

sync-gpu:
	ssh $(GPU_HOST) "mkdir -p $(GPU_DIR)"
	rsync -av --exclude '.venv' --exclude 'runs' --exclude 'data' ./ $(GPU_HOST):$(GPU_DIR)/

pull-tiny:
	hf download $(HF_TINY) --repo-type dataset --local-dir .

train-tiny:
	ssh $(GPU_HOST) "cd $(GPU_DIR) && make pull-tiny && python3 train.py"

train-gpu:
	ssh $(GPU_HOST) "cd $(GPU_DIR) && make pull-data && python3 train.py"

eval-gpu:
	ssh $(GPU_HOST) "cd $(GPU_DIR) && python3 evaluate.py --adapter runs/lora_rl --name final --out runs/eval_final.json"

fetch-gguf:
	mkdir -p runs
	rsync -av $(GPU_HOST):$(GPU_DIR)/runs/gguf ./runs/

serve:
	llama-server -m $$(find $(RUN_GGUF) -name '*.gguf' ! -name 'mmproj*' | head -1) \
	  --mmproj $$(find $(RUN_GGUF) -name 'mmproj*.gguf' | head -1) --port 8080 -ngl 99

infer:
	@test -n "$(IMG)" -a -n "$(Q)" || (echo 'usage: make infer IMG=path.jpg Q="question"' && exit 1)
	$(PY) inference.py "$(IMG)" "$(Q)"

app:
	$(PY) app.py

check:
	$(PY) -m py_compile config.py common.py prompts.py nvidia.py progress.py build_data.py train.py evaluate.py inference.py app.py
	@echo "syntax ok"

clean:
	rm -rf __pycache__ tests/__pycache__ .venv
