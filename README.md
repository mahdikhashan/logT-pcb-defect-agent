# LogT zoom method on PCB defects (Qwen3.5-4B)

Implements the zoom method from [LogT (arXiv:2611.19200)](https://arxiv.org/abs/2611.19200) on the
PCB defect dataset [Yeongkwon/pcb-defect-coco](https://huggingface.co/datasets/Yeongkwon/pcb-defect-coco)
(MIT; synthetic defects). Nemotron generates the reasoning traces, Qwen3.5-4B is the student.

## Data engine

`build_data.py` follows Section 3 of the paper. `nvidia/nemotron-3.5-super-vl-120b-a12b` plays all three
large models of the paper. Nothing filters the finished traces, because the paper describes no such step.

| Step | Paper | Here |
|---|---|---|
| 1. Question | Qwen2.5-VL-72B writes two candidate QA pairs for one random box or a pair; format filter | Nemotron |
| 2. QA judge | 106B VLM, twice with the order reversed | Nemotron |
| 3. Difficulty | average@8 of the untrained student (Qwen2.5-VL-7B), no tools, temperature 0.8 | Untrained Qwen3.5-4B (Q4 GGUF) in `llama-server` |
| 4. Caption | A VLM captions the image | Nemotron |
| 5. Logic chains | GPT-OSS-120B, from the question and caption only | Nemotron, text only |
| 6. Selector | 106B VLM, sees the image | Nemotron |
| 7. Trace | 106B VLM, turn by turn, at most 6 zooms; direct answer for easy questions | Nemotron |

**Run it:** put an NVIDIA API key in `.TOKEN` (ignored by git), then `make setup data`. A stopped run continues
where it was. All threads and processes share one limit of 40 requests per minute. More boards at once:
`--threads 32`. Several processes: `--shard 0 --shards 2` in one terminal and `--shard 1 --shards 2` in another.

**Choices the paper leaves open** (marked OURS in `prompts.py` and commented in `config.py`): the rules and examples it
omits from its two printed prompts, all other prompts, the share of two-object questions, the crop scale, and
answer matching. The prompts also explain the six defect types, and the question step gets the class of each box.

**Differences from the paper:** Qwen3.5-4B with QLoRA and frozen vision layers instead of Qwen2.5-VL-7B, 100 boards
instead of 7.1k samples, images of at most 1024 px, and a higher SFT learning rate with a smaller batch.

## Training

SFT runs 3 epochs. RL is GRPO: 100 steps, 8 rollouts, reward = correct 1.0 + format 0.5, without easy questions.

**Chat format:** SFT, evaluation, RL and inference share one prompt and a patched chat template
(`common.py`). Qwen3.5's own template marks only the last assistant turn the way generation starts
every turn, which taught the model to answer without zooming.

**Data:** [nanoman1/pcb-logt-large-data](https://huggingface.co/datasets/nanoman1/pcb-logt-large-data)
has 504 older Grok traces (not the paper pipeline) and 86 validation questions. `make pull-data` downloads it. The first small set is
[nanoman1/pcb-logt-tiny-data](https://huggingface.co/datasets/nanoman1/pcb-logt-tiny-data) (`make pull-tiny`).

**Notebook:** `train_colab.ipynb` runs SFT and RL on a Kaggle or Colab T4. SFT saves checkpoints and
continues from the last one if the session ends.

## Run order

| Step | Where | Command |
|---|---|---|
| 0. Offline checks | Mac | `make check test` |
| 1. Build traces | Mac | `make setup data` |
| 2. Copy to the GPU | Mac | `make sync-gpu GPU_HOST=user@host` |
| 3. Train | A10 | `make train-gpu GPU_HOST=user@host` |
| 4. Copy the model back | Mac | `make fetch-gguf GPU_HOST=user@host` |
| 5. Run it | Mac | `make serve-mac` in one terminal, then `make infer IMG=... Q="..."` |

Training writes `runs/results.json` with accuracy per tier, the zoom hit rate and the mean number
of zooms, for three models: untuned, after SFT, and after RL.

## Files

- `common.py`: zoom parsing, crop geometry, IoG, turn rendering. Shared by all stages.
- `build_data.py`: the data engine. `nvidia.py`: API client and rate limit. `progress.py`: live progress. `prompts.py`: all prompts.
- `train.py`: baseline evaluation, multi-image SFT, zoom-loop evaluation, GRPO, GGUF export.
- `inference.py`: the zoom loop on the Mac, talking to `llama-server`.
- `tests/test_common.py`: offline checks for zoom geometry and parsing.

## Risks to check on the first run

- **Multi-image input:** the zoom loop calls `tok(text=..., images=[...])`. Check this on one
  item before the full run, since the processor signature may differ.
- **Memory:** a trace can hold up to 7 images. `MODEL_SIDE=1024` and `MAX_SEQ=8192` are set for
  the 24 GB A10. If training runs out of memory, lower `MAX_ZOOMS` to 4 in `config.py`.
- **RL memory:** if it runs out, lower `MAX_ZOOMS` or `MODEL_SIDE` in `config.py`.
