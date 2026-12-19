# LogT zoom method on PCB defects (Qwen3.5-4B)

Implements the zoom method from [LogT (arXiv:2611.19200)](https://arxiv.org/abs/2611.19200) on the
PCB defect dataset [Yeongkwon/pcb-defect-coco](https://huggingface.co/datasets/Yeongkwon/pcb-defect-coco)
(MIT; synthetic defects). Grok generates the reasoning traces, Qwen3.5-4B is the student.

## What the method does here

| Paper stage | Here |
|---|---|
| QA synthesis, exact answers | Built from COCO boxes: easy, medium and hard templates. Each question lists its relevant boxes. |
| Logic chains (multi-hop and exhaustive) | `grok-4.3` writes both chains |
| Chain selection | `grok-4.5` picks one |
| Zoom trace, turn by turn | `grok-4.6` writes each turn. A zoom crops an earlier image, and the crop goes back to the model. |
| Quality judge | `grok-4.7` checks the finished trace against the image |
| Keep only good traces | Right answer, at most 6 zooms, IoG ≥ 0.8 with a relevant box (medium and hard) |
| SFT on traces | 3 epochs, multi-image conversations (board, then each crop) |
| RL | GRPO, 100 steps, 8 multi-turn rollouts (each zoom crop is fed back), reward = correct 1.0 + format 0.5 |

**Chat format:** SFT, evaluation, RL and inference share one prompt and a patched chat template
(`common.py`). Qwen3.5's own template marks only the last assistant turn the way generation starts
every turn, which taught the model to answer without zooming.

**Data:** [nanoman1/pcb-logt-large-data](https://huggingface.co/datasets/nanoman1/pcb-logt-large-data)
has 504 training traces and 86 validation questions. `make pull-data` downloads it. The first small set is
[nanoman1/pcb-logt-tiny-data](https://huggingface.co/datasets/nanoman1/pcb-logt-tiny-data) (`make pull-tiny`).

**Notebook:** `train_colab.ipynb` runs SFT and RL on a Kaggle or Colab T4. SFT saves checkpoints and
continues from the last one if the session ends.

## Run order

| Step | Where | Command |
|---|---|---|
| 0. Offline checks | Mac | `make check test data-dryrun` |
| 1. Build traces | Mac | `export XAI_API_KEY=...` then `make data` |
| 2. Copy to the GPU | Mac | `make sync-gpu GPU_HOST=user@host` |
| 3. Train | A10 | `make train-gpu GPU_HOST=user@host` |
| 4. Copy the model back | Mac | `make fetch-gguf GPU_HOST=user@host` |
| 5. Run it | Mac | `make serve-mac` in one terminal, then `make infer IMG=... Q="..."` |

Training writes `runs/results.json` with accuracy per tier, the zoom hit rate and the mean number
of zooms, for three models: untuned, after SFT, and after RL.

## Files

- `common.py`: zoom parsing, crop geometry, IoG, turn rendering. Shared by all stages.
- `01_make_data.py`: question templates, chains, selector, turn-by-turn trace, judge.
- `02_train_a10.py`: baseline evaluation, multi-image SFT, zoom-loop evaluation, GRPO, GGUF export.
- `03_zoom_infer.py`: the zoom loop on the Mac, talking to `llama-server`.
- `tests/test_common.py`: offline checks for zoom geometry and parsing.

## Risks to check on the first run

- **Multi-image input:** the zoom loop calls `tok(text=..., images=[...])`. Check this on one
  item before the full run, since the processor signature may differ.
- **Memory:** a trace can hold up to 7 images. `MODEL_SIDE=1024` and `MAX_SEQ=8192` are set for
  the 24 GB A10. If training runs out of memory, lower `MAX_ZOOMS` to 4 in `config.py`.
- **RL memory:** if it runs out, lower `MAX_ZOOMS` or `MODEL_SIDE` in `config.py`.
- **Grok model names:** `config.py` defaults to the names in xAI's model list. Set `GROK_*`
  environment variables to change them.
