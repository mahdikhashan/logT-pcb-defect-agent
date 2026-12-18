# LogT-style PCB defect VLM

Small pipeline: generate PCB defect questions with Grok, fine-tune Qwen3.5-4B
(SFT then GRPO) with Unsloth on an A10, then run the exported model on a Mac.

Data: [Yeongkwon/pcb-defect-coco](https://huggingface.co/datasets/Yeongkwon/pcb-defect-coco)
(MIT). Synthetic defects, so results may not transfer to real boards.

## Steps

| Step | Where | Command |
|---|---|---|
| 1. Check question mix | Mac | `make data-dryrun` |
| 2. Build data with Grok | Mac | `export XAI_API_KEY=...` then `make data` |
| 3. Copy to A10 | Mac | `make sync-gpu GPU_HOST=user@host` |
| 4. Train | A10 | `python3 02_train_a10.py` (or `make train-gpu`) |
| 5. Copy model back | Mac | `make fetch-gguf GPU_HOST=user@host` |
| 6. Ask a question | Mac | `make infer IMG=data/images/val/x.jpg Q="..."` |

## Data

- **Questions** are built from the COCO boxes, so the answers are exact. Three tiers:
  - `easy`: name the defect type on a board with one defect class.
  - `medium`: left or right of the topmost defect of one class (V*-style).
  - `hard`: count defects in the left and upper half (two conditions at once).
- **Grok** writes three things, each with a different model:
  - `GROK_CHAIN` (default `grok-4.3`, text only): reasoning steps.
  - `GROK_TRACE` (default `grok-4.6`, image): the reasoning that is trained on.
  - `GROK_JUDGE` (default `grok-4.7`, image): keeps only traces that are correct for the image.
- Sizes: 300 training samples (100 per tier), 100 validation samples (34/33/33).
- Only traces whose final letter matches the gold answer and that pass the judge are kept.

## Training (A10, 24 GB)

- SFT: 1 epoch over the 300 samples, LoRA r=16, 16-bit base model.
- GRPO: 25 steps, 4 rollouts per prompt. Reward: 0.5 for format, 2.0 for the correct letter.
- Evaluates the untuned model, the SFT model and the RL model on the 100 validation samples,
  and writes `runs/results.json`.
- Exports `runs/gguf` (Q4_K_M, with the mmproj file) for the Mac.

If GRPO runs out of memory, set `num_generations=2` and `per_device_train_batch_size=2`
in `02_train_a10.py`.

## Mac inference

Install llama.cpp (`brew install llama.cpp`) and run `make infer`. Check the
`llama-mtmd-cli` flags with `llama-mtmd-cli --help` on your version.

## Not included (planned for later)

- Multi-turn zoom tool calls. The traces describe the region in one pass, without crops.
- Larger datasets and the paper's full 7.1k-sample set.
