"""Training, run on the A10: the LogT zoom method on Qwen3.5-0.8B (paper arXiv:2611.19200).

  1. Baseline evaluation of the untuned model (evaluate.py).
  2. SFT, 1 epoch over the traces. Each trace is a multi-image conversation: the full board,
     then each zoom crop goes back as a user turn.
  3. Evaluation after SFT.
  4. RL, paper Section 4.2: off-the-shelf GRPO on the SFT model.
     - Multi-turn rollouts: the model zooms, the crop is fed back, up to MAX_ZOOMS = 6.
     - 8 rollouts per prompt. Reward = R_CORRECT (1.0) for the right answer + R_FORMAT (0.5)
       for the right format. No zoom reward, as in the paper.
     - Advantage = group-normalised reward. PPO-style clipped ratio (clip-low 0.2,
       clip-high 0.315). No KL term. Learning rate 1e-6.
     - Our budget: RL_STEPS = 25 (the paper runs 100).
     - One gradient update per step, so the importance ratio is 1 and the clip is inactive
       on that update. The clip is kept so the loss matches the paper's form.
  5. Evaluation after RL, then GGUF export (Q4_K_M + mmproj) for inference.py.

Untested on hardware: written without an A10 to run it on. Run a short check first.
"""
import json
import os
import random

from unsloth import FastVisionModel  # import first so Unsloth patches transformers and trl

import torch
from trl import SFTConfig, SFTTrainer
from unsloth.trainer import UnslothVisionDataCollator

import common as K
import config as C
from evaluate import episode, evaluate, load_full, load_jsonl, model_img

os.makedirs(C.RUN_DIR, exist_ok=True)


def build_model():
    model, tok = FastVisionModel.from_pretrained(
        "unsloth/Qwen3.5-0.8B",
        load_in_4bit=False,
        use_gradient_checkpointing="unsloth",
        max_seq_length=C.MAX_SEQ,
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )
    return model, tok


# ---- SFT: multi-image conversation --------------------------------------------

def sft_messages(rec):
    imgs = [model_img(load_full(p)) for p in rec["images"]]
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": imgs[0]},
        {"type": "text", "text": rec["question_text"]}]}]
    next_crop = 1
    for turn in rec["turns"]:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": K.render_turn(turn)}]})
        if turn.get("zoom") is not None:
            msgs.append({"role": "user", "content": [
                {"type": "image", "image": imgs[next_crop]},
                {"type": "text", "text": "Zoomed view."}]})
            next_crop += 1
    return msgs


def sft(model, tok, train):
    FastVisionModel.for_training(model)
    data = [{"messages": sft_messages(r)} for r in train]
    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        data_collator=UnslothVisionDataCollator(model, tok),
        train_dataset=data,
        args=SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=C.SFT_EPOCHS,
            # T4 (Colab) has no bf16; A10 and newer GPUs use bf16.
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            learning_rate=2e-4,
            warmup_steps=5,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=os.path.join(C.RUN_DIR, "sft"),
            save_strategy="no",
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=C.MAX_SEQ,
        ),
    )
    trainer.train()


# ---- RL: GRPO, paper Section 4.2 ----------------------------------------------

def reward(reply, gold):
    """Paper rewards: r = r_correct + r_format."""
    fmt = "<reasoning>" in reply and "</reasoning>" in reply and K.parse_answer(reply) is not None
    correct = K.parse_answer(reply) == gold
    return (C.R_CORRECT if correct else 0.0) + (C.R_FORMAT if fmt else 0.0), correct


def token_logprobs(model, tok, turn):
    """Per-token log-probs of one turn's generated tokens under the current policy."""
    inputs = tok(text=turn["prompt"], images=turn["images"], return_tensors="pt")
    P = inputs["input_ids"].shape[1]
    gen = turn["gen"].to("cuda")
    ids = torch.cat([inputs["input_ids"][0].to("cuda"), gen]).unsqueeze(0)
    d = {k: v.to("cuda") for k, v in inputs.items()}
    d["input_ids"] = ids
    d["attention_mask"] = torch.ones_like(ids)
    # Per-token multimodal tensors must cover the generated tokens too; they are text, so 0 = text.
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in d and d[key].shape[-1] == P:
            d[key] = torch.cat([d[key], torch.zeros((1, gen.shape[0]), dtype=d[key].dtype, device="cuda")], dim=1)
    logits = model(**d).logits[0, P - 1:-1].float()
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(-1, gen.unsqueeze(-1)).squeeze(-1)


def rl(model, tok, train):
    rng = random.Random(C.SEED)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=C.RL_LR, betas=(0.9, 0.99), weight_decay=0.0)
    log = []
    for step in range(C.RL_STEPS):
        prompts = rng.sample(train, C.RL_PROMPTS_PER_STEP)
        FastVisionModel.for_inference(model)
        batch, step_rewards, step_correct = [], [], []
        for rec in prompts:
            group = []
            for _ in range(C.RL_ROLLOUTS):
                turns, reply, _ = episode(model, tok, rec, sample=True)
                r, ok = reward(reply, rec["answer"])
                if len(group) == 0:   # first rollout of each prompt: show what the model wrote
                    print("sample reply (reward %.2f, gold %s):\n%s\n---" % (r, rec["answer"], reply[-400:]), flush=True)
                group.append((turns, r))
                step_rewards.append(r)
                step_correct.append(ok)
            rs = torch.tensor([r for _, r in group])
            std = rs.std()
            adv = (rs - rs.mean()) / (std + 1e-4) if std > 0 else torch.zeros_like(rs)
            batch += [(turns, a.item()) for (turns, _), a in zip(group, adv)]

        FastVisionModel.for_training(model)
        opt.zero_grad()
        total_tokens = sum(len(t["gen"]) for turns, _ in batch for t in turns) or 1
        for turns, a in batch:
            if a == 0.0:
                continue
            loss = 0.0
            for t in turns:
                lp = token_logprobs(model, tok, t)
                # One update per step: the ratio is 1 here. Kept in the paper's form.
                ratio = torch.exp(lp - lp.detach())
                clipped = torch.clamp(ratio, 1 - C.RL_CLIP_LOW, 1 + C.RL_CLIP_HIGH)
                loss = loss - torch.min(ratio * a, clipped * a).sum()
            (loss / total_tokens).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        entry = {"step": step,
                 "mean_reward": round(sum(step_rewards) / len(step_rewards), 3),
                 "accuracy": round(sum(step_correct) / len(step_correct), 3)}
        log.append(entry)
        print("rl", entry, flush=True)
    return log


def main():
    train = load_jsonl(C.SFT_FILE)
    val = load_jsonl(C.VAL_FILE)
    print(f"train {len(train)}, val {len(val)}", flush=True)

    model, tok = build_model()
    results = {"baseline": evaluate("baseline", model, tok, val)}

    sft(model, tok, train)
    results["sft"] = evaluate("after sft", model, tok, val)

    results["rl_log"] = rl(model, tok, train)
    results["rl"] = evaluate("after rl", model, tok, val)

    model.save_pretrained(os.path.join(C.RUN_DIR, "lora_rl"))
    tok.save_pretrained(os.path.join(C.RUN_DIR, "lora_rl"))
    # GGUF export is slow on Colab and needs llama.cpp; turn it on with EXPORT_GGUF=1.
    if os.environ.get("EXPORT_GGUF") == "1":
        model.save_pretrained_gguf(os.path.join(C.RUN_DIR, "gguf"), tok, quantization_method="q4_k_m")
    with open(os.path.join(C.RUN_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("done:", json.dumps({k: v for k, v in results.items() if k != "rl_log"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
