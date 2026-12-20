"""Training, run on the A10: the LogT zoom method on Qwen3.5-4B (paper arXiv:2611.19200).

  1. Baseline evaluation of the untuned model (evaluate.py).
  2. SFT, SFT_EPOCHS passes over the traces. Each trace is a multi-image conversation: the full board,
     then each zoom crop goes back as a user turn.
  3. Evaluation after SFT.
  4. RL, paper Section 4.2: off-the-shelf GRPO on the SFT model.
     - Multi-turn rollouts: the model zooms, the crop is fed back, up to MAX_ZOOMS = 6.
     - 8 rollouts per prompt. Reward = R_CORRECT (1.0) for the right answer + R_FORMAT (0.5)
       for the right format. No zoom reward, as in the paper.
     - Advantage = group-normalised reward. PPO-style clipped ratio (clip-low 0.2,
       clip-high 0.315). No KL term. Learning rate 1e-6.
     - Our budget: RL_STEPS = 100, as in the paper.
     - One gradient update per step, so the importance ratio is 1 and the clip is inactive
       on that update. The clip is kept so the loss matches the paper's form.
  5. Evaluation after RL, then GGUF export (Q4_K_M + mmproj) for inference.py.

Untested on hardware: written without an A10 to run it on. Run a short check first.
"""
import gc
import json
import os
import random
import shutil
import time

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
        C.MODEL_NAME,
        load_in_4bit=C.LOAD_4BIT,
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
    return model, K.fix_chat_template(tok)


# ---- SFT: multi-image conversation --------------------------------------------

def sft_messages(rec):
    imgs = [model_img(load_full(p)) for p in rec["images"]]
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": imgs[0]},
        {"type": "text", "text": K.student_prompt(rec["question_text"])}]}]
    next_crop = 1
    for turn in rec["turns"]:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": K.render_turn(turn)}]})
        if turn.get("zoom") is not None:
            msgs.append({"role": "user", "content": [
                {"type": "image", "image": imgs[next_crop]},
                {"type": "text", "text": "Zoomed view."}]})
            next_crop += 1
    return msgs


def fit_memory(model, collator, data):
    """Try one forward and backward pass on the longest trace. If it does not fit, leave out the traces
    with that many images and try the next size, so SFT cannot run out of memory hours later."""
    size = lambda d: sum(p["type"] == "image" for m in d["messages"] for p in m["content"])
    chars = lambda d: sum(len(p.get("text", "")) for m in d["messages"] for p in m["content"])
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    while data:
        longest = max(data, key=lambda d: (size(d), chars(d)))
        batch = loss = None
        try:
            batch = {k: v.to(model.device) for k, v in collator([longest]).items()}
            with torch.autocast(model.device.type, dtype=dtype, enabled=model.device.type == "cuda"):
                loss = model(**batch).loss
            loss.backward()
            fits = True
        except torch.cuda.OutOfMemoryError:
            fits = False
        tokens = batch["input_ids"].shape[1] if batch else "?"
        del batch, loss
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"memory check: {size(longest)} images, {tokens} tokens:", "fits" if fits else "does not fit", flush=True)
        if fits:
            return data
        kept = [d for d in data if size(d) < size(longest)]
        print(f"leaving out {len(data) - len(kept)} traces with {size(longest)} images", flush=True)
        data = kept
    raise RuntimeError("Not even the shortest trace fits in GPU memory")


def sft(model, tok, train):
    """SFT on the traces. Saves a checkpoint every SFT_SAVE_STEPS steps; if the session dies, call it
    again on a freshly loaded model and it continues from the last checkpoint."""
    FastVisionModel.for_training(model)
    ckpt_dir = os.path.join(C.RUN_DIR, "sft")
    resume = os.path.isdir(ckpt_dir) and any(d.startswith("checkpoint-") for d in os.listdir(ckpt_dir))
    if resume:
        print("continuing SFT from the last checkpoint in", ckpt_dir, flush=True)
    data = [{"messages": sft_messages(r)} for r in train]
    collator = UnslothVisionDataCollator(
        model, tok,
        resize="max",                      # keep our sizes; the default shrinks images to 512 px
        train_on_responses_only=True,      # learn the zoom and answer turns, not the prompts
        instruction_part=K.INSTRUCTION_PART,
        response_part=K.RESPONSE_PART,
    )
    data = fit_memory(model, collator, data)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        data_collator=collator,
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
            output_dir=ckpt_dir,
            save_strategy="steps",
            save_steps=C.SFT_SAVE_STEPS,
            save_total_limit=1,
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=C.MAX_SEQ,
        ),
    )
    trainer.train(resume_from_checkpoint=resume)
    model.save_pretrained(os.path.join(C.RUN_DIR, "lora_sft"))
    tok.save_pretrained(os.path.join(C.RUN_DIR, "lora_sft"))
    shutil.rmtree(ckpt_dir, ignore_errors=True)     # finished: the next SFT run starts fresh


# ---- RL: GRPO, paper Section 4.2 ----------------------------------------------

def reward(replies, gold):
    """Paper rewards: r = r_correct (1.0) + r_format (0.5). No zoom reward, as in the paper.
    The format covers the whole episode: every turn has to follow it, not only the last one."""
    correct = K.same_answer(K.parse_answer(replies[-1]), gold)
    return C.R_CORRECT * correct + C.R_FORMAT * K.format_ok(replies), correct


def token_logprobs(model, tok, turn):
    """Per-token log-probs of one turn's generated tokens under the current policy."""
    device = model.device
    d = dict(tok(text=turn["prompt"], images=turn["images"], return_tensors="pt").to(device))
    P = d["input_ids"].shape[1]
    gen = turn["gen"].to(device)
    d["input_ids"] = torch.cat([d["input_ids"], gen[None]], dim=1)
    d["attention_mask"] = torch.ones_like(d["input_ids"])
    # Per-token multimodal tensors must cover the generated tokens too; they are text, so 0 = text.
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in d and d[key].shape[-1] == P:
            d[key] = torch.cat([d[key], d[key].new_zeros((1, len(gen)))], dim=1)
    # Only the generated positions: full logits over several images do not fit on a T4.
    logits = model(**d, logits_to_keep=len(gen) + 1).logits[0, -len(gen) - 1:-1].float()
    return torch.log_softmax(logits, dim=-1).gather(-1, gen[:, None]).squeeze(-1)


def check_zooms(model, tok, train, n=8):
    """RL can only improve zooming that the SFT model already does. Stop early if it does not zoom."""
    FastVisionModel.for_inference(model)
    recs = random.Random(C.SEED).sample(train, min(n, len(train)))
    rate = sum(len(episode(model, tok, r)[2]) > 0 for r in recs) / len(recs)
    print(f"SFT check: the model zooms on {rate:.0%} of {len(recs)} training prompts", flush=True)
    if rate < C.RL_MIN_ZOOM:
        raise RuntimeError("The SFT model rarely zooms, so RL would be wasted. Check the SFT step first.")


def rl(model, tok, train):
    """GRPO over multi-turn zoom rollouts: zoom, get the crop back, continue, then answer."""
    train = [r for r in train if not r.get("easy")]     # paper B.2: no questions the base model always solves
    check_zooms(model, tok, train)
    rng = random.Random(C.SEED)
    params = [p for p in model.parameters() if p.requires_grad]
    assert params, "No trainable weights: load the adapter with trainable=True"
    opt = torch.optim.AdamW(params, lr=C.RL_LR, betas=(0.9, 0.99), weight_decay=0.0)
    out, log = os.path.join(C.RUN_DIR, "lora_rl"), []
    for step in range(C.RL_STEPS):
        t0 = time.time()
        FastVisionModel.for_inference(model)
        batch, stats = [], []
        for rec in rng.sample(train, C.RL_PROMPTS_PER_STEP):
            group = []
            for _ in range(C.RL_ROLLOUTS):
                turns, _, zooms = episode(model, tok, rec, sample=True)
                replies = [t["reply"] for t in turns]
                r, ok = reward(replies, rec["answer"])
                group.append((turns, r))
                stats.append((r, ok, K.format_ok(replies), len(zooms)))
            if step % C.RL_SAVE_EVERY == 0:
                print(f"sample, gold {rec['answer']}, reward {r}:\n" + "\n[crop]\n".join(replies) + "\n---", flush=True)
            rs = torch.tensor([r for _, r in group])
            adv = (rs - rs.mean()) / (rs.std() + 1e-4)
            batch += [(turns, a) for (turns, _), a in zip(group, adv.tolist()) if a != 0.0]

        if batch:   # every group tied means there is nothing to learn from this step
            FastVisionModel.for_training(model)
            opt.zero_grad()
            total = sum(len(t["gen"]) for turns, _ in batch for t in turns)
            for turns, a in batch:
                for t in turns:          # every turn of the episode, including the zoom calls
                    lp = token_logprobs(model, tok, t)
                    # One update per step: the ratio is 1 here. Kept in the paper's form.
                    ratio = torch.exp(lp - lp.detach())
                    clipped = torch.clamp(ratio, 1 - C.RL_CLIP_LOW, 1 + C.RL_CLIP_HIGH)
                    (-torch.min(ratio * a, clipped * a).sum() / total).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        mean = [round(sum(x) / len(stats), 3) for x in zip(*stats)]
        entry = dict(zip(("mean_reward", "accuracy", "format_ok", "mean_zooms"), mean),
                     step=step, updated=bool(batch), seconds=round(time.time() - t0))
        log.append(entry)
        print("rl", entry, flush=True)
        if (step + 1) % C.RL_SAVE_EVERY == 0 or step + 1 == C.RL_STEPS:
            model.save_pretrained(out)
            tok.save_pretrained(out)
            with open(os.path.join(C.RUN_DIR, "rl_log.json"), "w") as f:
                json.dump(log, f)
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
