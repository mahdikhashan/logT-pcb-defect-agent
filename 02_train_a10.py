"""Stage 2, run on the A10: the zoom method on Qwen3.5-4B.

  1. Baseline: zoom-loop evaluation of the untuned model on the validation set.
  2. SFT, 1 epoch over the 300 traces. Each trace is a multi-image conversation: the full board,
     then each zoom crop goes back to the model as a user turn, as in the paper.
  3. Evaluation after SFT.
  4. GRPO, 25 steps, single-turn. Reward: format 0.5, correct answer 2.0, zoom hit 1.0 (a zoom
     with IoG >= 0.8 on a relevant box). Deviation: RL rollouts do not get crop feedback.
  5. Evaluation after RL, then GGUF export (Q4_K_M + mmproj) for the Mac.

Unsloth calls follow the Qwen3.5 (4B) vision notebooks. Run from the folder with config.py, data/.
"""
import json
import os
import re

from unsloth import FastVisionModel  # import first so Unsloth patches transformers and trl

import torch  # noqa: F401
from datasets import Dataset
from PIL import Image
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
from unsloth.trainer import UnslothVisionDataCollator

import common as K
import config as C

os.makedirs(C.RUN_DIR, exist_ok=True)


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def load_full(rel_path):
    return Image.open(os.path.join(C.ROOT, rel_path)).convert("RGB")


def model_img(im):
    return K.thumb(im, C.MODEL_SIDE)


def build_model():
    model, tok = FastVisionModel.from_pretrained(
        "unsloth/Qwen3.5-4B",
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


# ---- Multi-image conversation for SFT -----------------------------------------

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


# ---- Zoom loop: generation with crops fed back -------------------------------

def run_episode(model, tok, rec):
    """Greedy zoom loop. Returns (answer letter or None, list of zoom boxes in full-image coords)."""
    full = load_full(rec["images"][0])
    regions = {0: (0.0, 0.0, 1.0, 1.0)}
    images = [model_img(full)]
    msgs = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": rec["question_text"]}]}]
    zooms_abs = []
    for _ in range(C.MAX_ZOOMS + 1):
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = tok(text=prompt, images=images, return_tensors="pt").to("cuda")
        out = model.generate(**inputs, max_new_tokens=400, do_sample=False, use_cache=True)
        reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        zooms = K.parse_zoom(reply)
        if zooms and len(zooms_abs) < C.MAX_ZOOMS:
            iid, box = zooms[0]
            if iid not in regions or not K.valid_box(box):
                break
            abs_box = K.to_absolute(regions, iid, box)
            regions[len(images)] = tuple(abs_box)
            images.append(model_img(K.crop_pil(full, abs_box)))
            zooms_abs.append(abs_box)
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": reply}]})
            msgs.append({"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": "Zoomed view."}]})
            continue
        return K.parse_answer(reply), zooms_abs
    return None, zooms_abs


def evaluate(name, model, tok, val):
    FastVisionModel.for_inference(model)
    right, hits, zoom_counts, per_tier = {}, {}, [], {}
    for rec in val:
        answer, zooms_abs = run_episode(model, tok, rec)
        t = rec["tier"]
        per_tier.setdefault(t, []).append(answer == rec["answer"])
        rel_abs = [b for b in rec["relevant"]]
        hits.setdefault(t, []).append(K.hit(zooms_abs, rel_abs) if rel_abs else False)
        zoom_counts.append(len(zooms_abs))
    summary = {t: round(sum(v) / len(v), 3) for t, v in per_tier.items()}
    summary["all"] = round(sum(sum(v) for v in per_tier.values()) / len(val), 3)
    summary["zoom_hit"] = round(sum(sum(v) for v in hits.values()) / len(val), 3)
    summary["mean_zooms"] = round(sum(zoom_counts) / len(zoom_counts), 2)
    print(name, summary, flush=True)
    return summary


# ---- SFT ----------------------------------------------------------------------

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
            num_train_epochs=1,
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


# ---- GRPO (single-turn, zoom reward against ground truth) ---------------------

def _text(completion):
    if isinstance(completion, list):
        return completion[0]["content"] if completion else ""
    return completion


def format_reward(completions, **kwargs):
    out = []
    for c in completions:
        t = _text(c)
        ok = "<reasoning>" in t and "</reasoning>" in t and K.parse_answer(t) is not None
        out.append(0.5 if ok else 0.0)
    return out


def correct_reward(completions, answer, **kwargs):
    return [2.0 if K.parse_answer(_text(c)) == a else 0.0 for c, a in zip(completions, answer)]


def zoom_reward(completions, relevant, **kwargs):
    out = []
    for c, rel in zip(completions, relevant):
        zooms = [b for iid, b in K.parse_zoom(_text(c)) if iid == 0 and K.valid_box(b)]
        out.append(1.0 if rel and K.hit(zooms, rel) else 0.0)
    return out


def grpo(model, tok, train):
    FastVisionModel.for_training(model)
    rows = []
    for r in train:
        rows.append({
            "prompt": [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": r["question_text"]}]}],
            "image": model_img(load_full(r["images"][0])),
            "answer": r["answer"],
            "relevant": r["relevant"],
        })
    trainer = GRPOTrainer(
        model=model,
        args=GRPOConfig(
            learning_rate=5e-6,
            adam_beta1=0.9,
            adam_beta2=0.99,
            weight_decay=0.1,
            warmup_ratio=0.1,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            logging_steps=1,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=1,
            num_generations=4,
            max_prompt_length=1024,
            max_completion_length=512,
            max_steps=25,
            save_steps=25,
            max_grad_norm=0.1,
            report_to="none",
            output_dir=os.path.join(C.RUN_DIR, "rl"),
            importance_sampling_level="sequence",
            mask_truncated_completions=False,
            loss_type="dr_grpo",
        ),
        processing_class=tok,
        reward_funcs=[format_reward, correct_reward, zoom_reward],
        train_dataset=Dataset.from_list(rows),
    )
    trainer.train()


def main():
    train = load_jsonl(C.SFT_FILE)
    val = load_jsonl(C.VAL_FILE)
    print(f"train {len(train)}, val {len(val)}", flush=True)

    model, tok = build_model()
    results = {"baseline": evaluate("baseline", model, tok, val)}

    sft(model, tok, train)
    results["sft"] = evaluate("after sft", model, tok, val)

    grpo(model, tok, train)
    results["rl"] = evaluate("after rl", model, tok, val)

    model.save_pretrained(os.path.join(C.RUN_DIR, "lora_rl"))
    tok.save_pretrained(os.path.join(C.RUN_DIR, "lora_rl"))
    model.save_pretrained_gguf(os.path.join(C.RUN_DIR, "gguf"), tok, quantization_method="q4_k_m")
    with open(os.path.join(C.RUN_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("done:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
