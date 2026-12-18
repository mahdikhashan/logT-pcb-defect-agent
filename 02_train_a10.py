"""Stage 2, run on the A10: baseline eval -> SFT (1 epoch) -> eval -> GRPO (25 steps) -> eval -> GGUF.

Follows Unsloth's Qwen3.5 (4B) vision notebooks: FastVisionModel, UnslothVisionDataCollator,
SFTTrainer, GRPOTrainer. Run from the folder that holds config.py and data/.
"""
import json
import os
import re

from unsloth import FastVisionModel  # import first so Unsloth patches transformers and trl

import torch  # noqa: F401  (needed by Unsloth at runtime)
from datasets import Dataset
from PIL import Image
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
from unsloth.trainer import UnslothVisionDataCollator

import config as C

OUT = os.path.join(C.ROOT, "runs")
os.makedirs(OUT, exist_ok=True)
ANSWER_RE = re.compile(r"Answer:\s*\(?([A-F])\b")


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def pil(rel_path):
    im = Image.open(os.path.join(C.ROOT, rel_path)).convert("RGB")
    im.thumbnail((C.MAX_SIDE, C.MAX_SIDE))
    return im


def build_model():
    model, tok = FastVisionModel.from_pretrained(
        "unsloth/Qwen3.5-4B",
        load_in_4bit=False,                      # 16-bit LoRA, as in the notebook
        use_gradient_checkpointing="unsloth",
        max_seq_length=C.MAX_SEQ,
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,            # images are input only, so keep the encoder frozen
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


def predict(model, tok, rec):
    """Greedy answer for one validation record. Returns (letter or None, raw reply)."""
    img = pil(rec["image"])
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": rec["question_text"]}]}]
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
    inputs = tok(img, prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=400, do_sample=False, use_cache=True)
    reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    found = ANSWER_RE.findall(reply)
    return (found[-1] if found else None), reply


def evaluate(name, model, tok, val):
    FastVisionModel.for_inference(model)
    per_tier = {}
    for rec in val:
        letter, _ = predict(model, tok, rec)
        hit = letter == rec["answer"]
        per_tier.setdefault(rec["tier"], []).append(hit)
    summary = {t: round(sum(v) / len(v), 3) for t, v in per_tier.items()}
    summary["all"] = round(sum(sum(v) for v in per_tier.values()) / len(val), 3)
    print(name, summary, flush=True)
    return summary


def sft(model, tok, train):
    FastVisionModel.for_training(model)
    data = []
    for r in train:
        data.append({"messages": [
            {"role": "user", "content": [
                {"type": "image", "image": pil(r["image"])},
                {"type": "text", "text": r["question_text"]}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": r["reasoning_target"]}]},
        ]})
    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        data_collator=UnslothVisionDataCollator(model, tok),
        train_dataset=data,
        args=SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,       # effective batch 4, so 300 samples = 75 steps
            num_train_epochs=1,
            learning_rate=2e-4,
            warmup_steps=5,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=os.path.join(OUT, "sft"),
            save_strategy="no",
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=2048,
        ),
    )
    trainer.train()


def _text(completion):
    if isinstance(completion, list):
        return completion[0]["content"] if completion else ""
    return completion


def format_reward(completions, **kwargs):
    rewards = []
    for c in completions:
        t = _text(c)
        ok = "<reasoning>" in t and "</reasoning>" in t and ANSWER_RE.search(t) is not None
        rewards.append(0.5 if ok else 0.0)
    return rewards


def correct_reward(completions, answer, **kwargs):
    rewards = []
    for c, a in zip(completions, answer):
        found = ANSWER_RE.findall(_text(c))
        rewards.append(2.0 if found and found[-1] == a else 0.0)
    return rewards


def grpo(model, tok, train):
    FastVisionModel.for_training(model)
    rows = []
    for r in train:
        rows.append({
            "prompt": [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": r["question_text"]}]}],
            "image": pil(r["image"]),
            "answer": r["answer"],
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
            num_generations=4,                   # 4 rollouts per prompt; lower to 2 if out of memory
            max_prompt_length=1024,
            max_completion_length=512,
            max_steps=25,
            save_steps=25,
            max_grad_norm=0.1,
            report_to="none",
            output_dir=os.path.join(OUT, "rl"),
            importance_sampling_level="sequence",
            mask_truncated_completions=False,
            loss_type="dr_grpo",
        ),
        processing_class=tok,
        reward_funcs=[format_reward, correct_reward],
        train_dataset=Dataset.from_list(rows),
    )
    trainer.train()


def main():
    train = load_jsonl(C.SFT_FILE)
    val = load_jsonl(C.VAL_FILE)
    print(f"train {len(train)}, val {len(val)}")

    model, tok = build_model()
    results = {}
    results["baseline"] = evaluate("baseline", model, tok, val)

    sft(model, tok, train)
    results["sft"] = evaluate("after sft", model, tok, val)

    grpo(model, tok, train)
    results["rl"] = evaluate("after rl", model, tok, val)

    model.save_pretrained(os.path.join(OUT, "lora_rl"))
    tok.save_pretrained(os.path.join(OUT, "lora_rl"))
    model.save_pretrained_gguf(os.path.join(OUT, "gguf"), tok, quantization_method="q4_k_m")

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("done. results:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
