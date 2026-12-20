"""Evaluation, run on the A10 (or any CUDA machine).

Runs the zoom loop from the paper on the validation set and reports accuracy per tier, the zoom
hit rate (IoG >= 0.8 on a relevant box) and the mean number of zooms.

  python evaluate.py                       # base model
  python evaluate.py --adapter runs/lora_rl  # a trained LoRA adapter

`episode()` is also used by train.py for the RL rollouts, so both share one zoom loop.
"""
import argparse
import json
import os

from unsloth import FastVisionModel  # import first so Unsloth patches transformers

from PIL import Image

import common as K
import config as C


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def load_full(rel_path):
    return Image.open(os.path.join(C.ROOT, rel_path)).convert("RGB")


def model_img(im):
    return K.student_view(im)


def load_model(adapter=None, trainable=False):
    """Base student, optionally with a LoRA adapter (trainable=True to continue with RL)."""
    model, tok = FastVisionModel.from_pretrained(
        C.MODEL_NAME,
        load_in_4bit=C.LOAD_4BIT,
        use_gradient_checkpointing="unsloth",
        max_seq_length=C.MAX_SEQ,
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model, K.fix_chat_template(tok)


def episode(model, tok, rec, sample=False):
    """One multi-turn zoom episode.

    Returns (turns, final reply, zoom boxes in full-image coords). Each turn keeps the prompt text,
    the images it saw and the generated token ids, so RL can recompute log-probabilities.
    """
    full = load_full(rec["images"][0])
    regions = {0: (0.0, 0.0, 1.0, 1.0)}
    images = [model_img(full)]
    msgs = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": K.student_prompt(rec["question_text"])}]}]
    turns, zooms_abs, reply = [], [], ""
    for _ in range(C.MAX_ZOOMS + 1):
        prompt = K.generation_prompt(tok, msgs)
        inputs = tok(text=prompt, images=list(images), return_tensors="pt").to(model.device)
        # The model config only stops at <|endoftext|>; a turn ends at <|im_end|>. Without this the
        # model keeps going and writes the next user turn itself.
        gen_kwargs = dict(max_new_tokens=C.RL_MAX_NEW, use_cache=True, eos_token_id=K.turn_end_id(tok))
        if sample:
            gen_kwargs.update(do_sample=True, temperature=C.RL_TEMP)
        else:
            gen_kwargs.update(do_sample=False)
        out = model.generate(**inputs, **gen_kwargs)
        gen = out[0][inputs["input_ids"].shape[1]:]
        reply = tok.decode(gen, skip_special_tokens=True)
        turns.append({"prompt": prompt, "images": list(images), "gen": gen.detach().cpu(), "reply": reply})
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
        break
    return turns, reply, zooms_abs


def evaluate(name, model, tok, val):
    FastVisionModel.for_inference(model)
    right, hits, last, counts, fmt = {}, {}, [], [], []
    for rec in val:
        turns, reply, zooms_abs = episode(model, tok, rec, sample=False)
        fmt.append(K.format_ok([x["reply"] for x in turns]))
        t = rec["tier"]
        right.setdefault(t, []).append(K.same_answer(K.parse_answer(reply), rec["answer"]))
        hits.setdefault(t, []).append(K.hit(zooms_abs, rec["relevant"]) if rec["relevant"] else False)
        last.append(K.hit(zooms_abs[-1:], rec["relevant"]))
        counts.append(len(zooms_abs))
    summary = {t: round(sum(v) / len(v), 3) for t, v in right.items()}
    summary["all"] = round(sum(sum(v) for v in right.values()) / len(val), 3)
    summary["zoom_hit"] = round(sum(sum(v) for v in hits.values()) / len(val), 3)
    summary["last_zoom_hit"] = round(sum(last) / len(last), 3)   # any zoom may be a wide one; this is the close-up
    summary["mean_zooms"] = round(sum(counts) / len(counts), 2)
    summary["format_ok"] = round(sum(fmt) / len(fmt), 3)
    print(name, summary, flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="LoRA folder to load (e.g. runs/lora_rl)")
    ap.add_argument("--name", default="eval")
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    args = ap.parse_args()
    val = load_jsonl(C.VAL_FILE)
    model, tok = load_model(args.adapter)
    summary = evaluate(args.name, model, tok, val)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
