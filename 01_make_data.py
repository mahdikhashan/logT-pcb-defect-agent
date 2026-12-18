"""Stage 1, run on the Mac: build PCB questions and Grok-written reasoning.

The question and the answer come from the COCO boxes, so the answer is exact.
Grok does three jobs, each with a different model:
  chain  (MODEL_CHAIN, text)  writes short reasoning steps
  trace  (MODEL_TRACE, image) writes the reasoning that is trained on
  judge  (MODEL_JUDGE, image) keeps only traces that are correct for this image

Usage:
  export XAI_API_KEY=your_key
  python 01_make_data.py --dry-run   # question mix only: no downloads, no API calls
  python 01_make_data.py             # full run
"""
import argparse
import base64
import io
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter

from PIL import Image

import config as C


def http_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "pcb-vlm/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def load_split(split):
    """Return one item per image: its file name and defect boxes (class, normalised centre)."""
    path = os.path.join(C.DATA_DIR, f"instances_{split}.json")
    if not os.path.exists(path):
        os.makedirs(C.DATA_DIR, exist_ok=True)
        with open(path, "wb") as f:
            f.write(http_get(f"{C.HF_BASE}/annotations/instances_{split}.json"))
    d = json.load(open(path))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = {i["id"]: i for i in d["images"]}
    per = {}
    for a in d["annotations"]:
        per.setdefault(a["image_id"], []).append(a)
    items = []
    for iid, anns in per.items():
        im = imgs[iid]
        W, H = im["width"], im["height"]
        boxes = [{
            "cls": cats[a["category_id"]],
            "cx": round((a["bbox"][0] + a["bbox"][2] / 2) / W, 3),
            "cy": round((a["bbox"][1] + a["bbox"][3] / 2) / H, 3),
        } for a in anns]
        items.append({"split": split, "file": im["file_name"], "boxes": boxes})
    return items


def pretty(cls):
    return cls.replace("_", " ")


# ---- Question templates. Easy, medium and hard by construction. -------------

def spec_easy(pool, rng):
    """Easy: name the defect type on a board that has only one defect class."""
    cands = [it for it in pool if len({b["cls"] for b in it["boxes"]}) == 1]
    it = rng.choice(cands)
    return it, {
        "question": "Which type of defect is visible on this printed circuit board?",
        "options": [pretty(c) for c in C.CLASSES],
        "answer": pretty(it["boxes"][0]["cls"]),
    }


def spec_medium(pool, rng):
    """Medium: left or right of the topmost defect of one class (V*-style relative position)."""
    cands = []
    for it in pool:
        for cls in {b["cls"] for b in it["boxes"]}:
            same = [b for b in it["boxes"] if b["cls"] == cls]
            if len(same) < 2:
                continue
            top = min(same, key=lambda b: b["cy"])
            if abs(top["cx"] - 0.5) >= 0.2:          # clearly left or right of centre
                cands.append((it, cls, top))
    it, cls, top = rng.choice(cands)
    side = "left" if top["cx"] < 0.5 else "right"
    return it, {
        "question": f"Is the topmost {pretty(cls)} defect on the left or right side of the board?",
        "options": ["left", "right"],
        "answer": side,
    }


def spec_hard(pool, rng):
    """Hard: count defects that satisfy two conditions at once (left half and upper half)."""
    cands = []
    for it in pool:
        for cls in {b["cls"] for b in it["boxes"]}:
            same = [b for b in it["boxes"] if b["cls"] == cls]
            if len(same) < 3:
                continue
            if any(abs(b["cx"] - 0.5) < 0.03 or abs(b["cy"] - 0.5) < 0.03 for b in same):
                continue                              # no defect right on a midline
            n = sum(1 for b in same if b["cx"] < 0.5 and b["cy"] < 0.5)
            cands.append((it, cls, n, len(same)))
    it, cls, n, total = rng.choice(cands)
    nums = {n}
    while len(nums) < 4:
        nums.add(rng.randint(0, total))
    return it, {
        "question": (f"How many {pretty(cls)} defects lie in the left half and also "
                     f"the upper half of the board?"),
        "options": [str(x) for x in sorted(nums)],
        "answer": str(n),
    }


SPECS = {"easy": spec_easy, "medium": spec_medium, "hard": spec_hard}


def make_item(tier, items, rng, used):
    """Build one question for a tier, using an image not used before."""
    pool = [it for it in items if it["file"] not in used]
    for _ in range(50):
        try:
            it, spec = SPECS[tier](pool, rng)
            break
        except (IndexError, ValueError):
            continue
    else:
        raise RuntimeError(f"no candidates left for tier {tier}")
    opts = list(spec["options"])
    rng.shuffle(opts)
    letters = [chr(65 + i) for i in range(len(opts))]
    answer = letters[opts.index(spec["answer"])]
    question = (spec["question"] + "\n"
                + "\n".join(f"({l}) {o}" for l, o in zip(letters, opts))
                + "\nAnswer with the option's letter from the given choices directly.")
    used.add(it["file"])
    return {
        "tier": tier,
        "split": it["split"],
        "file": it["file"],
        "boxes": it["boxes"],
        "question_text": question,
        "answer": answer,
        "answer_text": spec["answer"],
    }


# ---- Files and Grok calls --------------------------------------------------

def ensure_image(rec):
    path = os.path.join(C.IMG_DIR, rec["split"], rec["file"])
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(http_get(f"{C.HF_BASE}/{rec['split']}/{rec['file']}"))
    return path


def image_part(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((C.MAX_SIDE, C.MAX_SIDE))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url, "detail": "high"}}


def grok(model, content, max_tokens=600, temperature=0.2):
    if not C.XAI_KEY:
        sys.exit("Set XAI_API_KEY first: export XAI_API_KEY=your_key")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()
    req = urllib.request.Request(C.XAI_URL, data=body, headers={
        "Authorization": f"Bearer {C.XAI_KEY}",
        "Content-Type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def parse_json(text):
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    return json.loads(m.group(1))


def facts_text(rec):
    return "\n".join(f"- {pretty(b['cls'])} at x={b['cx']}, y={b['cy']} (0,0 is top-left)"
                     for b in rec["boxes"])


def make_chain(rec):
    """Stage 1 of reasoning: text-only model writes the steps."""
    prompt = (f"Question about a PCB photo:\n{rec['question_text']}\n\n"
              f"Defects on the board (normalised centre coordinates):\n{facts_text(rec)}\n\n"
              "Write 2 to 4 short reasoning steps for answering the question. Each step names the "
              "defect or region to check. The last step states the comparison that gives the answer. "
              "Return only a JSON list of strings.")
    return parse_json(grok(C.MODEL_CHAIN, [{"type": "text", "text": prompt}], max_tokens=400))


def make_trace(rec, path, chain):
    """Stage 2: vision model writes the reasoning that is trained on."""
    steps = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(chain))
    prompt = (f"Question:\n{rec['question_text']}\n\n"
              f"The correct answer is ({rec['answer']}).\n"
              f"Reasoning steps to follow:\n{steps}\n\n"
              "Write the reasoning in 3 to 6 sentences, describing only what is visible in the image. "
              "Do not mention coordinates, boxes or annotations. "
              f"Finish with a last line exactly: Answer: {rec['answer']}")
    text = grok(C.MODEL_TRACE, [image_part(path), {"type": "text", "text": prompt}], max_tokens=500)
    text = text.strip()
    idx = text.rfind("Answer:")
    if idx < 0:
        return None
    final = re.match(r"\s*\(?([A-F])\b", text[idx + len("Answer:"):])
    if not final or final.group(1) != rec["answer"]:
        return None
    body = text[:idx].strip()
    return f"<reasoning>\n{body}\n</reasoning>\nAnswer: {rec['answer']}"


def judge(rec, path, target):
    """Stage 3: a different vision model checks the trace against the image."""
    prompt = (f"Question:\n{rec['question_text']}\nCorrect answer: ({rec['answer']}).\n\n"
              f"Proposed reasoning:\n{target}\n\n"
              "Check the image. Pass only if every visual claim in the reasoning is true for this "
              "image and the reasoning reaches the correct answer. "
              'Return only JSON: {"pass": true or false, "reason": "short reason"}')
    out = parse_json(grok(C.MODEL_JUDGE, [image_part(path), {"type": "text", "text": prompt}],
                          max_tokens=200, temperature=0))
    return bool(out.get("pass"))


def rel(path):
    return os.path.relpath(path, C.ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rng = random.Random(C.SEED)

    train_items = load_split("train")
    val_items = load_split("val")

    # Validation: templates only (no Grok), distinct images from the val split.
    val_used = set()
    val = []
    for tier, n in zip(C.TIERS, C.VAL_COUNTS):
        for _ in range(n):
            val.append(make_item(tier, val_items, rng, val_used))

    if args.dry_run:
        print("validation mix:", Counter(r["tier"] for r in val))
        for tier in C.TIERS:
            ex = next(r for r in val if r["tier"] == tier)
            print(f"\n[{tier}] answer={ex['answer']}\n{ex['question_text']}")
        return

    os.makedirs(C.DATA_DIR, exist_ok=True)
    with open(C.VAL_FILE, "w") as f:
        for r in val:
            path = ensure_image(r)
            f.write(json.dumps({**{k: v for k, v in r.items() if k != "boxes"},
                                "image": rel(path)}) + "\n")
    print("wrote", C.VAL_FILE, Counter(r["tier"] for r in val))

    # Training: keep only items whose trace passes validation and the judge.
    train_used = set()
    kept = []
    for tier in C.TIERS:
        ok, tries = 0, 0
        while ok < C.TRAIN_PER_TIER and tries < 400:
            tries += 1
            try:
                rec = make_item(tier, train_items, rng, train_used)
                path = ensure_image(rec)
                chain = make_chain(rec)
                target = make_trace(rec, path, chain)
                if target is None or not judge(rec, path, target):
                    continue
            except (json.JSONDecodeError, KeyError, IndexError, RuntimeError) as e:
                print("reject:", type(e).__name__, e)
                continue
            rec["image"] = rel(path)
            rec["chain"] = chain
            rec["reasoning_target"] = target
            kept.append(rec)
            ok += 1
        print(f"{tier}: kept {ok} of {tries} attempts")

    with open(C.SFT_FILE, "w") as f:
        for r in kept:
            f.write(json.dumps({k: v for k, v in r.items() if k != "boxes"}) + "\n")
    print("wrote", C.SFT_FILE, Counter(r["tier"] for r in kept))


if __name__ == "__main__":
    main()
