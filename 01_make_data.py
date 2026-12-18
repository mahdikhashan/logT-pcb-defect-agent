"""Stage 1, run on the Mac: build zoom-method training data for PCB defect questions.

Paper pipeline (LogT, arXiv:2611.19200), as implemented here:
  1. QA: question and answer come from the COCO boxes, so they are exact.
     Three tiers: easy, medium, hard. Each question has relevant boxes (its ground truth).
  2. Logic chains: grok-4.3 writes a multi-hop chain and an exhaustive-search chain.
  3. Chain selection: grok-4.5 picks one chain.
  4. Trace with zoom: grok-4.6 writes the trace one turn at a time. Each turn is either a zoom
     (crop of an earlier image, which then goes back to the model) or the final answer.
  5. Judge: grok-4.7 checks the finished trace against the image and the answer.
  Kept traces: right answer, at most MAX_ZOOMS zooms, and for medium and hard questions at
  least one zoom with IoG >= IOG_THRESH on a relevant box.

Usage:
  export XAI_API_KEY=your_key
  python 01_make_data.py --dry-run   # question mix only, no downloads or API calls
  python 01_make_data.py             # full run
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

import common as K
import config as C

lock = threading.Lock()


# ---- HTTP helpers ------------------------------------------------------------

def http_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "pcb-vlm/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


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


# ---- Dataset -----------------------------------------------------------------

def load_split(split):
    """One item per image: file name and every defect box, normalised to 0..1."""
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
        boxes = []
        for a in anns:
            x, y, w, h = a["bbox"]
            boxes.append({
                "cls": cats[a["category_id"]],
                "box": [round(x / W, 4), round(y / H, 4), round((x + w) / W, 4), round((y + h) / H, 4)],
            })
        items.append({"split": split, "file": im["file_name"], "boxes": boxes})
    return items


def centre(b):
    return ((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2)


def pretty(cls):
    return cls.replace("_", " ")


# ---- Question templates: exact answers, relevant boxes for the IoG check -----

def spec_easy(pool, rng):
    """Easy: name the defect type on a board that has only one defect class."""
    cands = [it for it in pool if len({b["cls"] for b in it["boxes"]}) == 1]
    it = rng.choice(cands)
    cls = it["boxes"][0]["cls"]
    return it, {
        "question": "Which type of defect is visible on this printed circuit board?",
        "options": [pretty(c) for c in C.CLASSES],
        "answer": pretty(cls),
        "relevant": [b["box"] for b in it["boxes"]],
    }


def spec_medium(pool, rng):
    """Medium: left or right of the topmost defect of one class (V*-style relative position)."""
    cands = []
    for it in pool:
        for cls in {b["cls"] for b in it["boxes"]}:
            same = [b for b in it["boxes"] if b["cls"] == cls]
            if len(same) < 2:
                continue
            top = min(same, key=lambda b: centre(b)[1])
            if abs(centre(top)[0] - 0.5) >= 0.2:
                cands.append((it, cls, top))
    it, cls, top = rng.choice(cands)
    side = "left" if centre(top)[0] < 0.5 else "right"
    return it, {
        "question": f"Is the topmost {pretty(cls)} defect on the left or right side of the board?",
        "options": ["left", "right"],
        "answer": side,
        "relevant": [top["box"]],
    }


def spec_hard(pool, rng):
    """Hard: count defects that meet two conditions at once (left half and upper half)."""
    cands = []
    for it in pool:
        for cls in {b["cls"] for b in it["boxes"]}:
            same = [b for b in it["boxes"] if b["cls"] == cls]
            if len(same) < 2:
                continue
            if any(abs(centre(b)[0] - 0.5) < 0.03 or abs(centre(b)[1] - 0.5) < 0.03 for b in same):
                continue
            counted = [b for b in same if centre(b)[0] < 0.5 and centre(b)[1] < 0.5]
            if not counted:
                continue                              # a zoom must be able to verify the count
            cands.append((it, cls, counted, len(same)))
    it, cls, counted, total = rng.choice(cands)
    n = len(counted)
    nums = {n}
    while len(nums) < 4:
        nums.add(rng.randint(0, max(total, 3)))
    return it, {
        "question": (f"How many {pretty(cls)} defects lie in the left half and also "
                     f"the upper half of the board?"),
        "options": [str(x) for x in sorted(nums)],
        "answer": str(n),
        "relevant": [b["box"] for b in counted],
    }


SPECS = {"easy": spec_easy, "medium": spec_medium, "hard": spec_hard}


def make_item(tier, items, rng, used):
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
    with lock:
        used.add(it["file"])
    return {
        "id": f"{it['split']}_{os.path.splitext(it['file'])[0]}_{tier}",
        "tier": tier,
        "split": it["split"],
        "file": it["file"],
        "question_text": question,
        "answer": answer,
        "answer_text": spec["answer"],
        "relevant": spec["relevant"],
    }


# ---- Files -------------------------------------------------------------------

def ensure_image(rec):
    path = os.path.join(C.IMG_DIR, rec["split"], rec["file"])
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(http_get(f"{C.HF_BASE}/{rec['split']}/{rec['file']}"))
    return path


def rel(path):
    return os.path.relpath(path, C.ROOT)


# ---- Stage 2 and 3: chains and selection --------------------------------------

def facts(rec, all_boxes):
    lines = [f"- {pretty(b['cls'])} box x0,y0,x1,y1 = {b['box']}" for b in all_boxes]
    return "\n".join(lines)


def make_chains(rec, all_boxes):
    prompt = (f"Question about a PCB photo:\n{rec['question_text']}\n\n"
              f"Defects on the board (normalised boxes, origin top-left):\n{facts(rec, all_boxes)}\n\n"
              "Write two reasoning chains that answer the question using zoom-in views.\n"
              "multi_hop: 2 to 4 sequential steps; each step names the region or defect to zoom "
              "into, using the previous step's view.\n"
              "exhaustive: 2 to 4 steps that split the board into regions and scan each one.\n"
              'Return only JSON: {"multi_hop": [...], "exhaustive": [...]}')
    return parse_json(grok(C.MODEL_CHAIN, [{"type": "text", "text": prompt}], max_tokens=500))


def select_chain(rec, chains):
    prompt = (f"Question:\n{rec['question_text']}\n\n"
              f"Option multi_hop:\n{json.dumps(chains['multi_hop'])}\n\n"
              f"Option exhaustive:\n{json.dumps(chains['exhaustive'])}\n\n"
              "Choose the chain that is more efficient for this question (fewer zooms, no wasted "
              'steps). Return only JSON: {"choice": "multi_hop"} or {"choice": "exhaustive"}')
    out = parse_json(grok(C.MODEL_SELECT, [{"type": "text", "text": prompt}], max_tokens=60, temperature=0))
    choice = out.get("choice")
    return choice if choice in ("multi_hop", "exhaustive") else "multi_hop"


# ---- Stage 4: zoom trace, one turn at a time ----------------------------------

def turn_prompt(rec, chain, turns, force_answer):
    so_far = json.dumps(turns, ensure_ascii=False) if turns else "none yet"
    rule = ("You must answer now: set zoom to null and give the answer."
            if force_answer else
            "If you need a closer look, set zoom to a region of one image. Otherwise set zoom to "
            "null and give the answer.")
    return (f"Question:\n{rec['question_text']}\n\n"
            f"The correct answer is ({rec['answer']}).\n"
            f"Chain to follow:\n{json.dumps(chain, ensure_ascii=False)}\n\n"
            f"Turns so far:\n{so_far}\n\n"
            f"{rule}\n"
            "Reply with JSON only, in this form:\n"
            '{"reasoning": "1 to 3 sentences about what is visible", '
            '"zoom": {"image_id": <int>, "box": [x0, y0, x1, y1]} or null, '
            '"answer": null or the option letter}\n'
            "The box is normalised 0 to 1 inside the image you name. Describe only what is visible. "
            "Do not mention coordinates from any annotation.")


def trace_episode(rec, full_path, chain):
    """Build the zoom trace. Returns (turns, crop_images, zoom_abs) or None when it fails."""
    full = Image.open(full_path).convert("RGB")
    images = [full]
    regions = {0: (0.0, 0.0, 1.0, 1.0)}
    turns, zooms_abs = [], []
    for k in range(C.MAX_ZOOMS + 1):
        force = k == C.MAX_ZOOMS
        content = []
        for i, im in enumerate(images):
            content.append({"type": "text", "text": f"Image {i}:"})
            content.append(K.image_part(im))
        content.append({"type": "text", "text": turn_prompt(rec, chain, turns, force)})
        out = parse_json(grok(C.MODEL_TRACE, content, max_tokens=500))
        reasoning = str(out.get("reasoning", "")).strip()
        zoom = out.get("zoom")
        if zoom and not force:
            iid = int(zoom["image_id"])
            box = [float(v) for v in zoom["box"]]
            if iid not in regions or not K.valid_box(box):
                return None
            abs_box = K.to_absolute(regions, iid, box)
            regions[len(images)] = tuple(abs_box)
            images.append(K.crop_pil(full, abs_box))
            zooms_abs.append(abs_box)
            turns.append({"reasoning": reasoning, "zoom": {"image_id": iid, "box": box}})
        else:
            letter = str(out.get("answer") or "").strip()[:1].upper()
            turns.append({"reasoning": reasoning, "zoom": None, "answer": letter})
            return turns, images[1:], zooms_abs
    return None


def judge(rec, images, turns):
    content = []
    for i, im in enumerate(images):
        content.append({"type": "text", "text": f"Image {i}:"})
        content.append(K.image_part(im))
    prompt = (f"Question:\n{rec['question_text']}\nCorrect answer: ({rec['answer']}).\n\n"
              f"Proposed reasoning turns:\n{json.dumps(turns, ensure_ascii=False)}\n\n"
              "Check the images. Pass only if every visual claim is true for the images, the zooms "
              "look at the relevant part of the board, and the reasoning reaches the correct answer. "
              'Return only JSON: {"pass": true or false, "reason": "short reason"}')
    content.append({"type": "text", "text": prompt})
    out = parse_json(grok(C.MODEL_JUDGE, content, max_tokens=200, temperature=0))
    return bool(out.get("pass"))


def process(rec):
    """Full pipeline for one training question. Returns the kept record or None."""
    full_path = ensure_image(rec)
    chains = make_chains(rec, rec["_all_boxes"])
    chain_type = select_chain(rec, chains)
    chain = chains[chain_type]
    ep = trace_episode(rec, full_path, chain)
    if ep is None:
        return None
    turns, crops, zooms_abs = ep
    if turns[-1]["answer"] != rec["answer"]:
        return None
    if rec["tier"] != "easy" and not K.hit(zooms_abs, rec["relevant"]):
        return None
    if not judge(rec, [K.thumb(Image.open(full_path), C.GROK_SIDE)] + crops, turns):
        return None

    crop_dir = os.path.join(C.CROP_DIR, rec["id"])
    os.makedirs(crop_dir, exist_ok=True)
    images = [rel(full_path)]
    for k, im in enumerate(crops, start=1):
        p = os.path.join(crop_dir, f"{k}.jpg")
        im.convert("RGB").save(p, "JPEG", quality=92)
        images.append(rel(p))
    return {
        **{k: v for k, v in rec.items() if not k.startswith("_")},
        "chain_type": chain_type,
        "chain": chain,
        "images": images,
        "turns": turns,
        "zoom_hit": K.hit(zooms_abs, rec["relevant"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rng = random.Random(C.SEED)

    train_items = load_split("train")
    val_items = load_split("val")

    # Hard first: it has the fewest valid images, so it gets first pick.
    val_used, val = set(), []
    counts = dict(zip(C.TIERS, C.VAL_COUNTS))
    for tier in ["hard", "medium", "easy"]:
        for _ in range(counts[tier]):
            val.append(make_item(tier, val_items, rng, val_used))

    if args.dry_run:
        print("validation mix:", Counter(r["tier"] for r in val))
        for tier in C.TIERS:
            ex = next(r for r in val if r["tier"] == tier)
            print(f"\n[{tier}] answer={ex['answer']} relevant_boxes={len(ex['relevant'])}\n{ex['question_text']}")
        return

    os.makedirs(C.DATA_DIR, exist_ok=True)
    with open(C.VAL_FILE, "w") as f:
        for r in val:
            path = ensure_image(r)
            f.write(json.dumps({**r, "images": [rel(path)], "turns": None}) + "\n")
    print("wrote", C.VAL_FILE, Counter(r["tier"] for r in val), flush=True)

    all_boxes_by_file = {it["file"]: it["boxes"] for it in train_items}
    train_used, kept = set(), []
    for tier in ["hard", "medium", "easy"]:
        ok, tries = 0, 0
        while ok < C.TRAIN_PER_TIER and tries < 600:
            batch = []
            for _ in range(C.WORKERS * 2):
                try:
                    rec = make_item(tier, train_items, rng, train_used)
                except RuntimeError as e:
                    print("stop:", e, flush=True)
                    break
                rec["_all_boxes"] = all_boxes_by_file[rec["file"]]
                batch.append(rec)
            if not batch:
                break
            tries += len(batch)
            with ThreadPoolExecutor(max_workers=C.WORKERS) as pool:
                results = list(pool.map(lambda r: _safe(r), batch))
            for res in results:
                if res is not None and ok < C.TRAIN_PER_TIER:
                    kept.append(res)
                    ok += 1
            print(f"{tier}: kept {ok}/{C.TRAIN_PER_TIER} after {tries} candidates", flush=True)

    with open(C.SFT_FILE, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", C.SFT_FILE, Counter(r["tier"] for r in kept), flush=True)


def _safe(rec):
    try:
        return process(rec)
    except (json.JSONDecodeError, KeyError, IndexError, ValueError, TypeError, urllib.error.URLError) as e:
        print("reject:", type(e).__name__, str(e)[:120], flush=True)
        return None


if __name__ == "__main__":
    main()
