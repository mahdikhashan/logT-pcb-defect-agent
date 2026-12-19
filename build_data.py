"""Stage 1, run on the Mac: LogT zoom-method data for PCB defects, built from the paper's prompts.

Stages, each with the paper's prompt (see prompts.py) and our dataset's values:
  1. QA generator (MODEL_QA, image + crops): writes one question and brief answer for the
     defect boxes. Kept only when its answer matches the box-derived answer.
  2. Chains (MODEL_CHAIN): multi-hop and exhaustive chains in the paper's step format.
  3. Selector (MODEL_SELECT): picks one chain.
  4. Trace generator (MODEL_TRACE, image + ground-truth crops): writes one turn at a time;
     zoom calls crop the image and the crop goes back to the model.
  5. Judge (MODEL_JUDGE): checks the finished trace against the image.
A training trace is kept when its final answer matches, it has at most MAX_ZOOMS zooms,
its last zoom contains a defect (IoG >= IOG_THRESH), and the judge passes. A rejected trace is
written again with the reason, up to ATTEMPTS times.

Usage:
  export XAI_API_KEY=your_key
  python 01_make_data.py --dry-run   # question mix only, no downloads or API calls
  python 01_make_data.py             # full run
"""
import argparse
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw

import common as K
import config as C
import prompts as P

lock = threading.Lock()
stop = threading.Event()       # set when the account cannot be used any more


class AccountError(Exception):
    """The API key is invalid or the account has no credit."""

QA_TYPE = {"easy": "perception_single", "medium": "perception_multi", "hard": "counting"}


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
    for attempt in range(5):
        if stop.is_set():
            raise AccountError("stopped")
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code in (401, 402):          # bad key or no credit: every later call fails too
                stop.set()
                raise AccountError(f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}")
            if e.code != 429 and e.code < 500 or attempt == 4:
                raise
        time.sleep(5 * 2 ** attempt)          # rate limit or server error: wait, then try again


def check_account():
    """One tiny request per model, so a bad key or empty account shows up before any real work."""
    for model in sorted({C.MODEL_QA, C.MODEL_CHAIN, C.MODEL_SELECT, C.MODEL_TRACE, C.MODEL_JUDGE}):
        try:
            grok(model, [{"type": "text", "text": "Reply with ok."}], max_tokens=5)
        except (AccountError, urllib.error.URLError, OSError) as e:
            sys.exit(f"API check failed for {model}: {e}")
        print(f"API check: {model} ok", flush=True)


def parse_json(text):
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    return json.loads(m.group(1))


# ---- Dataset -------------------------------------------------------------------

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
            boxes.append({"cls": cats[a["category_id"]],
                          "box": [round(x / W, 4), round(y / H, 4),
                                  round((x + w) / W, 4), round((y + h) / H, 4)]})
        items.append({"split": split, "file": im["file_name"], "size": [W, H], "boxes": boxes})
    return items


def centre(b):
    return ((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2)


def pretty(cls):
    return cls.replace("_", " ")


# ---- Templates: the box-derived answer and the relevant boxes -----------------

def spec_easy(pool, rng):
    """Easy: which defect type is shown, on a board with only one defect class."""
    cands = [it for it in pool if len({b["cls"] for b in it["boxes"]}) == 1]
    it = rng.choice(cands)
    cls = it["boxes"][0]["cls"]
    return it, {"stem": "Which type of defect is visible on this printed circuit board?",
                "options": [pretty(c) for c in C.CLASSES],
                "answer": pretty(cls),
                "relevant": [b["box"] for b in it["boxes"]]}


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
    return it, {"stem": f"Is the topmost {pretty(cls)} defect on the left or right side of the board?",
                "options": ["left", "right"],
                "answer": side,
                "relevant": [top["box"]]}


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
                continue
            cands.append((it, cls, counted, len(same)))
    it, cls, counted, total = rng.choice(cands)
    n = len(counted)
    nums = {n}
    while len(nums) < 4:
        nums.add(rng.randint(0, max(total, 3)))
    return it, {"stem": (f"How many {pretty(cls)} defects lie in the left half and also "
                         f"the upper half of the board?"),
                "options": [str(x) for x in sorted(nums)],
                "answer": str(n),
                "relevant": [b["box"] for b in counted]}


SPECS = {"easy": spec_easy, "medium": spec_medium, "hard": spec_hard}


def make_item(tier, items, rng, used):
    """Pick an unused image. The lock covers choosing and marking, so two tiers never share one."""
    with lock:
        return _make_item(tier, items, rng, used)


def _make_item(tier, items, rng, used):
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
    used.add(it["file"])
    return {
        "id": f"{it['split']}_{os.path.splitext(it['file'])[0]}_{tier}",
        "tier": tier,
        "split": it["split"],
        "file": it["file"],
        "size": it["size"],
        "boxes": it["boxes"],
        "stem": spec["stem"],
        "options": opts,
        "letters": letters,
        "answer_text": spec["answer"],
        "answer": letters[opts.index(spec["answer"])],
        "relevant": spec["relevant"],
        "defect": pretty(next(b["cls"] for b in it["boxes"] if b["box"] == spec["relevant"][0])),
    }


def question_block(stem, options, letters):
    return (stem + "\n" + "\n".join(f"({l}) {o}" for l, o in zip(letters, options)) +
            "\nAnswer with the option's letter from the given choices directly.")


# ---- Images: drawn board, context and focused crops ---------------------------

def draw_regions(full, red_boxes, pad=1.5):
    """Board with red boxes (relevant defects) and blue boxes (wider context)."""
    im = full.copy()
    W, H = im.size
    dr = ImageDraw.Draw(im)
    for x0, y0, x1, y1 in red_boxes:
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        bx0, by0 = max(0, cx - w * pad), max(0, cy - h * pad)
        bx1, by1 = min(1, cx + w * pad), min(1, cy + h * pad)
        dr.rectangle([bx0 * W, by0 * H, bx1 * W, by1 * H], outline=(0, 0, 255), width=max(3, W // 500))
        dr.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline=(255, 0, 0), width=max(3, W // 400))
    return im


def context_crop(full, red_box, pad=1.5):
    x0, y0, x1, y1 = red_box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    return K.crop_pil(full, [max(0, cx - w * pad), max(0, cy - h * pad),
                             min(1, cx + w * pad), min(1, cy + h * pad)])


def focus_crop(full, red_box):
    return K.crop_pil(full, red_box)


def ensure_image(rec):
    path = os.path.join(C.IMG_DIR, rec["split"], rec["file"])
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = http_get(f"{C.HF_BASE}/{rec['split']}/{rec['file']}")
        Image.open(io.BytesIO(data)).load()     # raises on a broken or partial download
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)                   # never leaves a half-written image behind
    return path


def rel(path):
    return os.path.relpath(path, C.ROOT)


def labelled(parts):
    """parts: list of (label, PIL image) -> Grok content with a text label before each image."""
    content = []
    for label, im in parts:
        content.append({"type": "text", "text": label})
        content.append(K.image_part(im))
    return content


# ---- Stage 1: QA generator (paper Figure 7) -----------------------------------

def qa_generate(rec, full):
    """Returns (question, answer) when the generator's answer matches the box-derived answer."""
    W, H = rec["size"][0] * 1, rec["size"][1] * 1
    red = rec["relevant"]
    parts = [("Input image (red boxes: key regions; blue boxes: larger surrounding areas):",
              draw_regions(full, red))]
    for k, box in enumerate(red, start=1):
        parts.append((f"Larger cropped image {k} (includes red box {k}):", context_crop(full, box)))
        parts.append((f"Cropped image {k} (corresponds to red box {k}):", focus_crop(full, box)))
    task = (f"\n## This task\nInput image size: {W}x{H}. "
            f"Red boxes (normalised x0,y0,x1,y1): {json.dumps(red)}.\n"
            f"Annotated defect type in the red boxes: {rec['defect']}.\n"
            f"Question type: {QA_TYPE[rec['tier']]}. Answer options: {', '.join(rec['options'])}.\n"
            f"Keep this condition exactly (same target, same area, same comparison): {rec['stem']}\n"
            "Generate one question and its brief answer. The answer must be exactly what the "
            "boxes show for this question. If the question type does not fit, return valid false.\n"
            'Return only JSON: {"valid": true, "question": "...", "answer": "..."} or {"valid": false}.')
    content = labelled(parts) + [{"type": "text", "text": P.QA_SYSTEM + P.QA_RULES_OURS +
                                  P.QA_EXAMPLES_OURS + task}]
    out = parse_json(grok(C.MODEL_QA, content, max_tokens=300, temperature=0.3))
    if not out.get("valid") or not out.get("question") or not out.get("answer"):
        return None
    got = re.sub(r"[^a-z0-9]", "", str(out["answer"]).lower())
    want = re.sub(r"[^a-z0-9]", "", rec["answer_text"].lower())
    if want not in got and got not in want:
        return None
    return str(out["question"]).strip()


def qa_stage(rec):
    """Generator call for one item; sets question_text. Returns the record or None."""
    full = Image.open(ensure_image(rec)).convert("RGB")
    stem = qa_generate(rec, full)
    if stem is None:
        return None
    rec["question_text"] = question_block(stem, rec["options"], rec["letters"])
    return rec


# ---- Stage 2 and 3: chains and selection --------------------------------------

def facts(all_boxes):
    return "\n".join(f"- {pretty(b['cls'])} box x0,y0,x1,y1 = {b['box']}" for b in all_boxes)


def make_chains(rec):
    prompt = (f"Question about a PCB photo:\n{rec['question_text']}\n\n"
              f"Defects on the board (normalised boxes, origin top-left):\n{facts(rec['boxes'])}\n\n"
              + P.CHAIN_SYSTEM_OURS)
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


# ---- Stage 4: trace generator (paper Figure 8), one turn at a time -------------

def boxes_in(region, boxes):
    """Ground-truth boxes in the coordinates of one image (a region of the board)."""
    x0, y0, x1, y1 = region
    out = []
    for b in boxes:
        c = [(b[0] - x0) / (x1 - x0), (b[1] - y0) / (y1 - y0), (b[2] - x0) / (x1 - x0), (b[3] - y0) / (y1 - y0)]
        if min(c[2], 1) > max(c[0], 0) and min(c[3], 1) > max(c[1], 0):
            out.append([round(min(max(v, 0), 1), 3) for v in c])
    return out


def trace_turn_prompt(rec, chain, turns, force_answer, regions, feedback):
    """Paper Figure 8 input. The correct answer is not given to the generator."""
    steps = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(chain))
    so_far = json.dumps(turns, ensure_ascii=False) if turns else "none yet"
    rule = ("This is your last turn: set zoom to null and give the answer."
            if force_answer else "Set zoom to a region when you need a closer look.")
    return (P.TRACE_SYSTEM + P.TRACE_RULES_OURS +
            f"\n## This task\nInput image size: {rec['size'][0]}x{rec['size'][1]}. "
            "Image 0 is the original board with red boxes for the ground-truth region(s). "
            "The ground-truth crops are shown as annotations.\n"
            "Ground-truth boxes in each image's own coordinates (use them to place zooms, never mention them):\n"
            + "\n".join(f"- image {i}: {boxes_in(r, rec['relevant']) or 'none visible'}" for i, r in regions.items()) + "\n"
            "The last zoom before the answer must contain a ground-truth box completely. Claim only "
            "what the image really shows; if a detail is unclear, say so or zoom, do not invent it.\n"
            + (f"An earlier attempt was rejected for this reason, avoid it: {feedback}\n" if feedback else "") +
            f"Question:\n{rec['question_text']}\n\n"
            f"Logic chain:\n{steps}\n\n"
            f"Turns so far:\n{so_far}\n\n{rule}")


def trace_episode(rec, full, chain, feedback=""):
    """Zoom trace. Returns (turns, crop_images, zoom_abs) or None when it fails."""
    board = draw_regions(full, rec["relevant"])
    gt_crops = [focus_crop(full, b) for b in rec["relevant"][:3]]
    images = [board]
    regions = {0: (0.0, 0.0, 1.0, 1.0)}
    turns, zooms_abs = [], []
    for k in range(C.MAX_ZOOMS + 1):
        force = k == C.MAX_ZOOMS
        parts = [(f"Image {i}:", im) for i, im in enumerate(images)]
        parts += [(f"Annotation, ground-truth crop {j + 1}:", g) for j, g in enumerate(gt_crops)]
        content = labelled(parts) + [{"type": "text", "text": trace_turn_prompt(rec, chain, turns, force, regions, feedback)}]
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


# ---- Stage 5: judge ----------------------------------------------------------

def judge(rec, images, turns):
    parts = [(f"Image {i}:", im) for i, im in enumerate(images)]
    prompt = (f"Question:\n{rec['question_text']}\nCorrect answer: ({rec['answer']}).\n\n"
              f"Proposed reasoning turns:\n{json.dumps(turns, ensure_ascii=False)}\n\n"
              "Check the images. Pass only if every visual claim is true for the images, the zooms "
              "look at the relevant part of the board, and the reasoning reaches the correct answer. "
              'Return only JSON: {"pass": true or false, "reason": "short reason"}')
    out = parse_json(grok(C.MODEL_JUDGE, labelled(parts) + [{"type": "text", "text": prompt}],
                          max_tokens=200, temperature=0))
    return bool(out.get("pass")), str(out.get("reason", ""))


# ---- Full training item -------------------------------------------------------

def process(rec):
    """Stages 1 to 5 for one training question. Returns the kept record or None."""
    if all(qa_stage(rec) is None for _ in range(C.ATTEMPTS)):
        return dropped(rec, "question does not match the label")
    full = Image.open(ensure_image(rec)).convert("RGB")
    board = draw_regions(full, rec["relevant"])
    chains = make_chains(rec)
    chain_type = select_chain(rec, chains)
    chain, why = chains[chain_type], ""
    for attempt in range(C.ATTEMPTS):           # a rejected trace is written again with the reason
        try:
            ep = trace_episode(rec, full, chain, why)
        except (json.JSONDecodeError, AttributeError, KeyError, TypeError, ValueError):
            ep = None
        if ep is None:
            why = "a reply was not valid JSON or had an invalid zoom box"
            continue
        turns, crops, zooms_abs = ep
        hit = K.hit(zooms_abs[-1:], rec["relevant"])
        if turns[-1]["answer"] != rec["answer"]:
            why = "the final answer was wrong; look at the defects again"
        elif not hit:
            why = "the last zoom did not contain the defect"
        else:
            passed, why = judge(rec, [board] + crops, turns)
            if passed:
                break
    else:
        return dropped(rec, why)

    crop_dir = os.path.join(C.CROP_DIR, rec["id"])
    os.makedirs(crop_dir, exist_ok=True)
    images = [rel(ensure_image(rec))]
    for k, im in enumerate(crops, start=1):
        p = os.path.join(crop_dir, f"{k}.jpg")
        im.convert("RGB").save(p, "JPEG", quality=92)
        images.append(rel(p))
    return {**strip(rec), "chain_type": chain_type, "chain": chain, "images": images,
            "turns": turns, "zoom_hit": hit, "attempts": attempt + 1}


def dropped(rec, why):
    print(f"dropped {rec['id']}: {why[:200]}", flush=True)


def strip(rec):
    return {k: v for k, v in rec.items() if k not in ("boxes", "size", "letters")} | {
        "letters": rec["letters"]}


def fill(tier, items, n, rng, used, fn, workers, keep=None):
    """Collect n accepted records for a tier, running fn over candidates in parallel batches."""
    out, tries = [], 0
    while len(out) < n and tries < 800 and not stop.is_set():
        batch = []
        for _ in range(workers * 2):
            try:
                batch.append(make_item(tier, items, rng, used))
            except RuntimeError as e:
                print("stop:", e, flush=True)
                break
        if not batch:
            break
        tries += len(batch)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda r: safe(fn, r), batch))
        for res in results:
            if res is not None and len(out) < n:
                out.append(res)
                if keep:
                    keep(res)
        print(f"{tier}: {len(out)}/{n} after {tries} candidates", flush=True)
    return out


def safe(fn, rec):
    try:
        return fn(rec)
    except AccountError as e:
        print("ACCOUNT PROBLEM, stopping:", e, flush=True)
        return None
    except (json.JSONDecodeError, KeyError, IndexError, ValueError, TypeError,
            urllib.error.URLError, OSError) as e:
        print("reject:", type(e).__name__, str(e)[:120], flush=True)
        return None


def existing_train_files():
    """Image file names that already have a kept trace, from every sft_train*.jsonl file."""
    import glob
    names = set()
    for p in glob.glob(os.path.join(C.DATA_DIR, "sft_train*.jsonl")):
        for line in open(p):
            names.add(json.loads(line)["file"])
    print(f"excluding {len(names)} images that already have traces", flush=True)
    return names


def merge_shards():
    """Concatenate data/sft_train.shard*.jsonl into data/sft_train.jsonl."""
    import glob
    parts = sorted(glob.glob(os.path.join(C.DATA_DIR, "sft_train.*.jsonl")))
    seen, rows = set(), []
    for p in parts:
        for line in open(p):
            rec = json.loads(line)
            if rec["file"] in seen:     # one trace per image: never add a second one
                continue
            seen.add(rec["file"])
            rows.append(line)
    with open(C.SFT_FILE, "w") as f:
        f.writelines(rows)
    print(f"merged {len(parts)} files into {C.SFT_FILE}: {len(rows)} unique traces", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage", choices=["val", "train", "merge", "check"], default="val",
                    help="val: validation set. train: one shard of traces. merge: join shards.")
    ap.add_argument("--shard", type=int, default=0, help="which shard this process builds")
    ap.add_argument("--shards", type=int, default=4, help="how many parallel pipelines")
    ap.add_argument("--start", type=int, default=None, help="first training image index (inclusive)")
    ap.add_argument("--end", type=int, default=None, help="last training image index (exclusive)")
    args = ap.parse_args()
    if args.stage == "merge":
        merge_shards()
        return
    rng = random.Random(C.SEED)
    train_items = load_split("train")
    val_items = load_split("val")
    counts = dict(zip(C.TIERS, C.VAL_COUNTS))

    if args.stage == "check":
        # Test the key, and count the images in the range that can still give a question.
        used = existing_train_files() | {json.loads(x)["file"] for x in open(C.VAL_FILE)}
        pool = [it for it in train_items[args.start or 0:args.end] if it["file"] not in used]
        print(f"unused images in this range: {len(pool)}", flush=True)
        for tier in C.TIERS:
            marked = set()
            try:
                while True:
                    make_item(tier, pool, random.Random(0), marked)
            except RuntimeError:
                print(f"  usable for {tier}: {len(marked)}", flush=True)
        check_account()
        return

    if args.dry_run:
        used, val = set(), []
        for tier in ["hard", "medium", "easy"]:
            for _ in range(counts[tier]):
                val.append(make_item(tier, val_items, rng, used))
        print("validation mix (before QA check):", Counter(r["tier"] for r in val))
        for tier in C.TIERS:
            ex = next(r for r in val if r["tier"] == tier)
            print(f"\n[{tier}] answer={ex['answer']} ({ex['answer_text']})\n"
                  f"{question_block(ex['stem'], ex['options'], ex['letters'])}")
        return

    os.makedirs(C.DATA_DIR, exist_ok=True)
    workers = C.WORKERS

    def run_tiers(items, n_per_tier, fn, used, seed_offset, keep=None):
        """All three tiers at once. Each tier has its own RNG; the used-image set is shared."""
        def job(i, tier):
            return fill(tier, items, n_per_tier[tier], random.Random(C.SEED + seed_offset + i),
                        used, fn, workers, keep)
        with ThreadPoolExecutor(max_workers=len(C.TIERS)) as ex:
            futures = [ex.submit(job, i, t) for i, t in enumerate(C.TIERS)]
            return [r for f in futures for r in f.result()]

    if args.stage == "val":
        # Validation: QA generator only (no traces), all tiers in parallel.
        val_used = set()
        val = run_tiers(val_items, counts, qa_stage, val_used, seed_offset=0)
        with open(C.VAL_FILE, "w") as f:
            for r in val:
                f.write(json.dumps({**strip(r), "images": [rel(ensure_image(r))], "turns": None}) + "\n")
        print("wrote", C.VAL_FILE, Counter(r["tier"] for r in val), flush=True)

    if args.stage == "train":
        # One shard: every shards-th training image, its own used-image set, its own output.
        if args.start is None:
            pool = list(enumerate(train_items))
            tag = "shard"
        else:
            end = args.end if args.end is not None else len(train_items)
            pool = list(enumerate(train_items))[args.start:end]
            tag = f"r{args.start}-{end}.shard"
        shard_items = [it for i, it in pool if (i % args.shards) == args.shard]
        per_tier = {t: -(-C.TRAIN_PER_TIER // args.shards) for t in C.TIERS}   # ceil(100/shards)
        used = existing_train_files()   # never reuse an image that already has a kept trace
        free = sum(it["file"] not in used for it in shard_items)
        print(f"shard {args.shard}: {free} of {len(shard_items)} images are unused", flush=True)
        if not free:
            sys.exit("No unused images in this range: nothing to do")
        check_account()
        out = os.path.join(C.DATA_DIR, f"sft_train.{tag}{args.shard}.jsonl")

        def keep(rec):      # append at once: stopping early or rerunning a range loses nothing
            with lock, open(out, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        kept = run_tiers(shard_items, per_tier, process, used, 100 + 10 * args.shard, keep)
        print("STOPPED EARLY" if stop.is_set() else "FINISHED", out, "new traces:",
              len(kept), dict(Counter(r["tier"] for r in kept)), flush=True)


if __name__ == "__main__":
    main()
