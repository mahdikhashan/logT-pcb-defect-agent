"""The LogT data engine (arXiv:2611.19200, Section 3) on PCB boards.

One model (C.MODEL) plays every large-model role of the paper. Steps for one board:
  1. question    one random box, or a pair, gives two candidate QA pairs; a rule-based format filter
  2. judge       the QA quality judge runs twice, the second time with the order reversed; a pair is
                 kept only when both runs select it
  3. difficulty  average@8: the untrained student answers 8 times without tools (temperature 0.8).
                 All correct = easy question = direct answer, no zoom
  4. caption     describes the plain image for the chain generator
  5. chains      question + caption -> one multi-hop and one exhaustive chain. No boxes, no labels
  6. selector    full image + question + both chains -> the more appropriate chain
  7. trace       follows the chosen chain turn by turn; each zoom returns a crop
As in the paper, nothing filters the finished traces. `answer_match` and `zoom_hit` are only recorded.

  python3 build_data.py              # build, or continue after a stop
  python3 build_data.py --check      # first: do images and box coordinates work?
  python3 build_data.py --limit 3    # only the first 3 boards
  python3 build_data.py --report     # counts for the traces built so far
"""
import argparse
import io
import json
import os
import random
import shutil
import subprocess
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
import nvidia as N
import prompts as P
from progress import Progress

QA_TYPES = ("perception_single", "perception_multi", "counting", "ocr", "reasoning")
WORK_DIR = os.path.join(C.DATA_DIR, "work")
student_lock = threading.Lock()


# ---- Dataset -------------------------------------------------------------------

def download(url, path):
    """Fetch once. Never leaves a half-written file behind."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "dataset-builder/1.0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        if path.endswith(".jpg"):
            Image.open(io.BytesIO(data)).load()         # raises on a broken download
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return path


def load_split(split):
    """One item per image: file name, size and every defect box, normalised to 0..1."""
    path = download(f"{C.HF_BASE}/annotations/instances_{split}.json",
                    os.path.join(C.DATA_DIR, f"instances_{split}.json"))
    d = json.load(open(path))
    cats = {c["id"]: c["name"].replace("_", " ") for c in d["categories"]}
    items = {i["id"]: {"split": split, "file": i["file_name"], "size": [i["width"], i["height"]],
                       "boxes": []} for i in d["images"]}
    for a in d["annotations"]:
        it = items[a["image_id"]]
        (W, H), (x, y, w, h) = it["size"], a["bbox"]
        it["boxes"].append({"cls": cats[a["category_id"]],
                            "box": [round(x / W, 4), round(y / H, 4),
                                    round((x + w) / W, 4), round((y + h) / H, 4)]})
    return list(items.values())


def rel(path):
    return os.path.relpath(path, C.ROOT)


def board_path(item):
    return download(f"{C.HF_BASE}/{item['split']}/{item['file']}",
                    os.path.join(C.IMG_DIR, item["split"], item["file"]))


# ---- 1. Question: object-oriented QA synthesis (Section 3.1, Figure 7) ------------

def pick_objects(item, draw):
    """Drop boxes above 1% of the image, then take one random box or a random pair."""
    rng = random.Random(f"{C.SEED}-{item['file']}-{draw}")
    small = [b for b in item["boxes"]
             if (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) <= C.MAX_BOX_AREA]
    if not small:
        return None
    n = 2 if len(small) >= 2 and rng.random() < C.PAIR_SHARE else 1
    return rng.sample(small, n)


def around(box):
    """The contextual region: several times larger than the box."""
    (x0, y0, x1, y1), k = box, C.CONTEXT_SCALE / 2
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    return [max(0, cx - w * k), max(0, cy - h * k), min(1, cx + w * k), min(1, cy + h * k)]


def marked(full, red, blue=()):
    im = full.copy()
    W, H = im.size
    dr, line = ImageDraw.Draw(im), max(3, max(W, H) // 400)
    for boxes, color in ((blue, (0, 0, 255)), (red, (255, 0, 0))):
        for x0, y0, x1, y1 in boxes:    # drawn just outside the box, so it never hides the object
            dr.rectangle([x0 * W - line, y0 * H - line, x1 * W + line, y1 * H + line],
                         outline=color, width=line)
    return im


def object_parts(full, red_full, objs):
    """Contextual crop and focused crop of every target object."""
    parts = []
    for k, o in enumerate(objs, 1):
        parts += [N.text(f"Object {k} ({o['cls']}), larger crop around it:"),
                  N.image(K.crop_pil(red_full, around(o["box"]))),
                  N.text(f"Object {k} ({o['cls']}), crop of exactly its box:"),
                  N.image(K.crop_pil(full, o["box"]))]
    return parts


def format_ok(qa):
    """The rule-based filter: output format only."""
    q, a = qa.get("question"), str(qa.get("answer", "")).strip()
    return (qa.get("valid") is True and qa.get("type") in QA_TYPES and isinstance(q, str)
            and q.strip().endswith("?") and 0 < len(a.split()) <= 8)


def generate_qas(item, full, objs, tell):
    boxes = [o["box"] for o in objs]
    red = marked(full, boxes)
    W, H = full.size
    notes = "; ".join(f"red box {k}: {o['cls']}, [{int(o['box'][0] * W)}, {int(o['box'][1] * H)}, "
                      f"{int(o['box'][2] * W)}, {int(o['box'][3] * H)}]" for k, o in enumerate(objs, 1))
    user = ([N.text("Input image:"), N.image(marked(full, boxes, [around(b) for b in boxes]))]
            + object_parts(full, red, objs)
            + [N.text(f"Annotations. Input image size: {W}x{H}. Bounding boxes in pixels: {notes}.")])
    msgs = [{"role": "system", "content": P.QA_SYSTEM + P.QA_RULES_OURS + P.QA_EXAMPLES_OURS + "\n" + P.DOMAIN},
            {"role": "user", "content": user}]
    out = []
    for k in range(2):                                      # two candidate QA pairs
        tell("question", f"candidate {k + 1}/2")
        qa = N.parse_json(N.chat(msgs, temperature=0.8))
        if isinstance(qa, dict) and format_ok(qa):
            out.append({"type": qa["type"], "question": qa["question"].strip(),
                        "answer": str(qa["answer"]).strip().rstrip(".")})
    return out


# ---- 2. QA quality judge -------------------------------------------------------------

def judge_qas(full, objs, qas, tell):
    """Both runs must select the same pair; otherwise the candidates are discarded."""
    images = [N.text("Full image:"), N.image(full)] + object_parts(full, full, objs)
    picks = []
    for run, order in enumerate((list(range(len(qas))), list(reversed(range(len(qas)))))):
        tell("judge", f"run {run + 1}/2")
        pairs = "\n".join(f"Pair {n}: Q: {qas[i]['question']} A: {qas[i]['answer']}"
                          for n, i in enumerate(order, 1))
        out = N.ask([{"role": "system", "content": P.JUDGE_SYSTEM_OURS + "\n" + P.DOMAIN},
                     {"role": "user", "content": images + [N.text(pairs)]}],
                    lambda o: "selected" in o and (o["selected"] is None or
                                                   1 <= int(o["selected"]) <= len(order)))
        if out is None or out["selected"] is None:
            return None
        picks.append(order[int(out["selected"]) - 1])
    return qas[picks[0]] if picks[0] == picks[1] else None


# ---- 3. Difficulty: average@8 of the untrained student, without tools ------------------

def student_up():
    try:
        with urllib.request.urlopen(f"{C.STUDENT_URL}/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def start_student():
    """Run the untrained student with llama-server. Returns the process, or None if one is running."""
    if student_up():
        return None
    if not shutil.which("llama-server"):
        raise SystemExit("The difficulty check needs llama-server: brew install llama.cpp")
    port = C.STUDENT_URL.rsplit(":", 1)[1]
    print(f"Starting the student {C.STUDENT_GGUF}. The first start downloads 3.4 GB.", flush=True)
    log_path = os.path.join(C.DATA_DIR, "student.log")
    proc = subprocess.Popen(["llama-server", "-hf", C.STUDENT_GGUF, "--port", port, "-c", "4096",
                             "-np", "1", "-ngl", "99"], stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while not student_up():
        if proc.poll() is not None:
            raise SystemExit(f"llama-server stopped. See {rel(log_path)}")
        print(f"\r  loading the student, {int(time.time() - t0)} s", end="", flush=True)
        time.sleep(2)
    print("\n  student ready", flush=True)
    return proc


def student_answer(image_part, question):
    body = json.dumps({"messages": [{"role": "user", "content": [
        image_part, N.text(question + "\n" + P.STUDENT_PLAIN_OURS)]}],
        "temperature": 0.8, "max_tokens": 60, "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"{C.STUDENT_URL}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


def is_easy(full, qa, tell):
    """average@8 = 1. One wrong answer already settles it, so the rest is skipped."""
    part = N.image(K.thumb(full, C.MODEL_SIDE))
    tell("difficulty", "in line")
    with student_lock:
        for k in range(C.EASY_SAMPLES):
            if N.stop.is_set():
                raise N.AccountError("stopped")
            tell("difficulty", f"sample {k + 1}/{C.EASY_SAMPLES}")
            try:
                reply = student_answer(part, qa["question"])
            except OSError as e:
                raise N.ServiceError(f"student model: {e!r}")
            if not K.same_answer(reply, qa["answer"], loose=True):
                return False
    return True


# ---- 4 to 6. Caption, logic chains, selector (Section 3.2) -------------------------------

def chain_ok(chain):
    """Numbered steps "<noun phrase> (k)", where k names an image that exists by then."""
    if not isinstance(chain, list) or not 1 <= len(chain) <= C.MAX_ZOOMS:
        return False
    for n, step in enumerate(chain):
        head, _, tag = str(step).rstrip().rstrip(")").rpartition("(")
        if not head.strip() or not tag.isdigit() or int(tag) > n:
            return False
    return True


def make_chains(question, caption):
    return N.ask([{"role": "system", "content": P.CHAIN_SYSTEM_OURS},
                  {"role": "user", "content": f"Question: {question}\n\nImage caption: {caption}"}],
                 lambda o: chain_ok(o["multi_hop"]) and chain_ok(o["exhaustive"]), temperature=0.4)


def numbered(chain):
    return "\n".join(f"{n}. {s}" for n, s in enumerate(chain, 1))


def select_chain(full, question, chains):
    out = N.ask([{"role": "system", "content": P.SELECT_SYSTEM_OURS},
                 {"role": "user", "content": [N.text("Full image:"), N.image(full), N.text(
                     f"Question: {question}\n\nmulti_hop:\n{numbered(chains['multi_hop'])}\n\n"
                     f"exhaustive:\n{numbered(chains['exhaustive'])}")]}],
                lambda o: o["choice"] in ("multi_hop", "exhaustive"))
    return out and out["choice"]


# ---- 7. Reasoning trace (Figure 8) ----------------------------------------------------------

def box_rule():
    if C.BOX_UNITS == "pixel":
        return ("bbox is in pixels of the image you name, measured from its top-left corner. "
                "The size of every image is given with it.")
    return ("bbox uses relative coordinates from 0 to 1000 inside the image you name: (0, 0) is its "
            "top-left corner and (1000, 1000) its bottom-right corner.")


def trace_system(easy):
    ex = (("[1500, 0, 2900, 1100]", "[0, 1200, 1500, 2400]") if C.BOX_UNITS == "pixel"
          else ("[520, 0, 1000, 450]", "[0, 500, 520, 1000]"))
    rules = P.TRACE_RULES_OURS.replace("@@BOX_RULE@@", box_rule())
    shots = P.TRACE_EXAMPLES_OURS.replace("@@EX1@@", ex[0]).replace("@@EX2@@", ex[1])
    return P.TRACE_SYSTEM + rules + shots + "\n" + P.DOMAIN + ("\n" + P.TRACE_DIRECT_OURS if easy else "")


def to_unit(bbox, size):
    W, H = size if C.BOX_UNITS == "pixel" else (1000, 1000)
    x0, y0, x1, y1 = (float(v) for v in bbox)
    return [round(min(max(v, 0), 1), 4) for v in (x0 / W, y0 / H, x1 / W, y1 / H)]


def make_trace(full, objs, question, chain, tell):
    """Returns (turns, crops, zoom boxes on the board), or None when a turn never parses."""
    sizes, regions, crops, zooms, turns = [full.size], {0: (0.0, 0.0, 1.0, 1.0)}, [], [], []
    boxes = [o["box"] for o in objs]
    user = [N.text(f"Image 0, size {full.size[0]}x{full.size[1]}:"), N.image(marked(full, boxes))]
    for k, b in enumerate(boxes, 1):
        user += [N.text(f"Annotation, crop of ground-truth region {k}:"), N.image(K.crop_pil(full, b))]
    user.append(N.text(f"Question: {question}" + (f"\n\nLogic chain:\n{numbered(chain)}" if chain else "")))
    msgs = [{"role": "system", "content": trace_system(easy=not chain)}, {"role": "user", "content": user}]

    def turn_ok(o):
        if not str(o["reasoning"]).strip():
            return False
        z = o.get("zoom_in")
        if z:
            iid = int(z["image_id"])
            return (bool(chain) and len(zooms) < C.MAX_ZOOMS and iid in regions
                    and K.valid_box(to_unit(z["bbox"], sizes[iid])))
        return 0 < len(str(o["answer"]).split()) <= 8

    while True:
        tell("trace", f"turn {len(turns) + 1}")
        out = N.ask(msgs, turn_ok)
        if out is None:
            return None
        reasoning = str(out["reasoning"]).strip()
        msgs.append({"role": "assistant", "content": json.dumps(out, ensure_ascii=False)})
        if not out.get("zoom_in"):
            turns.append({"reasoning": reasoning, "zoom": None, "answer": str(out["answer"]).strip().rstrip(".")})
            return turns, crops, zooms
        iid = int(out["zoom_in"]["image_id"])
        box = to_unit(out["zoom_in"]["bbox"], sizes[iid])
        where = K.to_absolute(regions, iid, box)
        crop, new = K.crop_pil(full, where), len(crops) + 1
        regions[new] = tuple(where)
        sizes.append(crop.size)
        crops.append(crop)
        zooms.append(where)
        turns.append({"reasoning": reasoning, "zoom": {"image_id": iid, "box": box}})
        last = " You have used all zoom_in calls. Give the final answer now." if new == C.MAX_ZOOMS else ""
        msgs.append({"role": "user", "content": [
            N.text(f"Image {new}, size {crop.size[0]}x{crop.size[1]}, the crop from your zoom_in call:"),
            N.image(crop), N.text("Continue with the next turn." + last)]})


# ---- One board, all steps. The state is saved after each step, so a stopped run continues. ------

def state_path(item):
    return os.path.join(WORK_DIR, f"{item['split']}_{os.path.splitext(item['file'])[0]}.json")


def load_state(item):
    try:
        return json.load(open(state_path(item)))
    except (OSError, ValueError):
        return {"draw": 0, "log": []}


def save_state(item, st):
    tmp = state_path(item) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, ensure_ascii=False)
    os.replace(tmp, state_path(item))


def run_board(item, tell):
    """Draws new objects until a QA pair passes, at most C.MAX_DRAWS times. Returns the record or None."""
    st = load_state(item)
    full = Image.open(board_path(item)).convert("RGB")

    def again(why):
        st["log"].append(why)
        for k in ("cands", "qa", "easy", "caption", "chains", "choice"):
            if k != "caption":                  # the caption belongs to the image, not the question
                st.pop(k, None)
        st["draw"] += 1
        save_state(item, st)

    while st["draw"] < C.MAX_DRAWS:
        objs = pick_objects(item, st["draw"])
        if not objs:
            return None
        if "cands" not in st:
            st["cands"] = generate_qas(item, full, objs, tell)
            save_state(item, st)
        if not st["cands"]:
            again("no candidate in the right format")
            continue
        if "qa" not in st:
            st["qa"] = judge_qas(full, objs, st["cands"], tell)
            save_state(item, st)
        qa = st["qa"]
        if not qa:
            again("judge rejected the candidates")
            continue
        if "easy" not in st:
            st["easy"] = is_easy(full, qa, tell)
            save_state(item, st)
        chain = None
        if not st["easy"]:
            if "caption" not in st:
                tell("caption")
                st["caption"] = N.chat([{"role": "user", "content": [N.image(full), N.text(P.CAPTION_OURS)]}])
                save_state(item, st)
            if not st.get("chains"):
                tell("chains")
                st["chains"] = make_chains(qa["question"], st["caption"])
                save_state(item, st)
            if not st["chains"]:
                again("no chains in the right format")
                continue
            if not st.get("choice"):
                tell("selector")
                st["choice"] = select_chain(full, qa["question"], st["chains"])
                save_state(item, st)
            if not st["choice"]:
                again("the selector gave no valid choice")
                continue
            chain = st["chains"][st["choice"]]
        made = make_trace(full, objs, qa["question"], chain, tell)
        if not made:
            again("a trace turn was never in the right format")
            continue
        st["record"] = make_record(item, objs, st, qa, chain, *made)
        save_state(item, st)
        return st["record"]
    return None


def make_record(item, objs, st, qa, chain, turns, crops, zooms):
    rid = f"{item['split']}_{os.path.splitext(item['file'])[0]}"
    folder = os.path.join(C.CROP_DIR, rid)
    shutil.rmtree(folder, ignore_errors=True)
    images = [rel(board_path(item))]
    for k, im in enumerate(crops, 1):
        os.makedirs(folder, exist_ok=True)
        p = os.path.join(folder, f"{k}.jpg")
        im.save(p, "JPEG", quality=95)
        images.append(rel(p))
    boxes = [o["box"] for o in objs]
    return {"id": rid, "tier": qa["type"], "split": item["split"], "file": item["file"],
            "question_text": qa["question"], "answer": qa["answer"], "relevant": boxes,
            "defect": objs[0]["cls"], "easy": st["easy"], "caption": st.get("caption"),
            "chains": st.get("chains"), "chain_type": st.get("choice") if chain else "direct",
            "chain": chain, "images": images, "turns": turns,
            "answer_match": K.same_answer(turns[-1]["answer"], qa["answer"], loose=True),
            "zoom_hit": K.hit(zooms, boxes), "model": C.MODEL}


# ---- Run --------------------------------------------------------------------------------------------

def write_dataset(items):
    """Collect every finished board, in board order, into the SFT file."""
    rows = [st["record"] for st in map(load_state, items) if st.get("record")]
    if rows:
        tmp = f"{C.SFT_FILE}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.replace(tmp, C.SFT_FILE)
    return rows


def report(rows):
    n = len(rows)
    if not n:
        print("No finished traces yet.")
        return
    zooms = [sum(t["zoom"] is not None for t in r["turns"]) for r in rows]
    tools = [r for r in rows if r["chain"]]
    print(f"\nFinished traces: {n}")
    print("  question types:", dict(Counter(r["tier"] for r in rows)))
    print("  strategy:", dict(Counter(r["chain_type"] for r in rows)))
    print("  zooms per trace:", dict(sorted(Counter(zooms).items())))
    print(f"  final answer equals the QA answer: {sum(r['answer_match'] for r in rows)}/{n}")
    if tools:
        print(f"  a zoom covers the target (IoG >= {C.IOG_THRESH}): {sum(r['zoom_hit'] for r in tools)}/{len(tools)}")


def check_paths():
    """Never mix with, or overwrite, traces from the earlier pipeline."""
    if os.path.exists(C.SFT_FILE):
        first = open(C.SFT_FILE).readline()
        if first.strip() and "model" not in json.loads(first):
            raise SystemExit(f"{rel(C.SFT_FILE)} holds traces from the old pipeline. Move it away first.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=C.THREADS, help="boards worked on at once in this process")
    ap.add_argument("--shard", type=int, default=0, help="which part of the boards this process builds")
    ap.add_argument("--shards", type=int, default=1, help="how many processes share the boards")
    ap.add_argument("--limit", type=int, default=None, help="only the first N boards")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--check", action="store_true", help="test image calls and box coordinates, build nothing")
    args = ap.parse_args()
    check_paths()
    os.makedirs(WORK_DIR, exist_ok=True)
    names = open(C.BOARDS_FILE).read().split()
    by_name = {it["file"]: it for it in load_split("train")}
    boards = [by_name[n] for n in names]
    if args.check:
        check_api(boards)
        return
    if args.report:
        report(write_dataset(boards))
        return
    download(C.VAL_URL, C.VAL_FILE)
    mine = boards[:args.limit][args.shard::args.shards]
    todo = [it for it in mine if not load_state(it).get("record")]
    for it in todo:                                     # a new run gives failed boards new draws
        st = load_state(it)
        if st["draw"] >= C.MAX_DRAWS:
            os.remove(state_path(it))
    print(f"{len(mine)} boards, {len(mine) - len(todo)} already done. Model {C.MODEL}, "
          f"at most {C.RPM} requests per minute.", flush=True)
    if todo:
        N.api_key()
        proc = start_student()
        try:
            with Progress(len(mine), len(mine) - len(todo), N.usage) as bar:
                run_all(todo, args.threads, bar)
        finally:
            if proc:
                proc.terminate()
    report(write_dataset(boards))
    left = sum(not load_state(it).get("record") for it in mine)
    print(f"\n{left} boards are not finished. Run the same command again to continue them." if left
          else f"\nDone: {rel(C.SFT_FILE)}")


def check_api(items):
    """Not part of the data engine: do images work, and which box units does the model really write?"""
    N.api_key()
    C.API_TRIES = 1                     # a check answers at once; only the build waits through outages
    errors = {"pixel": [], "1000": []}
    print("Testing 3 images, up to a minute each ...", flush=True)
    for it in items[:3]:
        full = Image.open(board_path(it)).convert("RGB")
        W, H = full.size
        true = around(it["boxes"][0]["box"])
        try:
            out = N.ask([{"role": "user", "content": [
                N.text(f"Image 0, size {W}x{H}:"), N.image(marked(full, [true])),
                N.text(f"Give the bounding box of the red rectangle. {box_rule()} "
                       'Return only JSON: {"bbox": [x0, y0, x1, y1]}')]}], lambda o: len(o["bbox"]) == 4)
        except (N.ServiceError, N.AccountError) as e:
            raise SystemExit(f"Image calls do not work right now: {e}")
        if not out:
            raise SystemExit("The model did not return a box.")
        for unit, (w, h) in (("pixel", (W, H)), ("1000", (1000, 1000))):
            got = [float(v) / n for v, n in zip(out["bbox"], (w, h, w, h))]
            errors[unit].append(max(abs(a - b) for a, b in zip(got, true)))
        print(f"{it['file']}: model {out['bbox']}, true pixels {[round(v * n) for v, n in zip(true, (W, H, W, H))]}")
    worst = {u: max(e) for u, e in errors.items()}
    best = min(worst, key=worst.get)
    print(f"Largest error, as a share of the image: {', '.join(f'{u} {e:.3f}' for u, e in worst.items())}")
    if worst[C.BOX_UNITS] <= 0.03:
        print(f"OK: images work and BOX_UNITS = {C.BOX_UNITS!r} is right.")
    else:
        raise SystemExit(f"Do not build yet: BOX_UNITS = {C.BOX_UNITS!r} does not fit. " + (
            f"Set BOX_UNITS = {best!r} in config.py and check again." if worst[best] <= 0.03
            else "The boxes are off in both units."))


def run_all(todo, threads, bar):
    def work(item):
        name = os.path.splitext(item["file"])[0]
        if N.stop.is_set():
            return
        bar.step(name, "question")
        try:
            rec = run_board(item, lambda step, detail="": bar.step(name, step, detail))
            if rec:
                n = len(rec["turns"]) - 1
                bar.end(name, True, f"{rec['chain_type']}, {n} zoom{'s' * (n != 1)}. Q: {rec['question_text']} "
                                    f"A: {rec['answer']}")
            else:
                bar.end(name, False, "no valid question after all draws")
        except N.AccountError as e:
            bar.end(name, False, f"stopped ({e}); progress is saved")
        except N.ServiceError as e:
            bar.end(name, False, f"service problem ({e}); progress is saved")
        except Exception as e:                          # one broken board must not end the run
            bar.end(name, False, f"error {e!r}; progress is saved")

    ex = ThreadPoolExecutor(max_workers=threads)
    futures = [ex.submit(work, it) for it in todo]
    try:
        for f in futures:
            f.result()
    except KeyboardInterrupt:
        N.stop.set()
        bar.say("Stopping. Open requests finish first; press Ctrl+C again to quit at once.")
        for f in futures:
            f.cancel()
    ex.shutdown(wait=True)


if __name__ == "__main__":
    main()
