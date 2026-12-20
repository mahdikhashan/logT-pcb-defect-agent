"""Zoom geometry, parsing and rendering shared by data generation, training and inference.

Coordinates:
- A zoom names an image id and a box [x0, y0, x1, y1], normalised 0..1 inside that image.
- Image 0 is the full board. Each zoom creates a new image whose region is known in
  full-image coordinates, so every crop maps back to the board.
"""
import re

from PIL import Image

import config as C

ZOOM_RE = re.compile(
    r'<zoom image="(\d+)">\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*</zoom>')
ANSWER_RE = re.compile(r"Answer:[ \t]*(.+)")


def parse_zoom(text):
    """All zoom calls in a model reply, as (image_id, box)."""
    return [(int(m[0]), [float(v) for v in m[1:]]) for m in ZOOM_RE.findall(text)]


def parse_answer(text):
    """The text after the last "Answer:", or None."""
    found = ANSWER_RE.findall(text)
    return found[-1].strip() if found else None


def _words(s):
    s = re.sub(r"[^a-z0-9.%/+-]+", " ", str(s).lower())
    words = [w.strip(".-") for w in s.split()]
    num = dict(zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11))))
    return [num.get(w, w) for w in words if w and w not in ("a", "an", "the", "is", "it")]


def same_answer(pred, gold, loose=False):
    """Does a predicted answer match? An option letter (validation questions) is compared as a letter.
    `loose` also accepts a short reply that contains the answer, such as "on the left side"."""
    if pred is None:
        return False
    if re.fullmatch(r"[A-F]", str(gold)):
        m = re.match(r"\(?([A-F])\b", str(pred).strip())
        return bool(m) and m.group(1) == gold
    p, g = _words(pred), _words(gold)
    if not g or p == g:
        return bool(g)
    return loose and len(p) <= len(g) + 6 and any(p[i:i + len(g)] == g for i in range(len(p)))


def valid_box(box):
    x0, y0, x1, y1 = box
    return (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
            and (x1 - x0) >= C.MIN_ZOOM_SIDE and (y1 - y0) >= C.MIN_ZOOM_SIDE)


def to_absolute(regions, image_id, box):
    """Map a box inside image_id to full-image coordinates."""
    rx0, ry0, rx1, ry1 = regions[image_id]
    w, h = rx1 - rx0, ry1 - ry0
    x0, y0, x1, y1 = box
    return [rx0 + x0 * w, ry0 + y0 * h, rx0 + x1 * w, ry0 + y1 * h]


def iog(zoom_abs, gt_abs):
    """Intersection over ground truth: |Z intersect G| / |G|, both in full-image coordinates."""
    ix0, iy0 = max(zoom_abs[0], gt_abs[0]), max(zoom_abs[1], gt_abs[1])
    ix1, iy1 = min(zoom_abs[2], gt_abs[2]), min(zoom_abs[3], gt_abs[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    gt_area = (gt_abs[2] - gt_abs[0]) * (gt_abs[3] - gt_abs[1])
    return inter / gt_area if gt_area > 0 else 0.0


def hit(zooms_abs, relevant_abs):
    """True when any zoom covers any relevant box with IoG >= IOG_THRESH."""
    return any(iog(z, g) >= C.IOG_THRESH for z in zooms_abs for g in relevant_abs)


def crop_pil(full, box_abs):
    W, H = full.size
    x0, y0, x1, y1 = box_abs
    return full.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))


def thumb(im, side):
    out = im.copy()
    out.thumbnail((side, side))
    return out


def student_view(im):
    """An image as the student gets it: at most MODEL_SIDE on the long side, never enlarged."""
    return thumb(im, C.MODEL_SIDE)


def render_turn(turn):
    """Assistant text for one turn: reasoning, then either a zoom call or the answer."""
    body = f"<reasoning>\n{turn['reasoning']}\n</reasoning>"
    if turn.get("zoom") is not None:
        z = turn["zoom"]
        coords = ",".join(f"{v:.3f}" for v in z["box"])
        return body + f'\n<zoom image="{z["image_id"]}">{coords}</zoom>'
    return body + f"\nAnswer: {turn['answer']}"


# ---- What the student sees: one prompt and one chat format for SFT, evaluation, RL, inference ----

DIRECT = "Answer with the option's letter from the given choices directly."
INSTRUCTIONS = """You can zoom into the image before answering.
In every turn, first describe what you see inside <reasoning></reasoning>. Then do one of these:
- zoom in: <zoom image="ID">x0,y0,x1,y1</zoom>
- finish: Answer: your brief answer (only the option letter when the question lists options)
Image 0 is the full board, and each zoom adds the next image. Box values go from 0 to 1 inside the image you name."""

# Generation starts every assistant turn with this, so every trained turn must start with it too.
RESPONSE_PART = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION_PART = "<|im_start|>user\n"


def student_prompt(question):
    """The stored question asks for a bare letter, which contradicts the zoom format. Replace that line."""
    return question.replace(DIRECT, "").strip() + "\n\n" + INSTRUCTIONS


def fix_chat_template(tok):
    """Qwen3.5's template adds the empty think block only to the last assistant turn. In a zoom
    conversation that marks final answers, while generation puts it before every turn, so the
    trained model answers at once and never zooms. Add the block to every assistant turn."""
    old, new = "{%- if loop.index0 > ns.last_query_index %}", "{%- if true %}"
    for t in {id(x): x for x in (tok, getattr(tok, "tokenizer", tok))}.values():
        tpl = t.chat_template
        if old in tpl:
            t.chat_template = tpl.replace(old, new)
        elif new not in tpl:
            raise RuntimeError("Unexpected chat template: cannot apply the zoom fix")
    return tok


def generation_prompt(tok, msgs):
    """Prompt text for the next turn. Qwen3.5-4B opens a thinking block by default, but the traces are
    trained with an empty one (RESPONSE_PART), so thinking has to be off."""
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    if not prompt.endswith(RESPONSE_PART):
        raise RuntimeError("The generation prompt does not match the trained turns")
    return prompt


def turn_end_id(tok):
    return getattr(tok, "tokenizer", tok).convert_tokens_to_ids("<|im_end|>")


def format_ok(replies):
    """Every turn reasons; every turn but the last makes one zoom call; the last one answers."""
    if not replies or any(not re.search(r"<reasoning>.+?</reasoning>", r, re.S) for r in replies):
        return False
    return (all(len(parse_zoom(r)) == 1 for r in replies[:-1])
            and not parse_zoom(replies[-1]) and parse_answer(replies[-1]) is not None)
