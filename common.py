"""Zoom geometry, parsing and rendering shared by data generation, training and inference.

Coordinates:
- A zoom names an image id and a box [x0, y0, x1, y1], normalised 0..1 inside that image.
- Image 0 is the full board. Each zoom creates a new image whose region is known in
  full-image coordinates, so every crop maps back to the board.
"""
import base64
import io
import re

from PIL import Image

import config as C

ZOOM_RE = re.compile(
    r'<zoom image="(\d+)">\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*</zoom>')
ANSWER_RE = re.compile(r"Answer:\s*\(?([A-F])\b")


def parse_zoom(text):
    """All zoom calls in a model reply, as (image_id, box)."""
    return [(int(m[0]), [float(v) for v in m[1:]]) for m in ZOOM_RE.findall(text)]


def parse_answer(text):
    found = ANSWER_RE.findall(text)
    return found[-1] if found else None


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


def image_part(im, side=C.GROK_SIDE):
    """OpenAI-style image part for the xAI API."""
    buf = io.BytesIO()
    thumb(im.convert("RGB"), side).save(buf, "JPEG", quality=92)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url, "detail": "high"}}


def render_turn(turn):
    """Assistant text for one turn: reasoning, then either a zoom call or the answer."""
    body = f"<reasoning>\n{turn['reasoning']}\n</reasoning>"
    if turn.get("zoom") is not None:
        z = turn["zoom"]
        coords = ",".join(f"{v:.3f}" for v in z["box"])
        return body + f'\n<zoom image="{z["image_id"]}">{coords}</zoom>'
    return body + f"\nAnswer: {turn['answer']}"
