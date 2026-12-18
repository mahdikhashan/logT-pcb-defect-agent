"""Stage 3, run on the Mac: zoom inference with the exported model.

Start the server first (see Makefile: make serve-mac), then:
  python 03_zoom_infer.py path/to/board.jpg "Question text with options"

The client runs the paper's loop: the model writes turns; a zoom call crops the board and sends
the crop back as the next user turn, until the model answers or MAX_ZOOMS is reached.
Crops are saved under runs/mac/ so you can see what the model looked at.
"""
import base64
import io
import json
import os
import sys
import urllib.request

from PIL import Image

import common as K
import config as C

SERVER = os.environ.get("LLAMA_SERVER", "http://localhost:8080/v1/chat/completions")


def img_url(im):
    buf = io.BytesIO()
    K.thumb(im.convert("RGB"), C.MODEL_SIDE).save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def chat(messages):
    body = json.dumps({"messages": messages, "temperature": 0, "max_tokens": 400}).encode()
    req = urllib.request.Request(SERVER, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def run(board_path, question):
    full = Image.open(board_path).convert("RGB")
    regions = {0: (0.0, 0.0, 1.0, 1.0)}
    out_dir = os.path.join(C.RUN_DIR, "mac")
    os.makedirs(out_dir, exist_ok=True)

    first = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": img_url(full)}},
        {"type": "text", "text": question}]}
    messages = [first]
    zooms = 0
    while True:
        reply = chat(messages)
        print("--- model:\n" + reply.strip(), flush=True)
        calls = K.parse_zoom(reply)
        if calls and zooms < C.MAX_ZOOMS:
            iid, box = calls[0]
            if iid not in regions or not K.valid_box(box):
                break
            abs_box = K.to_absolute(regions, iid, box)
            crop = K.crop_pil(full, abs_box)
            zooms += 1
            regions[len(regions)] = tuple(abs_box)
            crop.save(os.path.join(out_dir, f"crop_{zooms}.jpg"), "JPEG", quality=92)
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_url(crop)}},
                {"type": "text", "text": "Zoomed view."}]})
            continue
        break
    answer = K.parse_answer(reply)
    print(f"\nANSWER: {answer}   zooms used: {zooms}")
    return answer


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run(sys.argv[1], sys.argv[2])
