"""Inference, run on the Mac: the zoom loop against a local llama-server.

Start the server (make serve), then:
  python inference.py path/to/board.jpg "Question text with options"

`ZoomSession.turns()` is also used by app.py, which shows each turn as it arrives.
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


def _url(im):
    buf = io.BytesIO()
    K.thumb(im.convert("RGB"), C.MODEL_SIDE).save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def chat(messages):
    body = json.dumps({"messages": messages, "temperature": 0, "max_tokens": 400,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(SERVER, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


class ZoomSession:
    """One board and one question. Each call to turns() yields the model's turns in order."""

    def __init__(self, board, question):
        self.full = board.convert("RGB")
        self.question = question

    def turns(self):
        """Yields dicts: {"text", "crop" (PIL or None), "answer" (letter or None)}."""
        regions = {0: (0.0, 0.0, 1.0, 1.0)}
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _url(self.full)}},
            {"type": "text", "text": K.student_prompt(self.question)}]}]
        zooms = 0
        while True:
            reply = chat(messages)
            calls = K.parse_zoom(reply)
            if calls and zooms < C.MAX_ZOOMS:
                iid, box = calls[0]
                if iid not in regions or not K.valid_box(box):
                    yield {"text": reply, "crop": None, "answer": K.parse_answer(reply)}
                    return
                abs_box = K.to_absolute(regions, iid, box)
                crop = K.crop_pil(self.full, abs_box)
                regions[len(regions)] = tuple(abs_box)
                zooms += 1
                yield {"text": reply, "crop": crop, "answer": None}
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": _url(crop)}},
                    {"type": "text", "text": "Zoomed view."}]})
                continue
            yield {"text": reply, "crop": None, "answer": K.parse_answer(reply)}
            return


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    board = Image.open(sys.argv[1])
    session = ZoomSession(board, sys.argv[2])
    answer = None
    for k, turn in enumerate(session.turns(), start=1):
        print(f"--- turn {k}\n{turn['text'].strip()}")
        if turn["crop"] is not None:
            path = os.path.join(C.RUN_DIR, "mac", f"crop_{k}.jpg")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            turn["crop"].save(path, "JPEG", quality=92)
            print(f"(zoom crop saved to {path})")
        answer = turn["answer"] or answer
    print(f"\nANSWER: {answer}")


if __name__ == "__main__":
    main()
