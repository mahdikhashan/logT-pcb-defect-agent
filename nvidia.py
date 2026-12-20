"""NVIDIA API client. Every request, retries included, takes a slot from one rate limiter that all
threads and all processes on this machine share, so running more of them never exceeds C.RPM."""
import base64
import fcntl
import io
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request

import config as C

stop = threading.Event()        # set when the key cannot be used, or the user stops the run


class AccountError(Exception):
    """The key is invalid or out of credit, or the run was stopped."""


class ServiceError(Exception):
    """The API kept failing. The board stays unfinished and the next run continues it."""


def api_key():
    key = os.environ.get("NVIDIA_API_KEY", "")
    if not key and os.path.exists(C.TOKEN_FILE):
        key = open(C.TOKEN_FILE).read().strip()
    if not key:
        raise SystemExit("No API key: put it in the .TOKEN file next to build_data.py")
    return key


class Limiter:
    """Starts at most `rpm` requests in any 60 seconds. The start times live in a locked file."""

    def __init__(self, path, rpm):
        self.path, self.rpm = path, rpm
        self.lock = threading.Lock()

    def take(self):
        while not stop.is_set():
            wait = self._try()
            if wait <= 0:
                return
            stop.wait(min(wait, 5) + random.uniform(0, 0.05))
        raise AccountError("stopped")

    def _try(self):
        with self.lock, open(self.path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            now = time.time()
            times = [t for t in map(float, f.read().split()) if now - 61 < t <= now]
            gap = 60 / self.rpm                       # spread the calls: no bursts
            wait = times[-1] + gap - now if times else 0
            if len(times) >= self.rpm:
                wait = max(wait, times[-self.rpm] + 61 - now)
            if wait <= 0:
                times.append(now)
            f.seek(0)
            f.truncate()
            f.write("\n".join(f"{t:.3f}" for t in times))
            return wait


os.makedirs(C.DATA_DIR, exist_ok=True)
limiter = Limiter(os.path.join(C.DATA_DIR, ".rate"), C.RPM)
usage = {"calls": 0, "ok": 0, "prompt_tokens": 0, "completion_tokens": 0, "last_error": ""}
_ulock = threading.Lock()


def image(im):
    """One image part of a message."""
    out = im.convert("RGB")
    out.thumbnail((C.API_SIDE, C.API_SIDE))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=92)
    return {"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def text(s):
    return {"type": "text", "text": s}


def note(**kw):
    with _ulock:
        for k, v in kw.items():
            usage[k] = v if isinstance(v, str) else usage[k] + v


def chat(messages, temperature=0.2):
    """One reply. Waits through rate limits and outages with growing pauses."""
    body = json.dumps({"model": C.MODEL, "messages": messages, "temperature": temperature,
                       "max_tokens": C.API_MAX_TOKENS,
                       "chat_template_kwargs": {"enable_thinking": C.THINKING}}).encode()
    for attempt in range(C.API_TRIES):
        limiter.take()
        note(calls=1)
        req = urllib.request.Request(C.API_URL, data=body, headers={
            "Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            u = d.get("usage") or {}
            note(ok=1, prompt_tokens=u.get("prompt_tokens", 0),
                 completion_tokens=u.get("completion_tokens", 0), last_error="")
            out = d["choices"][0]["message"].get("content") or ""
            return re.sub(r"^.*</think>", "", out, flags=re.S).strip()
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors="replace")
            note(last_error=f"HTTP {e.code}: {msg[:110]}")
            if e.code in (401, 402, 403):
                stop.set()
                raise AccountError(f"HTTP {e.code}: {msg}")
            if e.code != 429 and e.code < 500:
                raise ServiceError(f"HTTP {e.code}: {msg}")
        except (OSError, ValueError, KeyError, IndexError) as e:   # network, timeout, broken reply
            note(last_error=repr(e)[:110])
        if attempt == C.API_TRIES - 1:
            break
        if stop.wait(min(60, 4 * 2 ** attempt) * random.uniform(0.8, 1.2)):
            raise AccountError("stopped")
    raise ServiceError(usage["last_error"])


def parse_json(s):
    """The JSON object in a reply, or None."""
    m = re.search(r"\{.*\}", s or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def ask(messages, check, temperature=0.2):
    """chat() until `check` accepts the parsed JSON. Returns None after C.FORMAT_TRIES bad replies."""
    for k in range(C.FORMAT_TRIES):
        out = parse_json(chat(messages, min(1.0, temperature + 0.2 * k)))
        try:
            if out is not None and check(out):
                return out
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            pass
    return None
