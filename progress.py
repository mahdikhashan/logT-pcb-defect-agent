"""Live progress in the terminal: one bar for all boards and one bar per board being worked on."""
import shutil
import sys
import threading
import time

STEPS = ["question", "judge", "difficulty", "caption", "chains", "selector", "trace"]


def bar(done, total, width):
    n = int(width * done / total) if total else width
    return "█" * n + "░" * (width - n)


def clock(s):
    return f"{int(s) // 3600}:{int(s) % 3600 // 60:02d}:{int(s) % 60:02d}"


class Progress:
    def __init__(self, total, done, usage):
        self.total, self.before, self.usage = total, done, usage
        self.finished = self.failed = 0
        self.active, self.lock = {}, threading.Lock()
        self.t0, self.lines = time.time(), 0
        self.live = sys.stdout.isatty()
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.closed.set()
        self.thread.join()
        self._draw()

    def step(self, board, name, detail=""):
        with self.lock:
            old = self.active.get(board)
            self.active[board] = (name, detail, old[2] if old else time.time())
        if not self.live:
            print(f"{board}: {STEPS.index(name) + 1}/{len(STEPS)} {name} {detail}", flush=True)

    def end(self, board, ok, message):
        with self.lock:
            self.active.pop(board, None)
            self.finished += ok
            self.failed += not ok
        self.say(f"{'✓' if ok else '✗'} {board}: {message}")

    def say(self, message):
        with self.lock:
            self._clear()
            print(message, flush=True)
        if self.live:
            self._draw()

    def _clear(self):
        if self.live and self.lines:
            sys.stdout.write(f"\033[{self.lines}F\033[J")
            self.lines = 0

    def _rows(self):
        width, height = shutil.get_terminal_size((100, 30))
        done, el, u = self.before + self.finished, time.time() - self.t0, self.usage
        left = self.total - done - self.failed
        eta = clock(el / self.finished * left) if self.finished else "?"
        rows = [f"Boards {bar(done, self.total, 30)} {done}/{self.total}  failed {self.failed}  "
                f"time {clock(el)}  left ~{eta}",
                f"API calls {u['calls']} ({u['calls'] / max(el, 60) * 60:.0f}/min)  tokens "
                f"{(u['prompt_tokens'] + u['completion_tokens']) / 1e6:.2f}M"
                + (f"  waiting: {u['last_error']}" if u["last_error"] else "")]
        show = list(self.active.items())
        room = max(1, height - 5)
        for board, (name, detail, t) in show[:room]:
            k = STEPS.index(name)
            rows.append(f"  {board:<22} {bar(k, len(STEPS), 14)} {k + 1}/{len(STEPS)} {name:<10} "
                        f"{detail:<14} {clock(time.time() - t)}")
        if len(show) > room:
            rows.append(f"  ... and {len(show) - room} more")
        return [r[:width - 1] for r in rows]

    def _draw(self):
        if not self.live:
            return
        with self.lock:
            rows = self._rows()
            self._clear()
            sys.stdout.write("\n".join(rows) + "\n")
            sys.stdout.flush()
            self.lines = len(rows)

    def _loop(self):
        while not self.closed.wait(0.5):
            self._draw()
