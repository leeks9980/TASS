"""One live text line in PowerShell or Jupyter, with durable event messages."""

import shutil
import sys
from bisect import bisect_right
from time import monotonic
from unicodedata import east_asian_width


def success_label(recent, size):
    if len(recent) < size:
        return f"최근 {size}회 집계 중 ({len(recent)}/{size})"
    return f"최근 {size}회 {sum(list(recent)[-size:]) / size:.1%}"


def seconds_label(seconds):
    hours, remainder = divmod(round(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}시간 {minutes}분"
    if minutes:
        return f"{minutes}분 {seconds}초"
    return f"{seconds}초"


def columns(text):
    return sum(2 if east_asian_width(character) in ("F", "W") else 1 for character in text)


class TrainingOutput:
    def __init__(self, total, stage_boundaries, *, notebook=False):
        self.total = total
        self.stage_boundaries = stage_boundaries
        self.notebook = notebook
        self.terminal = sys.stdout.isatty() and not notebook
        self.display = None
        self.terminal_columns = 0
        self.last_refresh = float("-inf")
        self.started = None
        self.initial_steps = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        if self.terminal_columns:
            print(flush=True)

    def begin(self, steps):
        self.started, self.initial_steps = monotonic(), steps

    def event(self, message):
        if self.terminal_columns:
            print("\r" + " " * self.terminal_columns + "\r", end="")
            self.terminal_columns = 0
            self.last_refresh = float("-inf")
        print(message, flush=True)

    def status(self, phase, steps, episodes, recent, *, force=False):
        if not self.terminal and not self.notebook:
            return
        now = monotonic()
        if not force and now - self.last_refresh < 5:
            return
        self.last_refresh = now
        fraction = min(steps / self.total, 1.0)
        filled = int(fraction * 20)
        bar = "#" * filled + "-" * (20 - filled)
        progress = f"[{bar}] {fraction:.1%} {steps:,}/{self.total:,}"
        stage = bisect_right(self.stage_boundaries, steps)
        counts = f"{stage}단계 · 에피소드 {episodes:,}"
        success = f"{success_label(recent, 100)} · {success_label(recent, 200)}"
        elapsed = now - self.started if self.started is not None else 0
        speed = (steps - self.initial_steps) / elapsed if elapsed > 0 else 0
        timing = (f"{speed:.1f} 스텝/초 · 남은 시간 약 {seconds_label(max(self.total - steps, 0) / speed)}"
                  if speed > 0 else "속도 집계 중")
        groups = [progress, phase, counts, success, timing]
        if self.terminal:
            width = shutil.get_terminal_size((120, 24)).columns - 1
            short_bar = "#" * (filled // 2) + "-" * (10 - filled // 2)
            compact_progress = f"[{short_bar}] {fraction:.1%} {steps:,}/{self.total:,}"
            narrow = [compact_progress, phase, success]
            options = (groups, groups[:-1], [progress, phase, success], narrow)
            line = next((" | ".join(parts) for parts in options if columns(" | ".join(parts)) <= width),
                        f"{compact_progress} | {phase}")
            padding = " " * max(0, min(width, self.terminal_columns) - columns(line))
            print("\r" + line + padding, end="", flush=True)
            self.terminal_columns = columns(line)
        else:
            from IPython.display import display

            content = {"text/plain": " | ".join(groups)}
            if self.display is None:
                self.display = display(content, raw=True, display_id=True)
            else:
                self.display.update(content, raw=True)
