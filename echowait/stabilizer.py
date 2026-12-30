"""Adaptive visual stabilization: hand over the next screenshot as soon as the screen settles.

After an action executes, a GUI needs a moment to react, and how long differs from action to
action. Instead of sleeping for a fixed time, the stabilizer polls the screen. It compares each
screenshot with the one before; when at most ``max_changed_pixels`` pixels changed it releases the
newer screenshot, otherwise the newer one becomes the reference and polling continues. Once
``timeout_s`` has passed since the action, the screenshot just taken is released in any case.

    stabilizer = Stabilizer()                    # the desktop preset
    ...                                          # execute the action
    action_end = time.monotonic()
    frame, reason, frames = stabilizer.wait_for_stable(take_screenshot, action_end)
    screenshot = frame.image                     # the observation of the next model call

``take_screenshot()`` returns one encoded screenshot (PNG, or any format Pillow opens). The
stabilizer needs no model server. ``on_capture(frame, purpose)`` is called for every screenshot
right after it was taken; speculative early inference starts its trials there (see
``echowait.early_inference``).

``record``, if given, receives one dict per event:

    {"kind": "capture", "index": 3, "purpose": "recheck", "after_action_s": 1.86, "capture_s": 0.18}
    {"kind": "release", "reason": "static", "index": 4, "captures": [1, 2, 3, 4], "wait_s": 2.72}

``purpose`` is ``"observation"`` for the first screenshot after an action and ``"recheck"`` for
every later one. ``reason`` is ``"static"`` (the screen settled), ``"cap"`` (``timeout_s`` passed)
or ``"wait_action"`` (the single screenshot after a WAIT action). ``wait_s`` is the time from the
end of the action to the release.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image

Capture = Callable[[], bytes]
OnCapture = Callable[["Frame", str], object]
Record = Callable[[dict], object]


@dataclass(frozen=True)
class StabilizerConfig:
    """When to look at the screen and what counts as settled.

    The defaults are the desktop preset: a 1920x1080 Ubuntu desktop whose top bar fills rows 0-27
    and whose notification banner appears in rows 28-115, columns 730-1260. Other screens set
    their own values.
    """

    first_capture_delay_s: float = 0.5      # the first screenshot, this long after the action ended
    capture_interval_s: float = 0.5         # each later one, this long after the previous capture finished
    timeout_s: float = 9.0                  # from then on the screenshot just taken is released in any case
    channel_threshold: int = 16             # a pixel changed when its largest RGB channel difference exceeds this
    ignored_top_rows: int = 28              # rows of the top bar (clock, indicators): never compared
    # Notification banner region (top, bottom, left, right), bounds inclusive: when every changed
    # pixel lies inside it, nothing counts as changed. None for a screen without such a region.
    banner_box: tuple[int, int, int, int] | None = (28, 115, 730, 1260)
    max_changed_pixels: int = 2000          # settled when at most this many pixels changed
    wait_action_s: float = 2.0              # after a WAIT action: sleep this long, then one screenshot


DESKTOP = StabilizerConfig()


@dataclass(frozen=True)
class Frame:
    """One captured screenshot."""

    index: int          # 1 for the stabilizer's first capture, 2 for the next, ...
    image: bytes        # the encoded screenshot, as the capture function returned it
    started: float      # clock reading right before the capture
    finished: float     # clock reading right after it


def decode_screenshot(image: bytes) -> np.ndarray:
    """The RGB pixels of an encoded screenshot, as a ``(height, width, 3)`` uint8 array."""
    return np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))


def changed_pixels(a: np.ndarray, b: np.ndarray, config: StabilizerConfig = DESKTOP) -> int:
    """The number of pixels that changed between two decoded screenshots of the same size.

    A pixel changed when any RGB channel differs by more than ``channel_threshold``. Rows above
    ``ignored_top_rows`` are skipped, and the count is 0 when every changed pixel lies inside
    ``banner_box``: a notification sliding in or out is no change of the application's screen.
    """
    differs = (np.maximum(a, b) - np.minimum(a, b)).max(axis=2) > config.channel_threshold
    body = differs[config.ignored_top_rows:]
    count = int(body.sum())
    if count and config.banner_box is not None:
        rows, columns = np.nonzero(body)
        top, bottom, left, right = config.banner_box
        offset = config.ignored_top_rows
        if (rows.min() + offset >= top and rows.max() + offset <= bottom and columns.min() >= left
                and columns.max() <= right):
            return 0
    return count


class Stabilizer:
    """Decides when the screen has settled after an action.

    ``clock`` and ``sleep`` default to ``time.monotonic`` and ``time.sleep``. ``changed``, if
    given, replaces the pixel rule: ``changed(previous_image, new_image) -> bool`` on the encoded
    screenshots. ``record`` receives the rows described in the module docstring.
    """

    def __init__(self, config: StabilizerConfig | None = None, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], object] = time.sleep,
                 changed: Callable[[bytes, bytes], bool] | None = None, record: Record | None = None):
        self.config = config or DESKTOP
        self.clock, self.sleep = clock, sleep
        self.record = record or (lambda row: None)
        self.captures = 0                   # screenshots taken so far; the index of the latest frame
        self._changed_rule = changed

    def wait_for_stable(self, capture: Capture, action_end: float,
                        on_capture: OnCapture | None = None) -> tuple[Frame, str, list[Frame]]:
        """Poll the screen after an action until it settles; returns ``(frame, reason, frames)``.

        ``capture()`` takes one screenshot; ``action_end`` is the clock reading at the moment the
        action finished. ``frame`` is the released screenshot, ``reason`` is ``"static"`` or
        ``"cap"``, and ``frames`` are all screenshots of this wait in order (``frames[-1]`` is
        ``frame``).
        """
        config = self.config
        remaining = config.first_capture_delay_s - (self.clock() - action_end)
        if remaining > 0:
            self.sleep(remaining)
        reference = self._capture(capture, "observation", action_end, on_capture)
        frames, pixels = [reference], {}
        while True:
            self.sleep(config.capture_interval_s)
            frame = self._capture(capture, "recheck", action_end, on_capture)
            frames.append(frame)
            if not self._changed(reference, frame, pixels):
                return self._release(frame, "static", frames, action_end)
            if self.clock() - action_end >= config.timeout_s:
                return self._release(frame, "cap", frames, action_end)
            pixels.pop(reference.index, None)
            reference = frame

    def wait_action(self, capture: Capture, action_end: float,
                    on_capture: OnCapture | None = None) -> tuple[Frame, str, list[Frame]]:
        """After a WAIT action: sleep ``wait_action_s``, then release a single screenshot."""
        self.sleep(self.config.wait_action_s)
        frame = self._capture(capture, "observation", action_end, on_capture)
        return self._release(frame, "wait_action", [frame], action_end)

    def _capture(self, capture: Capture, purpose: str, action_end: float, on_capture: OnCapture | None) -> Frame:
        started = self.clock()
        image = capture()
        finished = self.clock()
        if not image:
            raise RuntimeError("the capture function returned no screenshot")
        self.captures += 1
        frame = Frame(self.captures, image, started, finished)
        self.record(dict(kind="capture", index=frame.index, purpose=purpose, after_action_s=started - action_end,
                         capture_s=finished - started))
        if on_capture is not None:
            on_capture(frame, purpose)
        return frame

    def _changed(self, previous: Frame, new: Frame, pixels: dict[int, np.ndarray]) -> bool:
        """Did the screen change between two frames? ``pixels`` holds the decoded frames of this wait."""
        if self._changed_rule is not None:
            return self._changed_rule(previous.image, new.image)
        for frame in (previous, new):
            if frame.index not in pixels:
                pixels[frame.index] = decode_screenshot(frame.image)
        return changed_pixels(pixels[previous.index], pixels[new.index], self.config) > self.config.max_changed_pixels

    def _release(self, frame: Frame, reason: str, frames: list[Frame],
                 action_end: float) -> tuple[Frame, str, list[Frame]]:
        self.record(dict(kind="release", reason=reason, index=frame.index, captures=[f.index for f in frames],
                         wait_s=self.clock() - action_end))
        return frame, reason, frames
