"""Adaptive visual stabilization (``echowait.stabilizer``) on a fake clock and a scripted screen.

Run: ``python tests/test_stabilizer.py`` or ``pytest tests/test_stabilizer.py``.
"""
import dataclasses
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent), str(TESTS)]      # the package, and the helper modules next to this file

from echowait import DESKTOP, Frame, Stabilizer, StabilizerConfig, changed_pixels, decode_screenshot  # noqa: E402
from echowait_fakes import CAPTURE_S, Clock, png  # noqa: E402


class Feed:
    """A capture function: the screen follows ``script``, a list of (seconds after the action, image),
    and one capture takes ``capture_s``."""

    def __init__(self, clock, script, capture_s=CAPTURE_S):
        self.clock, self.script, self.capture_s = clock, list(script), capture_s
        self.action_end, self.starts = clock.t, []

    def __call__(self):
        since = self.clock.t - self.action_end
        self.starts.append(round(since, 6))
        self.clock.t += self.capture_s
        return [image for at, image in self.script if at <= since][-1]


class Restless(Feed):
    """A screen on which every screenshot differs from the one before."""

    def __init__(self, clock, capture_s=CAPTURE_S):
        super().__init__(clock, [(0.0, b"")], capture_s)

    def __call__(self):
        super().__call__()
        return b"screen-%d" % len(self.starts)


def stabilizer(clock, **kw):
    kw.setdefault("changed", lambda a, b: a != b)       # byte labels stand for screens
    return Stabilizer(clock=clock, sleep=clock.sleep, **kw)


def blank(height=200, width=1300):
    return np.full((height, width, 3), 100, np.uint8)


# ---------------------------------------------------------------- the pixel rule

def test_the_default_config_is_the_desktop_preset():
    assert dataclasses.asdict(StabilizerConfig()) == dict(
        first_capture_delay_s=0.5, capture_interval_s=0.5, timeout_s=9.0, channel_threshold=16, ignored_top_rows=28,
        banner_box=(28, 115, 730, 1260), max_changed_pixels=2000, wait_action_s=2.0)
    assert DESKTOP == StabilizerConfig() and Stabilizer().config is DESKTOP


def test_a_pixel_changed_when_a_channel_differs_by_more_than_the_threshold():
    a, b = blank(), blank()
    assert changed_pixels(a, b) == 0
    b[50, 10] = (116, 100, 100)                         # a difference of exactly 16 is no change
    assert changed_pixels(a, b) == 0
    b[50, 10] = (117, 100, 100)
    b[51, 10] = (100, 100, 83)                          # any one channel is enough
    b[52, 10] = (84, 84, 84)                            # 16 in every channel is not
    assert changed_pixels(a, b) == changed_pixels(b, a) == 2
    a[60, 20], b[60, 20] = 250, 5                       # bytes do not wrap around
    assert changed_pixels(a, b) == changed_pixels(b, a) == 3
    assert changed_pixels(a, b, dataclasses.replace(DESKTOP, channel_threshold=0)) == 4


def test_the_top_rows_are_never_compared():
    a, b = blank(), blank()
    b[:28] = 0
    assert changed_pixels(a, b) == 0
    b[28, 0] = 0
    assert changed_pixels(a, b) == 1
    assert changed_pixels(a, b, dataclasses.replace(DESKTOP, ignored_top_rows=0)) == 28 * 1300 + 1


def test_changes_inside_the_banner_box_count_as_zero():
    a, b = blank(), blank()
    b[40:100, 800:1200] = 0                             # a notification slides in
    assert changed_pixels(a, b) == 0
    b[28, 730] = b[115, 1260] = 0                       # the box's corners belong to it
    assert changed_pixels(a, b) == 0
    inside = 60 * 400 + 2
    for row, column in ((116, 1000), (40, 729), (40, 1261), (150, 5)):
        c = b.copy()
        c[row, column] = 0                              # one changed pixel outside: everything counts
        assert changed_pixels(a, c) == inside + 1, (row, column)
    assert changed_pixels(a, b, dataclasses.replace(DESKTOP, banner_box=None)) == inside


def test_decode_screenshot_gives_rgb_pixels():
    out = io.BytesIO()
    Image.new("RGBA", (40, 30), (10, 200, 30, 128)).save(out, format="PNG")
    pixels = decode_screenshot(out.getvalue())
    assert pixels.shape == (30, 40, 3) and pixels.dtype == np.uint8 and tuple(pixels[0, 0]) == (10, 200, 30)


# ---------------------------------------------------------------- polling

def test_a_static_screen_is_released_after_two_captures():
    clock = Clock()
    feed = Feed(clock, [(0.0, b"page")])
    frame, reason, frames = stabilizer(clock).wait_for_stable(feed, clock.t)
    assert reason == "static" and feed.starts == [0.5, 1.18]        # 0.5 s after the action, 0.5 s after the capture
    assert frame is frames[-1] and [f.index for f in frames] == [1, 2] and frame.image == b"page"
    assert round(clock.t - feed.action_end, 6) == 1.36
    assert isinstance(frame, Frame) and round(frame.finished - frame.started, 6) == CAPTURE_S


def test_polling_follows_the_screen_until_it_settles():
    clock = Clock()
    feed = Feed(clock, [(0.0, b"loading"), (0.8, b"half"), (1.4, b"done")])
    frame, reason, frames = stabilizer(clock).wait_for_stable(feed, clock.t)
    assert reason == "static" and feed.starts == [0.5, 1.18, 1.86, 2.54]
    assert [f.image for f in frames] == [b"loading", b"half", b"done", b"done"] and frame.index == 4
    assert round(clock.t - feed.action_end, 6) == 2.72


def test_the_first_capture_waits_only_for_the_rest_of_the_delay():
    for already, first in ((0.3, 0.5), (0.5, 0.5), (0.7, 0.7)):
        clock = Clock()
        feed = Feed(clock, [(0.0, b"page")])
        clock.sleep(already)                            # time that passed between the action and the call
        stabilizer(clock).wait_for_stable(feed, feed.action_end)
        assert feed.starts[0] == first, already


def test_a_screen_that_keeps_changing_is_released_at_the_timeout():
    clock = Clock()
    feed = Restless(clock)
    frame, reason, frames = stabilizer(clock).wait_for_stable(feed, clock.t)
    # capture k finishes 0.68 k seconds after the action; the first one at or after 9 s is the 14th
    assert reason == "cap" and len(frames) == 14 and frame.image == b"screen-14"
    assert feed.starts[-1] == 9.34 and round(clock.t - feed.action_end, 6) == 9.52


def test_the_timeout_counts_from_the_end_of_the_capture():
    for timeout, captures in ((1.5, 2), (1.75, 3), (2.25, 3), (2.5, 4)):
        clock = Clock(0.0)
        feed = Restless(clock, capture_s=0.25)          # captures end at 0.75, 1.5, 2.25, 3.0
        config = dataclasses.replace(DESKTOP, timeout_s=timeout)
        frame, reason, frames = stabilizer(clock, config=config).wait_for_stable(feed, 0.0)
        assert (reason, len(frames)) == ("cap", captures), timeout


def test_on_capture_sees_every_frame_before_it_is_compared():
    clock, seen, compared = Clock(), [], []

    def changed(a, b):
        compared.append((a, b, len(seen)))
        return a != b
    feed = Feed(clock, [(0.0, b"loading"), (0.8, b"done")])
    s = stabilizer(clock, changed=changed)
    frame, _, frames = s.wait_for_stable(feed, clock.t, on_capture=lambda f, purpose: seen.append((f, purpose)))
    assert [f for f, _ in seen] == frames and [p for _, p in seen] == ["observation", "recheck", "recheck"]
    assert compared == [(b"loading", b"done", 2), (b"done", b"done", 3)]


def test_the_pixel_rule_decides_on_png_screenshots():
    grey = (200, 200, 200)
    page = [((300, 300, 900, 900), (10, 10, 10))]
    banner = [((800, 40, 1200, 100), (0, 0, 0))]
    script = [(0.0, png(grey)), (0.6, png(grey, boxes=page)), (1.3, png(grey, boxes=page + banner))]
    clock = Clock()
    feed = Feed(clock, script)
    frame, reason, frames = Stabilizer(clock=clock, sleep=clock.sleep).wait_for_stable(feed, clock.t)
    # the page changed between captures 1 and 2; between 2 and 3 only the banner did
    assert reason == "static" and len(frames) == 3 and frame.image == script[2][1]
    edge = [((100, 500, 150, 540), (0, 0, 0))]                          # 50 x 40 = 2,000 pixels
    over = edge + [((400, 600, 401, 601), (0, 0, 0))]                   # one more
    for boxes, captures in ((edge, 2), (over, 3), ([((0, 0, 1920, 28), (0, 0, 0))], 2)):
        clock = Clock()
        feed = Feed(clock, [(0.0, png(grey)), (0.6, png(grey, boxes=boxes))])
        _, reason, frames = Stabilizer(clock=clock, sleep=clock.sleep).wait_for_stable(feed, clock.t)
        assert (reason, len(frames)) == ("static", captures), boxes


def test_wait_action_sleeps_then_takes_one_screenshot():
    clock, seen = Clock(), []
    feed = Feed(clock, [(0.0, b"old"), (1.6, b"new")])
    frame, reason, frames = stabilizer(clock).wait_action(feed, clock.t, on_capture=lambda f, p: seen.append(p))
    assert reason == "wait_action" and feed.starts == [2.0] and frames == [frame] and frame.image == b"new"
    assert seen == ["observation"] and round(clock.t - feed.action_end, 6) == 2.18


def test_an_empty_capture_is_an_error():
    clock = Clock()
    try:
        stabilizer(clock).wait_for_stable(lambda: b"", clock.t)
    except RuntimeError as error:
        assert "no screenshot" in str(error)
    else:
        raise AssertionError("an empty screenshot was accepted")


def test_record_rows():
    clock, rows = Clock(), []
    feed = Feed(clock, [(0.0, b"loading"), (0.8, b"done")])
    s = stabilizer(clock, record=rows.append)
    s.wait_for_stable(feed, clock.t)
    rounded = [{k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()} for row in rows]
    assert rounded == [
        dict(kind="capture", index=1, purpose="observation", after_action_s=0.5, capture_s=0.18),
        dict(kind="capture", index=2, purpose="recheck", after_action_s=1.18, capture_s=0.18),
        dict(kind="capture", index=3, purpose="recheck", after_action_s=1.86, capture_s=0.18),
        dict(kind="release", reason="static", index=3, captures=[1, 2, 3], wait_s=2.04)]
    del rows[:]
    feed.action_end = clock.t
    s.wait_action(feed, clock.t)                        # the frame numbers go on
    assert [(r["kind"], r["index"]) for r in rows] == [("capture", 4), ("release", 4)] and s.captures == 4
    assert rows[1]["reason"] == "wait_action" and rows[1]["captures"] == [4]


def test_other_screens_set_their_own_values():
    config = StabilizerConfig(first_capture_delay_s=0.25, capture_interval_s=1.0, timeout_s=4.0, channel_threshold=0,
                              ignored_top_rows=0, banner_box=None, max_changed_pixels=0, wait_action_s=0.5)
    clock = Clock(0.0)
    feed = Feed(clock, [(0.0, png((0, 0, 0), (64, 48))), (1.0, png((0, 0, 0), (64, 48), [((0, 0, 1, 1), (1, 0, 0))]))],
                capture_s=0.25)
    frame, reason, frames = Stabilizer(config, clock=clock, sleep=clock.sleep).wait_for_stable(feed, 0.0)
    assert feed.starts == [0.25, 1.5, 2.75] and reason == "static" and len(frames) == 3     # one pixel, one level
    clock = Clock(0.0)
    feed = Feed(clock, [(0.0, b"x")], capture_s=0.25)
    Stabilizer(config, clock=clock, sleep=clock.sleep).wait_action(feed, 0.0)
    assert feed.starts == [0.5]


if __name__ == "__main__":
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception:
                import traceback
                traceback.print_exc()
                failed += 1
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
