"""Turning a small grey camera picture into something to steer by.

A frame is a bytes object, FRAME_W x FRAME_H, one brightness (0-255) per pixel,
row by row from the top.
"""
import math

from . import config as cfg

W, H = cfg.FRAME_W, cfg.FRAME_H
FAR_ROWS = range(20, 27)     # floor about 25-35 cm ahead
NEAR_ROWS = range(36, 45)    # floor just in front of the nose


def _tape_in_row(frame, row, near_x):
    """Centre of the dark stripe in one row, from -1 (left) to 1 (right)."""
    pixels = frame[row * W:(row + 1) * W]
    floor = sorted(pixels)[int(W * 0.7)]         # most of the row is floor
    darkest = min(pixels)
    if floor - darkest < cfg.MIN_CONTRAST:
        return None                                # nothing dark enough
    cut = (floor + darkest) / 2

    # Collect runs of dark pixels. Tape is narrow; a big shadow or shoe is not.
    runs, start = [], None
    for x in range(W + 1):
        dark = x < W and pixels[x] < cut
        if dark and start is None:
            start = x
        elif not dark and start is not None:
            if x - start <= 14:
                runs.append((start + x - 1) / 2)
            start = None
    if not runs:
        return None
    half = (W - 1) / 2
    centres = [(c - half) / half for c in runs]
    # If there are several, prefer the one closest to where the tape just was.
    return min(centres, key=lambda c: abs(c - near_x))


def find_line(frame, last_near=0.0, last_far=0.0):
    """Return (near, far) positions of the tape. Either can be None."""
    def average(rows, last):
        found = [p for p in (_tape_in_row(frame, r, last) for r in rows)
                 if p is not None]
        if len(found) < len(rows) / 2:
            return None                            # too few rows agree
        return sorted(found)[len(found) // 2]      # the middle value ignores odd ones
    return average(NEAR_ROWS, last_near), average(FAR_ROWS, last_far)


LANE_NEAR_ROWS = range(25, 35)   # road about 15-25 cm ahead
LANE_FAR_ROWS = range(15, 24)    # road about 25-45 cm ahead


def _pixels_per_metre(row):
    """How big one metre of floor looks in this row, from the camera's height and tilt."""
    tilt = math.radians(cfg.CAMERA_TILT)
    focal = (W / 2) / math.tan(math.radians(cfg.CAMERA_WIDTH) / 2)
    down = math.sin(tilt) + (row + 0.5 - H / 2) / focal * math.cos(tilt)
    return focal * down / cfg.CAMERA_HEIGHT


LANE_ROWS = (29, 19)             # middles of the near and far groups
TAPE_ROWS = (40, 23)


def bend_to(position, row):
    """How tightly to turn to reach a point in the picture: 1 / radius, plus = right.

    Half-way down a row, the picture tells us both how far ahead and how far to the side
    the point is. One circle joins the rover to it while pointing the right way.
    """
    tilt = math.radians(cfg.CAMERA_TILT)
    focal = (W / 2) / math.tan(math.radians(cfg.CAMERA_WIDTH) / 2)
    v = (row + 0.5 - H / 2) / focal
    down = math.sin(tilt) + v * math.cos(tilt)
    ahead = cfg.CAMERA_FORWARD + cfg.CAMERA_HEIGHT * (
        math.cos(tilt) - v * math.sin(tilt)) / down
    side = position * (W - 1) / 2 / _pixels_per_metre(row)
    return 2 * side / (ahead ** 2 + side ** 2)


def ground_point(row, x):
    """Where on the floor a pixel is: (metres ahead of our middle, metres right), or None."""
    tilt = math.radians(cfg.CAMERA_TILT)
    focal = (W / 2) / math.tan(math.radians(cfg.CAMERA_WIDTH) / 2)
    v = (row + 0.5 - H / 2) / focal
    down = math.sin(tilt) + v * math.cos(tilt)
    if down < 0.03:
        return None
    ahead = cfg.CAMERA_HEIGHT * (math.cos(tilt) - v * math.sin(tilt)) / down
    return cfg.CAMERA_FORWARD + ahead, (x - (W - 1) / 2) / _pixels_per_metre(row)


def _road_marks_in_row(frame, row):
    """Find road markings in one row. Returns (pixel, lanes) pairs.

    "lanes" is how far the middle of our lane is from that mark, in lane widths, with
    plus meaning to the right. We can tell the marks apart by what is beside them:
      road on both sides           yellow centre line, half a lane to our left
      light ground to its right    our own road edge, half a lane to our right
      light ground to its left     the far road edge, one and a half lanes to our left
    """
    pixels = frame[row * W:(row + 1) * W]
    cut = sorted(pixels)[W // 10] + cfg.LINE_BRIGHTNESS      # lighter than this isn't road
    narrow = max(3, 0.05 * _pixels_per_metre(row))           # paint alone is this thin
    marks, start = [], None
    for x in range(W + 1):
        light = x < W and pixels[x] > cut
        if light and start is None:
            start = x
        elif not light and start is not None:
            at_left, at_right, wide = start == 0, x == W, x - start > narrow
            if not at_left and not at_right and not wide:
                marks.append(((start + x - 1) / 2, 0.5))
            elif wide and at_right and not at_left:
                marks.append((start, -0.5))
            elif wide and at_left and not at_right:
                marks.append((x - 1, 1.5))
            start = None                # anything else, such as a box, is no help
    return marks


def find_lane(frame, last_near=0.0, last_far=0.0):
    """Return (near, far) positions of the middle of our lane, from -1 to 1.

    We drive on the right, so the yellow line should stay on our left.
    """
    half = (W - 1) / 2

    def middle(rows, last):
        row_scale = _pixels_per_metre(rows[len(rows) // 2])
        expected = last * half / row_scale                   # metres to the right
        found = []
        for row in rows:
            for x, lanes in _road_marks_in_row(frame, row):
                guess = (x - half) / _pixels_per_metre(row) + lanes * cfg.LANE_WIDTH
                if abs(guess - expected) < cfg.LANE_WIDTH * 0.7:
                    found.append(guess)
        if len(found) < 3:
            return None
        return max(-1.5, min(1.5, sorted(found)[len(found) // 2] * row_scale / half))
    return middle(LANE_NEAR_ROWS, last_near), middle(LANE_FAR_ROWS, last_far)


def lane_blocked(frame, near, far):
    """Is something standing in our lane, just ahead?

    The distance sensor only looks straight ahead, so round a bend it notices things late.
    The camera can see where the lane goes. If the road there isn't road-coloured, stop.
    """
    half = (W - 1) / 2
    near_row, far_row = LANE_ROWS
    a = near * half / _pixels_per_metre(near_row)          # metres to the right
    b = far * half / _pixels_per_metre(far_row)
    covered = 0
    for row in range(far_row, near_row + 7):
        side = a + (b - a) * (near_row - row) / (near_row - far_row)
        scale = _pixels_per_metre(row)
        x, reach = half + side * scale, max(1, int(0.03 * scale))
        first, last = int(x) - reach, int(x) + reach
        if first < 0 or last >= W:
            continue
        pixels = frame[row * W:(row + 1) * W]
        cut = sorted(pixels)[W // 10] + cfg.LINE_BRIGHTNESS
        covered += min(pixels[first:last + 1]) > cut
    return covered >= 4


def upright_thing(frame):
    """Is there something standing up, close ahead?

    Lines painted on the ground slant in the picture, as they run away from us. The side of
    a box or cone goes straight up. So look for an edge that stays in the same column.
    Without this, the rover can mistake a cone's side for the edge of the road.
    """
    half, tracks = (W - 1) / 2, {}
    for row in range(8, 40):
        pixels = frame[row * W:(row + 1) * W]
        cut = sorted(pixels)[W // 10] + cfg.LINE_BRIGHTNESS
        narrow, start, edges = max(3, 0.05 * _pixels_per_metre(row)), None, []
        for x in range(W + 1):
            light = x < W and pixels[x] > cut
            if light and start is None:
                start = x
            elif not light and start is not None:
                if x - start > narrow:
                    edges += [e for e in (start, x) if 0 < e < W]
                start = None
        fresh = {}
        for e in edges:
            first_column, count = tracks.get(e, (e, 0))
            fresh[e] = (first_column, count + 1)
            # Its foot is where the edge ends. Is that close, and near our path?
            if count + 1 >= 9 and row >= 22 and abs(e - half) / _pixels_per_metre(row) < 0.14:
                return True
        tracks = fresh
    return False


def picture_change(old, new):
    """How much the floor picture changed: is the floor moving past?

    The overall brightness is taken out first. Otherwise a flickering lamp looks like
    movement, and a jammed rover would think it was driving.
    """
    if old is None or new is None:
        return 0.0
    pairs = range((H // 2) * W, H * W, 3)          # only look at the floor
    diffs = [new[i] - old[i] for i in pairs]
    overall = sum(diffs) / len(diffs)
    return sum(abs(d - overall) for d in diffs) / len(diffs)
