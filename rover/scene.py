"""Turning the network's labels into things to drive by: where the lane goes, and who is in it."""
import math

from . import config as cfg
from .net import CAR, CONE, MY_LANE, PERSON, ROWS
from .vision import H, LANE_ROWS, W, _pixels_per_metre, ground_point

NEAR, FAR = range(12, 17), range(8, 12)        # rows of the label grid


def lane(shares, things, half_lane=cfg.LANE_WIDTH / 2):
    """Return (near, far) positions of the middle of our lane, or None for each."""
    half = (W - 1) / 2
    COLS = len(things) // ROWS
    centre = COLS - 0.5                            # middle of the picture, in pixels

    def middle(rows, wide_row):
        found = []
        for row in rows:
            p = shares[row * COLS:(row + 1) * COLS]
            kinds = things[row * COLS:(row + 1) * COLS]
            best, start = (0, 0, 0), None      # the longest run that is probably our lane
            for c in range(COLS + 1):
                if c < COLS and p[c] > 127:
                    start = c if start is None else start
                elif start is not None:
                    best, start = max(best, (c - start, start, c - 1)), None
            size, a, b = best
            if size < 3:
                continue
            scale = _pixels_per_metre(row * 2 + 0.5)
            # An edge only counts if it's in the picture, and isn't just something in the way.
            if a > 0 and kinds[a - 1] < CAR:
                edge = a - (p[a] - 127) / max(1, p[a] - p[a - 1])
                found.append((edge * 2 + 0.5 - centre) / scale + half_lane)
            if b < COLS - 1 and kinds[b + 1] < CAR:
                edge = b + (p[b] - 127) / max(1, p[b] - p[b + 1])
                found.append((edge * 2 + 0.5 - centre) / scale - half_lane)
        if len(found) < 2:
            return None
        found.sort()
        mid = (found[(len(found) - 1) // 2] + found[len(found) // 2]) / 2
        return max(-2.5, min(2.5, mid * _pixels_per_metre(wide_row) / half))
    return middle(NEAR, LANE_ROWS[0]), middle(FAR, LANE_ROWS[1])


def find(things, kind, least=2):
    """Where each thing of one kind stands, as (metres ahead, metres to the right)."""
    COLS = len(things) // ROWS
    shift = W / 2 - COLS                           # ground_point expects the standard width
    left = {i for i, k in enumerate(things) if k == kind}
    spots = []
    while left:
        todo, cells = [left.pop()], []
        while todo:                                  # collect cells that touch
            i = todo.pop()
            cells.append(i)
            x = i % COLS
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    j = i + dy * COLS + dx
                    if 0 <= x + dx < COLS and j in left:
                        left.remove(j)
                        todo.append(j)
        if len(cells) < least:
            continue
        foot = max(i // COLS for i in cells)         # it stands on its lowest cells
        xs = [i % COLS for i in cells if i // COLS >= foot - 1]
        point = ground_point(min(H - 1, foot * 2 + 1.5), sum(xs) / len(xs) * 2 + 0.5 + shift)
        if point:
            spots.append(point)
    return sorted(spots)


def lane_at(ahead, near, far):
    """How far to the right our lane is, this many metres ahead."""
    half = (W - 1) / 2
    z1, x1 = ground_point(LANE_ROWS[0], half + near * half)
    z2, x2 = ground_point(LANE_ROWS[1], half + far * half)
    # A gentle curve through both points that starts at the rover.
    b = (x1 * z2 * z2 - x2 * z1 * z1) / (z1 * z2 * (z2 - z1))
    a = (x1 - b * z1) / (z1 * z1)
    ahead = min(ahead, z2 * 1.5)
    return a * ahead * ahead + b * ahead


def in_the_way(things, near, far, patient=False):
    """What we must wait for, if anything: "person", "car", "cone" or None.

    When patient, ignore people who are only standing beside the road.
    """
    half = cfg.LANE_WIDTH / 2
    # How far to the left and right of the middle of our lane matters, for each kind. People
    # matter across the whole road. Close up, someone crossing from the far side is out of the
    # camera's view, so the time to stop is while they can still be seen.
    for kind, name, reach, left, right in (
            (PERSON, "person", cfg.PERSON_STOP, 3 * half + (0 if patient else 0.10),
             half + (0 if patient else 0.14)),
            (CAR, "car", cfg.CAR_STOP, half - 0.05, half - 0.05),
            (CONE, "cone", cfg.CAR_STOP, half + 0.03, half + 0.03)):
        for ahead, side in find(things, kind):
            if ahead < reach and -left < side - lane_at(ahead, near, far) < right:
                return name
    return None


class Memory:
    """Remembers people who have slipped out of view.

    Someone close by and off to one side vanishes from the picture while still being there.
    This keeps track of where they were, allowing for the rover's own movement, until it's
    seen that they've gone or enough time has passed.
    """

    def __init__(self):
        self.people = []                    # [ahead, side, seconds since seen]

    def update(self, dt, speed, turning, seen, widest):
        """speed in metres a second and turning in radians a second, as best we can guess.
        widest is how far to the side the picture reaches, per metre ahead."""
        angle = turning * dt
        kept = []
        for ahead, side, age in self.people:
            ahead -= speed * dt
            ahead, side = (ahead * math.cos(angle) + side * math.sin(angle),
                           -ahead * math.sin(angle) + side * math.cos(angle))
            forward = ahead - cfg.CAMERA_FORWARD
            in_view = 0.22 < forward < 1.0 and abs(side) < 0.8 * widest * forward
            if age + dt < cfg.REMEMBER and ahead > -0.05 and not in_view:
                kept.append([ahead, side, age + dt])
        for ahead, side in seen:
            if ahead < 1.15:
                kept = [k for k in kept if math.hypot(k[0] - ahead, k[1] - side) > 0.25]
                kept.append([ahead, side, 0.0])
        self.people = kept

    def waiting_for(self, near, far):
        """Is someone we can't see any more likely to be stepping into our path?"""
        half = cfg.LANE_WIDTH / 2
        return any(age > 0 and ahead < 0.62
                   and -3 * half - 0.18 < side - lane_at(max(0.1, ahead), near, far) < half + 0.14
                   for ahead, side, age in self.people)
