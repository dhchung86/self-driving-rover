"""A larger town: oncoming cars, people crossing, houses, trees, and awkward light.

It draws colour pictures, and can also say what every pixel really is. Those answers are
only for training and scoring the neural network. The driving program never gets them.
"""
import math

from rover import config as cfg

from .world import (ASPHALT, CAM_FOV, CAM_H, CAM_TILT, CAM_X, FLOOR, LOOK_FOCAL, PAINT, WHITE,
                    YELLOW, World, sign_colour, smooth_loop, SIGN_HEIGHT)

LANE = cfg.LANE_WIDTH
LIGHTS = ("clear", "shadows", "glare", "night")
OTHER, MY_LANE, CAR, PERSON, CONE = range(5)            # what a pixel can be
SPACING = 0.0107                                         # metres between path points
SUN = -0.9                                               # which way the low sun is

_CORNERS = [(1.00, 0.85), (2.20, 0.74), (3.50, 0.80), (4.70, 0.74), (5.85, 0.88), (6.30, 1.50),
            (6.24, 2.40), (6.28, 3.15), (5.75, 3.72), (4.75, 3.78), (3.95, 3.42), (3.10, 3.42),
            (2.35, 3.78), (1.30, 3.76), (0.74, 3.15), (0.80, 2.30), (0.74, 1.50)]


def _even(path):
    """The same loop, with points evenly spaced."""
    out, left = [], 0.0
    for i, (x0, y0) in enumerate(path):
        x1, y1 = path[(i + 1) % len(path)]
        length = math.hypot(x1 - x0, y1 - y0)
        while left < length:
            out.append((x0 + (x1 - x0) * left / length, y0 + (y1 - y0) * left / length))
            left += SPACING
        left -= length
    return out


def _nearest(path, points):
    return [min(range(len(path)), key=lambda i: math.dist(path[i], p)) for p in points]


TOWN_PATH = _even(smooth_loop(_CORNERS))
CROSSINGS = _nearest(TOWN_PATH, ((2.9, 0.77), (6.25, 2.45), (3.5, 3.4), (0.79, 2.4)))

# A second town with different roads. The network never trains here, so it's a fairer test.
_CORNERS_2 = [(1.2, 1.15), (1.9, 0.80), (2.8, 0.74), (3.6, 1.10), (4.4, 1.12), (5.2, 0.78),
              (6.0, 1.05), (6.28, 1.80), (6.00, 2.60), (5.95, 3.30), (5.30, 3.80), (4.30, 3.72),
              (3.40, 3.80), (2.50, 3.55), (1.60, 3.74), (0.92, 3.30), (0.98, 2.50), (0.80, 1.80)]
TOWN_2_PATH = _even(smooth_loop(_CORNERS_2))
CROSSINGS_2 = _nearest(TOWN_2_PATH, ((2.5, 0.72), (6.1, 2.3), (3.9, 3.75), (0.95, 2.7)))
TREES = [(1.75, 1.75), (2.55, 1.55), (3.9, 1.6), (5.3, 1.75), (5.35, 2.95), (2.0, 2.9),
         (3.0, 2.55), (4.3, 2.6), (0.17, 0.2), (6.85, 0.25), (6.82, 4.4), (0.15, 4.4),
         (3.5, 4.3), (1.55, 2.5)]
HOUSES = [(3.25, 1.95, 0.30), (4.65, 1.95, 0.30), (2.1, 2.2, 0.26), (5.2, 2.35, 0.24)]
PAINTS = [(44, 92, 170), (236, 190, 54), (232, 234, 236), (176, 34, 38), (60, 130, 110)]
SHIRTS = [(214, 70, 60), (60, 110, 200), (240, 200, 70), (150, 80, 170), (40, 150, 130)]


def _rays(w, rows, focal, centre):
    """Floor point for each pixel, or None for sky, plus the pixel's place in the view."""
    out = []
    for row in range(rows):
        v = (row + 0.5 - centre) / focal
        down = math.sin(CAM_TILT) + v * math.cos(CAM_TILT)
        ahead = math.cos(CAM_TILT) - v * math.sin(CAM_TILT)
        for col in range(w):
            u = (col + 0.5 - w / 2) / focal
            out.append(None if down <= 0.03 else
                       (CAM_X + ahead * CAM_H / down, u * CAM_H / down))
    return out


VIEW_FOCAL = (cfg.FRAME_W / 2) / math.tan(CAM_FOV / 2)
VIEW = (cfg.FRAME_W, cfg.FRAME_H, VIEW_FOCAL, cfg.FRAME_H / 2)
LOOK = (cfg.LOOK_W, cfg.LOOK_H, LOOK_FOCAL, cfg.LOOK_H)
VIEWS = {lens: (w, *VIEW[1:]) for lens, w in cfg.SEE_W.items()}
LOOKS = {lens: (w, *LOOK[1:]) for lens, w in cfg.LOOK_WIDE.items()}
RAYS = {v: _rays(*v) for v in (*VIEWS.values(), *LOOKS.values())}


class Town(World):
    w, h, cell = 7.0, 4.6, 0.008
    nx, ny = int(w / cell), int(h / cell)

    def __init__(self, seed=0, track="town", light="clear", cars=3, people=4, lens=None):
        self.cars, self.people, self.hits = [], [], {"car": 0, "person": 0}
        self.light, self.lens = light, lens or cfg.LENS
        super().__init__(seed, track)
        r = self.rng
        n = len(self.path)
        for i in range(cars):
            self.cars.append({"at": (n * (0.3 + i / max(1, cars)) + r.uniform(-60, 60)) % n,
                              "pace": r.uniform(0.20, 0.28), "v": 0.0,
                              "paint": PAINTS[(seed + i) % len(PAINTS)]})
        for i in range(people):
            self.add_person(i % len(self.crossings), r.choice((1, -1)), wait=r.uniform(0, 6))

    def set_track(self, kind):
        self.track, self.is_road = kind, True
        self.path = TOWN_2_PATH if kind == "town2" else TOWN_PATH
        self.crossings = CROSSINGS_2 if kind == "town2" else CROSSINGS
        clear = self.path[::12]                          # keep trees and houses off the road
        self.trees = [(x, y) for x, y in TREES + [(3.3, 2.0), (4.9, 2.9)] * (kind == "town2")
                      if min(math.dist((x, y), p) for p in clear) > 0.66]
        self.houses = [(x, y, r) for x, y, r in HOUSES
                       if min(math.dist((x, y), p) for p in clear) > r + 0.5]
        self.shades, self.floor_dim = {}, 0
        half = PAINT / 2 + 0.002
        self.grid = bytearray(self.nx * self.ny)
        self._paint(-LANE / 2, LANE / 2, 1)
        self.mine = bytes(self.grid)                     # which floor is our lane
        self._paint(-1.5 * LANE, LANE / 2, ASPHALT)
        self._paint(LANE / 2 - half, LANE / 2 + half, WHITE)
        self._paint(-1.5 * LANE - half, -1.5 * LANE + half, WHITE)
        self._paint(-LANE / 2 - half, -LANE / 2 + half, YELLOW, dashed=True)
        for at in self.crossings:                             # zebra stripes
            (x0, y0), (x1, y1) = self.path[at], self.path[at + 1]
            length = math.hypot(x1 - x0, y1 - y0)
            dx, dy = (x1 - x0) / length, (y1 - y0) / length
            for i in range(-28, 29):
                for j in range(-102, 34):
                    a, o = i * 0.0042, j * 0.0042
                    k = int((y0 + dy * a + dx * o) / self.cell) * self.nx \
                        + int((x0 + dx * a - dy * o) / self.cell)
                    self.grid[k] = WHITE if int((o + 1.5 * LANE) / 0.05) % 2 else ASPHALT
        # Shade is stored coarsely: 5 cm squares.
        self.sw, self.sh = int(self.w / 0.05), int(self.h / 0.05)
        shade = bytearray(self.sw * self.sh)
        spots = [(x + 0.25, y + 0.2, 0.34) for x, y in self.trees]
        spots += [(x + 0.25, y + 0.25, r + 0.15) for x, y, r in self.houses]
        rng = __import__("random").Random(7)
        for _ in range(26):                              # and some from things overhead
            x, y = self.path[rng.randrange(len(self.path))]
            spots.append((x + rng.uniform(-.3, .3), y + rng.uniform(-.3, .3), rng.uniform(.1, .28)))
        for x, y, r in spots:
            for j in range(self.sh):
                for i in range(self.sw):
                    if ((i + .5) * .05 - x) ** 2 + ((j + .5) * .05 - y) ** 2 < r * r:
                        shade[j * self.sw + i] = 1
        self.shade = bytes(shade)

    # --- who is where -------------------------------------------------------------------
    def beside(self, at, offset):
        """A point beside the path. Plus is to the right. Returns x, y and the road's angle."""
        n = len(self.path)
        i, t = int(at) % n, at - int(at)
        (x0, y0), (x1, y1) = self.path[i], self.path[(i + 1) % n]
        a = math.atan2(y1 - y0, x1 - x0)
        return (x0 + (x1 - x0) * t - math.sin(a) * offset,
                y0 + (y1 - y0) * t + math.cos(a) * offset, a)

    def add_person(self, crossing, side=1, wait=0.0, at=None):
        self.people.append({"at": self.crossings[crossing] if at is None else at, "side": side,
                            "offset": 0.62 if side > 0 else -0.92, "wait": wait,
                            "pace": self.rng.uniform(0.10, 0.16), "going": False,
                            "shirt": self.rng.choice(SHIRTS), "guest": at is not None})

    def runs_out(self, metres, pace=0.35):
        """Someone dashes into the road ahead without looking, from our side."""
        self._last = None
        self.add_person(0, 1, at=(self._here() + metres / SPACING) % len(self.path))
        self.people[-1].update(offset=0.34, pace=pace, going=True, rash=True)

    def car_spot(self, car):
        x, y, a = self.beside(car["at"], -LANE)
        return x, y, a + math.pi

    def solid(self):
        out = list(self.obstacles)
        for car in self.cars:
            x, y, a = self.car_spot(car)
            out += [(x + d * math.cos(a), y + d * math.sin(a), 0.075) for d in (-0.07, 0.07)]
        out += [(*self.beside(p["at"], p["offset"])[:2], 0.03) for p in self.people]
        return out

    def move(self, left, right, dt):
        before = self.collisions
        super().move(left, right, dt)
        if self.collisions > before:                     # what did we bump into?
            near = [(math.hypot(x - self.x, y - self.y), "car")
                    for x, y, _ in map(self.car_spot, self.cars)]
            near += [(math.hypot(x - self.x, y - self.y), "person") for x, y in
                     (self.beside(p["at"], p["offset"])[:2] for p in self.people)]
            if near and min(near)[0] < 0.32:
                self.hits[min(near)[1]] += 1
        self._move_cars(dt)
        self._move_people(dt)

    def _gap(self, start, end):
        """Metres along the road from one path point to another, the short way round."""
        n = len(self.path)
        return ((end - start + n / 2) % n - n / 2) * SPACING

    def _move_cars(self, dt):
        for car in self.cars:
            goal = car["pace"]
            for p in self.people:                        # cars give way at crossings
                if -0.95 < p["offset"] < 0.30 and (p["going"] or p["offset"] < -0.3):
                    if 0.10 < self._gap(p["at"], car["at"]) < 0.55 and p["offset"] > -0.62:
                        goal = 0.0
            for other in self.cars:
                if other is not car and 0 < self._gap(other["at"], car["at"]) < 0.55:
                    goal = 0.0
            x, y, a = self.car_spot(car)
            for ox, oy, r in [*self.obstacles, (self.x, self.y, 0.1)]:
                f = (ox - x) * math.cos(a) + (oy - y) * math.sin(a)
                s = -(ox - x) * math.sin(a) + (oy - y) * math.cos(a)
                if 0 < f < 0.45 and abs(s) < r + 0.06:
                    goal = 0.0
            car["v"] += (goal - car["v"]) * min(1, dt / 0.25)
            car["at"] = (car["at"] - car["v"] * dt / SPACING) % len(self.path)

    def _move_people(self, dt):
        here = self._here()
        for p in list(self.people):
            if p["wait"] > 0:
                p["wait"] -= dt
                continue
            kerb = LANE / 2 + 0.08 if p["side"] > 0 else -1.5 * LANE - 0.08
            step = p["pace"] * dt * -p["side"]
            at_kerb = not p["going"] and (p["offset"] - kerb) * p["side"] <= 0
            if at_kerb:
                # Look both ways first, as a sensible person would.
                gap = self._gap(here, p["at"])
                moving = abs(self.vl + self.vr) / 2 > 0.03
                rover_ok = not -0.15 < gap < (0.80 if moving else 0.17)
                cars_ok = all(not -0.15 < self._gap(p["at"], c["at"]) < (
                    0.7 if c["v"] > 0.03 else 0.12) for c in self.cars)
                if not (rover_ok and cars_ok):
                    continue
                p["going"] = True
            # Don't walk into something that's standing on the crossing.
            x, y, _ = self.beside(p["at"], p["offset"] + 0.12 * -p["side"])
            if math.hypot(x - self.x, y - self.y) < 0.15 and not (
                    p.get("rash") and abs(self.vl + self.vr) > 0.04):
                continue
            p["offset"] += step
            end = -0.92 if p["side"] > 0 else 0.62
            if (p["offset"] - end) * p["side"] <= 0:
                if p["guest"]:
                    self.people.remove(p)
                    continue
                p["side"], p["going"] = -p["side"], False
                p["wait"] = self.rng.uniform(3, 12)

    def _here(self):
        """Roughly where the rover is along the path, looking near the last place first."""
        n, last = len(self.path), getattr(self, "_last", None)
        ring = range(n) if last is None else [(last + k) % n for k in range(-40, 41)]
        i = min(ring, key=lambda k: (self.path[k][0] - self.x) ** 2 + (self.path[k][1] - self.y) ** 2)
        if last is not None and math.dist(self.path[i], (self.x, self.y)) > 0.25:
            self._last = None
            return self._here()
        self._last = i
        return i

    # --- pictures -------------------------------------------------------------------------
    def _things(self):
        """Upright things: (distance, kind, x, y, half width, height, lift, extra)."""
        out = [(x, y, "tree", 0.17, 0.50, 0, None) for x, y in self.trees]
        out += [(x, y, "house", r, 0.42, 0, i) for i, (x, y, r) in enumerate(self.houses)]
        out += [(x, y, "cone", r, 0.20, 0, None) for x, y, r in self.obstacles]
        out += [(x, y, "sign", cfg.SIGN_SIZE / 2, cfg.SIGN_SIZE, SIGN_HEIGHT - cfg.SIGN_SIZE / 2,
                 (kind, facing)) for x, y, facing, kind in self.signs]
        for car in self.cars:
            x, y, a = self.car_spot(car)
            seen = math.atan2(self.y - y, self.x - x) - a
            out.append((x, y, "car", 0.075 * abs(math.cos(seen)) + 0.14 * abs(math.sin(seen)),
                        0.115, 0, car["paint"]))
        for p in self.people:
            x, y, _ = self.beside(p["at"], p["offset"])
            out.append((x, y, "person", 0.032, 0.19, 0, p["shirt"]))
        return sorted(((math.hypot(x - self.x, y - self.y), x, y, *rest)
                       for x, y, *rest in out), key=lambda t: -t[0])

    def _paint_of(self, kind, a, b, extra):
        """Colour of an upright thing at a (-1 to 1 across) and b (0 top to 1 foot)."""
        if kind == "person":
            if b < 0.24:
                return (224, 176, 140) if abs(a) < 0.62 and b > 0.07 else (70, 48, 34) \
                    if abs(a) < 0.62 else None
            return extra if b < 0.62 else ((48, 54, 84) if abs(a) < 0.72 and abs(a) > 0.12 else None)
        if kind == "car":
            if b < 0.42:
                return None if abs(a) > 0.78 else ((40, 56, 70) if b > 0.10 and abs(a) < 0.66 else extra)
            if b > 0.82:
                return (28, 28, 30) if 0.45 < abs(a) < 0.92 else None
            return (250, 244, 200) if abs(a) > 0.72 and 0.5 < b < 0.66 else extra
        if kind == "cone":
            return ((240, 236, 228) if 0.45 < b < 0.62 else (232, 98, 30)) \
                if abs(a) < 0.25 + 0.7 * b else None
        if kind == "tree":
            if b < 0.68:
                return (52, 104, 50) if a * a + ((b - 0.34) / 0.34) ** 2 < 1 else None
            return (98, 72, 48) if abs(a) < 0.16 else None
        if kind == "house":
            if b < 0.35:
                return (150, 74, 56) if abs(a) < 0.35 + 2 * b else None
            return (118, 150, 176) if 0.5 < b < 0.7 and 0.3 < abs(a) < 0.65 else (226, 208, 176)
        kind, facing = extra                              # a sign
        return sign_colour(kind, a, 2 * b - 1)

    def draw(self, view, labels=False, fine=False):
        """Draw the scene. Returns RGB bytes, and what each pixel is if asked."""
        W, H, focal, centre = view
        rng, light = self.rng, self.light
        c, s = math.cos(self.heading), math.sin(self.heading)
        x0, y0, cell, nx, grid = self.x, self.y, self.cell, self.nx, self.grid
        w, h, texture, shade, sw = self.w, self.h, self.texture, self.shade, self.sw
        ground = {FLOOR: (96, 142, 82), ASPHALT: (74, 79, 85), WHITE: (226, 227, 222),
                  YELLOW: (222, 180, 50)}
        sky = {"night": (26, 30, 46), "glare": (236, 226, 200)}.get(light, (178, 196, 212))
        sun = rng.uniform(0.82, 1.1) * (0.9 if light == "glare" else 1)
        out, what = bytearray(W * H * 3), bytearray(W * H)
        rough = 13 if light == "night" else 7
        noise = rng.randbytes(W * H)
        for i, ray in enumerate(RAYS[view]):
            k = i * 3
            if ray is None:
                out[k], out[k + 1], out[k + 2] = sky
                continue
            f, side = ray
            gx, gy = x0 + f * c - side * s, y0 + f * s + side * c
            if not (0 <= gx < w and 0 <= gy < h):
                r, g, b = 120, 132, 110
                lit = sun
            else:
                cellk = int(gy / cell) * nx + int(gx / cell)
                r, g, b = ground[grid[cellk]]
                lit = sun * (texture[(int(gy * 60) & 127) * 128 + (int(gx * 60) & 127)] / 208)
                if self.mine[cellk] and f < 1.3:
                    what[i] = MY_LANE
                if light == "shadows" and shade[min(self.sh - 1, int(gy * 20)) * sw
                                                + min(sw - 1, int(gx * 20))]:
                    lit *= 0.45
            if light == "night":                         # only the headlights
                lit *= 0.13 + 1.15 * math.exp(-f / 0.55 - (side / (0.12 + f * 0.45)) ** 2)
            n = (noise[i] * rough >> 7) - rough
            r, g, b = r * lit + n, g * lit + n, b * lit + n
            out[k] = 0 if r < 0 else 255 if r > 255 else int(r)
            out[k + 1] = 0 if g < 0 else 255 if g > 255 else int(g)
            out[k + 2] = 0 if b < 0 else 255 if b > 255 else int(b)
        for thing in self._things():
            self._upright(thing, out, what, view, sun, fine)
        if light == "glare":
            self._glare(out, W, H, focal, centre)
        return (bytes(out), bytes(what)) if labels else bytes(out)

    def _upright(self, thing, out, what, view, sun, fine):
        W, H, focal, centre = view
        far, x, y, kind, half, tall, lift, extra = thing
        if far > 4:
            return
        foot, top = self._in_view(x, y, lift), self._in_view(x, y, lift + tall)
        if foot is None or top is None:
            return
        depth, u, v = foot
        mid, low, high = W / 2 + u * focal, centre + v * focal, centre + top[2] * focal
        wide = half * focal / depth
        lit = sun
        if kind == "sign":
            turn = math.cos(math.atan2(self.y - y, self.x - x) - extra[1])
            wide *= abs(turn)
            if turn < 0:
                return self._pole(out, W, H, mid, low, high, wide)
        if self.light == "night":
            lit *= 0.13 + 1.1 * math.exp(-far / 0.75 - (u / 0.55) ** 2)
        if wide < 0.4 or low - high < 1:
            return
        label = {"car": CAR, "person": PERSON, "cone": CONE}.get(kind, OTHER)
        steps = (0.25, 0.75) if fine else (0.5,)
        share = len(steps) ** 2
        for row in range(max(0, int(high)), min(H, int(low) + 1)):
            for col in range(max(0, int(mid - wide)), min(W, int(mid + wide) + 1)):
                hits, r, g, b = 0, 0, 0, 0
                for dy in steps:
                    for dx in steps:
                        p, q = (col + dx - mid) / wide, (row + dy - high) / (low - high)
                        if -1 <= p <= 1 and 0 <= q <= 1:
                            shade = self._paint_of(kind, p, q, extra)
                            if shade:
                                hits, r, g, b = hits + 1, r + shade[0], g + shade[1], b + shade[2]
                if hits:
                    i = row * W + col
                    if hits * 2 >= share:
                        what[i] = label
                    for j, value in enumerate((r, g, b)):
                        value = (value * lit + out[i * 3 + j] * (share - hits)) / share
                        out[i * 3 + j] = min(255, int(value))

    def _pole(self, out, W, H, mid, low, high, wide):
        for row in range(max(0, int(high)), min(H, int(low) + 1)):
            for col in range(max(0, int(mid - wide)), min(W, int(mid + wide) + 1)):
                k = (row * W + col) * 3
                out[k:k + 3] = bytes((120, 122, 124))

    def _glare(self, out, W, H, focal, centre):
        """A low sun: a bright patch, a streak on the road, and washed-out colours."""
        turn = math.atan2(math.sin(SUN - self.heading), math.cos(SUN - self.heading))
        if abs(turn) > 1.0:
            return
        px = W / 2 + math.tan(turn) * focal
        py = centre - 0.42 * focal
        for row in range(H):
            for col in range(W):
                dx, dy = (col - px) / W, (row - py) / W
                add = 190 * math.exp(-(dx * dx + dy * dy) / 0.05) + 95 * math.exp(-dx * dx / 0.006) + 18
                k = (row * W + col) * 3
                for j in range(k, k + 3):
                    value = out[j] + add
                    out[j] = 255 if value > 255 else int(value)

    def see(self, labels=False):
        """The small colour picture the neural network gets."""
        return self.draw(VIEWS[self.lens], labels)

    def camera(self):
        """The same picture in grey, for the classic method."""
        self.colour = self.see()
        p, wide = self.colour, cfg.SEE_W[self.lens]
        edge = (wide - cfg.FRAME_W) // 2                # only the middle, as it always had
        return bytes((p[k] * 77 + p[k + 1] * 151 + p[k + 2] * 28) >> 8
                     for row in range(cfg.FRAME_H)
                     for k in range((row * wide + edge) * 3, (row * wide + edge + cfg.FRAME_W) * 3, 3))

    def look(self):
        return self.draw(LOOKS[self.lens], fine=True)

    def sign_reach(self):
        return 0.80 * (cfg.LOOK_WIDE[self.lens] / 2 - 6) / LOOK_FOCAL
