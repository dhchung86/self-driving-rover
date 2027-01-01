"""A virtual room: floor, tape, obstacles, and a rover with imperfect motors.

This stands in for the real hardware. It gives the brain the same three things the
real rover does (a camera frame, a distance, and wheels), and nothing else.
"""
import math
import random

from rover import config as cfg

ROOM_W, ROOM_H = 4.0, 3.0          # metres
CELL = 0.004                        # floor map resolution
NX, NY = int(ROOM_W / CELL), int(ROOM_H / CELL)
TAPE_WIDTH = 0.019
BODY_RADIUS = 0.12
NOSE = 0.10                         # distance sensor, ahead of the middle
FULL_SPEED = 0.62                   # m/s at throttle 1
WHEEL_GAP = 0.15
SKID = 1.7                          # four fixed wheels scrub, so turns are slower
DEAD_ZONE = 0.12                    # below this a motor hums but doesn't turn

# The camera's place on the rover comes from the rover's own settings.
CAM_H, CAM_X = cfg.CAMERA_HEIGHT, cfg.CAMERA_FORWARD
CAM_TILT, CAM_FOV = math.radians(cfg.CAMERA_TILT), math.radians(cfg.CAMERA_WIDTH)

TRACK = [(0.70, 0.75), (1.40, 0.55), (2.20, 0.62), (3.00, 0.55), (3.45, 1.00),
         (3.35, 1.60), (2.85, 1.85), (2.60, 2.25), (2.05, 2.45), (1.55, 2.10),
         (1.10, 2.25), (0.60, 2.00), (0.50, 1.35)]


def smooth_loop(points, per_segment=60):
    """A smooth closed curve through the points (Catmull-Rom)."""
    out, n = [], len(points)
    for i in range(n):
        p0, p1, p2, p3 = (points[(i + k) % n] for k in (-1, 0, 1, 2))
        for s in range(per_segment):
            t = s / per_segment
            out.append(tuple(
                0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                       + (3 * b - a - 3 * c + d) * t ** 3)
                for a, b, c, d in zip(p0, p1, p2, p3)))
    return out


# The road's bends are gentler, as a road is much wider than tape. These points are the
# middle of OUR lane: the right-hand one, on the inside of the loop.
ROAD = [(0.95, 0.72), (1.55, 0.62), (2.25, 0.70), (2.90, 0.64), (3.36, 1.00),
        (3.38, 1.60), (3.12, 2.18), (2.55, 2.38), (2.00, 2.22), (1.45, 2.34),
        (0.88, 2.22), (0.60, 1.72), (0.58, 1.16)]

TAPE_PATH, ROAD_PATH = smooth_loop(TRACK), smooth_loop(ROAD)

# What each spot on the floor is, and how bright it looks to the camera.
FLOOR, TAPE, ASPHALT, WHITE, YELLOW = range(5)
PAINT = 0.018
DASH, DASH_GAP = 0.10, 0.08


def _camera_rays():
    """For each pixel: (forward, sideways) floor point in metres, or None for sky."""
    W, H = cfg.FRAME_W, cfg.FRAME_H
    focal = (W / 2) / math.tan(CAM_FOV / 2)
    rays = []
    for row in range(H):
        v = (row + 0.5 - H / 2) / focal
        for col in range(W):
            u = (col + 0.5 - W / 2) / focal
            down = math.sin(CAM_TILT) + v * math.cos(CAM_TILT)
            ahead = math.cos(CAM_TILT) - v * math.sin(CAM_TILT)
            if down <= 0.03:
                rays.append(None)
            else:
                k = CAM_H / down
                rays.append((CAM_X + ahead * k, u * k))
    return rays


RAYS = _camera_rays()


# --- signs ---------------------------------------------------------------------------
LETTERS = ("111011101110111", "100001001010101", "111001001010111",
           "001001001010100", "111001001110100")                      # S T O P
STOP, YIELD, BALL, BOX = "stop", "yield", "ball", "box"              # the last three are look-alikes
SIGN_FROM_LANE = cfg.LANE_WIDTH / 2 + 0.08                            # metres right of our lane
SIGN_HEIGHT = 0.085                                                    # middle of the sign
LOOK_FOCAL = (cfg.LOOK_W / 2) / math.tan(CAM_FOV / 2)


def sign_colour(kind, a, b):
    """Colour of a sign at (a, b), each from -1 to 1 across its face. None is see-through."""
    red, white = (196, 24, 32), (240, 240, 236)
    if kind == STOP:
        if abs(a) + abs(b) > 1.414:
            return None
        if max(abs(a), abs(b)) > 0.92 or abs(a) + abs(b) > 1.31:
            return white
        col, row = int((a + 0.75) / 0.1), int((b + 0.35) / 0.14)
        if a > -0.75 and b > -0.35 and col < 15 and row < 5 and LETTERS[row][col] == "1":
            return white
        return red
    if kind == YIELD:                                   # a triangle, point down
        edge = 1 - abs(a) * 2 - b
        if edge < 0 or b < -1:
            return None
        return red if edge < 0.55 or b < -0.7 else white
    if kind == BALL:
        return red if a * a + b * b <= 1 else None
    return red                                          # BOX


def _look_rays():
    rays = []
    for row in range(cfg.LOOK_H):
        v = (row + 0.5 - cfg.LOOK_H) / LOOK_FOCAL
        down = math.sin(CAM_TILT) + v * math.cos(CAM_TILT)
        ahead = math.cos(CAM_TILT) - v * math.sin(CAM_TILT)
        for col in range(cfg.LOOK_W):
            u = (col + 0.5 - cfg.LOOK_W / 2) / LOOK_FOCAL
            rays.append(None if down <= 0.03 else
                        (CAM_X + ahead * CAM_H / down, u * CAM_H / down))
    return rays


LOOK_RAYS = _look_rays()


class World:
    w, h, cell = ROOM_W, ROOM_H, CELL
    nx, ny = NX, NY
    light = "clear"

    def __init__(self, seed=0, track="road"):
        self.rng = random.Random(seed)
        r = self.rng
        # No two motors are the same: each side is a few percent off.
        self.left_gain = 1 + r.uniform(-0.05, 0.05)
        self.right_gain = 1 + r.uniform(-0.05, 0.05)
        self.texture = bytes(r.randrange(190, 226) for _ in range(128 * 128))
        self.obstacles = []            # (x, y, radius)
        self.signs = []                # (x, y, direction it faces, kind)
        self.jammed = False
        self.set_track(track)
        self.place_on_track(0)
        self.trail = 0.0
        self.collisions = 0
        self._touching = False

    # --- setting up ------------------------------------------------------------
    def set_track(self, kind):
        """road, worn (road with faded paint), fresh, faded or gap (kinds of tape)."""
        self.track = kind
        self.is_road = kind in ("road", "worn")
        self.path = ROAD_PATH if self.is_road else TAPE_PATH
        self.shades = {TAPE: 158 if kind == "faded" else 45, ASPHALT: 72,
                       WHITE: 138 if kind == "worn" else 225,
                       YELLOW: 124 if kind == "worn" else 180}
        self.floor_dim = 85 if self.is_road else 0       # grass is darker than a floor
        self.grid = bytearray(self.nx * self.ny)
        if self.is_road:
            lane, half = cfg.LANE_WIDTH, PAINT / 2
            self._paint(-1.5 * lane, lane / 2, ASPHALT)
            self._paint(lane / 2 - half, lane / 2 + half, WHITE)
            self._paint(-1.5 * lane - half, -1.5 * lane + half, WHITE)
            self._paint(-lane / 2 - half, -lane / 2 + half, YELLOW, dashed=True)
        else:
            self._paint(-TAPE_WIDTH / 2, TAPE_WIDTH / 2, TAPE, gap=kind == "gap")

    def _paint(self, start, end, what, dashed=False, gap=False):
        """Paint a stripe that runs along the path, between two sideways offsets."""
        path, grid, n, along = self.path, self.grid, len(self.path), 0.0
        across = [start + (end - start) * i / max(1, int((end - start) / (self.cell * 0.75)))
                  for i in range(max(1, int((end - start) / (self.cell * 0.75))) + 1)]
        for i, (x0, y0) in enumerate(path):
            x1, y1 = path[(i + 1) % n]
            length = math.hypot(x1 - x0, y1 - y0)
            skip = gap and 330 <= i < 352
            steps = int(length / (self.cell * 0.75)) + 1
            dx, dy = (x1 - x0) / length, (y1 - y0) / length
            for s in range(steps):
                t = s / steps * length
                if skip or dashed and (along + t) % (DASH + DASH_GAP) > DASH:
                    continue
                x, y = x0 + dx * t, y0 + dy * t
                for o in across:                         # right of the path is (-dy, dx)
                    c, r = int((x - dy * o) / self.cell), int((y + dx * o) / self.cell)
                    if 0 <= c < self.nx - 1 and 0 <= r < self.ny - 1:
                        k = r * self.nx + c
                        grid[k] = grid[k + 1] = grid[k + self.nx] = what
            along += length

    def place_on_track(self, index, sideways=0.0, twist=0.0):
        x0, y0 = self.path[index % len(self.path)]
        x1, y1 = self.path[(index + 3) % len(self.path)]
        self.heading = math.atan2(y1 - y0, x1 - x0) + twist
        self.x = x0 - sideways * math.sin(self.heading)
        self.y = y0 + sideways * math.cos(self.heading)
        self.vl = self.vr = 0.0
        self._touching = False

    # --- physics -----------------------------------------------------------------
    def move(self, left, right, dt):
        """Advance the rover by dt seconds. y points down the map, like a screen."""
        def target(throttle, gain):
            if self.jammed or abs(throttle) < DEAD_ZONE:
                return 0.0
            return throttle * gain * FULL_SPEED
        catch_up = min(1.0, dt / 0.10)             # motors take a moment to respond
        self.vl += (target(left, self.left_gain) - self.vl) * catch_up
        self.vr += (target(right, self.right_gain) - self.vr) * catch_up
        v = (self.vl + self.vr) / 2
        self.heading += (self.vl - self.vr) / (WHEEL_GAP * SKID) * dt
        x = self.x + v * math.cos(self.heading) * dt
        y = self.y + v * math.sin(self.heading) * dt
        hit = not (BODY_RADIUS < x < self.w - BODY_RADIUS
                   and BODY_RADIUS < y < self.h - BODY_RADIUS)
        for ox, oy, r in self.solid():
            near = math.hypot(x - ox, y - oy)
            if near < r + BODY_RADIUS and near < math.hypot(self.x - ox, self.y - oy):
                hit = True
        if hit:
            if not self._touching:
                self.collisions += 1
        else:
            self.trail += abs(v) * dt
            self.x, self.y = x, y
        self._touching = hit

    def solid(self):
        """Everything that can be bumped into, as (x, y, radius)."""
        return self.obstacles

    # --- sensors ------------------------------------------------------------------
    def distance(self):
        """What the ultrasonic sensor reports: metres, or None for a missed echo."""
        if self.rng.random() < 0.02:
            return None
        nx = self.x + NOSE * math.cos(self.heading)
        ny = self.y + NOSE * math.sin(self.heading)
        best, solid = 4.0, self.solid()
        for deg in (-14, -7, 0, 7, 14):            # sound spreads out in a cone
            a = self.heading + math.radians(deg)
            dx, dy = math.cos(a), math.sin(a)
            if abs(dx) > 1e-6:
                best = min(best, ((self.w if dx > 0 else 0) - nx) / dx)
            if abs(dy) > 1e-6:
                best = min(best, ((self.h if dy > 0 else 0) - ny) / dy)
            for ox, oy, r in solid:
                along = (ox - nx) * dx + (oy - ny) * dy
                off = (ox - nx) ** 2 + (oy - ny) ** 2 - along ** 2
                if along > 0 and off < r * r:
                    best = min(best, along - math.sqrt(r * r - off))
        return max(0.02, best + self.rng.gauss(0, 0.004))

    def camera(self):
        """Draw what the camera would see, one pixel at a time."""
        c, s = math.cos(self.heading), math.sin(self.heading)
        x0, y0 = self.x, self.y
        grid, texture, shades, dim = self.grid, self.texture, self.shades, self.floor_dim
        out = bytearray(len(RAYS))
        flicker = self.rng.randrange(-4, 5)
        for i, ray in enumerate(RAYS):
            if ray is None:
                out[i] = 175
                continue
            f, side = ray
            gx, gy = x0 + f * c - side * s, y0 + f * s + side * c
            if not (0 <= gx < self.w and 0 <= gy < self.h):
                out[i] = 150                       # the wall
                continue
            what = grid[int(gy / self.cell) * self.nx + int(gx / self.cell)]
            grain = texture[(int(gy * 60) & 127) * 128 + (int(gx * 60) & 127)]
            if what == FLOOR:
                out[i] = grain - dim + flicker
            elif what == TAPE:
                out[i] = shades[TAPE] + flicker
            else:                                        # road surface is a little rough
                out[i] = shades[what] + (grain - 208) // 2 + flicker
        for sx, sy, _, _ in self.signs:
            self._draw_sign(out, sx, sy)
        for ox, oy, r in self.obstacles:
            self._draw_obstacle(out, ox, oy, r)
        return bytes(out)

    def _draw_obstacle(self, out, ox, oy, r):
        W, H = cfg.FRAME_W, cfg.FRAME_H
        c, s = math.cos(self.heading), math.sin(self.heading)
        f = (ox - self.x) * c + (oy - self.y) * s - CAM_X
        side = -(ox - self.x) * s + (oy - self.y) * c
        if f - r < 0.03 or f > 2.5:
            return
        focal = (W / 2) / math.tan(CAM_FOV / 2)
        near = f - r * 0.8

        def row_of(height):
            z = near * math.cos(CAM_TILT) + (CAM_H - height) * math.sin(CAM_TILT)
            y = (CAM_H - height) * math.cos(CAM_TILT) - near * math.sin(CAM_TILT)
            return H / 2 + focal * y / max(z, 0.02)
        top, bottom = int(max(0, row_of(0.20))), int(min(H, row_of(0.0)))
        mid, half = W / 2 + focal * side / near, focal * r / near
        for row in range(top, bottom):
            for col in range(int(max(0, mid - half)), int(min(W, mid + half))):
                out[row * W + col] = 110

    def add_sign(self, index, kind=STOP):
        """Put a sign beside our lane, facing the traffic."""
        x0, y0 = self.path[index % len(self.path)]
        x1, y1 = self.path[(index + 3) % len(self.path)]
        a = math.atan2(y1 - y0, x1 - x0)
        self.signs.append((x0 - SIGN_FROM_LANE * math.sin(a), y0 + SIGN_FROM_LANE * math.cos(a),
                           a + math.pi, kind))

    def sign_spot(self, start):
        """The first place from here on where a driver in our lane could read a sign.

        The camera sees 66 degrees. Round a right-hand bend, a sign beside the road is out
        of its view, so signs go where they can be seen for long enough, as on real roads.
        """
        here, kept = (self.x, self.y, self.heading), self.signs
        reach = self.sign_reach()
        for index in range(start, start + len(self.path), 5):
            self.signs = []
            self.add_sign(index)
            x, y = self.signs[0][:2]
            run = best = 0
            for back in range(95, 20, -3):
                self.place_on_track(index - back)
                spot = self._in_view(x, y, SIGN_HEIGHT)
                seen = spot and 0.3 < spot[0] < 0.95 and abs(spot[1]) < reach
                run = run + 1 if seen else 0
                if run >= 10 and spot[0] < cfg.SIGN_STOP_AT:
                    best = run
            if best:
                break
        self.signs = kept
        (self.x, self.y, self.heading) = here
        return index

    def sign_reach(self):
        """How far to the side a sign can be read, with room for a little wandering."""
        return 0.80 * (cfg.LOOK_W / 2 - 6) / LOOK_FOCAL

    def _in_view(self, x, y, height):
        """Where a point appears: (depth, right, down), with the last two per unit depth."""
        c, s = math.cos(self.heading), math.sin(self.heading)
        f = (x - self.x) * c + (y - self.y) * s - CAM_X
        side = -(x - self.x) * s + (y - self.y) * c
        drop = CAM_H - height
        depth = f * math.cos(CAM_TILT) + drop * math.sin(CAM_TILT)
        if depth < 0.05 or f < 0.05:
            return None
        return depth, side / depth, (drop * math.cos(CAM_TILT) - f * math.sin(CAM_TILT)) / depth

    def look(self):
        """A sharper colour picture of the top half of the view, for reading signs."""
        W, H, rng = cfg.LOOK_W, cfg.LOOK_H, self.rng
        c, s = math.cos(self.heading), math.sin(self.heading)
        sun = rng.uniform(0.72, 1.12)                     # passing clouds
        ground = {FLOOR: (96, 142, 82) if self.is_road else (212, 212, 206),
                  TAPE: (45, 45, 46), ASPHALT: (74, 79, 85), WHITE: (225, 226, 222),
                  YELLOW: (222, 180, 50)}
        out = bytearray(W * H * 3)
        noise = rng.randbytes(W * H)
        for i, ray in enumerate(LOOK_RAYS):
            if ray is None:
                colour = (178, 190, 200)
            else:
                gx, gy = self.x + ray[0] * c - ray[1] * s, self.y + ray[0] * s + ray[1] * c
                if 0 <= gx < self.w and 0 <= gy < self.h:
                    colour = ground[self.grid[int(gy / self.cell) * self.nx + int(gx / self.cell)]]
                else:
                    colour = (160, 156, 150)
            n = (noise[i] & 15) - 8
            for k in range(3):
                out[i * 3 + k] = max(0, min(255, int(colour[k] * sun) + n))

        things = [(math.hypot(x - self.x, y - self.y), "cone", x, y, r, 0)
                  for x, y, r in self.obstacles]
        things += [(math.hypot(x - self.x, y - self.y), kind, x, y, cfg.SIGN_SIZE / 2, facing)
                   for x, y, facing, kind in self.signs]
        for _, kind, x, y, half, facing in sorted(things, reverse=True):    # far ones first
            spot = self._in_view(x, y, 0.10 if kind == "cone" else SIGN_HEIGHT)
            if spot is None:
                continue
            depth, u, v = spot
            px, py = W / 2 + u * LOOK_FOCAL, H + v * LOOK_FOCAL
            tall = (0.10 if kind == "cone" else half) * LOOK_FOCAL / depth
            # A sign looks thinner from the side.
            toward = math.atan2(self.y - y, self.x - x)
            turn = 1.0 if kind == "cone" else math.cos(toward - facing)
            wide = half * LOOK_FOCAL / depth * abs(turn)
            if wide < 0.5:
                continue
            for row in range(max(0, int(py - tall)), min(H, int(py + tall) + 2)):
                for col in range(max(0, int(px - wide)), min(W, int(px + wide) + 2)):
                    mix, hits = [0, 0, 0], 0
                    for dy in (0.25, 0.75):
                        for dx in (0.25, 0.75):
                            a, b = (col + dx - px) / wide, (row + dy - py) / tall
                            if abs(a) > 1 or abs(b) > 1:
                                continue
                            if kind == "cone":
                                shade = ((240, 236, 228) if -0.1 < b < 0.25 else (232, 98, 30)) \
                                    if abs(a) < 0.25 + 0.35 * (b + 1) else None
                            elif turn < 0:
                                shade = (120, 122, 124) if sign_colour(kind, a, b) else None
                            else:
                                shade = sign_colour(kind, a, b)
                            if shade:
                                hits += 1
                                mix = [m + q for m, q in zip(mix, shade)]
                    if hits:
                        k = (row * W + col) * 3
                        for j in range(3):
                            value = mix[j] * sun + out[k + j] * (4 - hits)
                            out[k + j] = max(0, min(255, int(value / 4) + rng.randrange(-7, 8)))
        return bytes(out)

    def _draw_sign(self, out, x, y):
        """The same sign in the small grey picture."""
        W, H = cfg.FRAME_W, cfg.FRAME_H
        focal = (W / 2) / math.tan(CAM_FOV / 2)
        top, foot = self._in_view(x, y, SIGN_HEIGHT + 0.037), self._in_view(x, y, 0.0)
        plate = self._in_view(x, y, SIGN_HEIGHT - 0.037)
        if None in (top, foot, plate):
            return
        mid, half = W / 2 + plate[1] * focal, 0.037 * focal / plate[0]
        for row in range(max(0, int(H / 2 + top[2] * focal)),
                         min(H, int(H / 2 + foot[2] * focal))):
            reach = half if row < H / 2 + plate[2] * focal else 0.5
            for col in range(max(0, int(mid - reach)), min(W, int(mid + reach) + 1)):
                out[row * W + col] = 100

    def off_track(self):
        """Distance from the rover's middle to the path, and where along the loop."""
        d, i = min(((self.x - px) ** 2 + (self.y - py) ** 2, i)
                   for i, (px, py) in enumerate(self.path))
        return math.sqrt(d), i
