"""Connects the real driving code to the virtual room.

handle() takes and returns JSON text. The page uses it the same way whether Python
runs in the browser, on your computer, or on the rover.
"""
import base64
import json
import math

from rover import config as cfg
from rover.brain import Brain
from rover.guard import MotorGuard

from .town import LIGHTS, Town
from .world import BALL, BOX, STOP, YIELD, World

PHYSICS_DT = 0.02          # 50 steps a second
LOOK_DT = 1 / 5            # it looks for signs 5 times a second
BRAIN_DT = 1 / 15          # the camera and brain run 15 times a second

# Settings the page's sliders may change, and how far. Only in the simulator.
TUNABLE = {"LINE_SPEED": (0.25, 0.70), "STEER_P": (0.3, 2.2), "STOP_DISTANCE": (0.05, 0.50)}


class SimSession:
    def __init__(self, seed=1, track="road", light="clear", **town):
        self.eyes, self.lens = cfg.EYES, town.pop("lens", cfg.LENS)
        self.start(seed, track, light, **town)

    def start(self, seed=1, track="road", light="clear", **town):
        self.now = 0.0
        self.sent = {}
        self.off = 0.0
        self.hits = 0
        self.is_town = track.startswith("town")
        self.world = (Town(seed, track, light, lens=self.lens, **town) if self.is_town
                      else World(seed, track))
        self._new_brain()
        self.guard = MotorGuard(self.now)
        self.brain_due = self.look_due = 0.0
        if self.is_town:
            self.world.add_sign(self.world.sign_spot(430), STOP)
            self.world.place_on_track(0)
        elif self.world.is_road:
            for index, kind in ((150, STOP), (510, BALL)):
                self.world.add_sign(index, kind)
        self.picture = self.world.look()
        self.frame = self.world.camera()
        self.reading = None
        self.wifi = True
        self.crashed = False
        self.power = (0.0, 0.0)
        self.laps = 0
        self.progress = 0
        self.last_index = self.world.off_track()[1]
        self.closest = None
        self.log = []
        self.last_reason = None
        self.fault_time = None
        self.say("Ready. Pick a way to drive.")

    def _new_brain(self):
        self.brain = Brain()
        self.brain.track = "road" if self.world.is_road else "tape"
        if self.eyes == "classic" or not self.is_town:
            # The network learned the town's colours. The small tracks use the classic method.
            self.brain.net, self.brain.eyes = None, "classic"

    def say(self, text):
        self.log.append([round(self.now, 1), text])
        del self.log[:-30]

    # --- time ---------------------------------------------------------------------
    def advance(self, seconds):
        for _ in range(max(0, min(50, round(seconds / PHYSICS_DT)))):
            self.step()

    def step(self):
        self.now += PHYSICS_DT
        if self.now >= self.brain_due:
            self.brain_due = self.now + BRAIN_DT
            self._sense_and_think()
        self.power = self.guard.output(self.now)
        self.world.move(*self.power, PHYSICS_DT)
        self._watch()

    def _sense_and_think(self):
        self.frame = self.world.camera()
        reading = self.world.distance()
        if reading is not None:
            self.reading = reading
            self.guard.saw_distance(reading, self.now)
        if self.crashed:
            return                      # a crashed program sends nothing at all
        before = self.brain.mode, self.brain.stop_until is None
        was = self.brain.blocked
        if self.now >= self.look_due:
            self.look_due = self.now + LOOK_DT
            self.picture = self.world.look()
            self.brain.look_for_signs(self.now, self.picture)
        left, right = self.brain.step(self.now, self.frame, self.reading,
                                      self.world.colour if self.is_town else None)
        self.guard.command(left, right, self.now)
        if self.brain.moving:
            self.guard.saw_motion(self.now)
        if before != (self.brain.mode, self.brain.stop_until is None):
            self.say(self.brain.note)
        if self.brain.blocked != was and self.brain.blocked:
            self.say({"person": "Waiting for someone to cross", "car": "A car is in our lane",
                      "cone": "A cone is in our lane"}[self.brain.blocked])

    def _watch(self):
        reason = self.guard.reason
        if reason != self.last_reason:
            words = {"no commands": "Guard: no commands from the program, motors off",
                     "stuck": "Guard: trying to move but not moving, motors off",
                     "obstacle": "Guard: something is close, no driving forward",
                     "distance sensor silent": "Guard: distance sensor is silent",
                     "emergency stop": "Emergency stop"}
            if reason in words:
                self.say(words[reason])
            self.last_reason = reason
        if self.fault_time is not None and self.power == (0.0, 0.0):
            self.say("Power was cut %.2f s after the fault" % (self.now - self.fault_time))
            self.fault_time = None
        if self.is_town:
            hits = sum(self.world.hits.values())
            if hits > self.hits:
                self.say("Bumped a %s" % max(self.world.hits, key=self.world.hits.get))
            self.hits = hits
        if self.world.obstacles:
            gap = min(math.hypot(self.world.x - x, self.world.y - y) - r - 0.10
                      for x, y, r in self.world.obstacles)
            self.closest = gap if self.closest is None else min(self.closest, gap)
        if round(self.now / PHYSICS_DT) % 5:
            return
        self.off, i = self.world.off_track()
        moved = (i - self.last_index + len(self.world.path) // 2) % len(self.world.path) - len(self.world.path) // 2
        self.last_index = i
        if abs(moved) < 60:
            self.progress += moved
        if self.progress >= len(self.world.path):
            self.progress -= len(self.world.path)
            self.laps += 1
            self.say("Lap %d done" % self.laps)

    # --- requests from the page ------------------------------------------------------
    def request(self, msg):
        now, brain = self.now, self.brain
        if self.wifi and not self.crashed:
            brain.heard_from_page(now)
            if "mode" in msg:
                brain.set_mode(msg["mode"], now)
                self.say(brain.note)
            if "drive" in msg and brain.mode == Brain.MANUAL:
                brain.drive(*msg["drive"])
        if msg.get("stop") and self.wifi:
            self.guard.emergency_stop()
            brain.set_mode(Brain.IDLE, now)
        if msg.get("reset"):
            self.guard.reset(now)
            brain.set_mode(Brain.IDLE, now)
            self.say("Stop cleared")
        if msg.get("go"):
            self._get_going()
        if "person" in msg and self.is_town:
            if msg["person"] == "runs":
                self.world.runs_out(0.75)
                self.say("Someone ran out")
            elif len(self.world.people) < 10:
                here = self.world.off_track()[1]
                self.world.add_person(0, 1, at=(here + 95) % len(self.world.path))
                self.world.people[-1]["offset"] = 0.40
                self.say("Someone wants to cross")
        if "sign" in msg:
            self._add_sign(msg["sign"])
        fault = msg.get("fault")
        if fault == "wifi":
            self.wifi = not self.wifi
            self.say("Wi-Fi is back" if self.wifi else "Fault: the Wi-Fi dropped")
        elif fault == "crash":
            self.crashed = not self.crashed
            if not self.crashed:
                self._new_brain()
            self.say("Fault: the driving program crashed" if self.crashed
                     else "Program restarted")
        elif fault == "jam":
            self.world.jammed = not self.world.jammed
            self.say("Fault: the wheels are jammed" if self.world.jammed
                     else "Wheels are free")
        if fault and self.power != (0.0, 0.0):
            self.fault_time = now
        for name, value in msg.get("tune", {}).items():
            low, high = TUNABLE[name]
            setattr(cfg, name, max(low, min(high, float(value))))
        if "obstacle" in msg:
            self._toggle_obstacle(*msg["obstacle"])
        if "restart" in msg:
            sent = self.sent
            again = msg["restart"]
            self.eyes = "classic" if again.get("eyes") == "classic" else "network"
            self.lens = "standard" if again.get("lens") == "standard" else "wide"
            light = again.get("light", "clear")
            self.start(again.get("seed", 1), again.get("track", "road"),
                       light if light in LIGHTS else "clear")
            self.sent = sent

    def _get_going(self):
        """One button that clears whatever stopped the rover, and sets off again."""
        w = self.world
        fixed = []
        if self.crashed:
            fixed.append("restarted the program")
        if not self.wifi:
            fixed.append("reconnected the Wi-Fi")
        if w.jammed:
            fixed.append("freed the wheels")
        self.crashed, self.wifi, w.jammed = False, True, False
        ahead = [o for o in w.obstacles if math.hypot(o[0] - w.x, o[1] - w.y) < 0.75]
        if ahead:
            fixed.append("moved the cone" if len(ahead) == 1 else "moved the cones")
            w.obstacles = [o for o in w.obstacles if o not in ahead]
        off, index = w.off_track()
        x1, y1 = w.path[(index + 3) % len(w.path)]
        x0, y0 = w.path[index]
        turn = math.atan2(y1 - y0, x1 - x0) - w.heading
        if off > 0.06 or abs(math.atan2(math.sin(turn), math.cos(turn))) > 0.5:
            w.place_on_track(index)
            fixed.append("put it back on the %s" % self.brain.track)
        self._new_brain()
        self.guard.reset(self.now)
        self.brain.heard_from_page(self.now)
        self.brain.set_mode(Brain.LINE, self.now)
        self.say((", ".join(fixed) + ". Off we go" if fixed else "Off we go").capitalize())

    def _add_sign(self, kind):
        """Add a sign a little way ahead of the rover."""
        w = self.world
        if kind not in (STOP, BALL, BOX, YIELD) or not w.is_road:
            return
        # Keep its speed: looking for a good spot moves a pretend rover along the road.
        speeds = w.vl, w.vr
        spot = w.sign_spot(w.off_track()[1] + 75)
        w.vl, w.vr = speeds
        x, y = w.path[spot % len(w.path)]
        w.signs = [s for s in w.signs if math.hypot(s[0] - x, s[1] - y) > 0.36]   # make room
        w.add_sign(spot, kind)
        self.say("Stop sign added" if kind == STOP else "Look-alike added")

    def _toggle_obstacle(self, x, y):
        w = self.world
        for sign in w.signs:
            if math.hypot(sign[0] - x, sign[1] - y) < 0.08:
                w.signs.remove(sign)
                self.say("Sign removed")
                return
        for ob in w.obstacles:
            if math.hypot(ob[0] - x, ob[1] - y) < ob[2] + 0.06:
                w.obstacles.remove(ob)
                self.say("Obstacle removed")
                return
        if len(w.obstacles) < 8 and math.hypot(w.x - x, w.y - y) > 0.28:
            w.obstacles.append((float(x), float(y), 0.09))
            self.closest = None
            self.say("Obstacle placed")

    def handle(self, text):
        msg = self.sent = json.loads(text)
        self.request(msg)
        if "dt" in msg:
            self.advance(msg["dt"])
        return json.dumps(self.state(msg.get("first", False)))

    def state(self, first=False):
        w, b, g = self.world, self.brain, self.guard
        out = {
            "sim": True, "time": round(self.now, 2), "mode": b.mode, "note": b.note,
            "guard": g.reason, "latched": g.latched, "power": [round(p, 3) for p in self.power],
            "distance": self.reading, "camera": base64.b64encode(self.frame).decode(),
            "sees": b.sees_line and b.mode == Brain.LINE, "near": b.near, "far": b.far,
            "x": w.x, "y": w.y, "heading": w.heading,
            "obstacles": w.obstacles, "laps": self.laps, "lap_part": self.progress / len(w.path),
            "speed": (w.vl + w.vr) / 2, "closest": self.closest, "bumps": w.collisions,
            "wifi": self.wifi, "crashed": self.crashed, "jammed": w.jammed,
            "signs": w.signs, "look": base64.b64encode(self.picture).decode(),
            "reads": [[round(p, 2), round(d, 2), box] for p, d, box in b.signs],
            "waiting": b.waiting and b.mode == Brain.LINE,
            "sign_wait": max(0, round(b.stop_until - self.now, 1)) if b.stop_until else 0,
            "blocked": b.blocked if b.mode == Brain.LINE else None, "eyes": b.eyes,
            "light": w.light, "lens": self.lens, "log": self.log,
            "track": w.track, "off": self.off, "rows": [29, 19] if w.is_road else [40, 23],
        }
        if self.is_town:
            out["cars"] = [[*w.car_spot(c), c["paint"]] for c in w.cars]
            out["people"] = [[*w.beside(p["at"], p["offset"])[:2], p["shirt"]] for p in w.people]
            out["colour"] = base64.b64encode(w.colour).decode()
            if b.seen:
                out["labels"] = base64.b64encode(b.seen[1]).decode()
        if first or "restart" in self.sent:
            out["map"] = {"w": w.w, "h": w.h, "path": w.path, "frame": [cfg.FRAME_W, cfg.FRAME_H],
                          "look": [cfg.LOOK_W, cfg.LOOK_H],
                          "stop": cfg.STOP_DISTANCE, "lane": cfg.LANE_WIDTH,
                          "trees": getattr(w, "trees", []), "houses": getattr(w, "houses", []),
                          "crossings": [w.beside(c, 0) for c in getattr(w, "crossings", [])],
                          "tune": {k: [getattr(cfg, k), *v] for k, v in TUNABLE.items()}}
        return out
