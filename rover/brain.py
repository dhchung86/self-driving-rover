"""The driving program: decides where to go. The guard decides if it may."""
from . import config as cfg
from . import scene
from .net import SceneNet
from .signs import SignReader
from .vision import (LANE_ROWS, TAPE_ROWS, bend_to, find_lane, find_line, lane_blocked,
                     picture_change, upright_thing)


class Brain:
    IDLE, MANUAL, LINE = "idle", "manual", "line"

    def __init__(self):
        self.mode = self.IDLE
        self.track = cfg.TRACK             # "road" or "tape"
        self.note = "Ready"
        self.speed = self.turn = 0.0       # from the control page
        self.link_time = None              # when the page was last heard
        self.near = self.far = 0.0         # where the tape was last seen
        self.line_time = None
        self.found = False                 # seen any tape since starting?
        self.steer = 0.0
        self.last_error = 0.0
        self.last_frame = None
        self.moving = False
        self.sees_line = False
        self.waiting = False               # stopped for something in the way
        self.eyes = cfg.EYES               # "network" or "classic"
        self.net = None
        if self.eyes == "network":
            try:
                self.net = SceneNet()
            except ImportError:            # no numpy here, so use the classic method
                self.eyes = "classic"
        self.seen = None                   # the network's latest labels
        self.blocked = None                # "person", "car" or "cone", if we are waiting
        self.blocked_time = self.wait_start = -9.0
        self.memory = scene.Memory()
        self.last_step = None
        self.close_time = -9.0             # when something was last right in front
        self.asked = (0.0, 0.0)            # speed and turn we last asked for
        self.reader = SignReader()
        self.signs = []                    # latest look: (sureness, metres, box)
        self.votes = []                    # did each of the last looks see a stop sign?
        self.stop_until = None             # standing at a sign until this time
        self.sign_done = False             # already stopped for the sign in view
        self.sign_seen = -9.0

    # --- from the control page -------------------------------------------------
    def heard_from_page(self, now):
        self.link_time = now

    def set_mode(self, mode, now):
        if mode not in (self.IDLE, self.MANUAL, self.LINE):
            return
        self.mode = mode
        self.speed = self.turn = 0.0
        self.line_time, self.found = now, False
        self.wait_start = now
        self.stop_until, self.waiting, self.blocked = None, False, None
        self.last_error = self.steer = self.near = self.far = 0.0
        self.note = {"idle": "Stopped", "manual": "You are driving",
                     "line": "Following the %s" % self.track}[mode]

    def drive(self, speed, turn):
        self.speed = max(-1.0, min(1.0, float(speed)))
        self.turn = max(-1.0, min(1.0, float(turn)))

    # --- called about 5 times a second, with the colour picture ---------------------
    def look_for_signs(self, now, picture):
        self.signs = self.reader.read(picture)
        sure = [s for s in self.signs if s[0] > cfg.SIGN_SURE]
        self.votes = (self.votes + [bool(sure)])[-4:]
        if sure:
            self.sign_seen = now
        elif now - self.sign_seen > 1.0:
            self.sign_done = False                    # that sign is behind us now
        if (sure and self.mode == self.LINE and not self.sign_done
                and self.stop_until is None and sum(self.votes) >= 2
                and min(s[1] for s in sure) < cfg.SIGN_STOP_AT):
            self.stop_until, self.sign_done = now + cfg.SIGN_WAIT, True
            self.note = "Stopped at the stop sign"

    def _at_sign(self, now):
        if self.stop_until is None:
            return False
        if now < self.stop_until:
            return True
        self.stop_until = None
        self.note = "Following the %s" % self.track
        return False

    # --- called about 15 times a second -----------------------------------------
    def step(self, now, frame, distance, colour=None):
        """Return the (left, right) power this program would like."""
        self.moving = picture_change(self.last_frame, frame) > cfg.MOTION_THRESHOLD
        self.last_frame = frame
        self.ahead = 9.0 if distance is None else distance
        use_net = self.net and self.track == "road" and colour
        self.seen = self.net.read(colour) if use_net else None
        if self.seen:
            dt = min(0.3, now - self.last_step) if self.last_step is not None else 0.0
            speed, turn = self.asked
            self.memory.update(dt, speed * cfg.TOP_SPEED, turn * cfg.TOP_SPEED / cfg.TURN_EFFORT,
                               scene.find(self.seen[1], scene.PERSON),
                               len(self.seen[1]) / scene.ROWS / cfg.FRAME_W * 2 * 0.65)
        self.last_step = now

        if self.mode != self.IDLE and (
                self.link_time is None or now - self.link_time > cfg.LINK_TIMEOUT):
            self.set_mode(self.IDLE, now)
            self.note = "Lost the control page, so stopped"
        if self.mode == self.MANUAL:
            speed = self.speed * cfg.MANUAL_SPEED
            turn = self.turn * cfg.MANUAL_TURN
        elif self.mode == self.LINE:
            speed, turn = self._follow(now, frame)
            if self.mode == self.LINE and self._at_sign(now):
                speed = turn = 0.0
        else:
            speed = turn = 0.0
        speed = self._slow_for_obstacle(speed, distance)
        # The camera can't see the floor just in front of the bumper, and the distance sensor
        # has a narrow beam. Someone who has just left the beam may still be in the way.
        if distance is not None and distance < cfg.STOP_DISTANCE:
            self.close_time = now
        if self.mode == self.LINE and now - self.close_time < cfg.CLOSE_WAIT:
            speed = 0.0
        if self.mode == self.LINE:
            self.waiting = speed == 0.0 and self.stop_until is None
            if speed == 0.0:
                turn = 0.0                         # wait still, don't spin
        self.asked = speed, turn
        return speed + turn, speed - turn          # positive turn = to the right

    def _something_ahead(self, now):
        """Should we wait for a person, a car or a cone? Keeps waiting until it's clear."""
        patient = now - self.wait_start > cfg.PATIENCE
        found = scene.in_the_way(self.seen[1], self.near, self.far, patient)
        if not found and not patient and self.memory.waiting_for(self.near, self.far):
            found = "person"
        if found:
            self.blocked, self.blocked_time = found, now
        elif self.blocked and now - self.blocked_time > cfg.WAIT_CLEAR:
            self.blocked = None
        if self.blocked != "person" and now - self.blocked_time > 2.0:
            self.wait_start = now              # a fresh wait starts from here
        return self.blocked

    def _slow_for_obstacle(self, speed, distance):
        if speed <= 0 or distance is None or distance >= cfg.SLOW_DISTANCE:
            return speed
        gap = (distance - cfg.STOP_DISTANCE) / (cfg.SLOW_DISTANCE - cfg.STOP_DISTANCE)
        if gap <= 0.03:
            return 0.0
        return speed * max(0.55, min(1.0, gap))    # too little power won't turn a wheel

    def _follow(self, now, frame):
        if self.seen:
            near, far = scene.lane(*self.seen)
        else:
            find = find_lane if self.track == "road" else find_line
            near, far = find(frame, self.near, self.far)
        self.sees_line = near is not None or far is not None
        if not self.sees_line:
            hidden = self._something_ahead(now) if self.seen else upright_thing(frame)
            if self.found and (self.ahead < cfg.STOP_DISTANCE * 1.3 or hidden):
                self.line_time = now               # something is hiding the road: wait for it
                return 0.0, 0.0
            if not self.found and now - self.line_time > 0.3:
                self.set_mode(self.IDLE, now)
                self.note = "Can't see the %s. Point the rover along it and try again" % self.track
                return 0.0, 0.0
            if now - self.line_time > cfg.LINE_LOST_STOP:
                self.set_mode(self.IDLE, now)
                self.note = "Lost the %s, so stopped" % self.track
                return 0.0, 0.0
            return cfg.LINE_CURVE_SPEED * 0.8, self.steer    # keep turning the same way

        self.line_time, self.found = now, True
        if near is not None:
            self.near = near
        if far is not None:
            self.far = far
        if self.seen:
            if self._something_ahead(now):
                return 0.0, 0.0
        elif self.track == "road" and (upright_thing(frame) or (
                None not in (near, far) and lane_blocked(frame, near, far))):
            return 0.0, 0.0                       # wait for it to go

        # Work out the circle that would take the rover through each point, as a car's
        # driver does in a bend, then blend the two.
        rows = LANE_ROWS if self.track == "road" else TAPE_ROWS
        bends = [(weight, bend_to(point, row)) for weight, point, row in (
            (cfg.LOOK_AHEAD, far, rows[1]), (1 - cfg.LOOK_AHEAD, near, rows[0]))
            if point is not None]
        bend = sum(w * b for w, b in bends) / (sum(w for w, _ in bends) or 1)

        tight = min(1.0, abs(bend) / 3)                    # 3 = a 33 cm radius
        speed = cfg.LINE_SPEED + (cfg.LINE_CURVE_SPEED - cfg.LINE_SPEED) * tight
        steer = cfg.STEER_P * bend * speed * cfg.TURN_EFFORT \
            + cfg.STEER_D * (bend - self.last_error)
        self.steer = max(-0.45, min(0.45, steer))
        self.last_error = bend
        return speed, self.steer
