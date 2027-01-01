"""The motor guard: the last check before any power reaches the wheels.

The rest of the program only ASKS for wheel power. The guard decides what the
motors really get. It is deliberately small, so it is easy to read and test.
On the real rover it runs as its own process (see rover/real.py), so it can
still stop the wheels if the driving program crashes.
"""
from . import config as cfg


class MotorGuard:
    def __init__(self, now=0.0):
        self.left = self.right = 0.0      # what the program asked for
        self.command_time = None          # when it last asked
        self.distance = None              # metres, from the distance sensor
        self.distance_time = None
        self.motion_time = now            # when movement was last seen
        self.latched = None               # a stop that needs a person to clear
        self.reason = "waiting"

    # --- information coming in -----------------------------------------------
    def command(self, left, right, now):
        self.left, self.right, self.command_time = left, right, now

    def saw_distance(self, metres, now):
        self.distance, self.distance_time = metres, now

    def saw_motion(self, now):
        self.motion_time = now

    def emergency_stop(self, why="emergency stop"):
        self.latched = why

    def reset(self, now):
        self.latched = None
        self.left = self.right = 0.0
        self.motion_time = now

    # --- the decision ----------------------------------------------------------
    def output(self, now):
        """Return the (left, right) power that is allowed right now, -1 to 1."""
        left, right, self.reason = self._decide(now)
        if abs(left) < 0.05 and abs(right) < 0.05:
            self.motion_time = now        # not trying to move, so not stuck
        elif now - self.motion_time > cfg.STUCK_TIME:
            self.latched = "stuck"
            self.reason = "stuck"
            return 0.0, 0.0
        return left, right

    def _decide(self, now):
        if self.latched:
            return 0.0, 0.0, self.latched
        if self.command_time is None:
            return 0.0, 0.0, "waiting"
        if now - self.command_time > cfg.COMMAND_TIMEOUT:
            return 0.0, 0.0, "no commands"

        limit = cfg.MAX_THROTTLE
        left = max(-limit, min(limit, self.left))
        right = max(-limit, min(limit, self.right))

        if (left + right) / 2 > 0.03:              # asking to go forward?
            if (self.distance_time is None
                    or now - self.distance_time > cfg.SENSOR_TIMEOUT):
                return 0.0, 0.0, "distance sensor silent"
            if self.distance < cfg.STOP_DISTANCE:
                return 0.0, 0.0, "obstacle"
        # Backing away and turning on the spot are always allowed.
        return left, right, "ok"
