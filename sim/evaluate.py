"""Score the driving code over many simulated runs:  python -m sim.evaluate

Every run starts somewhere different (where the camera can see the track), with slightly different motors and different sensor noise.
"""
import argparse
import math
import random

from rover import config as cfg
from rover.vision import find_lane, find_line

from .session import SimSession
from .world import BALL, BOX, STOP, YIELD


HALF_ROVER = 0.09        # metres, to the outside of its wheels


def begin(seed, track="road", mode="line"):
    s = SimSession(seed, track)
    s.world.signs.clear()
    r = random.Random(1000 + seed)
    while True:       # start anywhere the camera can see the track, as a person would
        s.world.place_on_track(r.randrange(len(s.world.path)), r.uniform(-.02, .02),
                               r.uniform(-.15, .15))
        look = find_lane if s.world.is_road else find_line
        if None not in look(s.world.camera()):
            break
    s.last_index = s.world.off_track()[1]
    s.request({"mode": mode})
    return s, r


def run(s, seconds, until=lambda: False):
    end = s.now + seconds
    while s.now < end and not until():
        s.request({})
        s.advance(0.1)


def lap(seed, track="road"):
    s, _ = begin(seed, track)
    offs = []
    run(s, 60, lambda: (offs.append(s.world.off_track()[0]), s.laps >= 1
                        or s.brain.mode != "line")[1])
    return s.laps >= 1, s.now, max(offs)


def obstacle(seed):
    s, r = begin(seed)
    run(s, 1.5)
    ahead = s.world.off_track()[1] + r.randrange(110, 180)
    x, y = s.world.path[ahead % len(s.world.path)]
    s.world.obstacles.append((x, y, 0.09))
    run(s, 12)
    s.advance(0.02)
    stopped = s.power == (0.0, 0.0) and s.world.collisions == 0
    gap = s.closest
    s.world.obstacles.clear()
    before = s.world.trail
    run(s, 5)                        # it waits a few seconds to be sure
    return stopped, gap, s.world.trail - before > 0.3


def sign(seed, kind):
    """Drive past one sign. Returns (stood still for it, cm short of it)."""
    s, r = begin(seed)
    index = s.world.off_track()[1] + r.randrange(110, 600)
    index = s.world.sign_spot(index)
    s.world.add_sign(index, kind)
    x, y = s.world.path[index % len(s.world.path)]
    still, gap = 0.0, None
    passed = None
    while s.now < 34 and (passed is None or s.now < passed + 1):
        s.request({})
        s.advance(0.1)
        if passed is None and s.now > 4 and math.hypot(s.world.x - x, s.world.y - y) < 0.12:
            passed = s.now
        if s.power == (0.0, 0.0):
            still += 0.1
            gap = gap or 100 * (math.hypot(s.world.x - x, s.world.y - y) - 0.10)
    return still >= 1.5, gap, still


def fault(seed, kind):
    """Seconds from a fault until the motor power is zero."""
    s, _ = begin(seed)
    run(s, 2)
    s.request({"fault": kind})
    start = s.now
    while s.now - start < 5:
        s.request({})
        s.advance(0.02)
        if s.power == (0.0, 0.0):
            return s.now - start
    return math.inf


def report(runs):
    seeds = range(runs)
    lines = ["# Simulated results", "",
             "%d runs of each test, in the simulator only. The real rover will differ." % runs,
             "", "| Test | Result |", "|---|---|"]

    def laps(name, track):
        res = [lap(i, track) for i in seeds]
        ok = [r for r in res if r[0]]
        inside = sum(r[2] <= cfg.LANE_WIDTH / 2 - HALF_ROVER for r in res)
        extra = ", average %.0f s, never more than %.1f cm from the middle" % (
            sum(r[1] for r in ok) / len(ok), 100 * max(r[2] for r in ok)) if ok else ""
        lines.append("| Finish a lap, %s | %d of %d%s |" % (name, len(ok), runs, extra))
        if "road" in name:
            lines.append("| Keep every wheel in the lane, %s | %d of %d |" % (name, inside, runs))
    laps("road", "road")
    laps("road with worn paint", "worn")
    laps("fresh tape", "fresh")
    laps("faded tape", "faded")
    laps("tape with a gap", "gap")
    obs = [obstacle(i) for i in seeds]
    gaps = [100 * o[1] for o in obs]
    lines.append("| Stop for an obstacle | %d of %d, leaving %.0f to %.0f cm |" % (
        sum(o[0] for o in obs), runs, min(gaps), max(gaps)))
    lines.append("| Carry on within 5 seconds of it going | %d of %d |" % (sum(o[2] for o in obs), runs))
    res = [sign(i, STOP) for i in seeds]
    good = [x for x in res if x[0]]
    lines.append("| Stop at a stop sign, then go | %d of %d, %.0f to %.0f cm before it |" % (
        len(good), runs, min(x[1] for x in good), max(x[1] for x in good)))
    fooled = sum(sign(i, k)[2] > 0 for i in seeds for k in (BALL, BOX, YIELD))
    lines.append("| Wrongly stop for a red ball, red box or yield sign | %d of %d |" % (
        fooled, 3 * runs))
    for kind, name in (("wifi", "Wi-Fi drops"), ("crash", "Program crashes"),
                       ("jam", "Wheels jam")):
        t = [fault(i, kind) for i in seeds]
        lines.append("| %s | power off in %d of %d, slowest %.2f s |" % (
            name, sum(x < math.inf for x in t), runs, max(t)))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=20)
    text = report(p.parse_args().runs)
    print(text)
    with open("RESULTS.md", "w", encoding="utf-8") as f:
        f.write(text)
