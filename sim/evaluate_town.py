"""Score the driving in town, with both ways of seeing:  python -m sim.evaluate_town

The laps are driven in the second town, which the network never saw in training.
"""
import argparse
import multiprocessing as mp
import random

from rover import config as cfg
from .session import SimSession
from .town import LIGHTS, SPACING

HALF_ROVER = 0.09


def begin(seed, place, light, eyes, cars=0, people=0):
    s = SimSession(seed, place, light, cars=cars, people=people)
    s.eyes = eyes
    s._new_brain()
    s.world.signs = []
    s.request({"mode": "line"})
    return s


def lap(job):
    seed, light, eyes = job
    s, worst = begin(seed, "town2", light, eyes), 0
    while s.now < 120 and s.laps < 1 and s.brain.mode == "line":
        s.request({})
        s.advance(0.1)
        worst = max(worst, s.off)
    return light, eyes, s.laps >= 1, s.laps >= 1 and worst <= cfg.LANE_WIDTH / 2 - HALF_ROVER


def traffic(job):
    """Three minutes in busy streets. Returns bumps, laps and minutes driven."""
    seed, light, eyes = job
    s = begin(seed, "town", light, eyes, cars=4, people=7)
    while s.now < 180 and s.brain.mode == "line":
        s.request({})
        s.advance(0.1)
    return eyes, s.world.hits["person"], s.world.hits["car"], s.laps, s.brain.mode != "line"


def runs_out(job):
    """Someone dashes out this far ahead. Returns whether they were hit."""
    seed, metres, eyes = job
    s, r = begin(seed, "town", LIGHTS[seed % 4], eyes), random.Random(seed)
    s.world.place_on_track(r.randrange(len(s.world.path)))
    for i in range(70):
        s.request({})
        s.advance(0.1)
        if i == 20:
            s.world.runs_out(metres)
    return metres, eyes, s.world.hits["person"] > 0


def report(runs):
    eyes, names = ("network", "classic"), ("Neural network", "Classic method")
    with mp.Pool() as pool:
        laps = pool.map(lap, [(i, l, e) for l in LIGHTS for e in eyes for i in range(runs)], 1)
        busy = pool.map(traffic, [(i, LIGHTS[i % 4], e) for e in eyes for i in range(runs)], 1)
        dash = pool.map(runs_out, [(i, m, e) for m in (1.0, 0.75, 0.5) for e in eyes
                                   for i in range(runs)], 1)
    out = ["# Simulated results in town", "",
           "%d runs of each test, in the simulator only. The real rover will differ." % runs, "",
           "| A lap of a town it never trained in | %s | %s |" % names,
           "|---|---|---|"]
    for light in LIGHTS:
        cells = ["finished %d of %d, %d kept in lane" % (
            sum(x[2] for x in laps if x[:2] == (light, e)), runs,
            sum(x[3] for x in laps if x[:2] == (light, e))) for e in eyes]
        out.append("| %s | %s | %s |" % (light.capitalize(), *cells))
    out += ["", "| %d minutes in busy traffic, in all four kinds of light | %s | %s |" % (
        3 * runs, *names), "|---|---|---|"]
    for k, title in ((1, "People bumped"), (2, "Cars bumped"), (3, "Laps driven"),
                     (4, "Times it gave up")):
        out.append("| %s | %d | %d |" % (title, *(sum(x[k] for x in busy if x[0] == e) for e in eyes)))
    out += ["", "| Someone runs out without looking | %s | %s |" % names, "|---|---|---|"]
    for m in (1.0, 0.75, 0.5):
        cells = ["hit %d of %d" % (sum(x[2] for x in dash if x[:2] == (m, e)), runs) for e in eyes]
        out.append("| %.0f cm ahead | %s | %s |" % (100 * m, *cells))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=20)
    text = report(p.parse_args().runs)
    print(text)
    with open("RESULTS_TOWN.md", "w", encoding="utf-8") as f:
        f.write(text)
