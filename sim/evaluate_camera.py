"""Does the wider camera prevent bumps?   python -m sim.evaluate_camera --runs 96

Drives the same busy streets with each camera, three minutes at a time. Bumps come in
clusters, as one misjudged person is often bumped several times, so the fair thing to
count is how many runs had any bump at all.
"""
import argparse
import math
import multiprocessing as mp

from rover import config as cfg
from .evaluate_town import begin
from .town import LIGHTS

HALF_VIEW = {"wide": 51, "standard": 33}            # degrees to each side


def drive(job):
    """Returns (lens, people bumped, cars bumped, laps, was the person off to the side first?)."""
    seed, lens = job
    cfg.LENS = lens
    s = begin(seed, "town", LIGHTS[seed % 4], "network", cars=4, people=7)
    w, seen, hidden = s.world, [], None
    while s.now < 180 and s.brain.mode == "line":
        s.request({})
        s.advance(0.1)
        spots = []
        for p in w.people:
            x, y, _ = w.beside(p["at"], p["offset"])
            away = math.hypot(x - w.x, y - w.y)
            ahead = (x - w.x) * math.cos(w.heading) + (y - w.y) * math.sin(w.heading)
            side = -(x - w.x) * math.sin(w.heading) + (y - w.y) * math.cos(w.heading)
            angle = abs(math.degrees(math.atan2(side, ahead - cfg.CAMERA_FORWARD)))
            spots.append((away, angle > HALF_VIEW[lens], id(p)))
        seen = (seen + [spots])[-11:]                # the last second
        if w.hits["person"] and hidden is None:
            who = min(spots)[2]
            past = [out for moment in seen[:-1] for _, out, p in moment if p == who]
            hidden = sum(past) > len(past) / 2
    return lens, w.hits["person"], w.hits["car"], s.laps, hidden


def report(runs, first=0, lenses=tuple(HALF_VIEW)):
    with mp.Pool() as pool:
        got = pool.map(drive, [(i, lens) for lens in lenses for i in range(first, first + runs)], 1)
    rows = {lens: [g for g in got if g[0] == lens] for lens in lenses}
    names = {"wide": "Wide-angle (102 degrees)", "standard": "Standard (66 degrees)"}
    out = ["# Wide-angle or standard camera?", "",
           "%d three-minute runs in busy traffic, in the simulator only." % runs, "",
           "| | %s |" % " | ".join(names[l] for l in lenses), "|---" * (len(lenses) + 1) + "|"]
    for title, count in (
            ("Runs where a person was bumped", lambda r: sum(x[1] > 0 for x in r)),
            ("...where they were off to the side of the camera's view just before",
             lambda r: sum(x[4] is True for x in r)),
            ("People bumped, in all", lambda r: sum(x[1] for x in r)),
            ("Cars bumped, in all", lambda r: sum(x[2] for x in r)),
            ("Laps driven", lambda r: sum(x[3] for x in r))):
        out.append("| %s | %s |" % (title, " | ".join(str(count(rows[l])) for l in lenses)))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=96)
    p.add_argument("--first", type=int, default=0, help="which seed to start from")
    p.add_argument("--lens", choices=tuple(HALF_VIEW), help="try one camera only")
    a = p.parse_args()
    print(report(a.runs, a.first, (a.lens,) if a.lens else tuple(HALF_VIEW)))
