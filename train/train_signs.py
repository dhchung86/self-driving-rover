"""Teach the network to tell stop signs from look-alikes:  python -m train.train_signs

Needs numpy, for the training only. It makes its own pictures with the simulator, keeps
some back that the network never learns from, and scores itself on those.
"""
import json
import math
import random
from pathlib import Path

import numpy as np

from rover import config as cfg
from rover.signs import SignReader, patch, red_patches
from sim.town import LIGHTS, Town
from sim.world import BALL, BOX, LOOK_FOCAL, SIGN_HEIGHT, STOP, YIELD, World

HIDDEN = 16
OUT = Path(__file__).parent.parent / "rover" / "sign_model.json"


def pictures(count, seed):
    """Yield (patch, is_stop, kind, metres) from random places on the road."""
    r, made = random.Random(seed), 0
    small, town = World(seed, "road"), Town(seed, cars=2, people=3)
    while made < count:
        world = r.choice((small, town, town))
        if world is town:                          # red cars and shirts are good look-alikes
            town.light, town.lens = r.choice(LIGHTS), r.choice(("wide", "wide", "standard"))
            for thing, key in [(c, "paint") for c in town.cars] + [(p, "shirt") for p in town.people]:
                thing[key] = (r.randrange(150, 230), r.randrange(15, 70), r.randrange(15, 70)) \
                    if r.random() < 0.6 else tuple(r.randrange(20, 240) for _ in range(3))
        kind = r.choice([STOP, STOP, STOP, YIELD, BALL, BOX, "cone"])
        world.signs.clear()
        world.obstacles.clear()
        here, away = r.randrange(len(world.path)), r.uniform(0.38, 1.1)
        steps, d = 0, 0.0
        while d < away:
            a, b = world.path[(here + steps) % len(world.path)], world.path[(here + steps + 1) % len(world.path)]
            d, steps = d + math.dist(a, b), steps + 1
        if world is town:
            town._last = None
            for car in town.cars:
                car["at"] = (here + r.randrange(20, 150)) % len(town.path)
            for p in town.people:
                p["at"], p["offset"] = here + r.randrange(25, 110), r.uniform(-.95, .65)
        world.place_on_track(here, r.uniform(-0.05, 0.05), r.uniform(-0.25, 0.25))
        if kind == "cone":
            x, y = world.path[(here + steps) % len(world.path)]
            world.obstacles.append((x + r.uniform(-.1, .1), y + r.uniform(-.1, .1), 0.09))
        else:
            world.add_sign(here + steps, kind)
        shot = world.look()
        place, width = None, len(shot) // 3 // cfg.LOOK_H
        if kind == STOP:                           # is this patch the sign, or something else?
            spot = world._in_view(*world.signs[0][:2], SIGN_HEIGHT)
            place = spot and width / 2 + spot[1] * LOOK_FOCAL
        for box in red_patches(shot):
            is_sign = place is not None and abs((box[0] + box[2]) / 2 - place) < 3.5
            if kind != STOP or is_sign or world is town:
                yield patch(shot, box), is_sign, kind if kind != STOP or is_sign else "other", away
            made += 1


def train(x, y, seed=0, rounds=60):
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, 0.08, (x.shape[1], HIDDEN))
    w2 = rng.normal(0, 0.3, HIDDEN)
    values = [w1, np.zeros(HIDDEN), w2, np.zeros(1)]
    m, v, t = [np.zeros_like(p) for p in values], [np.zeros_like(p) for p in values], 0
    for _ in range(rounds):
        for idx in np.array_split(rng.permutation(len(x)), len(x) // 64):
            xb, yb = x[idx] + rng.normal(0, 0.03, (len(idx), x.shape[1])), y[idx]
            h = np.maximum(0, xb @ values[0] + values[1])
            p = 1 / (1 + np.exp(-(h @ values[2] + values[3])))
            e = (p - yb) / len(idx)
            back = (e[:, None] * values[2]) * (h > 0)
            grads = [xb.T @ back + 2e-4 * values[0], back.sum(0), h.T @ e, e.sum(keepdims=True)]
            t += 1
            for i, g in enumerate(grads):                          # the "Adam" method
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                values[i] = values[i] - 0.003 * (m[i] / (1 - 0.9 ** t)) / (
                    np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return values


def score(rows):
    reader = SignReader()
    lines, caught, signs, wrong, others = [], 0, 0, {}, {}
    near = {}
    for values, is_stop, kind, away in rows:
        says = reader.sureness(values) > cfg.SIGN_SURE
        if is_stop:
            caught, signs = caught + says, signs + 1
            b = near.setdefault(min(3, int((away - 0.38) / 0.18)), [0, 0])
            b[0], b[1] = b[0] + says, b[1] + 1
        else:
            others[kind] = others.get(kind, 0) + 1
            wrong[kind] = wrong.get(kind, 0) + says
    lines += ["| Single looks | Result |", "|---|---|",
              "| Stop signs recognised | %d of %d (%.1f%%) |" % (caught, signs, 100 * caught / signs)]
    for b in sorted(near):
        lines.append("| ...from %.0f to %.0f cm away | %.1f%% |" % (
            38 + 18 * b, 38 + 18 * (b + 1), 100 * near[b][0] / near[b][1]))
    for kind in sorted(others):
        lines.append("| %s mistaken for a stop sign | %d of %d |" % (
            {"ball": "Red balls", "box": "Red boxes", "cone": "Cones", "yield": "Yield signs", "other": "Red cars, shirts and roofs"}[kind],
            wrong[kind], others[kind]))
    return "\n".join(lines)


if __name__ == "__main__":
    rows = list(pictures(12000, 1))
    x = np.array([r[0] for r in rows])
    y = np.array([float(r[1]) for r in rows])
    w1, b1, w2, b2 = train(x, y)
    OUT.write_text(json.dumps({
        "hidden": np.round(w1.T, 4).tolist(), "hidden_bias": np.round(b1, 4).tolist(),
        "out": np.round(w2, 4).tolist(), "out_bias": round(float(b2[0]), 4)}))
    text = score(pictures(4000, 2))
    print(text)
    (Path(__file__).parent / "SIGN_RESULTS.md").write_text(
        "# Reading signs, on simulated pictures it never learned from\n\n" + text + "\n")
