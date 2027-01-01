"""Teach the network to label the scene:   python -m train.train_scene

Needs torch and numpy, for training only. The town simulator knows what every pixel is, so
the labels are free and exact. Scores come from pictures with a different random seed.
"""
import base64
import json
import math
import multiprocessing as mp
import random
import sys
from pathlib import Path

import numpy as np

from rover import config as cfg
from rover.net import ROWS, SceneNet
from sim.town import CAR, CONE, LIGHTS, MY_LANE, PERSON, Town

NAMES = {MY_LANE: "Our lane", CAR: "Cars", PERSON: "People", CONE: "Cones"}
OUT = Path(__file__).parent.parent / "rover" / "scene_model.json"


def pictures(job):
    """Random scenes from all over town. Returns pictures, labels and the light used."""
    count, seed, place = job
    r, town = random.Random(seed), Town(seed, place, cars=2, people=3)
    n, xs, ys, lights = len(town.path), [], [], []
    for _ in range(count):
        at = r.randrange(n) if r.random() < 0.6 else r.choice(town.crossings) - r.randrange(10, 90)
        town.light = r.choice(LIGHTS)
        town.place_on_track(at, r.gauss(0, 0.05), r.gauss(0, 0.16))
        for car in town.cars:
            car["at"] = (at + r.randrange(15, 160)) % n if r.random() < 0.6 else r.randrange(n)
            car["paint"] = tuple(r.randrange(20, 240) for _ in range(3))
        for p in town.people:
            p["at"] = at + r.randrange(20, 110) if r.random() < 0.55 else r.choice(town.crossings)
            p["offset"] = r.uniform(-0.95, 0.65)
            p["shirt"] = tuple(r.randrange(20, 250) for _ in range(3))
        town.obstacles = []
        if r.random() < 0.3:
            x, y, _ = town.beside(at + r.randrange(28, 100), r.uniform(-0.45, 0.25))
            town.obstacles.append((x, y, 0.09))
        town.signs = []
        if r.random() < 0.3:
            town.add_sign(at + r.randrange(30, 110), r.choice(("stop", "yield", "ball", "box")))
        picture, what = town.see(labels=True)
        xs.append(np.frombuffer(picture, np.uint8).reshape(cfg.FRAME_H, -1, 3))
        ys.append(np.frombuffer(what, np.uint8).reshape(cfg.FRAME_H, -1))
        lights.append(LIGHTS.index(town.light))
    return np.array(xs), np.array(ys), np.array(lights)


def gather(count, seed, place="town"):
    jobs = [(250, seed * 1000 + i, place) for i in range(count // 250)]
    with mp.Pool() as pool:
        parts = pool.map(pictures, jobs)
    return [np.concatenate(p) for p in zip(*parts)]


def halve(y):
    """Labels for each 2 x 2 block: a car, person or cone anywhere in it wins."""
    cols = y.shape[2] // 2
    blocks = y.reshape(len(y), ROWS, 2, cols, 2).transpose(0, 1, 3, 2, 4).reshape(len(y), ROWS, cols, 4)
    things = np.where(blocks >= CAR, blocks, 0).max(-1)
    lane = (blocks == MY_LANE).sum(-1) >= 2
    return np.where(things > 0, things, np.where(lane, MY_LANE, 0))


def train(x, y, rounds):
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.manual_seed(0)
    torch.set_num_threads(mp.cpu_count())

    def conv(a, b, step=1):
        return nn.Sequential(nn.Conv2d(a, b, 3, step, 1), nn.BatchNorm2d(b), nn.ReLU())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.down1, self.down2 = conv(3, 12, 2), conv(12, 24, 2)
            self.wide1, self.wide2 = conv(24, 24), conv(24, 24)
            self.join, self.out = conv(36, 16), nn.Conv2d(16, 5, 1)

        def forward(self, x):
            sharp = self.down1(x)
            wide = self.wide2(self.wide1(self.down2(sharp)))
            return self.out(self.join(torch.cat((F.interpolate(wide, scale_factor=2), sharp), 1)))

    net = Net()
    x, y = torch.from_numpy(x).permute(0, 3, 1, 2), torch.from_numpy(y).long()
    tune = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    batches = math.ceil(len(x) / 64)
    plan = torch.optim.lr_scheduler.OneCycleLR(tune, 6e-3, rounds * batches)
    weigh = torch.tensor([1, 1.2, 1.6, 3.0, 2.0])      # people are few pixels but matter most
    for k in range(rounds):
        total = 0
        for n, idx in enumerate(torch.randperm(len(x)).split(64)):
            # Every other batch uses just the middle, so it works with either lens.
            a = 32 * (n % 2)
            xb, yb = x[idx, :, :, a:128 - a].float() / 255, y[idx, :, a // 2:64 - a // 2]
            xb = xb * torch.empty(len(xb), 1, 1, 1).uniform_(.75, 1.25) \
                * torch.empty(len(xb), 3, 1, 1).uniform_(.9, 1.1) + torch.randn_like(xb) * .015
            loss = F.cross_entropy(net(xb.clamp(0, 1) - 0.4), yb, weigh)
            tune.zero_grad()
            loss.backward()
            tune.step()
            plan.step()
            total += loss.item()
        print("round %d  loss %.4f" % (k + 1, total / batches), flush=True)
    layers = {}
    for name in ("down1", "down2", "wide1", "wide2", "join"):    # fold the norm into the weights
        c, b, _ = getattr(net, name)
        size = (b.weight / torch.sqrt(b.running_var + b.eps)).detach()
        layers[name] = (c.weight.detach() * size[:, None, None, None],
                        (c.bias.detach() - b.running_mean) * size + b.bias.detach())
    layers["out"] = net.out.weight.detach(), net.out.bias.detach()
    return {k: (w.numpy(), b.numpy()) for k, (w, b) in layers.items()}


def save(layers):
    out = {}
    for name, (w, b) in layers.items():
        whole = np.concatenate((w.ravel(), b.ravel()))
        scale = float(np.abs(whole).max() / 32000)
        out[name] = {"shape": list(w.shape), "scale": scale, "data": base64.b64encode(
            np.round(whole / scale).astype("<i2").tobytes()).decode()}
    OUT.write_text(json.dumps(out))


def score(x, y, lights):
    """How well each thing is outlined (IoU), and how often a close person is missed."""
    net, right, either = SceneNet(), np.zeros((4, 5)), np.zeros((4, 5))
    close = missed = ghosts = empty = 0
    for picture, truth, light in zip(x, y, lights):
        says = np.frombuffer(net.read(picture.tobytes())[1], np.uint8).reshape(ROWS, -1)
        for k in range(1, 5):
            right[light, k] += ((says == k) & (truth == k)).sum()
            either[light, k] += ((says == k) | (truth == k)).sum()
        seen, real = (says == PERSON).sum(), (truth == PERSON).sum()
        if real >= 10:
            close, missed = close + 1, missed + (((says == PERSON) & (truth == PERSON)).sum() < 2)
        if real == 0:
            empty, ghosts = empty + 1, ghosts + (seen >= 3)
    lines = ["| Outline score (IoU, 100% is perfect) | " + " | ".join(l.capitalize() for l in LIGHTS) + " |",
             "|---|" + "---|" * 4]
    for k, name in NAMES.items():
        lines.append("| %s | " % name + " | ".join(
            "%.0f%%" % (100 * right[l, k] / max(1, either[l, k])) for l in range(4)) + " |")
    lines += ["", "- Missed a nearby person in %d of %d pictures (%.1f%%)." % (missed, close, 100 * missed / close),
              "- Saw a person who wasn't there in %d of %d (%.1f%%)." % (ghosts, empty, 100 * ghosts / empty)]
    return "\n".join(lines)


if __name__ == "__main__":
    if "score" not in sys.argv:                  # "score" alone skips the training
        x, y, _ = gather(14000, 1)
        print("pictures ready", x.shape, flush=True)
        save(train(x, halve(y), 16))
    text = ""
    for place, title in (("town", "New pictures of the town it trained in"),
                         ("town2", "A different town it has never seen")):
        x, y, lights = gather(3000, 2, place)
        text += "\n## %s\n\n%s\n" % (title, score(x, halve(y), lights))
    print(text)
    (Path(__file__).parent / "SCENE_RESULTS.md").write_text(
        "# Labelling the scene, on simulated pictures it never learned from\n" + text)
