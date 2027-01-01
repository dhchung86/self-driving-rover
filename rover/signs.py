"""Spotting stop signs in a colour picture, in two steps.

1. Find red patches. Quick, but it also picks up red boxes, balls and orange cones.
2. Show each patch to a small neural network, which says how sure it is that the patch is
   a stop sign. It learned from pictures made by the simulator: see train/train_signs.py.

One look can be wrong, so the rover only believes it after several looks agree.
"""
import json
import math
from pathlib import Path

from . import config as cfg

SIZE = 12                                   # each patch is shrunk or grown to 12 x 12
H = cfg.LOOK_H
FOCAL = (cfg.LOOK_W / 2) / math.tan(math.radians(cfg.CAMERA_WIDTH) / 2)


def red_patches(picture):
    """Boxes (left, top, right, bottom) around the red patches, in pixels."""
    W, red = len(picture) // 3 // H, set()
    for i in range(W * H):
        r, g, b = picture[i * 3], picture[i * 3 + 1], picture[i * 3 + 2]
        if r > 60 and r > 1.45 * g and r > 1.45 * b:
            red.add(i)
    boxes = []
    while red:
        todo = [red.pop()]
        cols, rows, count = [], [], 0
        while todo:                          # collect everything that touches
            i = todo.pop()
            x, y = i % W, i // W
            cols.append(x)
            rows.append(y)
            count += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    j = i + dy * W + dx
                    if 0 <= x + dx < W and j in red:
                        red.remove(j)
                        todo.append(j)
        left, right, top, bottom = min(cols), max(cols), min(rows), max(rows)
        wide, tall = right - left + 1, bottom - top + 1
        if wide >= 4 and tall >= 5 and 0.5 < wide / tall < 2 and count > 10 \
                and left > 0 and right < W - 1 and top > 0 and bottom < H - 1:
            boxes.append((left, top, right, bottom))
    return boxes


def patch(picture, box):
    """Cut out a patch and stretch it to SIZE x SIZE, with brightness evened out."""
    W = len(picture) // 3 // H
    left, top, right, bottom = box
    left, top, right, bottom = left - 1, top - 1, right + 2, bottom + 2
    values = []
    for j in range(SIZE):
        y = min(H - 1, max(0, int(top + (j + 0.5) * (bottom - top) / SIZE)))
        for i in range(SIZE):
            x = min(W - 1, max(0, int(left + (i + 0.5) * (right - left) / SIZE)))
            k = (y * W + x) * 3
            values += picture[k:k + 3]
    brightest = max(values) or 1
    return [v / brightest - 0.5 for v in values]


class SignReader:
    def __init__(self, path=Path(__file__).with_name("sign_model.json")):
        model = json.loads(Path(path).read_text())
        self.hidden, self.hidden_bias = model["hidden"], model["hidden_bias"]
        self.out, self.out_bias = model["out"], model["out_bias"]

    def sureness(self, values):
        """The network: 432 numbers in, one number from 0 to 1 out."""
        total = self.out_bias
        for weights, bias, out in zip(self.hidden, self.hidden_bias, self.out):
            h = bias + sum(w * v for w, v in zip(weights, values))
            if h > 0:
                total += h * out
        return 1 / (1 + math.exp(-max(-30, min(30, total))))

    def read(self, picture):
        """All red patches, as (sureness, metres away, box)."""
        found = []
        for box in red_patches(picture):
            tall = box[3] - box[1] + 1
            found.append((self.sureness(patch(picture, box)),
                          FOCAL * cfg.SIGN_SIZE / (tall + 0.6), box))
        return sorted(found, reverse=True)
