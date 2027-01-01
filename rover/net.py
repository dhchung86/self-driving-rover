"""The neural network that labels the road scene, as a small "segmentation" model.

In:   a colour picture 48 pixels high, and 64 or 128 wide, depending on the lens.
Out:  for each 2 x 2 block of pixels, which of five things it is, and how likely it is to
      be our lane.

It is a small U-Net: two steps down, two layers that see the wider scene, one step back up
joined to the sharper early features. train/train_scene.py makes the weights.

Running it needs numpy. In a web page, the same sums are done in JavaScript instead.
"""
import base64
import json
from pathlib import Path

from . import config as cfg

OTHER, MY_LANE, CAR, PERSON, CONE = range(5)
ROWS = cfg.FRAME_H // 2
outside = None            # a page can put its own faster version here


class SceneNet:
    def __init__(self, path=Path(__file__).with_name("scene_model.json")):
        self.np = None
        if outside is None:
            import numpy                              # ImportError if it isn't installed
            self.np = np = numpy
            self.layers = {}
            for name, layer in json.loads(Path(path).read_text()).items():
                whole = np.frombuffer(base64.b64decode(layer["data"]), dtype="<i2")
                whole = whole.astype(np.float32) * layer["scale"]
                split = int(np.prod(layer["shape"]))
                self.layers[name] = whole[:split].reshape(layer["shape"]), whole[split:]

    def _conv(self, x, name, step=1):
        """A 3 x 3 convolution, then "keep only what's positive"."""
        np = self.np
        weights, bias = self.layers[name]
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        y = np.tensordot(weights, windows[:, ::step, ::step], ((1, 2, 3), (0, 3, 4)))
        return np.maximum(0, y + bias[:, None, None])

    def read(self, picture):
        """Return (lane, things), each a byte per block: lane as 0-255, things as above."""
        if outside is not None:
            both = bytes(outside(picture))
            return both[:len(both) // 2], both[len(both) // 2:]
        np = self.np
        x = np.frombuffer(picture, dtype=np.uint8).reshape(cfg.FRAME_H, -1, 3)
        x = x.transpose(2, 0, 1).astype(np.float32) / 255 - 0.4
        sharp = self._conv(x, "down1", 2)
        wide = self._conv(sharp, "down2", 2)
        wide = self._conv(self._conv(wide, "wide1"), "wide2")
        up = wide.repeat(2, axis=1).repeat(2, axis=2)
        joined = self._conv(np.concatenate((up, sharp)), "join")
        weights, bias = self.layers["out"]
        score = np.tensordot(weights[:, :, 0, 0], joined, (1, 0)) + bias[:, None, None]
        score = np.exp(score - score.max(0))
        share = score / score.sum(0)
        return ((share[MY_LANE] * 255).astype(np.uint8).tobytes(),
                share.argmax(0).astype(np.uint8).tobytes())
