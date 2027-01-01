"""The real rover. Run on the Raspberry Pi with:  ~/rover/bin/python -m rover.real

NOT YET TRIED ON REAL HARDWARE. For the first run, prop the rover up so all four
wheels hang free, and keep a hand near the battery holder's switch.

Two separate processes run here:
  * the motor guard, the only one that can power the wheels
  * the driving program (camera, brain and control page), which sends requests

If the driving program dies, its messages stop and the guard stops the wheels.
If the guard dies, the driving program switches the motors off and quits. If the whole
computer freezes, neither can help: use the battery holder's switch.
"""
import base64
import json
import multiprocessing as mp
import os
import signal
import threading
import time

from . import config as cfg
from .brain import Brain
from .guard import MotorGuard

SENSOR_ADDRESS = 0x2F       # SparkFun ultrasonic sensor (SEN-24805)


def _set_motors(kit, left, right):
    # Wired as in the build steps: 1 and 2 on the right, 3 and 4 on the left.
    kit.motor1.throttle = kit.motor2.throttle = right
    kit.motor3.throttle = kit.motor4.throttle = left


def _motors_off():
    from adafruit_motorkit import MotorKit
    _set_motors(MotorKit(), 0.0, 0.0)


def _read_distance(i2c):
    """Ask the sensor for a reading. Returns metres, or None if there was none."""
    data = bytearray(2)
    while not i2c.try_lock():
        time.sleep(0.001)
    try:
        i2c.writeto(SENSOR_ADDRESS, bytes([1]))
        i2c.writeto_then_readfrom(SENSOR_ADDRESS, bytes([1]), data)
    except OSError:
        return None
    finally:
        i2c.unlock()
    mm = data[0] << 8 | data[1]
    return mm / 1000 if mm > 0 else None


def guard_process(pipe):
    """The only code that powers the wheels."""
    import board
    from adafruit_motorkit import MotorKit

    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl+C is handled by the parent
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit()))
    i2c = board.I2C()
    kit = MotorKit(i2c=i2c)
    guard = MotorGuard(time.monotonic())
    sensor_due = report_due = 0.0
    parent = os.getppid()
    try:
        _set_motors(kit, 0.0, 0.0)
        while True:
            if os.getppid() != parent:
                break                                  # the driving program has died
            now = time.monotonic()
            while pipe.poll():
                kind, *data = pipe.recv()
                if kind == "drive":
                    guard.command(data[0], data[1], now)
                    if data[2]:
                        guard.saw_motion(now)
                elif kind == "stop":
                    guard.emergency_stop()
                elif kind == "reset":
                    guard.reset(now)
            if now >= sensor_due:
                sensor_due = now + 0.07
                metres = _read_distance(i2c)
                if metres is not None:
                    guard.saw_distance(metres, now)
            power = guard.output(now)
            _set_motors(kit, *power)
            if now >= report_due:
                report_due = now + 0.05
                pipe.send((guard.reason, guard.latched, power, guard.distance))
            time.sleep(0.02)
    except (EOFError, BrokenPipeError):
        pass
    finally:
        _set_motors(kit, 0.0, 0.0)


class Camera:
    def __init__(self):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (1280, 720) if cfg.LENS == "wide" else (640, 480),
                  "format": "BGR888"}))
        self.cam.start()

    def frames(self):
        """Three small pictures: grey, colour for the neural network, and colour for signs."""
        full = self.cam.capture_array("main")          # red, green, blue
        if cfg.CAMERA_FLIPPED:
            full = full[::-1, ::-1]
        if cfg.LENS == "wide":
            full = full[120:600]                        # the middle 480 rows
        small = full[5::10, 5::10]                      # 48 rows of 64 or 128
        edge = (small.shape[1] - cfg.FRAME_W) // 2
        middle = small[:, edge:edge + cfg.FRAME_W]
        grey = (middle @ (0.30, 0.59, 0.11)).astype("uint8")
        rows = [int((r + 0.5) * 240 / cfg.LOOK_H) for r in range(cfg.LOOK_H)]
        wide = cfg.LOOK_WIDE[cfg.LENS]
        cols = [int((c + 0.5) * full.shape[1] / wide) for c in range(wide)]
        return grey.tobytes(), small.astype("uint8").tobytes(), full[rows][:, cols].astype("uint8").tobytes()


class RealSession:
    """Same handle() as the simulator, so the same control page works."""

    def __init__(self):
        self.pipe, other = mp.Pipe()
        self.guard = mp.Process(target=guard_process, args=(other,), daemon=True)
        self.guard.start()
        other.close()
        self.camera = Camera()
        self.brain = Brain()
        self.lock = threading.Lock()
        self.frame = bytes(cfg.FRAME_W * cfg.FRAME_H)
        self.colour = bytes(cfg.SEE_W[cfg.LENS] * cfg.FRAME_H * 3)
        self.picture = bytes(cfg.LOOK_WIDE[cfg.LENS] * cfg.LOOK_H * 3)
        self.report = ("waiting", None, (0.0, 0.0), None)
        self.started = time.monotonic()
        self.log = []
        self.last_note = None

    def run(self):
        """The driving loop. Never returns unless something is wrong."""
        look_due = 0.0
        while True:
            if not self.guard.is_alive():
                raise RuntimeError("The motor guard stopped, so the rover is shutting down.")
            frame, colour, picture = self.camera.frames()
            with self.lock:
                now = time.monotonic()
                self.frame, self.colour, self.picture = frame, colour, picture
                while self.pipe.poll():
                    self.report = self.pipe.recv()
                if now >= look_due:
                    look_due = now + 0.2
                    self.brain.look_for_signs(now, picture)
                left, right = self.brain.step(now, frame, self.report[3], colour)
                self.pipe.send(("drive", left, right, self.brain.moving))
            time.sleep(0.02)

    def close(self):
        if self.guard.is_alive():
            self.guard.terminate()
            self.guard.join(2)
        _motors_off()

    def handle(self, text):
        msg = json.loads(text)
        with self.lock:
            now, brain = time.monotonic(), self.brain
            brain.heard_from_page(now)
            if msg.get("stop"):
                self.pipe.send(("stop",))
                brain.set_mode(Brain.IDLE, now)
            if msg.get("reset"):
                self.pipe.send(("reset",))
                brain.set_mode(Brain.IDLE, now)
            if "mode" in msg:
                brain.set_mode(msg["mode"], now)
            if "drive" in msg and brain.mode == Brain.MANUAL:
                brain.drive(*msg["drive"])
            reason, latched, power, distance = self.report
            if (brain.note, reason) != self.last_note:
                self.last_note = (brain.note, reason)
                self.log = (self.log + [[round(now - self.started, 1),
                                         "%s (guard: %s)" % (brain.note, reason)]])[-30:]
            out = {"sim": False, "time": now - self.started, "mode": brain.mode,
                   "note": brain.note, "guard": reason, "latched": latched, "power": power,
                   "distance": distance, "camera": base64.b64encode(self.frame).decode(),
                   "sees": brain.sees_line and brain.mode == Brain.LINE,
                   "near": brain.near, "far": brain.far, "log": self.log,
                   "rows": [29, 19] if brain.track == "road" else [40, 23],
                   "track": brain.track, "look": base64.b64encode(self.picture).decode(),
                   "reads": [[round(p, 2), round(d, 2), box] for p, d, box in brain.signs]}
            if brain.seen:
                out["colour"] = base64.b64encode(self.colour).decode()
                out["labels"] = base64.b64encode(brain.seen[1]).decode()
            if msg.get("first"):
                out["map"] = {"frame": [cfg.FRAME_W, cfg.FRAME_H],
                              "look": [cfg.LOOK_W, cfg.LOOK_H], "stop": cfg.STOP_DISTANCE}
            return json.dumps(out)


def main():
    from server import serve
    session = RealSession()
    try:
        serve(session, host="0.0.0.0", pin=True)       # runs in the background
        session.run()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        session.close()


if __name__ == "__main__":
    main()
