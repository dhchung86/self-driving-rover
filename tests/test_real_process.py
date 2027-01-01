"""Runs the real rover code against pretend parts, to check the two-process safety.

It proves the wheels are told to stop if either program dies. It can't prove
anything about the real motors, sensor or camera.
"""
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
PRETEND = {
    "board.py": """
        class Bus:
            def try_lock(self): return True
            def unlock(self): pass
            def writeto(self, *a): pass
            def writeto_then_readfrom(self, a, out, data): data[0], data[1] = 7, 208   # 2 m
        def I2C(): return Bus()
    """,
    "adafruit_motorkit.py": """
        import os
        class Motor:
            def __init__(self, n): self.n = n
            def __setattr__(self, k, v):
                object.__setattr__(self, k, v)
                if k == "throttle" and self.n == 1:
                    with open(os.environ["WHEEL_LOG"], "w") as f: f.write(str(v))
        class MotorKit:
            def __init__(self, i2c=None):
                for n in range(1, 5): setattr(self, "motor%d" % n, Motor(n))
    """,
    "run_it.py": """
        import json, os, threading, time
        import rover.real as real
        class Camera:
            n = 0
            def frames(self):
                self.n += 1; time.sleep(0.05)
                return bytes((i * 7 + self.n * 31 * (i % 5)) % 256 for i in range(64 * 48)), bytes(128 * 48 * 3), bytes(192 * 36 * 3)
        real.Camera = Camera
        if __name__ == "__main__":
            s = real.RealSession()
            def page():
                s.handle('{"mode": "manual"}')
                while True:
                    s.handle('{"drive": [1, 0]}'); time.sleep(0.05)
            threading.Thread(target=page, daemon=True).start()
            print(s.guard.pid, flush=True)
            try: s.run()
            finally: s.close()
    """,
}


@unittest.skipIf(os.name == "nt", "uses Mac and Linux signals")
class TwoProcesses(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        for name, text in PRETEND.items():
            Path(self.dir.name, name).write_text(textwrap.dedent(text))
        self.log = Path(self.dir.name, "wheel")
        env = dict(os.environ, WHEEL_LOG=str(self.log),
                   PYTHONPATH="%s%s%s" % (self.dir.name, os.pathsep, ROOT))
        self.main = subprocess.Popen([sys.executable, str(Path(self.dir.name, "run_it.py"))],
                                     env=env, stdout=subprocess.PIPE, text=True,
                                     stderr=subprocess.DEVNULL)
        self.guard_pid = int(self.main.stdout.readline())
        self.wait(lambda v: v > 0.3, 8)

    def tearDown(self):
        self.main.kill()
        self.main.wait()
        self.main.stdout.close()
        self.dir.cleanup()

    def wheel(self):
        try:
            return float(self.log.read_text() or "nan")
        except (OSError, ValueError):
            return float("nan")

    def wait(self, good, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if good(self.wheel()):
                return
            time.sleep(0.02)
        self.fail("wheel power is %r" % self.wheel())

    def test_wheels_stop_if_the_driving_program_is_killed(self):
        os.kill(self.main.pid, signal.SIGKILL)
        self.wait(lambda v: v == 0, 1.5)
        time.sleep(0.5)
        self.assertEqual(self.wheel(), 0)
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(self.guard_pid)],
                               capture_output=True, text=True).stdout.strip()
        self.assertIn(state[:1], ("", "Z"))        # the guard has quit too

    def test_wheels_stop_if_the_guard_is_killed(self):
        os.kill(self.guard_pid, signal.SIGKILL)
        self.wait(lambda v: v == 0, 1.5)

    def test_wheels_stop_if_the_driving_program_freezes(self):
        os.kill(self.main.pid, signal.SIGSTOP)
        self.wait(lambda v: v == 0, 1.5)
        os.kill(self.main.pid, signal.SIGCONT)
