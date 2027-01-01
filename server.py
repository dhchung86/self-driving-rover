"""Shows the control page and passes its messages to the rover (real or simulated).

To drive the simulator on your own computer:   python server.py
This needs Python 3.9 or newer. With numpy installed too, the rover sees with its neural
network. Without it, it uses the classic method.
"""
import json
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).parent / "web" / "index.html"


def serve(session, host="127.0.0.1", port=8000, pin=False):
    """Start the page in the background. With a PIN, only people who know it can drive."""
    code = "%06d" % secrets.randbelow(10 ** 6) if pin else ""
    wrong = {"count": 0}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] != "/":
                return self.reply(404, b"{}")
            page = PAGE.read_text(encoding="utf-8")
            page = page.replace("/*SERVER*/", "window.ROVER_SERVER=%s;" %
                                json.dumps({"pin": pin}))
            self.reply(200, page.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            # This header can't be sent by other websites, so they can't drive the rover.
            if self.path != "/rover" or self.headers.get("X-Rover") is None:
                return self.reply(404, b"{}")
            if pin and (wrong["count"] >= 20 or
                        not secrets.compare_digest(self.headers["X-Rover"], code)):
                if self.headers["X-Rover"] != "none":
                    wrong["count"] += 1
                return self.reply(403, b"{}")
            size = int(self.headers.get("Content-Length", 0))
            if size > 4000:
                return self.reply(413, b"{}")
            try:
                answer = session.handle(self.rfile.read(size).decode())
            except (ValueError, TypeError, KeyError, AttributeError):
                return self.reply(400, b"{}")
            self.reply(200, answer.encode())

        def log_message(self, *_):
            pass

    httpd = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    if pin:
        print("Open http://rover.local:%d on the same Wi-Fi.  PIN: %s" % (port, code))
    return httpd


class LiveSim:
    """Runs the simulator in real time, like the rover would."""

    def __init__(self):
        from sim.session import SimSession
        self.sim = SimSession(track="town")
        self.lock = threading.Lock()

    def handle(self, text):
        msg = json.loads(text)
        msg.pop("dt", None)                 # real time is kept below, not by the page
        with self.lock:
            return self.sim.handle(json.dumps(msg))

    def run(self):
        last = time.monotonic()
        while True:
            time.sleep(0.02)
            now = time.monotonic()
            with self.lock:
                self.sim.advance(min(0.2, now - last))
            last = now


if __name__ == "__main__":
    live = LiveSim()
    serve(live)
    print("The simulator is at http://127.0.0.1:8000   (Ctrl+C to quit)")
    webbrowser.open("http://127.0.0.1:8000")
    try:
        live.run()
    except KeyboardInterrupt:
        pass
