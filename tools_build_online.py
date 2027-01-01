"""Packs the Python files into one file, so a web page can run them without a server."""
import json
import sys
from pathlib import Path

root = Path(__file__).parent
files = ["rover/__init__.py", "rover/config.py", "rover/guard.py", "rover/vision.py",
         "rover/brain.py", "rover/signs.py", "rover/sign_model.json", "rover/net.py",
         "rover/scene.py", "rover/scene_model.json", "sim/__init__.py", "sim/world.py",
         "sim/town.py", "sim/session.py"]
Path(sys.argv[1]).write_text(json.dumps({f: (root / f).read_text(encoding="utf-8") for f in files}),
                             encoding="utf-8")
