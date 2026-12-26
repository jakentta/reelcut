"""Gives a test a Reelcut folder of its own, which is deleted afterwards. The real one (.reelcut in the user's folder) holds
the open edit, the AI's answers, the logs and the settings of whoever runs the tests, and no test may write there.
A test file imports this before anything of Reelcut's. (Where REELCUT_HOME is set already, that folder is used, and stays.)
"""
import atexit
import os
import shutil
import tempfile
from pathlib import Path

if not os.environ.get("REELCUT_HOME"):
    HOME = Path(tempfile.mkdtemp(prefix="reelcut-test-home-"))
    os.environ["REELCUT_HOME"] = str(HOME)
    atexit.register(shutil.rmtree, HOME, ignore_errors=True)
    for f in (Path.home() / ".reelcut" / "models").glob("silero-vad-*.onnx"):       # (or its 2 MB are downloaded every time)
        (HOME / "models").mkdir(exist_ok=True)
        shutil.copy2(f, HOME / "models" / f.name)
