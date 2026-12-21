"""Run this zip directly with python3 -IB AirDive-start.zip [offline|physics|cpu]."""
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10 or newer is required.")
with tempfile.TemporaryDirectory(prefix="airdive-bootstrap-") as directory:
    with zipfile.ZipFile(sys.argv[0]) as z:
        for name in ("quickstart.py", "region.py", "assets/libero-pro-tasks.zip"):
            z.extract(name, directory)
    rc = subprocess.call([sys.executable, "-IBS", str(Path(directory) / "quickstart.py"), *sys.argv[1:]])
    raise SystemExit(rc)
