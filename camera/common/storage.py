"""Settings and measured points, one JSON file each in the folder data/."""
import json
import shutil
from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = CAMERA_DIR / "data"
CAPTURE_DIR = CAMERA_DIR / "captures"
LOG_DIR = CAMERA_DIR / "logs"


class JsonFile:
    def __init__(self, name: str):
        self.path = DATA_DIR / name

    def read(self):
        """OSError / ValueError when the file is missing or damaged."""
        return json.loads(self.path.read_text(encoding="utf-8"))

    def write(self, data):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def adopt_old_files(old_dir: Path = CAMERA_DIR, new_dir: Path = DATA_DIR) -> list:
    """Moves the data files of the version without folders into data/. A file that exists in both places:
    the newer one is used, the other one is kept as *.bak."""
    moved = []
    for old in sorted(old_dir.glob("*.json")):
        new = new_dir / old.name
        new_dir.mkdir(exist_ok=True)
        if new.exists():
            if old.stat().st_mtime <= new.stat().st_mtime:
                shutil.move(old, new.with_suffix(".old.bak"))
                continue
            shutil.move(new, new.with_suffix(".bak"))
        shutil.move(old, new)
        moved.append(old.name)
    return moved
