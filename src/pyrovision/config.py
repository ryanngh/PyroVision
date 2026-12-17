"""Doc/ghi file cau hinh JSON (toa do vat ly va ket qua hieu chuan)."""

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT_DIR / "configs" / "config.json"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_config(cfg: dict, path: Path = DEFAULT_CONFIG) -> None:
    Path(path).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
