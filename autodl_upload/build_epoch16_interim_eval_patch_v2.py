"""Build the v2 Epoch-16 interim-eval patch (AutoDL OpenCV/NumPy fix).

Changes vs v1 (already uploaded):
  - GT masks are read through the official PIL loader
    (eval_cholecseg8k.load_grasper_gt) instead of cv2.imdecode, which fails
    on the server's OpenCV 4.10 / NumPy 1.26 build.
  - GPU helpers receive torch.device objects (matches the server hotfix).
  - --max-samples N smoke mode; previous failed metrics are archived to
    previous_runs/<timestamp>/ instead of being mixed into new aggregates.

Only the two files changed since v1 are included.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "autodl_upload"
ZIP_PATH = OUT_DIR / "epoch16_interim_eval_patch_v2.zip"
MANIFEST = OUT_DIR / "EPOCH16_PATCH_MANIFEST_V2.csv"

FILES = [
    "cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py",
    "cholecseg8k_fewshot_adaptation/tests/test_interim_eval.py",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    rows = []
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in FILES:
            path = PROJECT_ROOT / rel
            assert path.is_file(), rel
            zf.write(path, arcname=rel)
            rows.append({
                "relative_path": rel,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=["relative_path", "size_bytes", "sha256"]
    )
    writer.writeheader()
    writer.writerows(rows)
    MANIFEST.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        assert set(zf.namelist()) == set(FILES)
        assert zf.testzip() is None
    print(json.dumps({
        "zip": ZIP_PATH.name,
        "files": len(rows),
        "size_bytes": ZIP_PATH.stat().st_size,
        "sha256": sha256(ZIP_PATH),
        "crc_check": "OK",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
