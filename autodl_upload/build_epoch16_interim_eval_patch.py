"""Build the Epoch-16 interim-eval patch ZIP for manual upload to AutoDL.

Only the files actually needed on the server:
  - sam3/perflib/fused.py (training-compat fix, matching the server edit)
  - scripts/interim_eval_epoch16.py (new A/B evaluator)
  - scripts/inspect_checkpoint.py (adds transfer_finetuned_weights + finiteness scan)
  - tests/test_interim_eval.py (regression tests)
No checkpoints, no dataset, no venv/pycache/history outputs.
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
ZIP_PATH = OUT_DIR / "epoch16_interim_eval_patch.zip"
MANIFEST = OUT_DIR / "EPOCH16_PATCH_MANIFEST.csv"

FILES = [
    "sam3/perflib/fused.py",
    "cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py",
    "cholecseg8k_fewshot_adaptation/scripts/inspect_checkpoint.py",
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
