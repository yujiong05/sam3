"""Build the full-validation (880-frame) A/B evaluation patch.

Changes vs v3 (already uploaded):
  - --all-val mode: every validation frame, manifest order, no sampling
  - per-frame loop refactored into process_sample(); A and B always see the
    identical frame list
  - aggregates: macro (miss=0) vs pixel (micro) Dice/IoU separation,
    detection recall, detected-only mean Dice, negative FP rate with the
    negative-only Dice agreement kept out of positive metrics
  - per_video.csv (video18 / video43 x A/B x pos/neg) + deltas_b_minus_a
  - run_config.json; periodic metrics flush (--save-every); error rows keep
    full tracebacks and are counted, never silently dropped
  - disk-friendly visualization: only misses, FPs, lowest/highest Dice and a
    deterministic every-100th slice (capped), rendered in a second pass

Only the two changed files are included.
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
ZIP_PATH = OUT_DIR / "epoch16_full_val_patch.zip"
MANIFEST = OUT_DIR / "EPOCH16_FULL_VAL_PATCH_MANIFEST.csv"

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
