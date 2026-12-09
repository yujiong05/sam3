"""Create the small Linux-compat patch ZIP (manual-upload path).

Contains exactly the files that changed after the v1 bundle, at their
repository-relative paths, so it can be unzipped directly over the AutoDL
tree:  unzip -o linux_compat_patch_*.zip -d /root/autodl-tmp/sam3
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "autodl_upload"
PATCH_ZIP = OUT_DIR / "linux_compat_patch_20261105.zip"
PATCH_CSV = OUT_DIR / "PATCH_MANIFEST.csv"

PATCHED_FILES = [
    "cholecseg8k_fewshot_adaptation/data_audit/fewshot_positive_bbox_review/index.json",
    "cholecseg8k_fewshot_adaptation/data_manifest/manual_review/existing_coco_sha256.json",
    "cholecseg8k_fewshot_adaptation/data_manifest/manual_review/manual_groups.json",
    "cholecseg8k_fewshot_adaptation/scripts/apply_manual_review.py",
    "cholecseg8k_fewshot_adaptation/scripts/audit_trainability.py",
    "cholecseg8k_fewshot_adaptation/scripts/inspect_checkpoint.py",
    "cholecseg8k_fewshot_adaptation/scripts/render_fewshot_bbox_review.py",
    "cholecseg8k_fewshot_adaptation/scripts/train.py",
    "cholecseg8k_fewshot_adaptation/tests/test_fewshot_review.py",
    "cholecseg8k_fewshot_adaptation/tests/test_manual_review.py",
    "cholecseg8k_fewshot_adaptation/tests/test_train_config.py",
    "pyproject.toml",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    rows = []
    with zipfile.ZipFile(PATCH_ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in PATCHED_FILES:
            path = PROJECT_ROOT / rel
            assert path.is_file(), rel
            zf.write(path, arcname=rel)
            rows.append({
                "relative_path": rel,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=["relative_path", "size_bytes", "sha256"]
    )
    writer.writeheader()
    writer.writerows(rows)
    PATCH_CSV.write_text(buffer.getvalue(), encoding="utf-8", newline="")

    with zipfile.ZipFile(PATCH_ZIP, "r") as zf:
        names = zf.namelist()
        assert len(names) == len(PATCHED_FILES)
        assert set(names) == set(PATCHED_FILES)
        assert zf.testzip() is None
    print(json.dumps({
        "patch_zip": PATCH_ZIP.name,
        "files": len(rows),
        "size_bytes": PATCH_ZIP.stat().st_size,
        "sha256": sha256_file(PATCH_ZIP),
        "crc_check": "OK",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
