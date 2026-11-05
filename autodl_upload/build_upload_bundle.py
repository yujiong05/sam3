"""Build the AutoDL upload ZIP for the CholecSeg8k few-shot adaptation run.

Bundles ONLY what training/evaluation needs:
  - official sam3/ package (incl. the BPE vocab used by the config)
  - cholecseg8k_fewshot_adaptation/{configs,scripts,tests,data_manifest,
    data_audit,README.md}  (outputs/ excluded: no training has run yet)
  - archive/ raw CholecSeg8k frames + GT masks
  - checkpoints/sam3.pt
  - the two cross-directory shared source files required by imports:
      cholecseg8k_reproduction/eval_cholecseg8k.py
      experiments/sam3_experiment_utils.py
  - pyproject.toml / README_TRAIN.md / LICENSE

Never includes: .venv, .git, __pycache__, *.pyc, sam3.egg-info, Kvasir-SEG,
zero-shot outputs, videos/demo images.  Read-only for the source tree.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "autodl_upload"
ZIP_PATH = OUT_DIR / "cholecseg8k_fewshot_autodl_bundle.zip"
MANIFEST_CSV = OUT_DIR / "UPLOAD_MANIFEST.csv"

STORED_SUFFIXES = {".pt", ".png", ".jpg", ".jpeg", ".mp4", ".gz", ".zip", ".npz"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_files(root: Path) -> list[tuple[Path, str]]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        files.append((path, path.relative_to(PROJECT_ROOT).as_posix()))
    return files


def collect_bundle_files() -> list[tuple[Path, str]]:
    entries: dict[str, Path] = {}

    def add_file(rel: str):
        path = PROJECT_ROOT / rel
        assert path.is_file(), f"missing bundle file: {rel}"
        entries[rel] = path

    def add_tree(root_rel: str):
        for path, rel in iter_files(PROJECT_ROOT / root_rel):
            entries[rel] = path

    add_tree("sam3")
    for rel in (
        "cholecseg8k_fewshot_adaptation/README.md",
        "pyproject.toml",
        "README_TRAIN.md",
        "LICENSE",
        "checkpoints/sam3.pt",
        "cholecseg8k_reproduction/eval_cholecseg8k.py",
        "experiments/sam3_experiment_utils.py",
    ):
        add_file(rel)
    for sub in ("configs", "scripts", "tests", "data_manifest", "data_audit"):
        add_tree(f"cholecseg8k_fewshot_adaptation/{sub}")
    add_tree("archive")
    return sorted(entries.items())


def write_zip(entries: list[tuple[Path, str]]) -> list[dict]:
    rows: list[dict] = []
    started = time.perf_counter()
    with zipfile.ZipFile(
        ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
        allowZip64=True,
    ) as zf:
        for index, (rel, path) in enumerate(entries, start=1):
            compress_type = (
                zipfile.ZIP_STORED if path.suffix.lower() in STORED_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            zf.write(path, arcname=rel, compress_type=compress_type)
            rows.append({
                "relative_path": rel,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
            if index % 2000 == 0:
                print(f"  packed {index}/{len(entries)} "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    return rows


def write_manifest(rows: list[dict]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=["relative_path", "size_bytes", "sha256"]
    )
    writer.writeheader()
    writer.writerows(rows)
    tmp = MANIFEST_CSV.with_suffix(".csv.tmp")
    tmp.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    tmp.replace(MANIFEST_CSV)


KEY_FILES = [
    "sam3/model_builder.py",
    "sam3/assets/bpe_simple_vocab_16e6.txt.gz",
    "sam3/train/train.py",
    "sam3/train/trainer.py",
    "sam3/train/data/coco_json_loaders.py",
    "pyproject.toml",
    "README_TRAIN.md",
    "LICENSE",
    "checkpoints/sam3.pt",
    "cholecseg8k_reproduction/eval_cholecseg8k.py",
    "experiments/sam3_experiment_utils.py",
    "cholecseg8k_fewshot_adaptation/README.md",
    "cholecseg8k_fewshot_adaptation/configs/grasper_10shot_box.yaml",
    "cholecseg8k_fewshot_adaptation/scripts/train.py",
    "cholecseg8k_fewshot_adaptation/scripts/evaluate.py",
    "cholecseg8k_fewshot_adaptation/scripts/fewshot_common.py",
    "cholecseg8k_fewshot_adaptation/data_manifest/fewshot_seed300.csv",
    "cholecseg8k_fewshot_adaptation/data_manifest/train_manifest.csv",
    "cholecseg8k_fewshot_adaptation/data_manifest/val_manifest.csv",
    "cholecseg8k_fewshot_adaptation/data_manifest/test_manifest.csv",
    "cholecseg8k_fewshot_adaptation/data_manifest/manual_review/"
    "train_fewshot_seed300_manual.json",
    "cholecseg8k_fewshot_adaptation/data_manifest/manual_review/manual_groups.json",
    "cholecseg8k_fewshot_adaptation/data_manifest/coco/joint/val.json",
]

FORBIDDEN_MARKERS = (
    ".venv/", ".git/", "__pycache__/", ".pyc", "sam3.egg-info/",
    "kvasir", "cholecseg8k_reproduction/outputs",
    "cholecseg8k_reproduction/readme", "experiments/outputs",
    "experiments/test_", "bbox_previews", "autodl_upload/",
)


def verify_zip(entries: list[tuple[Path, str]]) -> dict:
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = set(zf.namelist())
        assert len(names) == len(entries), "duplicate/missing entries in zip"
        bad = zf.testzip()
        assert bad is None, f"CRC failure at: {bad}"

        missing = [key for key in KEY_FILES if key not in names]
        assert not missing, f"key files missing from zip: {missing}"

        forbidden = sorted(
            name for name in names
            if any(marker in name.lower() for marker in FORBIDDEN_MARKERS)
        )
        assert not forbidden, f"forbidden content in zip: {forbidden[:10]}"

        endo = sum(1 for n in names if n.endswith("_endo.png"))
        watershed = sum(1 for n in names if n.endswith("_endo_watershed_mask.png"))
        raw = sum(1 for n in names if n.endswith("_endo_mask.png"))
        color = sum(1 for n in names if n.endswith("_endo_color_mask.png"))
        archive_total = sum(1 for n in names if n.startswith("archive/"))
        assert endo == watershed == raw == color == 8080, (endo, watershed, raw, color)
        assert archive_total == 32320, archive_total

        # Spot-extract key structure + data files to a temp dir.
        spot = [
            "cholecseg8k_fewshot_adaptation/data_manifest/manual_review/"
            "train_fewshot_seed300_manual.json",
            "cholecseg8k_fewshot_adaptation/data_manifest/fewshot_seed300.csv",
            "cholecseg8k_fewshot_adaptation/configs/grasper_10shot_box.yaml",
            "cholecseg8k_reproduction/eval_cholecseg8k.py",
            "experiments/sam3_experiment_utils.py",
            "pyproject.toml",
            "sam3/model_builder.py",
            "sam3/assets/bpe_simple_vocab_16e6.txt.gz",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            zf.extractall(tmp, members=spot)
            manual = json.loads((Path(tmp) / spot[0]).read_text(encoding="utf-8"))
            assert len(manual["images"]) == 20 and len(manual["annotations"]) == 13
            assert manual["categories"][0]["name"] == "grasper"
            fewshot = (Path(tmp) / spot[1]).read_text(encoding="utf-8").splitlines()
            assert len(fewshot) == 21  # header + 10 positives + 10 negatives
            cfg = (Path(tmp) / spot[2]).read_text(encoding="utf-8")
            assert "gradient_accumulation_steps: 1" in cfg
            assert "C:\\" not in cfg and "C:/" not in cfg, \
                "Windows absolute path leaked into the training config"

    return {
        "entries": len(names),
        "archive_files": archive_total,
        "endo_images": endo,
        "watershed_masks": watershed,
        "crc_check": "OK",
        "spot_extraction": "OK",
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    print("Collecting bundle files ...")
    entries = collect_bundle_files()
    total_bytes = sum(p.stat().st_size for _, p in entries)
    print(f"  {len(entries)} files, {total_bytes / 2**30:.2f} GiB")

    print("Writing ZIP (already-compressed formats stored) ...")
    rows = write_zip(entries)
    write_manifest(rows)

    print("Verifying ZIP ...")
    result = verify_zip(entries)
    zip_sha = sha256_file(ZIP_PATH)
    summary = {
        "zip_path": str(ZIP_PATH),
        "zip_size_bytes": ZIP_PATH.stat().st_size,
        "zip_size_gib": round(ZIP_PATH.stat().st_size / 2**30, 3),
        "zip_sha256": zip_sha,
        "source_files": len(entries),
        "source_bytes": total_bytes,
        "checkpoint_size_bytes": (PROJECT_ROOT / "checkpoints" / "sam3.pt").stat().st_size,
        "verification": result,
        "manifest_csv": str(MANIFEST_CSV),
    }
    (OUT_DIR / "BUILD_REPORT.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
