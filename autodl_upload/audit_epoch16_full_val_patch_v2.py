"""Mandatory pre-delivery audit: verify SERVER fixes INSIDE the patch ZIP.

Checks the EXTRACTED zip contents (not merely the working tree) so a patch
can never silently revert a fix that was applied on AutoDL.
"""

from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = PROJECT_ROOT / "autodl_upload" / "epoch16_full_val_patch_v2.zip"


def main() -> int:
    checks: list[tuple[str, bool]] = []

    def check(name: str, condition) -> None:
        checks.append((name, bool(condition)))
        print(("PASS" if condition else "FAIL"), name)

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(ZIP_PATH) as zf:
            names = zf.namelist()
            check("zip contains exactly the 2 expected files", len(names) == 2)
            check("fused.py NOT in zip (no needless overwrite)",
                  not any("fused.py" in n for n in names))
            zf.extractall(tmp)

        interim = (Path(tmp) / "cholecseg8k_fewshot_adaptation/scripts"
                   / "interim_eval_epoch16.py").read_text(encoding="utf-8")
        tests_src = (Path(tmp) / "cholecseg8k_fewshot_adaptation/tests"
                     / "test_interim_eval.py").read_text(encoding="utf-8")

        check("interim: device_obj = torch.device(device)",
              "device_obj = torch.device(device)" in interim)
        check("interim: reset_gpu_peak(device_obj)",
              "reset_gpu_peak(device_obj)" in interim)
        check("interim: gpu_snapshot(device_obj)",
              "gpu_snapshot(device_obj)" in interim)
        check("interim: no bare reset_gpu_peak()/gpu_snapshot() call",
              "reset_gpu_peak()" not in interim
              and "gpu_snapshot()" not in interim)
        check("interim: PIL GT loader used",
              "gt = load_grasper_gt(" in interim)
        check("interim: cv2 GT read fully removed",
              "read_grasper_mask_cv2" not in interim)
        check("interim: normalize_mask defined and applied (>=3 sites)",
              "def normalize_mask" in interim
              and interim.count("normalize_mask(") >= 3)
        check("interim: --split train/val/test support present",
              "--split" in interim
              and 'choices=("val", "train", "test")' in interim)
        check("tests: cv2_decode_works catches "
              "(cv2.error, TypeError, ValueError)",
              "except (cv2.error, TypeError, ValueError):" in tests_src)
        check("tests: decode failure returns False instead of crashing",
              "return False" in tests_src)

    fused = (PROJECT_ROOT / "sam3" / "perflib" / "fused.py").read_text(
        encoding="utf-8"
    )
    check("LOCAL fused.py: differentiable training branch present",
          "if torch.is_grad_enabled():" in fused
          and "y = linear(mat1)" in fused)
    check("LOCAL fused.py: fused inference path preserved",
          "addmm_act_op(" in fused)

    failed = [name for name, ok in checks if not ok]
    print("AUDIT:", "ALL PASS" if not failed else f"FAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
