# Kvasir-SEG zero-shot reproduction

> 目录说明：本实验目录原位于 `experiments/reproduction/`，已于 2026-10-31
> 整体迁移至项目根目录 `kvasir_seg_reproduction/`，与 `experiments/` 和
> `cholecseg8k_reproduction/` 平级。迁移仅修正路径常量与本 README 的命令，
> **未修改任何历史指标或结果文件**。

## Environment

- Project root: `C:\Users\yujiong\Desktop\论文复现\sam3`
- Windows 11, CUDA, RTX 4050 Laptop GPU
- PyTorch 2.10.0+cu128
- SAM 3 checkpoint: `checkpoints/sam3.pt`
- No training or fine-tuning
- No official `sam3/` source changes

## Dataset layout found on disk

The downloaded archive was located under:

```text
kvasir-seg/
└── Kvasir-SEG/
    ├── images/
    │   ├── cju0qkwl35piu0993l0dewei2.jpg
    │   └── ...
    └── masks/
        ├── cju0qkwl35piu0993l0dewei2.jpg
        └── ...
```

Integrity checks found:

- 1000 image files
- 1000 GT mask files
- 1000 unique case-insensitive stems
- No unpaired image or mask
- No decoding failure
- No image/GT size mismatch
- No empty GT after `grayscale >= 127`
- 333 unique image sizes
- 2,575,997 intermediate grayscale pixels in GT masks, caused by JPEG compression

GT is opened only after inference for metrics. It is never converted into a model prompt.

## Formal evaluation setup

Evaluator:

```text
kvasir_seg_reproduction/eval_kvasir_seg.py
```

Fixed primary configuration:

- Text prompt: `polyp`
- SAM 3 confidence threshold: `0.5`
- GT binarization: `grayscale >= 127`
- Batch size: `1`
- CUDA BF16 autocast
- Prediction fusion: logical OR over all instance masks
- Mask/GT alignment: nearest-neighbor interpolation

Command:

```powershell
.\.venv\python.exe kvasir_seg_reproduction\eval_kvasir_seg.py `
  --dataset-root kvasir-seg `
  --checkpoint checkpoints\sam3.pt `
  --output-dir kvasir_seg_reproduction\outputs\kvasir_seg `
  --text-prompt polyp `
  --confidence-threshold 0.5 `
  --gt-threshold 127 `
  --resume
```

## Final formal-run state (completed)

Output:

```text
kvasir_seg_reproduction\outputs\kvasir_seg\
```

State recorded in `summary.json`:

- Intended samples: 1000
- Successful rows in `metrics.csv`: **1000**
- Unique successful stems: **1000**
- Failed rows: 0
- Pending samples: 0
- `summary.json` status: `completed`, completed flag `true`
- Empty-prediction count: 1000
- Mean Dice: **0.0**, mean IoU: **0.0** (all quantiles and min/max are 0)

All 1000 successful rows have `detection_count = 0`, `dice = 0`, `iou = 0` under
the fixed `polyp` / 0.5 setting: the official SAM 3 pipeline produced no
candidates on any image of this medical dataset (zero-shot, no GT input).

Final invocation statistics:

- Model load: 22.342027 s
- Sum image inference for 1000 rows: 565.195633 s
- Mean image inference: 0.565196 s
- Peak allocated GPU memory: 4.971137 GiB
- Peak reserved GPU memory: 5.207031 GiB

Historical note: the run was once manually interrupted at 800/1000 and later
resumed to completion with `--resume`; the seven extra mask files from the
interrupted invocation were re-inferred and overwritten during the resumed run.

## Zero-detection diagnosis

Diagnostic script:

```text
kvasir_seg_reproduction/diagnose_kvasir_zero_detections.py
```

It uses random images and text prompts only. It does not open GT masks or use GT boxes as prompts.

Reproduction command:

```powershell
.\.venv\python.exe kvasir_seg_reproduction\diagnose_kvasir_zero_detections.py `
  --sample-count 4 `
  --sample-seed 20261030 `
  --prompts polyp "colorectal polyp" "colon polyp" lesion `
  --thresholds 0.5 0.1 0.01 `
  --control-image experiments\multiDog.png `
  --control-prompt dog `
  --output-dir kvasir_seg_reproduction\outputs\kvasir_seg_diagnostics\zero_detection_20261030
```

Diagnostic output:

```text
kvasir_seg_reproduction\outputs\kvasir_seg_diagnostics\zero_detection_20261030\diagnostics.json
```

Selected Kvasir stems:

```text
cju5ktjwofed70817eg58ef7u
cju2t16vuucaq0835xcpsivn2
cju5ukkg6kv7u08011x2b6zl5
cju32phw2bv130801yj7bkouq
```

### Score aggregation

| Prompt | Max base query score | Presence score range | Max joint score |
|---|---:|---:|---:|
| `polyp` | 0.668015 | 0.000779–0.002397 | 0.001331 |
| `colorectal polyp` | 0.775945 | 0.002183–0.070560 | 0.051201 |
| `colon polyp` | 0.688468 | 0.001598–0.047426 | 0.032651 |
| `lesion` | 0.716219 | 0.815233–0.963231 | 0.620537 |

Official kept-instance counts:

- `polyp`: 0 at thresholds 0.5, 0.1, and 0.01 for all four images
- `colorectal polyp`: 0 at 0.5 and 0.1; 0, 0, 9, and 1 at 0.01
- `colon polyp`: 0 at 0.5 and 0.1; 0, 0, 4, and 1 at 0.01
- `lesion`: 1, 1, 0, and 0 at 0.5; many candidates at 0.1 and 0.01

Positive control:

- Image: `experiments/multiDog.png`
- Prompt: `dog`
- Official count at threshold 0.5: 3
- Max base query score: 0.979354
- Presence score: 0.912436
- Max joint score: 0.893598

The positive control confirms that local checkpoint loading, text prompting, processor threshold filtering, output parsing, and instance counting work in the same process.

## Cause conclusion

The all-zero formal result is not caused by incorrect mask parsing or an empty-query bug.

`Sam3Processor._forward_grounding` computes:

```text
joint score = sigmoid(pred_logits) * sigmoid(presence_logit_dec)
kept if joint score > confidence_threshold
```

For `polyp`, several individual query scores exceed 0.5, but the global presence score is only about 0.0008–0.0024. Their product is therefore below 0.01 and is filtered at every tested threshold. This is a model/prompt/domain presence-gating failure, not an evaluator indexing failure.

The exact internal training cause cannot be proven from this experiment, but the diagnostics show strong prompt sensitivity: broader medical wording such as `lesion` activates presence strongly, while `polyp` does not.

## Status

The full 1000-image evaluation under the fixed original setting is complete and
preserved as-is. It documents the official SAM 3 zero-shot behaviour (all-zero
detection) on Kvasir-SEG together with the presence-gating diagnosis above.
Any new primary evaluation with different prompts or thresholds should start
in a fresh output directory; this directory is kept unchanged as the historical
record.
