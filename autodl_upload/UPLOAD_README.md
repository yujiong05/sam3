# CholecSeg8k 10-shot AutoDL 上传包（v1 全量包 + Linux 兼容补丁）

## 用途

**当前状态**：v1 全量包已上传并解压；随后发现 Windows 反斜杠路径的
Linux 兼容问题与两个缺失依赖，修复内容已制成小补丁包
`linux_compat_patch_20261105.zip`（12 个文件，33KB）。在服务器上直接
覆盖解压即可，无需重传 6GB：

```bash
unzip -o linux_compat_patch_20261105.zip -d /root/autodl-tmp/sam3
pip install -e ".[train]"   # 使 pyproject 新增的 einops/pycocotools 生效
```

补丁内容清单与逐文件 SHA256 见 `PATCH_MANIFEST.csv`。原 v1 全量 ZIP
构建脚本保留（`build_upload_bundle.py`，一条命令可随时重建全量包）。

## 包含内容（32,581 个文件，约 6.13 GiB）

| 路径 | 说明 |
---|---|
| `sam3/` | 官方 SAM 3 源码（193 文件，含 `assets/bpe_simple_vocab_16e6.txt.gz`，即训练配置实际使用的 BPE） |
| `archive/` | CholecSeg8k 原始数据（17 视频 8080 帧 × endo/raw/color/watershed = 32,320 文件） |
| `checkpoints/sam3.pt` | 官方预训练权重（3.21 GiB） |
| `cholecseg8k_fewshot_adaptation/` | configs / scripts / tests / data_manifest（划分+COCO 全量）/ data_audit（人工审阅与修正预览）/ README |
| `cholecseg8k_reproduction/eval_cholecseg8k.py` | 共享数据集/评价函数（`fewshot_common.py` 实际 import） |
| `experiments/sam3_experiment_utils.py` | 共享 GPU/模型工具（`eval_cholecseg8k.py` 实际 import） |
| `pyproject.toml` `README_TRAIN.md` `LICENSE` | 依赖安装与官方训练说明 |

## 明确排除

`.venv/`、`.git/`、`__pycache__/`、`*.pyc`、`sam3.egg-info/`、根目录
`assets/`（示例图片/视频，训练不用）、`kvasir-seg/`、
`kvasir_seg_reproduction/`、CholecSeg8k Zero-shot 历史 outputs、
experiments/ 的图片/视频/医学实验产物、早期 A/B 探索预览、本地
compose/dry-run 临时报告、CUDA 缓存。

注：`data_manifest/coco/` 中的 joint/components JSON（共约 1MB）**保留**：
manual 训练的 val 使用 `coco/joint/val.json`，且回归测试依赖这些文件
（在 AutoDL 上可作训练前自检）。

## 解压位置

```bash
# 上传 ZIP 到 /root/autodl-tmp/ 后：
cd /root/autodl-tmp
unzip -q cholecseg8k_fewshot_autodl_bundle.zip -d /root/autodl-tmp/sam3
cd /root/autodl-tmp/sam3
```

## 环境安装

```bash
conda create -n sam3 python=3.12 -y && conda activate sam3
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train]" opencv-python-headless==4.10.0.84
```

`pyproject.toml` 的 `train` extras 已包含 `einops` 与 `pycocotools`
（模型导入与官方 COCO Dataset 实际必需；本版新增声明）。

> 若使用 v1 ZIP 解压后已装好环境：只需把本仓库中
> `cholecseg8k_fewshot_adaptation/scripts/`、`tests/`、
> `data_audit/fewshot_positive_bbox_review/index.json`、
> `data_manifest/manual_review/{manual_groups,existing_coco_sha256}.json`
> 与根目录 `pyproject.toml` 覆盖到服务器同名路径，再执行
> `pip install -e ".[train]"` 即可，无需重新上传 6GB 包。

## 训练前自检（CPU，不启动训练）

```bash
# 1) 单元测试（全部应 PASS）
for t in test_bbox_conversion test_checkpoint test_dataset test_fewshot_review test_manual_review test_train_config; do
  python cholecseg8k_fewshot_adaptation/tests/$t.py
done
# 2) Hydra 完整解析检查（真实 CLI overrides）
python cholecseg8k_fewshot_adaptation/scripts/train.py --compose-only --bbox-method manual
```

注：当前没有独立的 GPU 单 Batch 冒烟脚本（本地 6GB 卡无法运行训练路径）；
上述 compose-only + 单元测试通过后，直接以正式命令启动，第 1 个 step
即等价于 GPU 冒烟。若 OOM 立即回退并保留日志。

## 正式训练（单卡 3090/4090，人工修正版标注）

```bash
python cholecseg8k_fewshot_adaptation/scripts/train.py --run --bbox-method manual \
  --dataset-root /root/autodl-tmp/sam3/archive \
  --sam3-checkpoint /root/autodl-tmp/sam3/checkpoints/sam3.pt \
  --num-train-workers 4
```

固定参数：本地权重（不下载）、seed 300、40 epochs（800 次优化器更新）、
batch 1 无梯度累积、LR 0.1 缩放（8e-5/2.5e-5/5e-6，InverseSquareRoot
warmup 20）、Loss = Boxes5+GIoU2+分类20+Presence20（无 Mask/SemSeg）、
BF16+全级激活检查点、1008 分辨率、每 epoch 滚动 checkpoint.pt +
`checkpoint_40.pt`。val BBox mAP 仅作辅助监控；最终评价以 test 三视频
（video12/17/28）Mask 指标为准：

```bash
python cholecseg8k_fewshot_adaptation/scripts/evaluate.py \
  --checkpoint cholecseg8k_fewshot_adaptation/outputs/seed300/checkpoints/checkpoint_40.pt \
  --split test --resume
```

## 完整性

- `UPLOAD_MANIFEST.csv`：每个文件的相对路径、字节数、SHA256（32,581 行）。
- `BUILD_REPORT.json`：ZIP 大小/SHA256/条目数/CRC 与抽查解压结果。
