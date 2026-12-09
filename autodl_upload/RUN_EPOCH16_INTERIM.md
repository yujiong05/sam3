# Epoch 16 中间权重 A/B 推理评估 — AutoDL 运行说明（v3）

## 0a. v3 修复内容（Dice 计算异常排查）

```bash
unzip -o epoch16_interim_eval_patch_v3.zip -d /root/autodl-tmp/sam3
```

- 新增 `describe_array()`：只输出元数据（type/module/是否 ndarray/shape/
  dtype/strides/C_CONTIGUOUS/WRITEABLE/有限性/min/max/nonzero），**从不
  格式化数组内容**。
- 新增 `normalize_mask()`：torch → detach/cpu/numpy → `np.asarray` → 严格
  校验二维、shape 与 GT 完全一致、数值/布尔 dtype、浮点无 NaN/Inf →
  标准 bool + `ascontiguousarray`。不做 resize/裁剪/NaN 置零；shape 不符
  时报含双方 shape 的 ValueError。GT / union / top1 在进入
  `dice_iou()` 前全部经过该屏障。
- 评价定义不变：仍调用原 `eval_cholecseg8k.dice_iou()`，阈值、Top-1 选择、
  Union 定义、Dice/IoU 公式均未改动（二值掩码转换逐像素等价，有测试）。
- 新增 `--debug-arrays`：每张图 A/B 评价前打印上述元数据；异常时把元数据
  JSON 与完整 traceback 一并写入 metrics.csv 的 error 列。

## 0. v2 修复内容（先上传 v2 补丁）

```bash
unzip -o epoch16_interim_eval_patch_v2.zip -d /root/autodl-tmp/sam3
```

- GT Mask 改用官方 PIL 路径 `eval_cholecseg8k.load_grasper_gt()`（绕开服务器
  cv2.imdecode 与 NumPy 1.26.4 的兼容问题；二值化语义不变：watershed
  RGB(31,31,31) 精确匹配，并与 manifest 面积逐样本校验）。
- GPU 函数改为 `reset_gpu_peak(torch.device(device))` /
  `gpu_snapshot(torch.device(device))`（与服务器手动修复一致）。
- 新增 `--max-samples N` 冒烟模式；旧失败 metrics 自动归档到
  `previous_runs/<时间戳>/`，不混入新结果；error 行保留完整 traceback；
  样本仅在 A/B 推理全部成功后才标记 ok。

## 1. 上传并覆盖补丁

```bash
unzip -o epoch16_interim_eval_patch.zip -d /root/autodl-tmp/sam3
```

包含 4 个文件（逐文件 SHA256 见 `EPOCH16_PATCH_MANIFEST.csv`）：
`sam3/perflib/fused.py`（与服务器训练兼容修改一致；若服务器已改，覆盖后逻辑相同）、
`cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py`（新增）、
`cholecseg8k_fewshot_adaptation/scripts/inspect_checkpoint.py`（新增权重迁移函数）、
`cholecseg8k_fewshot_adaptation/tests/test_interim_eval.py`（新增回归）。

> 若担心覆盖服务器 `fused.py`：先 `md5sum sam3/perflib/fused.py` 备份，
> 本补丁的 grad-enabled 分支与服务器描述的实现完全一致，推理路径未改。

## 2. 快速自检（CPU，不推理）

```bash
cd /root/autodl-tmp/sam3
python cholecseg8k_fewshot_adaptation/tests/test_interim_eval.py
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py --dry-run
```

dry-run 会真实读取 `checkpoint.pt`、完成权重迁移并生成
`checkpoint_transfer_report.json` + `sample_manifest.csv`（不加载 CUDA）。

## 3. 正式 A/B 推理（RTX 5090，约几分钟）

先跑 1 张冒烟确认全链路（读图、PIL GT、A/B 推理、打分、解码、Dice/IoU、
四联图、metrics/summary）：

```bash
cd /root/autodl-tmp/sam3
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py --max-samples 1

# 带 Mask 元数据诊断运行（排查 Dice 异常时使用）：
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py \
  --max-samples 1 --debug-arrays

# 冒烟通过后运行全部 8 张（video18 无负样本帧，缺口如实报告）：
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py
```

默认参数即所需：checkpoint=`outputs/seed300/checkpoints/checkpoint.pt`、
reference=`checkpoints/sam3.pt`、prompt=`grasper`、threshold=0.5、seed=300、
val 抽样 3 正 + 2 负/视频。输出到
`cholecseg8k_fewshot_adaptation/outputs/seed300/interim_eval_epoch16/`：

- `sample_manifest.csv`（注意：video18 无负样本帧，实际 8 张而非 10 张，
  缺口在 manifest 与 summary 中如实报告，未擅自替换）
- `checkpoint_transfer_report.json`（1106 迁移 / 28 Mask-Head 保留 /
  unexpected / shape mismatch / strict / NaN-Inf 扫描 / epoch=16 steps=320）
- `metrics.csv` + `summary.json`（A/B × 正负样本全指标）
- `visualizations/`（每样本 4 联图：原图 | GT | A | B）

## 4. 判断口径

- 主口径：多候选 Mask 并集的 Dice/IoU 与像素级 TP/FP/FN（与既有
  CholecSeg8k Zero-shot 实验一致）；Top-1 Joint 候选仅作辅助列。
- A 与 B 使用完全相同的输入/提示/预处理/Grounding 路径/0.5 阈值。
- 负样本看误检率（pred_nonzero）；正样本看空检测率、Presence/Joint 提升。
