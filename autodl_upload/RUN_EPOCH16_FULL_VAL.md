# Epoch 16 完整数据集 A/B 评估 — AutoDL 运行说明（v2 补丁）

## 1. 上传补丁

```bash
unzip -o epoch16_full_val_patch_v2.zip -d /root/autodl-tmp/sam3
cd /root/autodl-tmp/sam3
```

补丁只含 2 个文件（逐文件 SHA256 见 `EPOCH16_FULL_VAL_PATCH_MANIFEST.csv`）：
`cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py`、
`cholecseg8k_fewshot_adaptation/tests/test_interim_eval.py`。
原有 8 张抽样模式完全保留（不加 `--all-val` 即为旧模式）。
v2 额外新增 `--split {val,train,test}`（默认 val），并保留全部服务器历史
修复（PIL GT、normalize_mask、torch.device GPU 统计、cv2_decode_works
异常捕获）。`fused.py` 不在本补丁内（无需改动，不会被覆盖）。

## 2. 自检（CPU，不推理）

```bash
python cholecseg8k_fewshot_adaptation/tests/test_interim_eval.py
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py --all-val --dry-run --max-samples 3
```

## 3. 冒烟（先确认全链路）

```bash
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py --all-val --max-samples 5
```

## 4. 正式完整评估（880 帧，video18 + video43）

```bash
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py --all-val
```

## 4b. 训练集 / 测试集完整评估（可选，同一脚本）

```bash
# 训练集 5680 帧（video01/09/20/24/25/26/27/35/37/48/52/55）：
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py --all-val --split train

# 正式测试集 1520 帧（video12/17/28）——最终汇报口径，不要用于调参：
python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py --all-val --split test
```

默认输出目录分别为 `outputs/seed300/full_train_epoch16/` 与
`outputs/seed300/full_test_epoch16/`；脚本会校验帧数（train=5680、
val=880、test=1520），不符合即拒绝运行，防止误评估错误划分。

A（sam3.pt 原始）与 B（Epoch16 微调迁移）在同一循环内评估**完全相同**的
880 帧。预计耗时：880 × 2 次前向（RTX 5090 约 30–90 分钟，视帧耗时）。
每 25 帧打印进度、每 50 帧落盘 `metrics.csv`，中断可用
`--output outputs/seed300/full_val_epoch16_resume` 换目录续跑（旧目录会
自动归档到 `previous_runs/<时间戳>/`，不会静默覆盖）。

输出目录 `cholecseg8k_fewshot_adaptation/outputs/seed300/full_val_epoch16/`：

| 文件 | 内容 |
|---|---|
| `metrics.csv` | 880 帧逐帧 A/B 全指标（Presence/Base/Joint、检测数、TP/FP/FN 像素、Dice/IoU、Top-1、耗时、status、error 完整 traceback） |
| `summary.json` | 总体 + 分正负 + 分视频 + `deltas_b_minus_a` + 迁移报告摘要 + GPU 峰值 |
| `per_video.csv` | video18 / video43 × A/B × 正/负 |
| `sample_manifest.csv` | 实际评估清单（全量 880，无抽样） |
| `run_config.json` | 完整实验参数与权重路径 |
| `visualizations/` | 只保存：全部漏检、全部误检、Dice 最低/最高各 5 张正样本、每 100 帧代表帧（上限 200，选择记录在 `selection.json`） |

## 5. 指标口径（重要）

- **宏平均（macro）**：逐帧 Dice/IoU 平均，正样本漏检记 0。
- **像素级（pixel/micro）**：TP/FP/FN 像素累加后计算，两者在 summary
  中分开报告。
- 负样本"空预测 Dice=1"只出现在负样本组内
  （`negative_macro_dice_agreement`），绝不混入正样本 Dice。
- 检出率/误检率、detected-only Dice 均单独列示；
  `deltas_b_minus_a` 给出 B−A 的 Presence/Base/Joint/Recall/FPR/Dice/IoU。
