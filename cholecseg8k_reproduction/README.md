# SAM 3 在 CholecSeg8k 上的零样本 Grasper 分割复现报告

## 1. 数据集与模型配置

| 项目 | 设置 |
|---|---|
| 数据集 | CholecSeg8k（项目根目录 `archive/`），17 个手术视频、8080 帧，854×480 |
| 目标类别 | Grasper（手术抓钳） |
| 模型 | 官方原版 SAM 3，本地 `checkpoints/sam3.pt`（不从 HF 下载） |
| 文本提示 | `grasper`（固定） |
| 置信度阈值 | 0.5（固定） |
| Batch size / 精度 | 1 / CUDA + BF16 autocast |
| 训练/微调 | 无，纯 zero-shot |
| GT 用途 | 仅事后评价与可视化，绝不参与候选选择、阈值调整或推理 |

### Grasper GT 编码（已三重验证）

外部资料“Grasper=灰度 49”与本地产物不符（全库无 49）。实际编码经三重验证：

1. torch_em 官方加载器 `LABEL_MAPS`：`(31,31,31)` → class 5 = Grasper；
2. 本地 303 帧交叉统计：`(31,31,31)` 在 color mask 中 100% 对应浅绿 `(170,255,0)`，
   与多篇公开论文图例一致；
3. 像素级一致性：watershed `(31,31,31)` 与浅绿区域 IoU=1.0，并固化为单元测试。

`*_endo_mask.png`（手绘）内部有空洞，会低估 GT 约 20%；本实验按官方加载器惯例
从 **watershed mask** 提取 Grasper GT。全库：正样本 6020 帧（74.5%）、负样本
2060 帧（25.5%）。

## 2. 三组评价协议（同一前向、相同解码）

每帧一次 `forward_grounding`，三组并行后处理：

| 组 | 保留规则 | 性质 |
|---|---|---|
| **A 原版** | `sigmoid(pred_logits) × sigmoid(presence_logit_dec) > 0.5`，并集 | **官方 SAM 3 真实性能** |
| B 屏蔽 Presence | `sigmoid(pred_logits) > 0.5`，并集 | 后处理消融，非官方 |
| C Top-1 Base | Base>0.5 中只取 Base 最高者 | 后处理消融，非官方 |

三组共享完全相同的 mask 解码（`pred_masks` 双线性上采样 + sigmoid>0.5）、尺寸
对齐与二值化。语义：GT 正样本 + 空预测 Dice/IoU=0；GT 负样本 + 空预测记满分但
**只在负样本组统计**；负样本是否误检以最终 mask 是否有非零前景判断。

## 3. 全量 8080 帧结果

### 总体（`summary.json`）

| 指标 | A 原版（官方） | B 屏蔽 Presence | C Top-1 Base |
|---|---|---|---|
| 正样本 mean Dice / IoU | **0.000 / 0.000** | 0.559 / 0.489 | **0.600 / 0.542** |
| 正样本空预测率 | **100%**（6020/6020） | 0.02%（1 帧） | 0.02% |
| 负样本误检率 | **0%** | 99.61% | 99.61% |
| 平均保留候选数 | 0.00 | 1.78 | 1.00 |

正样本 Dice 分布（B / C）：≥0.9 占 34.8% / **41.6%**；≥0.5 占 58.5% / 67.1%；
<0.1 占 24.1% / 30.3%。C>B 的帧 1684、B>C 的 2012、相等 2324——多候选并集
并非单向有害：有的帧错误候选污染并集（C 明显更好），有的帧多候选互补覆盖
完整抓钳（B 更好）。

### 原始分数统计（阈值过滤前）

| 量 | min | mean | max |
|---|---|---|---|
| Presence Score | 0.0015 | **0.0111** | 0.1176 |
| max Base Score | 0.4596 | **0.7512** | 0.9442 |
| max Joint Score | 0.0010 | 0.0086 | 0.0928 |

**8080 帧中 Presence Score 无一超过 0.118**，而 Base 分支平均最高分高达 0.751：
grounding 分支持续产出高置信抓钳候选，但 presence 全量、一致地将其压制在
0.5 阈值以下（A 组 8080 帧总检测数 = 0）。

### 分视频结果（`by_video.csv`，正样本 mean Dice）

B/C 组 Dice 跨视频差异大：video12 仅 0.037/0.034（该视频抓钳外观/视野特殊），
video25 高达 0.848/0.805，video20/28/43/55 均在 0.79–0.92 区间；A 组全部视频
均为 0。video09 全部 240 帧为负样本，A 组零误检。

### 耗时与显存

模型加载 11.5 s；推理总计 6069 s（101 min），均值 0.718 s/帧、中位数 0.640 s；
GPU 峰值 5.12 GiB allocated / 5.37 GiB reserved（RTX 4050 6GB 全程稳定，无 OOM）。
8080/8080 帧全部成功，失败 0。

## 4. Presence 失败机制

先期 3 帧最小诊断（历史证据，结论被全量数据证实）：

| 帧 | max Base | Presence | max Joint | Top-1 Dice vs GT |
|---|---|---|---|---|
| video35/frame_960 | 0.587 | 0.011 | 0.0065 | **0.977** |
| video52/frame_400 | 0.832 | 0.009 | 0.0076 | **0.951** |
| video24/frame_9876 | 0.588 | 0.008 | 0.0049 | 0.0003 |

机制链条：query/mask 分支产生高质量抓钳候选（Top-1 Dice 可达 0.95–0.98）→
presence head 给出 ~0.01 的“概念不存在”判断 → joint 分数被压到 ~0.005–0.008 →
任何合理阈值下全部过滤 → 空检测。全量数据（presence max=0.118、Base mean=0.751）
证明这是**系统性的**，不是个别帧现象。

同时 presence 并非“误报 bug”：负样本上 grounding 分支同样产生高分假候选
（max Base 最高 0.944），presence 正确地压掉了它们（A 组负样本误检率 0%）。
屏蔽 presence（B/C）后负样本误检率升至 99.6%——presence 是必需的精确率门控，
只是其在腔镜手术域对正样本存在系统性过度抑制。

## 5. 代表性案例（`outputs/full_evaluation/visualizations/`）

每张为五联图：原图 | GT（绿）| A 预测 | B 预测 | C 预测。

| 类别 | 文件 | 现象 |
|---|---|---|
| 原版漏检、屏蔽后正确 | `A_missed_B_correct__video01_frame_158.png` | A 空，B/C 与 GT 高度重合 |
| 屏蔽后大面积误检 | `B_large_false_area__video01_frame_149.png` | B/C 预测大区域与 GT 不符 |
| Top-1 准、并集被稀释 | `C_accurate_union_diluted__video01_frame_427.png` | C≈GT，B 被错误候选污染 |
| 负样本：原版正确、屏蔽后误检 | `negative_A_correct_B_false__video01_frame_100.png` | A 正确为空，B/C 检出假区域 |

## 6. 结论与局限

1. **原版 SAM 3（A 组）在本任务上完全失败**：8080 帧 0 检测，正样本 mean Dice=0。
   这是官方模型在当前设置下的真实性能。
2. **直接机制已证实**：presence head 的系统性抑制（观测证据充分）。
3. **B/C 为后处理消融，非官方结果**：屏蔽 presence 可恢复召回（正样本 Dice
   0.56–0.60、41.6% 帧达 0.9+），但负样本误检率 99.6%，不可直接使用。
4. **医学域偏移与概念泛化不足是潜在原因，尚未完全证明**：grasper 是腹腔镜
   特定器械概念，presence 的训练分布可能缺少此类样本；这一定性解释仍需
   进一步实验支持。
5. 评价纪律：GT 从未参与候选选择、阈值调整或推理；若用 GT 挑选候选或调参，
   将产生有偏的评价结果。

### 可能的后续方向（未实施）

- 全量记录 base>0.5 候选作为并行观测指标（本评估 C 组已提供该数据）；
- presence head 的医学域校准 / 温度缩放；
- 在含腹腔镜数据的域上研究 zero-shot 概念存在性判断；
- 与 SAM/SAM2 医学适配工作（如 MedSAM）的系统性对比。

## 7. 文件结构与复现

```text
cholecseg8k_reproduction/
├── eval_cholecseg8k.py        # 统一评估脚本（A/B/C + 断点续跑 + 可视化）
├── test_eval_cholecseg8k.py   # 单元测试（GT 编码/指标语义/A-B-C 规则/数据发现）
├── README.md                  # 本报告
└── outputs/full_evaluation/
    ├── metrics.csv            # 8080 帧逐帧 A/B/C 指标 + presence/base/joint 分数
    ├── by_video.csv           # 17 个视频分组统计
    ├── summary.json           # 总体指标、分数统计、耗时、显存、代表案例索引
    ├── dataset_scan.json      # 数据集完整性统计
    └── visualizations/        # 8 张代表性五联对比图
```

```powershell
# 单元测试（无需 CUDA；含全库 GT 只读扫描，约 6 分钟）
.\.venv\python.exe -m py_compile cholecseg8k_reproduction\eval_cholecseg8k.py cholecseg8k_reproduction\test_eval_cholecseg8k.py
.\.venv\python.exe cholecseg8k_reproduction\test_eval_cholecseg8k.py

# 全量评估（约 101 分钟，每 50 帧自动存档）
.\.venv\python.exe cholecseg8k_reproduction\eval_cholecseg8k.py

# 中断后继续（跳过 metrics.csv 中 status=ok 的帧）
.\.venv\python.exe cholecseg8k_reproduction\eval_cholecseg8k.py --resume

# 只读数据集检查 / 小规模试跑
.\.venv\python.exe cholecseg8k_reproduction\eval_cholecseg8k.py --scan-only
.\.venv\python.exe cholecseg8k_reproduction\eval_cholecseg8k.py --limit 10 --no-visualizations
```

常用参数：`--dataset-root`、`--checkpoint`、`--output-dir`、`--text-prompt`、
`--confidence-threshold`、`--limit`、`--frames-from-csv`、`--resume`、
`--checkpoint-interval`、`--no-visualizations`。

## 8. 约束遵守

- 未修改官方 `sam3/` 源码（`git diff -- sam3` 为空），未训练/微调，未用 GT 作输入。
- 未触碰原始数据集、权重、Kvasir-SEG 结果及 `experiments/` 其他实验。
- CUDA OOM/异常时保存已完成进度并明确报告，不自动降分辨率或切 CPU。
- 整合前的 pilot10/诊断/消融脚本已并入主脚本并清理，历史关键数值保留在本
  报告第 4 节，可由主脚本的 per-frame 分数与 C 组结果复现验证。

## 9. 代码审计修正（2026-10-30，不改变实验数据）

独立审核后做了一次代码质量修正，**未重跑、未覆盖 `full_evaluation/` 任何数据**：

1. **去除重复 Grounding**：旧版 `forward_frame()` 中 `set_text_prompt()` 内部已
   执行一次 `_forward_grounding`，随后又显式调用第二次。修正为
   `apply_text_prompt_without_grounding()`——逐行复现官方 `set_text_prompt` 的
   文本编码步骤（`backbone.forward_text([prompt])` + `backbone_out.update` +
   `_get_dummy_prompt`），再只调用一次 `model.forward_grounding`。官方输入
   预处理、文本编码与 Grounding 参数完全不变。
2. **CSV 原子化写入**：`write_metrics_csv()` 改为先写 `.tmp` + `fsync` 再
   `os.replace`，进程中断不会留下半截 metrics.csv。
3. **断点续跑去重**：新增 `merge_resume_rows()`，resume 时只保留选中帧的
   ok 行；失败/重复行被丢弃并重新评估，不再残留同帧旧失败记录。

**等价性验证（6 个固定样本，覆盖正/负样本、高/低 Dice、难视频 video12）**：

- 调用计数：旧路径每帧 2 次 `forward_grounding`，新路径 1 次（6/6 帧）；
- 张量级对比：官方首次 grounding、旧版第二次 grounding、新版唯一 grounding
  三者的 `pred_logits / presence_logit_dec / pred_masks / pred_boxes`
  最大绝对差全部为 **0.0**；
- 端到端复跑与正式 `full_evaluation` 的 17 个逐帧字段（三组 det/nonzero/
  dice/iou + presence/base/joint + GT）比对：**6 帧 × 17 字段零失配**。

结论：修正只消除冗余计算和工程隐患，**不改变任何 A/B/C 实验指标**；正式结果
无需重跑。回归测试新增 `TestAuditFixes`（原子写入、续跑去重、文本编码路径
mock 验证），全套 23 项测试通过。
