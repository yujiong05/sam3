# SAM 3 × CholecSeg8k 10-shot BBox + Presence 微调：本地准备阶段

> **状态：准备完成，等待人工确认，未启动训练。**
> BBox 生成策略（A/B）与数据划分需用户确认后，才在 AutoDL 上运行 seed300 微调。

本目录基于 SAM 3 官方 Few-Shot Adaptation 方法（论文 6.2 节）准备
CholecSeg8k Grasper 10-shot BBox 微调实验。零-shot A/B/C 评估结论保留在
`cholecseg8k_reproduction/`（Presence 过度抑制 → 全部漏检），本实验是后续
医学域迁移实验，**不覆盖任何历史结果，不修改 `sam3/` 源码与
`checkpoints/sam3.pt`**（`git diff -- sam3` 为空）。

## 0. 固定实验设置

| 项目 | 设置 |
|---|---|
| 初始化 | `checkpoints/sam3.pt`（本地加载，`load_from_HF=False`） |
| 目标类别 / 提示 | Grasper / `grasper` |
| 10-shot | 10 张正样本（额外 10 张负样本不计入 shot） |
| 轮数 / 种子 | 40 epochs / seed 300 |
| 损失 | Boxes(5) + GIoU(2) + IABCEMdetr 分类(20) + Presence(20)；Mask/SemSeg 关闭 |
| 精度 / Batch | BF16 AMP；单卡 batch 1，**无梯度累积**（见 5.1） |
| 分辨率 | 官方 1008（不修改） |
| 训练环境 | AutoDL Linux，RTX 3090/4090 24GB 单卡 |

## 1. 数据集审计（`scripts/audit_dataset.py`）

复用 `cholecseg8k_reproduction/eval_cholecseg8k.py` 的
`discover_frame_groups / extract_grasper_gt` 等已验证函数；GT 仍取 Watershed
Mask 的 `RGB=(31,31,31)`。

- **17 个视频、8080 帧**，图像与 raw/color/watershed 三类 mask 一一配对，
  缺失/孤儿/解码失败 = 0。
- **6020 正样本 / 2060 负样本**（正例率 74.50%）。
- 全部图像尺寸一致：**480×854**。
- Watershed(31,31,31) 与 color(170,255,0) 抽样交叉验证 76 帧，IoU 均为
  **1.000**（GT 编码再次确认）。
- Grasper 前景面积（正样本）：min 195 / 中位 10,157 / 均值 13,325 /
  p95 39,165 / max 80,225 px；无 <100px 的极小正样本。
- 连通域（8-连通）面积分布（全部帧合计）：`<16px:171`、`<32px:178`、
  `<64px:187`、`<128px:204`、`≥128px:8517` —— 小连通域非常稀少，
  `min_area=32` 只会过滤极少量标注碎屑。
- 36.0%（2168/6020）正样本含 ≥2 个 ≥128px 连通域：**多连通域是常态**
  （多器械或同一器械断裂），这是 A/B 策略取舍的核心事实。

完整结果：`data_audit/dataset_summary.json`，逐帧行为
`data_audit/frame_stats.csv`。

各视频分布（帧数 / 正样本 / 正例率）：

| 视频 | 帧 | 正 | 率 | | 视频 | 帧 | 正 | 率 |
|---|---|---|---|---|---|---|---|---|
| video01 | 1280 | 849 | .663 | | video27 | 400 | 304 | .760 |
| video09 | 240 | 0 | .000 | | video28 | 560 | 326 | .582 |
| video12 | 640 | 577 | .902 | | video35 | 240 | 240 | 1.000 |
| video17 | 320 | 240 | .750 | | video37 | 480 | 480 | 1.000 |
| video18 | 160 | 160 | 1.000 | | video43 | 720 | 502 | .697 |
| video20 | 160 | 160 | 1.000 | | video48 | 240 | 240 | 1.000 |
| video24 | 960 | 400 | .417 | | video52 | 800 | 800 | 1.000 |
| video25 | 320 | 320 | 1.000 | | video55 | 240 | 240 | 1.000 |
| video26 | 320 | 182 | .569 | | | | | |

（video09 是唯一全负样本视频。）

## 2. BBox 生成方法 A/B（`scripts/prepare_bbox_dataset.py`）

- **方法 A（joint）**：全部 Grasper 前景 → 1 个联合框。
- **方法 B（components）**：8-连通域逐个成框，`min_area=32px`
  （数据驱动：仅过滤全数据集 178 个 <32px 碎屑）。

定量对比（`data_audit/bbox_dataset_summary.json`）：

| 指标 | A joint | B components |
|---|---|---|
| 每正样本框数（test 1143 正） | **1.00** | 1.47（502 帧含 ≥2 框） |
| 框面积/掩码面积（test，越小越紧） | 4.82 | **3.00** |
| 10-shot 框数 | 10 | 14（4 次分裂） |

早期 A/B 探索阶段曾生成 27 张几何现象预览（single/two/many/sparse/
tiny/elongated/负样本各若干），**该目录已在人工分组确认后清理**；最终
人工审阅证据保留在 `data_audit/fewshot_positive_bbox_review/`（10-shot
逐样本 A/B 对照 + COCO 一致性核对）与 `data_audit/manual_review_previews/`
（人工修正版 13 框）。如需重新生成早期探索预览，运行
`scripts/prepare_bbox_dataset.py` 即可（A/B COCO 数据未变）。

### 推荐：方法 A（joint），B 保留待选

1. CholecSeg8k 是**语义标注**，无实例 ID；"1 连通域 = 1 把抓钳"无法验证。
2. 36% 正样本天然多连通域。方法 B 把（可能同一把）断裂器械监督成多个
   "实例"，会给分类/Presence 引入系统性假正例目标——正是零-shot 阶段
   Presence 校准最敏感的部分。
3. 方法 A 与 GT 语义定义、以及此前 Zero-shot A/B/C 评估的并集口径一致，
   便于直接对比；10-shot 场景下稳健性优先于框的紧致度。
4. B 的优点（框紧致度 3.0 vs 4.8）真实存在，因此两套 COCO 均已生成，
   确认后一行参数即可切换。

> **待确认**：默认推荐 A；如你检查预览后认为 B 的多框更符合真实器械
> 实例，训练命令加 `--bbox-method components`。

### 人工修正版（v1，来自人工视觉审核）

三张多连通域样本按人工分组决定修正（脚本只做空间位置校验，不做语义
推断，几何与描述不符即中止）：

| 帧 | 原始组件 | 人工分组 | 框数 |
|---|---|---|---|
| video01/frame_14894 | 3 | 右上(412,11,737,120) 单独；左下两组件并集 (43,300,175,372) | 2 |
| video24/frame_9713 | 2 | 左侧水平 (168,69,368,138)；中上方竖直 (391,1,503,198) | 2 |
| video37/frame_740 | 2 | 左侧 (157,94,337,255)；右上方 (483,25,647,129) | 2 |

其余 7 张单连通域正样本保持 joint 框不变（脚本逐一与 A 版 COCO 比对），
负样本无标注。总计 **20 图 / 13 框**。产物（独立目录，不覆盖 A/B）：

- `data_manifest/manual_review/manual_groups.json`（人工决定 + 逐组件
  area/bbox/质心/相对位置 + 分组框 xyxy/xywh）
- `data_manifest/manual_review/train_fewshot_seed300_manual.json`（COCO）
- `data_manifest/manual_review/manual_bboxes.csv`、
  `existing_coco_sha256.json`（A/B COCO 与 Zero-shot 结果写前写后哈希一致）
- `data_audit/manual_review_previews/`（3 张 `*_manual.png`、10 张
  `final_*.png`、1 张总览拼图；含目标编号与框坐标）

校验：13 框全部为分组像素并集的精确外接矩形、无零面积/越界；官方
DataLoader 实测 20 datapoints / 10 正(13 框) / 10 负(0 框)；
`tests/test_manual_review.py` 全部通过。确认后训练命令：

```bash
python cholecseg8k_fewshot_adaptation/scripts/train.py --bbox-method manual --run
```

## 3. 视频级划分（`scripts/create_split.py`）

严禁按帧随机划分（相邻帧高度相似 → 泄漏）。穷举全部
`(test 3 视频, val 2 视频)` 组合（61,880 种），按正例率/帧数占比/面积
分布接近全局、且 test 同时含正例富集与负例富集视频打分，确定性最优：

| split | 视频 | 帧 | 正样本 | 正例率 |
|---|---|---|---|---|
| train(12) | video01,09,20,24,25,26,27,35,37,48,52,55 | 5680 | 4215 | 74.2% |
| val(2) | video18, video43 | 880 | 662 | 75.2% |
| **test(3)** | **video12, video17, video28** | **1520** | **1143** | **75.2%** |

- 全局正例率 74.5%，test/val 均为 75.2%；test 含 video12(90.2%) 与
  video28(58.2%)，正负覆盖充分。
- video09（唯一全负视频）在 train，为 few-shot 负样本提供纯负域。
- test 三视频可从 `cholecseg8k_reproduction/outputs/full_evaluation/by_video.csv`
  直接对出 Zero-shot 基线。

**10-shot（seed 300）**：10 正样本来自 **10 个不同** train 视频，面积
5,079–50,965px 覆盖大小形态，帧间距 ≥25；10 负样本来自 5 个视频
（每视频 ≤2）。清单：`data_manifest/fewshot_seed300.csv`
（含 joint bbox 与 ≥128px 连通域框）。划分细节与打分见
`data_manifest/split_videos.json`。

## 4. COCO 转换与官方 DataLoader 验证

输出：`data_manifest/coco/{joint, components_min32}/
{train_fewshot_seed300, val, test}.json`（val 每 5 帧取 1 = 176 帧；
test 全量 1520 帧）。`file_name` 为相对 `archive/` 的正斜杠路径；
images.width/height 与真实图像一致（loader 用 json 宽高归一化、再用
实际尺寸反归一化，二者不一致会错位）；bbox 为 COCO 绝对像素 xywh；
**segmentation 字段省略**（`enable_segmentation=False`，loader 忽略，
DecodeRle 跳过 None）；负样本只保留 image 记录、不加 annotation。

官方数据路径验证（`tests/test_dataset.py`，直接实例化
`Sam3ImageDataset + COCO_FROM_JSON + collate_fn_api`，非仅解析 YAML）：

- 20 datapoints；正样本 query_text=`grasper`、1 个目标框，
  **归一化 cxcywh 与 COCO xywh 逐位一致**（atol 1e-5）。
- 负样本 query 存活（`object_ids_output=[]`）：`FilterEmptyTargets`
  只滤零面积目标、不滤空 query；训练 loader 的
  `include_negatives` 默认即 True —— **负样本确实参与 Presence 训练**
  （这是对官方训练路径的实际检查结论，不是推断）。
- 官方 collator 会把相同文本去重为共享 text batch（`text_ids=[0,0]`），
  正负混合 batch（2,3,1008,1008）collate 正常，`num_boxes=[1,0]`。

## 5. 训练配置（`configs/grasper_10shot_box.yaml`）

以官方 `odinw_text_only_train.yaml`（论文 ODinW13 10-shot 同款）为基，
仅做以下适配：

| 项 | 官方 ODinW | 本实验 | 原因 |
|---|---|---|---|
| 权重 | HF 下载 | `checkpoint_path` 本地 + `load_from_HF=False` | 禁止下载 |
| 数据 | 13 数据集 job array | 单数据集、无 job array | 医学单类 |
| launcher | 双卡 NCCL 集群 | 1 卡、`use_cluster=False`、`spawn` | 3090/4090 |
| batch | 全局 2（**2 GPU**×batch1×累积1） | **单 GPU**×batch1×累积1 = 全局 1 | 官方 collator/trainer 接口约束（累积>1 需 chunking collator 且 loss 求和） |
| seed | 123 | **300** | 实验要求 |
| `skip_saving_ckpts` | true | **false**；`save_freq=0`（每 epoch 滚动 `checkpoint.pt`）+ `save_list=[40]` | 必须保留最终权重 |
| 验证 | ODinW test | 本划分 val(176 帧)，COCO bbox AP | **仅辅助监控**；最终以 test 视频 Mask 指标为准 |

损失/优化器/学习率(0.1 缩放)/调度器/激活检查点/1008 分辨率全部沿用官方。
调度器为 InverseSquareRoot、warmup 20 步；batch 1、无梯度累积，每 epoch
20 次样本前向，40 epochs = **800 次优化器更新**（warmup 20 步占 2.5%；
`target_epoch_size` 等字段在当前 trainer 中未被消费，epoch=完整过一遍
20 张图）。断点续跑：重跑同命令会
自动从 `checkpoints/checkpoint.pt` 恢复（含 optimizer/scheduler/loss/epoch）。

**验证集口径**：val 的 COCO **BBox mAP 只作训练期辅助监控**；`--bbox-method
manual` 时 val 继续使用现有 joint 标注（验证集标注不改动）。最终性能一律
以 **test 三视频（video12/17/28）的 Mask 指标**（Dice/IoU、正样本空检测率、
负样本误检率，由 `evaluate.py` 迁移完整分割模型后计算）为准。

**运行（dry-run 已验证）**：

```bash
python cholecseg8k_fewshot_adaptation/scripts/train.py                 # dry-run, 默认 A
python cholecseg8k_fewshot_adaptation/scripts/train.py --bbox-method components
# Hydra 完整解析检查（真实 overrides，不建模型、不碰 CUDA、不训练）：
python cholecseg8k_fewshot_adaptation/scripts/train.py --compose-only --bbox-method manual
# AutoDL Linux 路径覆盖同样可用 compose-only 预检：
python cholecseg8k_fewshot_adaptation/scripts/train.py --compose-only \
  --dataset-root /root/autodl-tmp/sam3/archive --sam3-checkpoint /root/autodl-tmp/sam3/checkpoints/sam3.pt
# AutoDL 确认后：
python cholecseg8k_fewshot_adaptation/scripts/train.py --run --num-train-workers 4
```

包装器用 Hydra `initialize_config_dir` 加载本目录配置，再调用官方
`sam3.train.train.single_node_runner` —— 执行的训练代码 100% 上游原版
（官方入口无法加载 `sam3/` 之外的配置文件，且我们不得改动 `sam3/`）。

## 6. 参数冻结审计（`scripts/audit_trainability.py`，实例化实测）

官方 YAML 中的 `freeze_text_tower / freeze_image_tower` **是死配置**：
`sam3/` 全源码无任何引用。实例化 `eval_mode=False,
enable_segmentation=False` 模型后实测 `requires_grad`：

| 模块 | 参数量 | 可训练 | 冻结 |
|---|---:|---:|---:|
| backbone（视觉 ViT-L + 文本） | 807,764,480 | 全部 | 0 |
| transformer | 21,047,605 | 全部 | 0 |
| geometry_encoder | 8,215,808 | 全部 | 0 |
| dot_prod_scoring | 1,182,976 | 全部 | 0 |
| **合计** | **838,210,869** | **838,210,869** | **0** |

即该官方配方是**检测器全参微调**（含视觉与文本塔），不是冻结式适配。
报告：`outputs/seed300/diagnostics/trainability_audit.json`。

**单卡 24GB 风险评估**：fp32 参数 3.35GB + AdamW 双矩 6.71GB + 梯度
3.35GB ≈ **13.4GB** 固定开销，剩余 ~10GB 供 1008² ViT-L 激活（已开
4 级 activation checkpointing + BF16 + gradient_as_bucket_view）。
3090/4090 24GB 预计可跑但偏紧；若 OOM，先降 `num_train_workers=0`、
`val_epoch_freq=40`，**不得**改分辨率/架构或冻结模块（后者需改官方
代码，超出本实验约束）。6GB 本地卡不可行。

## 7. Checkpoint 迁移到分割模型（`scripts/inspect_checkpoint.py`）

BBox 训练模型无 Mask Head，评估需迁移到
`enable_segmentation=True` 完整模型。方案（不使用盲目 `strict=False`）：

1. 完整模型先由 `sam3.pt` 初始化（含 segmentation head）；
2. 读取微调 ckpt，逐 key 对比名称+shape；
3. 仅覆盖完全匹配的微调参数，segmentation head 保持预训练；
4. 合并结果对完整模型 **strict=True 加载**。

已用"未训练模拟 ckpt"全流程验证（`simulate → report → verify`）：

- 微调侧 1106 keys / **839,390,517 参数全部可迁移**，unexpected=0、
  shape mismatch=0；
 50 keys（10,100,993 参数：28 个 segmentation head + 22 个
  SAM2 高分辨率 neck 键）按设计保留 `sam3.pt` 原值；
- strict 加载成功，segmentation_head 28 键与 `sam3.pt` 逐位相等。

报告：`outputs/seed300/diagnostics/checkpoint_{report,verify}.json`。
模拟 ckpt（3.35GB，未训练、仅为验证用）已删除，可随时用
`python cholecseg8k_fewshot_adaptation/scripts/inspect_checkpoint.py simulate`
重新生成。

训练后评估（官方 joint = base×presence > 0.5，单次 grounding、BF16、
与此前评估同口径）：`scripts/evaluate.py --checkpoint <ckpt> --split test
--resume`（`--dry-run` 先在 CPU 验证迁移）。

## 8. 测试与静态检查

| 测试 | 覆盖 | 结果 |
|---|---|---|
| `tests/test_bbox_conversion.py` (7) | 空掩码/joint/components/min_area/COCO xywh/cv2 与官方 PIL 二值化等价/IoU | ALL PASS |
| `tests/test_dataset.py` (3) | 官方 Dataset+DataLoader+collate、bbox 逐位、负样本存活、完整 1008 管线 | ALL PASS |
| `tests/test_checkpoint.py` (5) | key 记账、shape 冲突、merge 覆盖与拒错、detector 前缀剥离 | ALL PASS |
| `py_compile` 全部 scripts/tests | 语法 | OK |
| `git diff -- sam3` | 官方源码未动 | 空 |

已知问题/限制：

1. B 方法中"接触的两把器械"会并成单框、"断裂的一把"会拆成多框 ——
   无实例标注，只能靠人工预览确认，故 A/B 并行保留。
2. 预览的"遮挡/接触"类别是几何代理（多连通域/低填充率），非语义识别。
3. `submitit`（集群调度）本地未安装，但训练只用本地单卡路径，不需要它；
   数据层测试直接实例化官方 Dataset/Collator 类，配置层由 `--compose-only`
   走真实 Hydra compose + 官方 resolver 全量解析验证。

## 9. 本地环境变更记录

- 新增 `opencv-python-headless==4.10.0.84`（连通域+快速解码；官方 dev
  依赖；注意 cv2 不支持本项目中文路径，代码内用 `np.fromfile+imdecode`）。
  首次误装 opencv 5 曾带入 numpy 2.5.4，**已回退 numpy==1.26.4**。
- 新增 `scipy==1.13.1`（官方 train extras；`eval_mode=False` 构建时
  Hungarian matcher 需要；纯推理不需要）。
- 新增 `hydra-core 1.3.8 + omegaconf 2.3.1`（官方 train extras；用于
   `--compose-only` 完整配置解析检查；不影响 numpy/torch 版本）。

## 10. AutoDL 上传与运行

**上传清单**（勿传 `.venv/`、各 outputs/ 历史 GPU 结果、GitHub 不同步
`archive/` 与 `sam3.pt`）：

1. 整个 repo 源码（含 `sam3/`、本目录、`cholecseg8k_reproduction/`）；
2. `checkpoints/sam3.pt`；
3. `archive/` 数据集（8080 帧，保持原相对路径）。

```bash
cd /root/autodl-tmp/sam3
conda create -n sam3 python=3.12 -y && conda activate sam3
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train]" opencv-python-headless==4.10.0.84
# 复查本地准备产物
python cholecseg8k_fewshot_adaptation/tests/test_bbox_conversion.py
python cholecseg8k_fewshot_adaptation/tests/test_dataset.py
python cholecseg8k_fewshot_adaptation/tests/test_checkpoint.py
python cholecseg8k_fewshot_adaptation/scripts/train.py   # 默认即 dry-run 校验
python cholecseg8k_fewshot_adaptation/scripts/train.py --run --num-train-workers 4
# 产出: cholecseg8k_fewshot_adaptation/outputs/seed300/checkpoints/checkpoint{,_40}.pt
python cholecseg8k_fewshot_adaptation/scripts/evaluate.py \
  --checkpoint cholecseg8k_fewshot_adaptation/outputs/seed300/checkpoints/checkpoint_40.pt \
  --split test --resume
```

数据/权重路径全部为 repo 相对路径，跨平台；如放别处用
`--dataset-root / --sam3-checkpoint` 覆盖。

## 11. 目录结构

```text
cholecseg8k_fewshot_adaptation/
├── README.md
├── configs/grasper_10shot_box.yaml
├── scripts/
│   ├── fewshot_common.py        # 共享库（复用 cholecseg8k_reproduction）
│   ├── audit_dataset.py         # 阶段1 数据审计
│   ├── prepare_bbox_dataset.py  # 阶段2 A/B 预览 + 阶段4 COCO
│   ├── create_split.py          # 阶段3 视频级划分 + 10-shot
│   ├── train.py                 # 阶段5 守卫式官方训练启动器
│   ├── audit_trainability.py    # 阶段5 参数冻结实测
│   ├── inspect_checkpoint.py    # 阶段6 迁移兼容（report/simulate/verify）
│   └── evaluate.py              # 训练后官方口径评估（预留）
├── tests/                       # 3 套回归，全部通过
├── data_audit/                  # dataset_summary / frame_stats / 27 预览
├── data_manifest/               # split / manifests / fewshot / coco(A,B)
└── outputs/seed300/diagnostics/ # trainability + checkpoint 报告（无训练产物）
```

## 12. 待用户确认的决策

1. **BBox 策略**：推荐 **A(joint)**；备选 B(components, min_area=32)。
   （人工分组修正版已另行确认，见"人工修正版"小节。）
2. **划分**：test=video12/17/28，val=video18/43，train=其余 12 个。
3. 确认后再进入 AutoDL 训练阶段；在此之前不会启动任何 CUDA 训练。
