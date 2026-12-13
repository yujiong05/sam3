# 官方 SAM 3.0 手术视频筛选集基线报告（Baseline）

- **实验名称：** `baseline_sam3_official`
- **对应问题：** 建立统一、可复现的官方 SAM 3.0 手术视频分割基线与失败案例清单，为后续 `bench/*` 创新实验提供公平对照（遵循 `AGENTS.md` 阶段 A/B/C）。
- **改进模块：** 无（未修改的官方 SAM 3.0 行为；所有新增实验开关保持默认关闭状态）。
- **Git 分支 / Commit：** 基线代码起点 `baseline/sam3-official` (`f1647e8`) / `research/docs` (`a89a52b`)；本评估基础设施位于 `bench/memory-window-repair`。
- **模型权重及 SHA256：** `checkpoints/sam3.pt` (`3,450,062,241` bytes)，SHA256 = `9999E2341CEEF5E136DAA386EECB55CB414446A00AC2B55EB2DFD2F7C3CF8C9E`
- **数据集及视频清单：** `experiments/screening/dataset_manifest.csv`（16 段手术视频序列，覆盖 9 台独立手术、2 个手术域：12 段 CholecSeg8k 腹腔镜胆囊切除 25fps 片段 + 4 段 SAR-RARP50 `video_34` 机器人前列腺切除 101s@1Hz 器械部件长时序追踪目标）。
  - **严格保留的盲测手术（未参与任何筛选或调试）：** CholecSeg8k 中其余 9 台手术 `video09, video17, video18, video24, video28, video35, video37, video43, video52`。
  - **数据性质说明：** CholecSeg8k 标注为器械类别级掩码（`31=Grasper`, `32=L-hook`），SAR-RARP50 为语义部件级掩码（`cls1/3/4/8`），而非严格多实例 ID RVOS；因此单目标初始化追踪属于“固定初始化诊断模式”，端到端文本引导模式评估器械整体（`31 ∪ 32`）分割。
- **配置文件：** `experiments/screening/configs/baseline.yaml`
- **与基线相比的代码改动：** 无功能性改动；推理精度采用权重 FP32 + `torch.autocast("cuda", dtype=torch.bfloat16)`，`apply_temporal_disambiguation=True`，`offload_video_to_cpu=True`，`offload_state_to_cpu=True`。
- **运行环境 / GPU：** Windows 11, Python 3.12.16 (`.venv`), PyTorch 2.10.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU (6.00 GiB VRAM)。
- **结果文件：** `experiments/screening/results/baseline.json`

---

## 1. 整体分割指标

### 1.1 模式一：固定初始化诊断模式（Protocol 0 — 官方 SAM 3.0 Tracker）

在第 0 帧（或目标首次出现帧）提供干净 GT 掩码初始化，其余帧无干预前向传播：

| 数据子集 | 序列数 | 手术数 | Macro J | Macro F | Macro J&F | Macro Dice | Visible J&F | Absence FP Rate | 平均 FPS | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall（全部筛选集）** | **16** | **9** | **0.6920** | **0.8118** | **0.7519** | **0.7584** | **0.7543** | **0.4145** | **7.45** | **5.172 GiB** |
| CholecSeg8k (80f @ 25fps) | 12 | 8 | 0.8043 | 0.9353 | 0.8698 | 0.8764 | 0.8716 | 0.3435 | 7.49 | 5.053 GiB |
| SAR-RARP50 (101s @ 1Hz) | 4 | 1 | 0.3549 | 0.4413 | 0.3981 | 0.4042 | 0.4025 | 0.5092 | 7.32 | 5.172 GiB |

### 1.2 模式二：端到端文本引导模式（Protocol 3 `T0_official_sam3`，零 GT 提示）

在 5 台独立手术的 CholecSeg8k 片段上运行完整 `Sam3VideoModel`（检测器 + 追踪器 + 记忆模块），文本提示为 `"tool"`，评测目标为可见器械并集（`class 31 ∪ 32`）：

| 序列 ID | 手术 ID | 检测命中帧 | Mean Top Score | Max Score | 轨迹数 | Recond 触发 | J | F | J&F | Dice | Absence FP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cholec_v01_28900` | `video01` | 65/80 | 0.768 | 0.934 | 2 | 0 | 0.8708 | 0.9556 | **0.9132** | 0.9267 | N/A |
| `cholec_v12_19500` | `video12` | 63/80 | 0.610 | 0.730 | 1 | 0 | 0.8602 | 0.8376 | **0.8489** | 0.9248 | N/A |
| `cholec_v25_00162` | `video25` | 80/80 | 0.787 | 0.879 | 2 | 3 `[32,48,64]` | 0.8859 | 0.9606 | **0.9232** | 0.9366 | N/A |
| `cholec_v26_01935` | `video26` | 35/80 | 0.648 | 0.836 | 1 | 0 | 0.7557 | 0.8402 | **0.7979** | 0.8033 | 0.1667 |
| `cholec_v55_00508` | `video55` | 80/80 | 0.859 | 0.945 | 3 | 3 `[0,32,64]` | 0.6696 | 0.8148 | **0.7422** | 0.7670 | N/A |
| **5 手术宏平均** | **5** | **64.6/80** | **0.734** | **0.865** | **1.8** | **1.2** | **0.8084** | **0.8818** | **0.8451** | **0.8717** | **0.1667** |

> **关键词汇发现（医学指代退化）：** 在同一批 CholecSeg8k 视频上使用细粒度手术器械术语 `prompt="grasper"` 时，官方 SAM 3.0 的 Presence Head 输出接近 `0.01`（全序列 `n_det = 0`），导致零检出；而使用通用词 `prompt="tool"` 可获得 0.8451 的端到端器械整体 J&F。这明确暴露了官方 SAM 3.0 在细粒度医学术语上的语义域偏移。

---

## 2. 逐序列基线明细（Protocol 0）

| 序列 ID | 数据集 | 手术 ID | 困难标签 | J | F | J&F | Dice | Vis J&F | Abs FP | FPS |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cholec_v01_00160` | CholecSeg8k | `video01` | `occlusion_reappear;gap5` | 0.7960 | 0.8922 | 0.8441 | 0.8647 | 0.8336 | 0.0000 | 7.28 |
| `cholec_v01_14859` | CholecSeg8k | `video01` | `dual_instrument;distractor` | 0.8816 | 0.9828 | 0.9322 | 0.9370 | 0.9322 | N/A | 7.38 |
| `cholec_v01_28900` | CholecSeg8k | `video01` | `dual_instrument;occlusion;gap3` | 0.7118 | 0.9274 | 0.8196 | 0.8125 | 0.8219 | 0.2000 | 7.94 |
| `cholec_v12_19500` | CholecSeg8k | `video12` | `dual_instrument;small_target` | 0.7812 | 0.9831 | 0.8821 | 0.8759 | 0.8821 | N/A | 7.39 |
| `cholec_v12_19580` | CholecSeg8k | `video12` | `dual_instrument;distractor` | 0.6262 | 0.9085 | **0.7673** | 0.7664 | 0.7673 | N/A | 7.24 |
| `cholec_v20_03260` | CholecSeg8k | `video20` | `dual_instrument;distractor` | 0.9450 | 0.9879 | 0.9664 | 0.9717 | 0.9664 | N/A | 7.49 |
| `cholec_v25_00162` | CholecSeg8k | `video25` | `normal;single_instrument` | 0.8648 | 0.9551 | 0.9099 | 0.9249 | 0.9099 | N/A | 7.40 |
| `cholec_v26_01935` | CholecSeg8k | `video26` | `occlusion_reappear;absence` | 0.7427 | 0.8401 | **0.7914** | 0.7990 | 0.8150 | **1.0000** | 7.57 |
| `cholec_v26_02095` | CholecSeg8k | `video26` | `severe_occlusion;long_gap31` | 0.7927 | 0.8694 | 0.8310 | 0.8371 | 0.8379 | 0.1739 | 7.42 |
| `cholec_v27_00240` | CholecSeg8k | `video27` | `late_entry;absence_prefix` | 0.8817 | 0.9944 | 0.9380 | 0.9368 | 0.9380 | N/A | 7.68 |
| `cholec_v48_00561` | CholecSeg8k | `video48` | `normal;single_instrument` | 0.8504 | 0.9776 | 0.9140 | 0.9184 | 0.9140 | N/A | 7.64 |
| `cholec_v55_00508` | CholecSeg8k | `video55` | `dual_instrument;distractor` | 0.7778 | 0.9047 | 0.8413 | 0.8721 | 0.8413 | N/A | 7.44 |
| `sar_v34_cls1` | SAR-RARP50 | `sar_video34` | `long_horizon_101s;continuous` | 0.1235 | 0.2158 | **0.1696** | 0.1751 | 0.1696 | N/A | 7.20 |
| `sar_v34_cls3` | SAR-RARP50 | `sar_video34` | `long_horizon_101s;gaps9` | 0.1352 | 0.1407 | **0.1380** | 0.1460 | 0.0962 | **0.6842** | 7.21 |
| `sar_v34_cls4` | SAR-RARP50 | `sar_video34` | `long_horizon_101s;gaps9;small` | 0.6227 | 0.7795 | 0.7011 | 0.7131 | 0.7189 | 0.3684 | 7.55 |
| `sar_v34_cls8` | SAR-RARP50 | `sar_video34` | `long_horizon_101s;severe_gaps11` | 0.5382 | 0.6293 | **0.5838** | 0.5828 | 0.6250 | **0.4750** | 7.31 |

---

## 3. FPS / 耗时 / 显存资源剖析（RTX 4050 6 GiB）

- **Tracker-only（Protocol 0）：** 模型加载 10.95s；单帧追踪平均 **7.45 FPS**；峰值 GPU 分配显存 **5.172 GiB**（安全低于 6.0 GiB 物理上限，无 WDDM 交换抖动）。
- **端到端文本模式（Protocol 3）：** 检测器+骨干前向峰值显存 **5.739 GiB**（接近 6.0 GiB 物理上限）；若未剥离 `multigpu_buffer` 预读且未对 Tracker 强制 `offload_state_to_cpu=True`，峰值显存会触及 6.84 GiB 并触发 Windows WDDM 共享内存换页（单帧退化至 17–25s）。采用单帧检测特征缓存 + CPU 状态卸载后，80 帧检测缓存稳定在 **~100s**（0.80 FPS），但在多轨迹场景下（如 `cholec_v55_00508` 存在 3 条活跃轨迹）仍会因 5.74 GiB 接近显存临界点出现明显帧耗时波动。

---

## 4. 目标问题专项观察与典型失败案例

1. **长时序低帧率与反复进出视野导致严重记忆漂移（SAR-RARP50）：**
   - `sar_v34_cls1`（`tool_clasp`, J&F = `0.1696`）与 `sar_v34_cls3`（`tool_shaft`, J&F = `0.1380`）在第 4–5 秒即发生自然漂移，随后 90+ 秒内无法自行恢复。
   - `sar_v34_cls8`（`suction_tool`, 11 次视野空窗, J&F = `0.5838`）在后期 `t=76` 彻底漂移并在 47.5% 的缺席帧上持续输出假阳性掩码。
2. **缺席帧假阳性极高（Absence FP）：**
   - 全部含缺席帧序列的平均 Absence FP Rate 达 **41.45%**（`cholec_v26_01935` 达 100%，`sar_v34_cls3` 达 68.42%，`sar_v34_cls8` 达 47.50%），说明 SAM 3.0 记忆库在目标离开画面后仍倾向于在背景或邻近器械上强行匹配。
3. **细粒度医学文本零检出与重条件化休眠：**
   - `"grasper"` 提示零检出；即使在 `"tool"` 提示下，官方 `_recondition_masklets()` 因硬编码要求 `det_score >= 0.8` 且 `IoU >= 0.8`，在 5 段手术视频中仅 2 段高分简单片段触发（3/5 片段 `recond=0`），在真正需要纠偏的低 IoU/遮挡重现片段上完全休眠。

---

## 5. 结论与下一步

- **结论：** `KEEP`（作为后续所有 `bench/*` 实验的统一、可复现官方基线，后续相同配置实验直接复用本基线数据，不重复消耗算力）。
- **下一步：** 以本基线为严格对照，首先验证优先级最高、改动最小的 **P1（纠偏后残留记忆污染与窗口记忆修复）**，再依据筛选结果决定后续迭代方向。
