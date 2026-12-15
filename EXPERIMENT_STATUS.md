# SAM3 毕设实验进度总览（EXPERIMENT_STATUS）

> 本文件遵循 `AGENTS.md` 第 9 节规范维护，保存在公共起点分支 `research/docs` 中，供后续所有新开创新点对话在启动时首先阅读，以同步固定基线、各轮实验结论、数据划分边界与下一轮研究优先级。
>
> **分支同步规范：** `research/docs` 仅同步研究资料、开发规范、本状态总览与各轮 Markdown 实验报告；各创新点源码、配置与结果 JSON 保存在各自独立的 `bench/*` 分支，不合并进 `research/docs` 或官方基线。

---

## 1. 固定基准与实验基础设施

| 项目 | 固定状态 / 路径 |
| --- | --- |
| 官方代码基线分支 / 标签 | `baseline/sam3-official` / `sam3-official-baseline-20261211` (`f1647e8`) — **禁止修改** |
| 实验分支统一起点 | `research/docs`（基于官方基线 `f1647e8`）— 所有新 `bench/*` 与 `integration/*` 均从此分支最新提交创建 |
| 模型权重与校验 | `checkpoints/sam3.pt`，SHA256 = `9999E2341CEEF5E136DAA386EECB55CB414446A00AC2B55EB2DFD2F7C3CF8C9E` |
| 本地默认算力环境 | Windows 11, `.venv` (Python 3.12.16, PyTorch 2.10.0+cu128), RTX 4050 Laptop GPU (6.00 GiB VRAM) |
| 推理精度与显存策略 | 权重保持 FP32 + `torch.autocast("cuda", dtype=torch.bfloat16)`；Tracker 峰值 5.17 GiB；端到端文本模式需单帧检测特征缓存 + 缓存后卸载检测器 + `offload_state_to_cpu=True`（峰值 5.74 GiB） |
| 固定筛选集（8 手术 + 1 长程） | 16 序列 / 9 手术：CholecSeg8k 8 手术（`video01, video12, video20, video25, video26, video27, video48, video55`，12 段）+ SAR-RARP50 `video_34`（4 目标）；清单与脚本存于 `bench/*` 的 `experiments/screening/` |
| 独立盲测手术（9 台 CholecSeg8k） | `video09, video17, video18, video24, video28, video35, video37, video43, video52`（与筛选集 100% 互斥；已用于 SC-AMG 冻结盲测一次，**严禁用于后续任何调参或初筛**） |

---

## 2. 实验筛选与盲测总表

| 轮次 | 实验名称 / 分支 / Commit | 改进模块 | 评估协议 | 核心结果摘要 | 结论 | 同步报告（`research/docs`） |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | `baseline_sam3_official`<br>`baseline/sam3-official` (`f1647e8`) | 无（官方 SAM 3.0） | Protocol 0 (16 seqs) + Protocol 3 (`prompt="tool"`, 5 手术) | P0 Overall `J&F=0.7519` (Cholec `0.8698`, SAR `0.3981`, AbsFP `41.45%`, 7.45 FPS, 5.17 GiB)；P3 `J&F=0.8451`（`"grasper"` 零检出） | **`KEEP`**（基线） | [baseline.md](experiments/screening/reports/baseline.md) |
| Round 1 (P1) | `p1_memory_window_repair`<br>`bench/memory-window-repair` (`174b8dd`) | 追踪器纠偏后记忆窗口清理与重条件化 | P1 受控污染 (16×2) + P2 自然失败 (6×2) + P3 端到端文本 (5) | 修复官方 `_clear_non_cond_mem_around_input` 状态不同步 Bug；P1 SAR `M4` `+8.53 J&F`（0 解码）、`J@+1` `+27.44`；但 P2 真实渐进漂移 `M4` 未胜 `M1` (`-0.0079`)，`M3` 全局重置在 `sar_v34_cls1/4` 与 Cholec Box 大跌；P3 因官方 `recond` 门槛过严仅 `+0.0001` | **`REVISE`** | [p1_memory_window_repair.md](experiments/screening/reports/p1_memory_window_repair.md) |
| Round 2 (SC-AMG) | `p2_memory_quality_gating`<br>`bench/memory-quality-gating` (`e7def4f`) | 追踪器事前自适应记忆门控 + 双准则缺席抑制（SC-AMG） | Protocol 0 (16 seqs × 8 组因子消融) + Protocol 3 (`prompt="tool"`, 5 手术 × 4 组) | 零训练/零额外显存；主推 `A5_sc_amg_keep_recent`：P0 Overall `J&F=0.7776` (`+2.58`，超官方 `0.7519` 及静态阈值 `0.7697`)，SAR `+9.53` (`0.3981→0.4934`, `cls8 +27.62`)，**AbsFP `41.45%→8.84%`** (`-32.61%`, 95% CI `[-60.6%, -8.3%]`)，记忆幻觉读占比降 `4.5×` (`3.94%→0.88%`)；P3 `0.8451→0.8501` (`+0.50`，零退化) | **`KEEP`** | [p2_memory_quality_gating.md](experiments/screening/reports/p2_memory_quality_gating.md) |
| Round 2 Blind | `sc_amg_blind_cholecseg8k`<br>`bench/memory-quality-gating` (`f503403`，代码冻结于 `e7def4f`) | 同上（**零改动、零调参**独立盲测） | P0 固定初始化 (8 含器械手术 / 49 全量序列含 `grasper+l_hook` × T0–T3) + P3 文本补充 (全 9 盲测手术含 `video09` 负控) | **零跨手术退化**：P0 手术宏平均 `T0=0.8774 → T1(A4)=0.9054 → T2(A5)=0.9058` (`+2.83`, 95% CI `[0.0000, +0.0796]`, 胜/负/平 `2/0/6` 手术 / `2/0/47` 序列)，缺席子集 AbsFP `100%→36.75%(T1)→25.64%(T2)`；未见 `l_hook` 空窗重入 `video37_00928_cls32` 上 `T2` 净胜 `T1` `+2.43 J&F` 与 `-22.23% AbsFP`（超加性 `+3.11`）；`T3(A2b)` 单用无短片独立收益 (`-0.0001`)；P3 9 手术 `0.9131` 零退化（`AbsFP=0%`） | **`KEEP`**（保留 `A5` 主方案 + `A4` 轻量基线） | [sc_amg_blind_cholecseg8k.md](experiments/blind_test/reports/sc_amg_blind_cholecseg8k.md) |
| Round 3 (EADR) | `p3_reassociation_surgical_recond`<br>`bench/reassociation-surgical-recond` (`35c09d9`) | 检测-追踪耦合层同步重条件化修复 + 失配重条件化 + 证据生命周期校准（`Sam3VideoBase`） | 全量 13 视频 / 9 手术 (`prompt="tool"`, 8 组消融) + 历史 5 手术 + 次级提示词 (`"surgical instrument"`, 7 视频) + 无缓存 E2E | 零训练/负显存开销（无缓存 E2E 降 `47 MiB`、提速 `+9.6%`）；历史 5 手术 `A3` `0.8513` (`+0.51`, 零退化, `AbsFP 16.67%→0%`, 超 SC-AMG P3 `0.8501`)、`A5` `0.8523`；次级提示词 `A2` `+1.00`、`A3` `+0.19` 均零退化；全量 13 视频 `A5` 显著胜官方内置启发式 `B2` (`+1.51` Seq / `+1.05` Surg, CI 严格为正) 且 `AbsFP 7.97%→3.26%`，但相对 `B0` 净增偏小且跨零（`Seq +0.18`, `Surg +0.36`），`A1` 有害、`A2` 在 `B0>>B1` 序列覆写健康轨迹致 `v01_28900 -2.88`、`sar_v34 -0.99` | **`REVISE`** | [p3_reassociation_surgical_recond.md](experiments/screening/reports/p3_reassociation_surgical_recond.md) |
| Round 4 (CPPC) | `p4_detector_presence_calibration`<br>`bench/detector-presence-calibration` (`4d75258`) | 检测器反事实低通无前景存在头先验校准（`Sam3Image` + `Sam3VideoBase`，与 SC-AMG / EADR 100% 正交） | 全量 13 视频 / 9 手术 / 1,061 帧 × 7 提示词（Track A 检测器 × 8 变体 + Track B 端到端视频 × 6 变体）+ 无缓存实流验证 | 零训练/零标注/+7~53 MiB 峰值显存；主推 `A3_cppc_lowpass_ema`：端到端 `"surgical instrument"` `0.5247→0.8229` (`+29.82`, 95% CI `[+0.1174, +0.4983]`, SAR `0→0.4911`; Track A `13/0/0` 完胜且 `AbsFP 0.0%`)、`"surgical tool"` `0.4742→0.8502` (`+37.60`, `12/0/1` 零退化, 超原生 `"tool"` 基线 `0.8442`, SAR `0→0.6798`)、`"surgical grasper"` `0.1106→0.4461` (`+33.55`, `8/0/5` 零退化)；统计显著胜域无关中灰 `A1` 与常量偏置 `B2`；域内 `"tool"` 零退化（`A2 +0.09`）；硬负概念 `"scissors"` 几乎零新增误报（`-0.19` vs `B2 -29.22` / `B1 -39.31`），`"cat"` `0/1061` 误报 | **`KEEP`**（保留 `A3_ema` 主方案 + `A2` 单探测轻量方案） | [p4_detector_presence_calibration.md](experiments/screening/reports/p4_detector_presence_calibration.md) |
| Round 5 (TG-MHD) | `p5_tracker_multimask_disambig`<br>`bench/tracker-multimask-disambig` (`efe725b`) | 追踪器解码 3 候选多掩码因果时序-粒度假设消歧与 `obj_ptr` 同步（`Sam3TrackerBase` + `Sam3TrackerPredictor`） | Protocol 0 (全量 16 序列 × 10 组消融含闭环 Oracle) + Protocol 3 (`prompt="tool"`, 5 手术 + SAR `video_34` × 3 变体) | 零训练/零额外显存（`1.255 GiB`）；闭环 3 候选 Oracle 显著高于基线（`0.7519→0.8207`, `+6.89`, SAR `+24.45`），但逐帧取证证实 80%+ SAR Oracle 空间系新入画同类机械臂与单目标 VOS 追踪器的语义并集错配；真实单实例目标（如 `sar_v34_cls4` 缝合针）存在 `5×–11×` 合法视面积动态变化，致全部因果变体均劣于基线：`A1` `0.7483` (`-0.35`), `A4` `0.7334` (`-1.85`, 手术 CI `[-0.0229,-0.0064]` 严格为负, `cls4 -25.35`, `OvPrec 21.9%`), `A5(no_ptr_sync)` `0.7179` (`-3.39`)；P3 同样一致退化（`0.8272→0.8223/0.8204`） | **`REJECT`**（已证伪，淘汰） | [p5_tracker_multimask_disambig.md](experiments/screening/reports/p5_tracker_multimask_disambig.md) |
| Round 6 (DH-SMS) | `p6_detector_semantic_masklet_synergy`<br>`bench/detector-semantic-masklet-synergy` (`10a1c76`) | 检测-追踪接口存在锚定双头语义-掩码轨迹协同（`Sam3ImageOnVideoMultiGPU` + `Sam3VideoBase`，与 `CPPC` / `SC-AMG` 100% 正交） | 全量 13 视频 / 9 手术 / 1,061 帧 × 4 提示词（`"tool"`, `"surgical instrument"`, `"scissors"`, `"cat"`）× 10 组消融（含 `B1/B2` 降阈值与 `B3` SegEarth-OV3 像素并集对照）+ 无缓存实流验证 | 零训练/零额外主干 FLOPs/实流仅 `+0.2–12.7 MiB` 显存；主推 `A6_dhsms_full`：域内 `"tool"`（`CPPC` 零增益区）`0.8441→0.8656` (`+2.15`, CI `[+0.0069,+0.0386]`, `10/2/1`, `Surg +2.05`, `Cholec +2.39`, `v12_19500 +9.30` / 实流 `+10.02`)；`"surgical instrument"` `0.5248→0.5489` (`+2.42`, CI `[+0.0014,+0.0541]`, `8/0/5` 零退化, `Surg +2.24`)；硬负 `"scissors"` 严格 `0.4602` (`+0.0000`, `0/0/13` vs `B3 -0.92` / `SAR -6.93`)，`"cat"` `0/1061` 误报；`A4` 在 `sar_v34` 略降 `-0.73`（无 `A4` 的 `A5/A3` 为 `0.7372`, `+0.11`） | **`KEEP`**（保留 `A6` 主方案 + `A5`/`A3` 机器人安全/极简消融变体） | [p6_detector_semantic_masklet_synergy.md](experiments/screening/reports/p6_detector_semantic_masklet_synergy.md) |

> 各轮代码、配置文件与完整结果 JSON 分别留存在对应实验分支：
> - P1 代码与结果：`bench/memory-window-repair` (`174b8dd`) — `experiments/screening/results/p1_memory_window_repair.json`
> - SC-AMG 筛选与盲测代码与结果：`bench/memory-quality-gating` (`e7def4f` / `f503403`) — `experiments/screening/results/p2_memory_quality_gating.json`、`experiments/blind_test/results/sc_amg_blind_cholecseg8k.json`
> - Round 3 EADR 代码与结果：`bench/reassociation-surgical-recond` (`35c09d9`) — `experiments/screening/results/p3_reassociation_surgical_recond.json`
> - Round 4 CPPC 代码与结果：`bench/detector-presence-calibration` (`4d75258`) — `experiments/screening/results/p4_detector_presence_calibration.json`
> - Round 5 TG-MHD 代码与结果：`bench/tracker-multimask-disambig` (`efe725b`) — `experiments/screening/results/p5_tracker_multimask_disambig.json`
> - Round 6 DH-SMS 代码与结果：`bench/detector-semantic-masklet-synergy` (`10a1c76`) — `experiments/screening/results/p6_detector_semantic_masklet_synergy.json`

---

## 3. 已完成实验核心结论汇总（P1 / SC-AMG / 独立盲测 / EADR / CPPC / TG-MHD / DH-SMS）

### 3.1 P1：纠偏后残留记忆污染与窗口记忆修复（`REVISE`）
- **定位的真实缺陷：** 官方 `Sam3TrackerPredictor._clear_non_cond_mem_around_input()` 仅清理 `output_dict_per_obj`，遗漏了 `propagate_in_video()` 实际读取的共享字典 `output_dict`，导致纠偏后仍有 23.5% 空间记忆与 47.7% `obj_ptr` 读自滞后污染窗口。
- **核心结论：** 同步清理与窗口清理 `M4` 在受控短窗污染（Protocol 1）中效果显著（SAR `+8.53 J&F`，0 额外解码）；但在真实渐进漂移（Protocol 2）中，污染往往早于固定窗口边界导致 `M4` 失效（`-0.0079`），而全局重置 `M3` 会丢弃历史多视角记忆导致多姿态器械暴跌（`-5` 至 `-20 J&F`）；高成本反向重播 `M5` 对未来帧几乎无额外收益（FPS 降 16%）。此外，端到端文本模式因官方 `_recondition_masklets()` 门限过严（`det_score >= 0.8 & IoU >= 0.8`）几乎不触发（`recond=0`）。因此结论为 **`REVISE`**，后续需转向“锚点一致性自适应隔离”与“检测-追踪失配重条件化”。

### 3.2 SC-AMG：自校准抗污染记忆门控与双准则缺席抑制（`KEEP`）
- **核心机制（零训练、零额外显存）：**
  1. **双准则缺席抑制（A4 核心）：** 针对 100% 缺席假阳性集中于“弱存在分数（`0 < logit < 1.8`）且解码器 `iou_score` 塌陷（`< 0.55`）或 `eff_iou < 0.35`”的物理特征，在解码后主动抑制空窗幻觉并将近邻帧 `t-1` 净化为干净 `no_obj`。
  2. **锚点自校准自适应记忆门控（A5 协同）：** 结合初始锚点与 EMA 历史统计，仅对历史长期记忆槽实施质量门控，阻断低质量与残余幻觉帧入库，同时**保留净化后的近邻帧 `t-1`** 以维持 SAM 3.0 的 `no_obj` 时序连续性先验。
- **筛选集验证结论：** `A5_sc_amg_keep_recent` 在 16 序列筛选集上全面优于官方基线、静态阈值基线（SAM2Long 式）与去近邻变体（Overall `+2.58`，SAR `+9.53`，AbsFP `-32.61%`，幻觉读占比降 `4.5×`，P3 `+0.50` 零退化）。因子消融证实盲删 `t-1` 会破坏 `no_obj` 先验反升 AbsFP。

### 3.3 SC-AMG 独立冻结盲测（9 台 CholecSeg8k 手术，`KEEP`）
- **严格冻结原则：** 零代码改动（`git diff e7def4f -- sam3/` 为空）、零参数调整，在 8 台含器械手术全部 49 条序列（含筛选集未作目标的 `l_hook`）及 `video09` 零器械负控上完成 T0/T1(A4)/T2(A5)/T3(A2b) 四组盲测。
- **关键结论：**
  1. **跨手术与跨类别泛化成立、零退化：** `T2 (A5)` 手术宏平均 J&F 由 `0.8774` 升至 `0.9058`（`+2.83` pts），缺席子集 AbsFP 由 `100.0%` 降至 `25.64%`（`-74.36%`）；Protocol 0（8 手术 / 49 序列）与 Protocol 3（9 手术）均 **0 退化**，显存与速度与基线持平（`5.172 GiB`, `5.32 vs 5.36 FPS`）。
  2. **协同贡献清晰：** 单独自适应门控 `T3 (A2b)` 无独立短片收益（`-0.0001`）；但在含 9 帧内部空窗与重入的 `blind_video37_00928_cls32` 上，`T2 (A5)` 较 `T1 (A4)` 再增 `+2.43 J&F`、再降 `-22.23% AbsFP`（超加性交互 `+3.11`），印证 `A4` 与自适应记忆门控的正向耦合。
  3. **保留决策与诚实边界：** 保留 **`A5`（完整 SC-AMG）** 为主方案、**`A4`** 为轻量消融基线。需注意 CholecSeg8k 为 80 帧（3.2 秒）短片，9 台盲测手术仅含 2 条自然缺席序列，致使 8 手术配对 Bootstrap 95% CI 下界触及 `0.0000`；后续获更多长时序手术测试集后应沿用同冻结配置追加长程盲测。

### 3.4 Round 3 EADR：端到端检测-追踪失配重条件化与轨迹生命周期校准（`REVISE`）
- **定位的官方源码级缺陷（`Sam3VideoBase`）：** （1）`_tracker_update_memories()` 在同帧立即用旧追踪掩码覆写 `_recondition_masklets()` 刚写入的 `cond_frame_outputs[frame_idx]["maskmem_features"]`，且周期重条件化未同步输出；（2）官方重条件化 `obj_score > 0.8 & IoU >= 0.8` 存在置信度悖论，真正漂移时休眠；（3）`IoU >= 0.10` 寄生重叠抵消衰减且 `hotstart` 后不抑制僵尸轨迹；（4）无轨迹初始化分支跳过 `new_det_thresh = 0.70`。此外，只读诊断已排除直接用原生 `obj_ptr` 余弦相似度做记忆隔离（无分离度：`0.2959 vs 0.2909`）。
- **核心消融结论（13 视频 / 9 手术 + 次级提示词 + 无缓存流式实测）：**
  1. **组件 3（`A3_evidence_lifecycle`）最稳健：** 历史 5 手术 `0.8462→0.8513`（`+0.51`, 零退化, `AbsFP 16.67%→0%`, 超越 SC-AMG 的 `0.8501`）；次级提示词 `"surgical instrument"` `+0.19` 零退化；全量 13 视频将 `AbsFP` 从 `7.97%` 压至 `3.26%`（`-4.71%`），仅在 `v01_00160` 遮挡临界误抑 1 帧可见帧（`-1.07`）。
  2. **组件 2（`A2_sync_mismatch_recond`）收益与退化呈清晰二象性：** 在追踪器漂移、检测器更优（`B1 > B0`）的序列上大幅提分（`v55_00508(tool) +3.71`、`"surgical instrument"` `v25_00162 +3.35` / `v55_00508 +3.67`，次级提示词零退化）；但在追踪器完整而单帧检测残缺（`B0 >> B1`）的序列上，过松的 `area_ratio >= 0.55` 允许残缺检测反复覆写健康轨迹并清掉 6 帧干净记忆，导致 `v01_28900 -2.88`、`sar_v34_cls1 -0.65`。
  3. **组件 1（`A1_birth_gate`）明确无效且有害：** 在 `tool` 上几乎中性（`-0.01`），在 `"surgical instrument"` 稀疏检出场景丢弃有效轨迹导致 `v01_28900 -3.50`。
  4. **显著优于官方内置启发式（`B2`）：** `A5` 在全部三套协议上统计显著超越直接开启官方确认/抑制/bbox 重条件化的 `B2`（全量 `+1.51` Seq / `+1.05` Surg，CI 严格为正），且无缓存端到端提速 `+9.6%`、降显存 `47 MiB`。
- **判定 `REVISE` 依据：** 全量 13 视频相对 `B0` 净增偏小且 95% CI 跨零，且 `sar_v34_cls1` 与 `v01_28900` 存在明确可修复退化。修订路径清晰：**移除 `A1`**，**保留 `A3`（收紧弱存在软抑至 `0.68 / 3 帧`）+ 同步覆写修复**，为 **`A2` 增加追踪器退化/非对称扩张护栏**（仅在 `trk_prob < 0.85` 或 `det_area >= 1.15 * trk_area & det_score >= 0.75` 时覆盖）。

### 3.5 Round 4 CPPC：检测器反事实无前景存在头先验校准（`KEEP`）
- **定位的官方机制根因（存在头-定位头解耦塌缩）：** 只读分层诊断发现，SAM 3.0 的定位头（`DotProductScoring`）在临床医学词（`"surgical instrument"`, `"surgical tool"`, `"surgical grasper"`, `"forceps"`）上已能以 `0.71–0.96` IoU 准确分割器械，但全局存在头（`presence_token_head`）受预训练词频与内镜暗红/暗角背景共同影响产生 `-3` 至 `-7` logit 的负先验偏置，使正帧联合得分压至 `0.004–0.13` 归零；而直接移除存在头（`B1`）会在缺席帧与负概念（`"scissors"`/`"cat"`）引发 `33–99%` 假阳性爆发。
- **核心机制（零训练、零标注、+7~53 MiB 显存）：** 在图像空间对视频首帧做重度低通滤波（`16×16` 双线性降采样还原 + `k=31, σ=8.0` 高斯模糊，保持 ViT 自然图像流形并消除全部器械边缘，跳过分割头以省开销），严格因果探测空背景参考存在 logit $z_{\text{ref}}$（`A3` 每 `32` 帧按 $\alpha=0.3$ 因果 EMA 刷新以适应长程机器人手术光照变化），施加单侧有界贝叶斯先验补偿 $\hat{\delta}=\text{clip}(-2.8 - z_{\text{ref}}, 0, 6.5)$。
- **全量筛选与实流验证结论（13 视频 / 9 手术 / 1,061 帧 × 7 提示词）：**
  1. **临床医学词端到端大幅跃升且统计显著：** 主推 `A3_cppc_lowpass_ema` 使 `"surgical instrument"` 端到端 J&F 由 `0.5247→0.8229`（`+29.82`, 95% CI `[+0.1174, +0.4983]`, `SAR 0→0.4911`；单帧检测器 Track A `13/0/0` 完胜且 `AbsFP 0.0%`）；`"surgical tool"` 由 `0.4742→0.8502`（`+37.60`, `12/0/1` 零退化, `SAR 0→0.6798`, 超越原生 `"tool"` 基线 `0.8442`）；细粒度 `"surgical grasper"` 由 `0.1106→0.4461`（`+33.55`, `8/0/5` 零退化）。且在 `"surgical instrument"` 与 `"surgical tool"` 上均统计显著超越域无关中灰基线 `A1`（`+15.56` / `+7.96`）与常量偏置 `B2`（`+8.20` / `+9.04`）。
  2. **域内零退化与负概念高安全：** 通用词 `"tool"` 自动近零偏置（`A2 +0.09`, `1/0/12` 零退化）；硬负概念 `"scissors"` 守住官方防线（`-0.19` vs `B2 -29.22` / `B1 -39.31`），域外 `"cat"` 全量 `0/1061` 误报；宽区间 $\tau_{\text{ref}}\in\{-3.2,-2.8,-2.4\}$ 稳健无脆弱敏感性。
  3. **实流一致性与诚实边界：** 无缓存实流验证（`v12_19500`, `v26_01935`）证实 `A2` 仅 1 次探测、实流 J&F 与缓存差 `~0.001`、峰值显存仅增 `+7~53 MiB`。唯一端到端负例 `v25_00162`（`-9.39`）系检测器本身提分（`+0.90`）后触发官方 `hotstart_dup_thresh=8` 去重导致前 13 帧空缺；对视觉证据 $\text{LLR}$ 本身极弱的极小遮挡细粒度器械（如 `v12_19500` `"surgical grasper"`）已达零训练存在头校准上界。

### 3.6 Round 5 TG-MHD：追踪器多掩码假设消歧与科学证伪（`REJECT`）
- **研究假设与实测证伪：** 官方 SAM 3.0 追踪器每帧解码 3 个粒度候选掩码并按单帧 `argmax(ious)` 择优；闭环 3 候选 GT Oracle 上界虽高达 `+6.89` J&F（SAR `+24.45`），但在全量 Protocol 0（16 序列 × 10 变体）与 Protocol 3（6 视频 × 3 变体）上，所有零训练因果重排变体均劣于官方基线（P0：`A1 0.7483`, `A4 0.7334` 手术 CI `[-0.0229, -0.0064]` 严格为负；P3：`0.8272→0.8223/0.8204`）。
- **逐帧取证揭示的两条根本物理原因：** （1）超过 80% 的 SAR 多掩码 Oracle 空间来自语义类标注中第 2/3 根同类机械臂新入画（如 `sar_v34_cls3` `f=5` 真值从 `120k` 突增至 `303k`），官方默认槽忠实追踪原有单实例（`pIoU=0.945, tIoU=0.801`），单目标追踪器在因果几何上不应吞并新入画实例；（2）内镜/机器人手术单实例真实 2D 视面积因镜头推拉与遮挡存在 `5×–11×` 合法变化（`sar_v34_cls4` 缝合针从 `27,725 px` 自然缩至 `2,578 px`），锚定尺度先验反而强选膨胀错误假设致 `cls4` 暴跌 `-25.35` 且 `AbsFP` 翻倍至 `73.7%`。真实单实例 CholecSeg8k 的闭环 Oracle 空间仅 `+1.03` J&F，不值得无条件覆写 `iou_prediction_head`。
- **附带架构实证与新方向线索：** （1）消融证实修改掩码假设时**必须同步切换 `sam_output_token`（`obj_ptr`）**（`A4 0.7334` vs `A5_no_ptr_sync 0.7179`, SAR `-5.31`）；（2）本轮只读源码探测（`Probe 2`）意外发现 `UniversalSegmentationHead.semantic_seg` 密集语义头被 `Sam3ImageOnVideoMultiGPU` 每帧算完即丢弃，抽测显示其在 SAR `"tool"` 上达 `0.8762` IoU（原生实例头仅 `0.2094`）、`v12_19500` `"tool"` 达 `0.9313`（实例头 `0.8735`）、双器械 `v55_00508` `"surgical grasper"` 达 `0.7143`（实例头 `0.0000`），但缺少存在头门控，构成极有价值的下一轮独立检测器创新候选。

### 3.7 Round 6 DH-SMS：存在锚定双头语义-掩码轨迹协同（`KEEP`）
- **定位的官方架构浪费与文献差异边界：** `UniversalSegmentationHead.semantic_seg`（`288×288` 文本条件密集语义头）每帧以零额外 FLOPs 计算却被 `Sam3ImageOnVideoMultiGPU` 直接丢弃。前置端到端错误解剖证实：在 `"tool"`（`CPPC` 零增益区间）下，双器械片段 `v12_19500`/`v12_19580` 分别有 `41.2%`/`23.1%` 漏检像素被 `semantic_seg` 捕获而无 DETR 查询 $\ge 0.35$，且追踪器 `FP` 中有 `14%–50%` 被 `semantic_seg < 0` 否决；同时帕累托预检证实单纯标量查询重打分无法脱离朴素降阈值曲线。与静态遥感单图 OVSS 方法 **SegEarth-OV3**（存在门控像素 `max`，无离散轨迹 ID）不同，DH-SMS 面向**流式视频多目标掩码轨迹追踪**，包含 4 个可独立开关的因果子机制：`A1` 语义验证 DETR 新生提权、`A2` 存在锚定未覆盖语义残差提案（经原生 `hotstart` 时序确认）、`A3` 防粘连局部连通域掩码精修（入 SAM 2 记忆库前补全杆部/尖端）、`A4` 单侧强负背景语义漂移衰减（仅 $S_t < -2.0$ 生效，前景与不确定区零扰动）。
- **全量筛选与实流验证结论（13 视频 / 9 手术 / 1,061 帧 × 4 提示词 × 10 变体）：**
  1. **域内 `"tool"` 与临床 `"surgical instrument"` 双提示统计显著增益：** 主推 `A6_dhsms_full` 在 `"tool"` 上将 `Seq J&F` 由 `0.8441→0.8656`（`+2.15`, 95% CI `[+0.0069,+0.0386]`, `10/2/1`）、`Surg J&F` 由 `0.8464→0.8669`（`+2.05`, CI `[+0.0055,+0.0380]`, `8/1/0`）、`Cholec` 由 `0.8531→0.8770`（`+2.39`，其中 `v12_19500 +9.30`, `v48_00561 +4.73`, `v55_00508 +4.54`, `v12_19580 +4.38`, `v01_00160 +3.71`）；在 `"surgical instrument"`（未开 `CPPC`）上由 `0.5248→0.5489`（`+2.42`, CI `[+0.0014,+0.0541]`, **`8/0/5` 零退化**）、`Surg J&F` 由 `0.5994→0.6219`（`+2.24`, **`7/0/2` 零退化**）。单体消融证实 `A3` 为最大核心驱动（`"tool"` `+1.51` Seq / `+1.42` Surg，CI 均严格为正）。
  2. **硬负安全显著优于直接文献基线与降阈值对照：** `"scissors"` 上 `A6` 保持精确 `0.4602`（`+0.0000`, `0/0/13` 零退化），而 `B3_segearth_union` 跌 `-0.92`（`SAR 0.9208→0.8515`, `-6.93`）、`B2_lower_det_0.35` 跌 `-0.58`；`"cat"` 全量 `0/1061` 误报、零触发；缺席帧假阳性率零增加。
  3. **实流低开销与诚实边界：** 无缓存实流验证（`v12_19500`, `v48_00561`）证实缓存-实流差仅 `0.0001`（`v12_19500` 实流净增 `+10.02` J&F，且消除 `v48_00561` 官方基线在插值核切换下 `4.62` pts 的脆弱抖动），峰值显存仅增 `+0.2–12.7 MiB`、耗时增 `+0.5%–7.7%`。局限在于：（a）闭环 `A4` 在长程机器人 `sar_v34` 上对暗部极细器械略微过修（`-0.73`，而无 `A4` 的 `A5`/`A3` 为 `0.7372`, `+0.11`）；（b）在纯并集 J&F 口径下 `A6` 相对 `B3_segearth_union` 的均值优势较温和且 CI 跨零（`"tool"` `+0.32`, `9/4` 胜负），后续论文须结合逐实例 HOTA/IDF1 与独立盲测以凸显离散掩码轨迹相对无 ID 像素并集的本质优势。

---

## 4. 已验证的工程避坑清单（本地 RTX 4050 / 6 GiB）

1. **禁止 `model.to(torch.bfloat16)`：** 会触发 RoPE 复数与线性层类型冲突；必须保持 FP32 权重 + `torch.autocast("cuda", dtype=torch.bfloat16)`。
2. **禁止 `offload_output_to_cpu_for_eval=True`：** 与 `run_mem_encoder=False` 组合会触发 `KeyError: 'maskmem_features'`。
3. **端到端文本模式（Protocol 3）防 OOM 规范：** 逐视频独立子进程 + 将 `state["input_batch"].img_batch` 转为 CPU 张量列表（原生支持，免去 80–101 帧全量驻留 ~1.2 GiB 显存）+ 单帧检测特征缓存（`bf16`）+ 缓存后执行 `model.detector.cpu()` + 全视频共享一份 `pos_enc`（可将检测缓存峰值控在 `5.28 GiB`、追踪回放控在 `1.90–2.59 GiB`，彻底避免 WDDM 换页和 CPU RAM 溢出）。
4. **细粒度手术提示词限制：** 原生 SAM 3.0 对细粒度手术词（如 `"grasper"`）存在 Presence Head 塌缩导致零检出；次级通用词 `"surgical instrument"` 亦在部分手术与 SAR-RARP50 上零检出；当前端到端手术基线统一使用 `"tool"` 作为主提示词，`"surgical instrument"` 作鲁棒性辅测。

---

## 5. 下一轮（Round 7）推荐候选实验优先级

> 截至 Round 6，已筛选出 **3 项分别位于检测器存在头、检测-追踪双头接口、追踪器记忆库且 100% 正交的 `KEEP` 模块**：**Round 4 `CPPC`** + **Round 6 `DH-SMS`** + **Round 2 `SC-AMG`**。严格遵守“一次只验证一个主要改进 / 先冻结盲测再跨层整合”原则：

1. **三项 `KEEP` 模块的冻结独立盲测与跨层正交整合（最高优先级）：**
   - 沿用 `bench/detector-presence-calibration` (`4d75258`) 与 `bench/detector-semantic-masklet-synergy` (`10a1c76`) 的零改动冻结配置，在 9 台 CholecSeg8k 独立盲测手术（含 `video09` 全空零器械负控手术）上分别执行单次端到端盲测，严格检验跨手术泛化与纯阴性手术 `0%` 假阳性率；
   - 随后从 `research/docs` 创建 `integration/cppc-dhsms-scamg` 分支，执行严格正交因子消融（`Baseline / +CPPC / +DH-SMS / +SC-AMG / 两两组合 / 全三层组合`），验证前端临床存在校准（`CPPC`）、中端语义-掩码轨迹协同（`DH-SMS`）与后端抗污染记忆门控（`SC-AMG`）的互补协同效应（特别观察 `CPPC` 解锁 `"surgical instrument"` 后对 `DH-SMS` 的放大作用，以及 `A5` vs `A6` 在长程机器人手术 `sar_v34` 上的权衡）。
2. **P3-Rev（EADR-v2）：`bench/reassociation-eadr-v2`（有针对性修订 Round 3，可选独立备选）**
   - 彻底移除有害的 `A1_birth_gate`；保留 `sync_recondition_memory_and_output` 覆写修复与 `A3` 证据生命周期（收紧弱存在软抑至 `trk_prob < 0.68 / 3 帧` 滞回）；为 `A2` 失配重条件化增加**非对称扩张与追踪器退化护栏**（仅在 `trk_prob < 0.85` 或 `det_area >= 1.15 * trk_area & det_score >= 0.75` 时触发），消除 `v01_28900` 与 `sar_v34_cls1` 退化，检验能否升级为 `KEEP`。
3. **长程跨术式数据扩展、逐实例 ID 评估与细粒度文本语义增强：**
   - 后续补充更多 SAR-RARP50 官方测试归档、Ref-EndoVis17/18 原片或 PhaKIR 长时序手术序列后，沿用冻结配置补测长程多空窗跨术式泛化及**逐实例 HOTA / IDF1**（进一步量化 `DH-SMS` 相对静态像素并集 `SegEarth-OV3` 的离散实例追踪优势）；针对 `"surgical grasper"` 等视觉 LLR 本身偏弱的细粒度词，后续可评估轻量视觉-语言原型融合或低秩微调（须先确认算力预算）。
