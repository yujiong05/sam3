# SAM3 毕设实验进度总览（EXPERIMENT_STATUS）

> 本文件遵循 `AGENTS.md` 第 9 节规范维护，供后续所有新开创新点对话在启动时首先阅读，以同步固定基线、已有筛选结果、数据划分与下一步研究优先级。

---

## 1. 固定基准与实验基础设施

| 项目 | 固定状态 / 路径 |
| --- | --- |
| 官方代码基线分支 / 标签 | `baseline/sam3-official` / `sam3-official-baseline-20261211` (`f1647e8`) — **禁止修改** |
| 实验分支统一起点 | `research/docs` (`a89a52b`) — 所有新 `bench/*` 与 `integration/*` 均从此分支创建 |
| 模型权重与校验 | `checkpoints/sam3.pt`，SHA256 = `9999E2341CEEF5E136DAA386EECB55CB414446A00AC2B55EB2DFD2F7C3CF8C9E` |
| 本地默认算力环境 | Windows 11, `.venv` (Python 3.12.16, PyTorch 2.10.0+cu128), RTX 4050 Laptop GPU (6.00 GiB VRAM) |
| 推理精度与显存策略 | 权重保持 FP32 + `torch.autocast("cuda", dtype=torch.bfloat16)`；Tracker 峰值 5.17 GiB；端到端文本模式需单帧检测特征缓存 + `offload_state_to_cpu=True`（峰值 5.74 GiB） |
| 固定筛选集清单 | [`experiments/screening/dataset_manifest.csv`](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/dataset_manifest.csv)（16 序列 / 9 手术：12 段 CholecSeg8k + 4 目标 SAR-RARP50 `video_34`） |
| 严格保留盲测手术 | CholecSeg8k 其余 9 台手术：`video09, video17, video18, video24, video28, video35, video37, video43, video52`（**禁止用于调参或初筛**） |
| 统一评估与统计脚本 | [`eval_framework.py`](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/eval_framework.py)、[`run_p1_screening.py`](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/run_p1_screening.py)、[`summarize_results.py`](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/summarize_results.py) |

---

## 2. 实验筛选总表

| 轮次 | 实验名称 / 分支 | 改进模块 | 评估协议 | 核心结果摘要 | 结论 | 报告与结果 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | `baseline_sam3_official` (`f1647e8` / `a89a52b`) | 无（官方 SAM 3.0） | Protocol 0 (16 seqs) + Protocol 3 (`prompt="tool"`, 5 surgeries) | P0 Overall `J&F=0.7519` (Cholec `0.8698`, SAR `0.3981`, AbsFP `41.45%`, 7.45 FPS, 5.17 GiB); P3 `J&F=0.8451` (`"grasper"` 零检出) | **`KEEP`** (基线) | [baseline.md](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/reports/baseline.md) / [baseline.json](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/results/baseline.json) |
| Round 1 | `p1_memory_window_repair` (`bench/memory-window-repair`) | 追踪器记忆清理与重条件化 | P1 受控污染 (16×2) + P2 自然失败 (6×2) + P3 端到端文本 (5) | 修复官方 `_clear_non_cond_mem_around_input` 状态不同步 Bug；P1 SAR `M4` `+8.53 J&F` (0 解码)、`J@+1` `+27.44`；但 P2 真实渐进漂移 `M4` 未胜 `M1` (`-0.0079`)，且 `M4` 不及 `M3` 在 `sar_v34_cls8` (`+67.71`) 而 `M3` 在 `sar_v34_cls1/4` 与 Cholec Box 大跌；P3 因官方 `recond` 门槛过严仅 `+0.0001` | **`REVISE`** | [p1_memory_window_repair.md](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/reports/p1_memory_window_repair.md) / [p1_memory_window_repair.json](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/results/p1_memory_window_repair.json) |
| Round 2 | `p2_memory_quality_gating` (`bench/memory-quality-gating`) | 追踪器事前记忆门控与双准则缺席抑制（SC-AMG） | Protocol 0 (16 seqs × 8 组因子消融) + Protocol 3 (`prompt="tool"`, 5 surgeries × 4 组) | 零训练/零额外显存；主推 `A5_sc_amg_keep_recent`：P0 Overall `J&F=0.7776` (`+2.58`, 超官方 `0.7519` 及 SAM2Long 式静态阈值 `0.7697`)，SAR `+9.53` (`0.3981→0.4934`, `cls8 +27.62`)，**AbsFP `41.45%→8.84%`** (`-32.61%`, 95% CI `[-60.6%,-8.3%]`)，记忆幻觉读占比降 `4.5×` (`3.94%→0.88%`)；P3 端到端文本 `0.8451→0.8501` (`+0.50`, 零退化)；同时证实盲删 `t-1` 会破坏 `no_obj` 连续性先验，必须“净化 `t-1` + 门控长期槽” | **`KEEP`** | [p2_memory_quality_gating.md](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/reports/p2_memory_quality_gating.md) / [p2_memory_quality_gating.json](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/screening/results/p2_memory_quality_gating.json) |
| Round 2 Blind | `sc_amg_blind_cholecseg8k` (`bench/memory-quality-gating`, 冻结 `e7def4f`) | 同上（**零改动、零调参**独立盲测） | P0 固定初始化 (8 含器械手术 / 49 全量序列含 `grasper+l_hook` × T0–T3) + P3 文本补充 (全 9 盲测手术含 `video09` 负控) | **零跨手术退化**：P0 手术级宏平均 `T0=0.8774 → T1(A4)=0.9054 → T2(A5)=0.9058` (`+2.83`, 95% CI `[0.0, +0.0796]`, 胜/负/平 `2/0/6` 手术 / `2/0/47` 序列)，缺席子集 AbsFP `100%→36.75%(T1)→25.64%(T2)`，在未见 `l_hook` 空窗重入 `video37_00928_cls32` 上 `T2` 净胜 `T1` `+2.43 J&F` 与 `-22.23% AbsFP`（超加性协同 `+3.11`）；`T3(A2b)` 单用无短片独立收益 (`-0.0001`)；P3 9 手术 `0.9131` 零退化（`AbsFP=0%`） | **`KEEP`**（保留 `A5` 主方案 + `A4` 轻量基线） | [sc_amg_blind_cholecseg8k.md](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/blind_test/reports/sc_amg_blind_cholecseg8k.md) / [sc_amg_blind_cholecseg8k.json](file:///c:/Users/yujiong/Desktop/论文复现/sam3/experiments/blind_test/results/sc_amg_blind_cholecseg8k.json) |

---

## 3. 已验证的关键科学发现与工程避坑清单

1. **官方 SAM 3.0 源码真实 Bug：** `Sam3TrackerPredictor._clear_non_cond_mem_around_input()` 仅清理了 `output_dict_per_obj`，遗漏了 `propagate_in_video()` 实际读取的共享字典 `output_dict`。该 Bug 导致纠偏后仍有 23.5% 空间记忆与 47.7% `obj_ptr` 读自滞后污染窗口。
2. **局部固定窗口清理 vs 全局重置的根本权衡：**
   - 真实长时序手术漂移往往早于局部窗口边界（如 `sar_v34_cls8`），导致固定窗口 `M4` 失效；
   - 全局重置 `M3` 丢弃干净初始锚点与历史多视角记忆，在弱纠偏（Box）和多姿态机器人器械上暴跌 `-5` 至 `-20 J&F`；
   - 高成本反向重播 `M5` 对未来帧无显著增益（相比 `M4` 仅 `+0.004`，FPS 降 16%），仅适用于离线历史帧修复。
3. **两大高收益未解瓶颈已暴露：**
   - **缺席帧假阳性极高（Absence FP = 41.45%）：** 目标离开画面后记忆库仍强行匹配背景/干扰器械，并反过来将假阳性写入记忆库诱发恶性漂移。
   - **手术文本端到端两大门槛：** 细粒度手术词 `"grasper"` 因 Presence Head 塌缩导致零检出；官方 `_recondition_masklets()` 要求 `det_score >= 0.8 & IoU >= 0.8`，在追踪器真正失真时完全休眠。
4. **本地 RTX 4050 (6 GiB) 工程约束：**
   - 切勿直接调用 `model.to(torch.bfloat16)`（RoPE 复数与线性层类型冲突）；使用 FP32 权重 + `torch.autocast("cuda", dtype=torch.bfloat16)`。
   - 切勿开启 `offload_output_to_cpu_for_eval=True`（与 `run_mem_encoder=False` 冲突触发 `KeyError: 'maskmem_features'`）。
   - 端到端文本模式必须对每段视频使用独立子进程 + 单帧检测缓存 + 缓存后调用 `model.detector.cpu()` 卸载检测器 + 全局共享一份 `pos_enc`（避免 CPU RAM 溢出和 >6 GiB WDDM 换页）。
5. **SAM 3.0 近邻槽 `no_obj` 连续性先验与双准则缺席特征（Round 2 新发现）：**
   - 诊断证实 100% 缺席假阳性位于弱存在分数（`0 < logit < 1.8`）且解码器 `iou_score` 塌陷至 `0.36–0.40`，而真实重入帧即使低 `logit` 其 `iou_score` 仍高（`~0.78`）。
   - 3 组严格因子对照证实盲目删除 `frame_filter` 的 `must_include = t-1` 会破坏 `no_obj` 时序先验并反升 `AbsFP`；正确架构是“双准则净化 `t-1` 为 `no_obj` + 自校准门控保护历史长期槽”（`A5_sc_amg_keep_recent`）。

---

## 4. 下一轮（Round 3）推荐候选实验优先级

> 遵守“一次只验证一个主要改进、从 `research/docs` 新建独立 `bench/*` 分支”原则：

1. **P3-Det：`bench/reassociation-surgical-recond`（端到端手术视频检测-追踪失配重条件化校准）**
   - 针对 Protocol 3 中官方重条件化因 `HIGH_CONF_THRESH=0.8 & IoU>=0.8` 在低 IoU 漂移时休眠（`recond=0`）的问题，设计适应手术域置信度分布的失配触发与轨迹重关联机制（与 Round 2 的追踪器事前门控高度互补）。
2. **P1-Rev2：`bench/memory-adaptive-quarantine`（锚点一致性自适应记忆隔离，零训练）**
   - 化解 Round 1 中 `M4` 与 `M3` 的两难，作为事后修复模块与 Round 2 事前门控在未来 `integration/` 阶段做 `Base / +A / +B / +A+B` 正交消融。
3. **SC-AMG 长程跨术式盲测扩展：**
   - 已完成 9 台 CholecSeg8k 预留手术的冻结独立盲测（`KEEP`，零退化）；后续获取更多 SAR-RARP50 官方测试归档或 PhaKIR 长时序手术视频后，以同一冻结配置补充长程多空窗盲测。
