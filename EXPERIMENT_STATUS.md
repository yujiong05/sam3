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

> 各轮代码、配置文件与完整结果 JSON 分别留存在对应实验分支：
> - P1 代码与结果：`bench/memory-window-repair` (`174b8dd`) — `experiments/screening/results/p1_memory_window_repair.json`
> - SC-AMG 筛选与盲测代码与结果：`bench/memory-quality-gating` (`e7def4f` / `f503403`) — `experiments/screening/results/p2_memory_quality_gating.json`、`experiments/blind_test/results/sc_amg_blind_cholecseg8k.json`

---

## 3. 已完成实验核心结论汇总（P1 / SC-AMG / 独立盲测）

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

---

## 4. 已验证的工程避坑清单（本地 RTX 4050 / 6 GiB）

1. **禁止 `model.to(torch.bfloat16)`：** 会触发 RoPE 复数与线性层类型冲突；必须保持 FP32 权重 + `torch.autocast("cuda", dtype=torch.bfloat16)`。
2. **禁止 `offload_output_to_cpu_for_eval=True`：** 与 `run_mem_encoder=False` 组合会触发 `KeyError: 'maskmem_features'`。
3. **端到端文本模式（Protocol 3）防 OOM 规范：** 逐视频独立子进程 + 单帧检测特征缓存（`bf16`）+ 缓存后执行 `model.detector.cpu()` + 全视频共享一份 `pos_enc`（可将峰值显存稳定控制在 `5.74 GiB`，避免 WDDM 换页和 CPU RAM 溢出）。
4. **细粒度手术提示词限制：** 原生 SAM 3.0 对细粒度手术词（如 `"grasper"`）存在 Presence Head 塌缩导致零检出；当前端到端手术基线统一使用 `"tool"` 作为通用器械提示。

---

## 5. 下一轮（Round 3）推荐候选实验优先级

> 严格遵守“一次只验证一个主要改进、从最新 `research/docs` 创建独立 `bench/*` 分支”原则：

1. **P3-Det：`bench/reassociation-surgical-recond`（端到端手术视频检测-追踪失配重条件化校准）**
   - 针对 Protocol 3 中官方 `_recondition_masklets()` 因 `HIGH_CONF_THRESH=0.8 & IoU>=0.8` 在追踪漂移时休眠（`recond=0`）的问题，设计适配手术域置信度分布的失配触发与轨迹重关联机制（与 Round 2 追踪器事前门控高度互补）。
2. **P1-Rev2：`bench/memory-adaptive-quarantine`（锚点一致性自适应记忆隔离，零训练）**
   - 针对 Round 1 中固定窗口 `M4` 与全局重置 `M3` 的两难，基于锚点一致性动态识别并隔离污染帧，作为事后修复模块待后续 `integration/` 阶段与 SC-AMG 做 `Base / +A / +B / +A+B` 正交消融。
3. **SC-AMG 长程跨术式盲测扩展：**
   - 后续补充更多 SAR-RARP50 测试归档或 PhaKIR 长时序手术序列后，沿用 `e7def4f` 冻结配置做长程多空窗跨术式盲测。
