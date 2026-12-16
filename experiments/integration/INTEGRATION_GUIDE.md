# SAM3 三模块整合说明与 AutoDL 2³ 消融实验指南

> **分支：** `integration/cppc-dhsms-scamg`（直接基于 `research/docs` @ `bf23c0e` 创建）
> **整合范围：** Round 4 `CPPC` (`bench/detector-presence-calibration`) + Round 6 `DH-SMS` (`bench/detector-semantic-masklet-synergy`) + Round 2 `SC-AMG` (`bench/memory-quality-gating`)
> **阶段状态：** 已完成源码整合、33 项单元/集成回归测试与本地 RTX 4050 最小 Smoke Test。本阶段仅验证功能、接口与稳定性，**不提前下 `KEEP`/`REJECT` 结论**，最终保留策略待 AutoDL 完整 2³ 八组消融及扩展数据集实验结果决定。

---

## 1. 改动文件总览

### 1.1 核心模型源码（仅 4 个文件，默认全关闭，与官方 SAM 3.0 `f1647e8` 逐位等价）

| 文件 | 承载模块 | 核心改动说明 |
| --- | --- | --- |
| [`sam3/model/sam3_image.py`](file:///c:/Users/yujiong/Desktop/论文复现/sam3/sam3/model/sam3_image.py) | `CPPC` + `DH-SMS` | 合并 CPPC 低通反事实无前景探测与存在头单侧校准（`_apply_presence_calibration`、`probe_presence_logit_on_null_image`、`_update_scores_and_boxes`），以及 DH-SMS 在 `Sam3ImageOnVideoMultiGPU._build_multigpu_buffer_next_chunk` 中受控透传 `semantic_seg` (`bf16`) 与 `presence_logit_dec`。 |
| [`sam3/model/sam3_video_base.py`](file:///c:/Users/yujiong/Desktop/论文复现/sam3/sam3/model/sam3_video_base.py) | `CPPC` + `DH-SMS` + 统一配置接口 | 合并 CPPC 流式因果校准、DH-SMS 四组件（`A1`/`A2`/`A3`/`A4`）与遥测，新增 `configure_presence_calibration()`、`configure_memory_gating()`、`configure_integrated_modules()` 与 `get_integrated_module_config()` 统一独立开关接口。 |
| [`sam3/model/sam3_tracker_base.py`](file:///c:/Users/yujiong/Desktop/论文复现/sam3/sam3/model/sam3_tracker_base.py) | `SC-AMG` | 完整复用 `bench/memory-quality-gating` 的自适应入库门控（`_evaluate_memory_admission`、`frame_filter`）与双准则缺席抑制（`track_step`），零参数改动。 |
| [`sam3/model/sam3_tracking_predictor.py`](file:///c:/Users/yujiong/Desktop/论文复现/sam3/sam3/model/sam3_tracking_predictor.py) | `SC-AMG` | 在 `_run_single_frame_inference` 的 `compact_current_out` 中透传 SC-AMG 标量门控状态键。 |

### 1.2 测试、配置与实验脚本

- 原三模块单元测试（零修改复用）：
  - `test/test_presence_calibration.py`（5 项）
  - `test/test_semantic_masklet_synergy.py`（5 项）
  - `test/test_memory_quality_gating.py`（6 项）
- 新增跨模块集成回归测试：`test/test_integrated_cppc_dhsms_scamg.py`（5 项，覆盖 2³ 开关切换与清零、CPPC→DH-SMS 校准传递、CPPC-EMA 预取清理与首帧防重复计数、SC-AMG 与 DH-SMS `A2`/`A4` 共存）。
- 2³ 八组消融配置：`experiments/integration/configs/cppc_dhsms_scamg_ablation.yaml`
- 统一推理与消融入口：`experiments/integration/run_integrated_ablation.py`
- 公共评测框架与筛选清单（从原分支同步，未改历史报告与结果）：`experiments/screening/eval_framework.py`、`experiments/screening/dataset_manifest.csv`

---

## 2. 三模块端到端数据流与执行顺序

在 `Sam3VideoBase.propagate_in_video_one_frame()` 的单帧流式推理中，三个模块严格按**检测前端 → 检测-追踪双头接口 → 追踪记忆后端**顺序串联：

```text
[Step 1] run_backbone_and_detection()
   ├─ (1.5) CPPC: _prepare_detector_presence_calibration()
   │        因果探测无前景参考存在 logit z_ref (首帧 + 每 32 帧 EMA 刷新)，计算单侧偏置 shift
   │        设置 detector.presence_calib_mode / presence_calib_bias
   ├─ (1.6) 同步 detector.include_semantic_seg_in_buffer = _is_semantic_synergy_active()
   └─ (2)   detector.forward_video_grounding_multigpu()
            ├─ Sam3Image._update_scores_and_boxes():
            │  若 CPPC 开启，先校准 dec_presence_out -> 写入 out["presence_logit_dec"] 并计算联合 pred_logits
            └─ Sam3ImageOnVideoMultiGPU._build_multigpu_buffer_next_chunk():
               若 DH-SMS 开启，透传 semantic_seg (bf16) 与 [已校准/原始] presence_logit_dec 至 det_out

[Step 2] run_tracker_propagation()  (run_mem_encoder=False)
   └─ Sam3TrackerBase.track_step() [SC-AMG]:
      ├─ frame_filter(): 按 mem_admitted + force_recent=True 筛选历史非条件记忆帧
      ├─ 双准则缺席抑制: 对 (0 < logit < 1.8 & iou < 0.55 & eff_iou < 0.35) 置空为 NO_OBJ_SCORE (-1024) 并替换 no_obj_ptr
      └─ _evaluate_memory_admission(): 因果更新 EMA_q / EMA_logA 并写入 mem_admitted

[Step 3] run_tracker_update_planning_phase()
   ├─ (3.1) DH-SMS 检测侧协同 (_apply_semantic_synergy_to_detections):
   │        使用 det_out["presence_logit_dec"] 与 semantic_seg 依次执行:
   │        A1 (新生提权) -> A3 (局部连通域防粘连精修) -> A2 (存在锚定未覆盖语义残差提案)
   ├─ (3.2) 官方 _associate_det_trk() + _process_hotstart() + 可选重条件化
   ├─ (3.4) DH-SMS 追踪侧协同 (_apply_semantic_drift_attenuation, A4):
   │        仅对 semantic_seg < -2.0 强负背景区向 tracker_low_res_masks_global 施加单侧衰减
   └─ (3.5) _tracker_update_memories(): 编码空间记忆并写回各 tracker_state

[Step 4] run_tracker_update_execution_phase() -> 初始化新轨 (含 A3 精修后掩码与 A2 提案) / 移除淘汰轨
[Step 5] build_outputs() -> 输出视频分辨率逐目标二值 Mask
```

---

## 3. 独立开关与配置接口

### 3.1 Python API（推荐入口）

所有三个模块在模型初始化后**默认全关闭**。运行时可通过 `Sam3VideoBase.configure_integrated_modules()` 独立控制任意 2³ 组合（切换前请对 `inference_state` 调用 `model.reset_state(state)`）：

```python
from sam3.model_builder import build_sam3_video_model

model = build_sam3_video_model(
    checkpoint_path="checkpoints/sam3.pt",
    load_from_HF=False,
    apply_temporal_disambiguation=True,
    device="cuda",
)

# 支持任意 2^3 = 8 组开关组合，未传 override 时自动采用各轮验证通过的冻结默认超参：
#   CPPC  默认: A3_cppc_lowpass_ema (tau_ref=-2.8, max_shift=6.5, refresh_every=32, ema_alpha=0.3)
#   DH-SMS默认: A6_dhsms_full (A1 + A2 + A3 + A4 全开)
#   SC-AMG默认: A5_sc_amg_keep_recent (adaptive, force_recent=True, absence_suppress_enable=True)
cfg_snapshot = model.configure_integrated_modules(
    enable_cppc=True,
    enable_dhsms=True,
    enable_scamg=True,
)

# 也支持按模块覆盖子变体，例如机器人安全版 DH-SMS (A5，关闭 A4) 或 1-probe CPPC (A2)：
model.configure_integrated_modules(
    enable_cppc=True,
    enable_dhsms=True,
    enable_scamg=True,
    cppc_cfg={"mode": "cppc_lowpass"},
    dhsms_cfg={
        "mode": "custom",
        "sem_birth_promo_enable": True,
        "sem_residual_spawn_enable": True,
        "sem_mask_refine_enable": True,
        "sem_drift_atten_enable": False,
    },
)
```

同时保留三个分模块独立配置方法：`configure_presence_calibration(...)`、`configure_semantic_synergy(...)`、`configure_memory_gating(...)` 以及只读状态查询 `get_integrated_module_config()`。

### 3.2 2³ 八组消融矩阵定义（见 `cppc_dhsms_scamg_ablation.yaml`）

| 变体名 | CPPC | DH-SMS | SC-AMG | 说明 |
| --- | :---: | :---: | :---: | --- |
| `M000_baseline` | OFF | OFF | OFF | 原始官方 SAM 3.0（逐位等价） |
| `M100_cppc` | ON | OFF | OFF | 仅 CPPC（`A3_cppc_lowpass_ema`） |
| `M010_dhsms` | OFF | ON | OFF | 仅 DH-SMS（`A6_dhsms_full`） |
| `M001_scamg` | OFF | OFF | ON | 仅 SC-AMG（`A5_sc_amg_keep_recent`） |
| `M110_cppc_dhsms` | ON | ON | OFF | CPPC + DH-SMS |
| `M101_cppc_scamg` | ON | OFF | ON | CPPC + SC-AMG |
| `M011_dhsms_scamg` | OFF | ON | ON | DH-SMS + SC-AMG |
| `M111_full` | ON | ON | ON | 完整三模块整合 |

配置中另附两个可选对照变体（默认不参与核心 8 组，可按需通过 `--variants` 指定）：`M111_full_dhsmsA5`（关闭 `A4`）与 `M111_full_cppcA2`（单次首帧探测）。

---

## 4. 整合中识别的冲突、边界问题与处理方式

1. **CPPC 与 DH-SMS 同文件修改冲突及 `presence_logit_dec` 传递（`sam3_image.py`、`sam3_video_base.py`）：**
   - 两模块均修改 `__init__` 与 `run_backbone_and_detection`，并在 `sam3_image.py` 共享 `presence_logit_dec`。
   - **处理：** 保持 CPPC 在 `_update_scores_and_boxes()` 中先校准 `dec_presence_out` 并写入 `out["presence_logit_dec"]`，随后 `Sam3ImageOnVideoMultiGPU._build_multigpu_buffer_next_chunk()` 将该校准后的 `presence_logit_dec` 透传给 DH-SMS。如此在临床医学提示词正例帧上 CPPC 同步解锁 DETR 与 DH-SMS 的存在锚点（`pres_ok > 0`），而在缺席帧/负概念（`"cat"`、无器械帧）上校准后仍 $\le -2.8 < 0$，保持 DH-SMS 防线严密。
2. **CPPC-EMA 周期刷新与 `multigpu_buffer` 1 帧预取滞后：**
   - `Sam3ImageOnVideoMultiGPU.forward_video_grounding_multigpu()` 会在处理第 `t-1` 帧时预计算第 `t` 帧存入 `multigpu_buffer[t]`。当 `cppc_lowpass_ema` 在第 `32` 帧刷新并改变 `shift` 时，若不清缓存，第 `32` 帧的检测得分与 DH-SMS `presence_logit_dec` 都会沿用旧偏置。
   - **处理：** 在 `_prepare_detector_presence_calibration()` 中，当 `need_init` 或 `need_refresh` 导致 `shift` 实际变化（`atol=1e-6`）且 `frame_idx in multigpu_buffer` 时清空过期 `multigpu_buffer`，确保刷新当帧即生效；若 `shift` 未变（如 `"tool"` 保持 `0.0`）则保留预取不增加任何冗余前向。
3. **`add_prompt(frame_idx=0)` + `propagate_in_video(start_frame_idx=0)` 首帧重复计数：**
   - 官方流式接口常先调 `add_prompt(0)` 再从 `0` 开始传播，会导致第 `0` 帧进入 `_prepare_detector_presence_calibration` 两次，若直接累加 `steps_seen` 会把第 32 帧的 EMA 刷新提前至第 31 帧。
   - **处理：** 在 `calib_cache` 中记录 `last_frame_idx`，连续重复调用同一 `frame_idx` 不重复累加 `steps_seen` 也不重复探测。
4. **SC-AMG 缺席抑制与 DH-SMS `A2`/`A4` 的数值与逻辑交互：**
   - 当 SC-AMG 在缺席帧将幻觉轨迹置为 `NO_OBJ_SCORE = -1024.0` 时，`tracker_low_res_masks_global > 0` 为全假，一方面自然阻止 DH-SMS `A2`（`pres_and_active`）以幻觉轨迹作为锚点在缺席帧误生残差提案；另一方面 DH-SMS `A4` 对 `-1024.0` 施加非正衰减（`[-3.0, 0.0]`）在 `float32`/`bfloat16` 下均严格保持有限且全负，零 NaN/Inf 风险。
5. **同一模型实例多组合切换的零残留保障：**
   - 在 `run_backbone_and_detection()` 中每次同步 `detector.include_semantic_seg_in_buffer`；在关闭 CPPC/SC-AMG 时主动清空 `detector.presence_calib_bias` 与 `tracker._last_memory_gating_log`；在 GPU 实测中验证 `M000 → M111 → M000` 往返输出掩码与初次基线**逐像素完全一致**。

---

## 5. 本地 RTX 4050 最小 Smoke Test 验证摘要

- **运行环境：** Windows 11, `.venv` (Python 3.12.16, PyTorch 2.10.0+cu128), NVIDIA GeForce RTX 4050 Laptop GPU (6.00 GiB VRAM), FP32 权重 + `torch.autocast("cuda", dtype=torch.bfloat16)` + `--offload-mode cpu`。
- **单元测试：** `unittest discover -s test -p "test_*.py"` **33/33 通过**（0.076s，覆盖原有 28 项 + 新增 5 项跨模块集成测试）。
- **GPU 流式 Smoke Test（2 段短视频 × 全 8 组组合 + 往返一致性校验，全部零报错）：**
  1. `cholec_v12_19500`（前 20 帧，`"surgical instrument"`，`experiments/integration/results/smoke_clip1_v12_19500.json`）：
     - 全部 8 组运行通过，峰值分配显存 `5.448–5.484 GiB`（预留 `5.750–5.875 GiB`）；
     - 开关与遥测一一对应：未开 CPPC 的 4 组保持官方零检出且 `CPPC_probes=0`；开启 CPPC 的 4 组均输出 `20/20` 非空 `(480, 854)` 布尔掩码；`M111_full` 同时触发三模块（`CPPC_probes=1`, `DH(b=19,r=23,s=2,d=18)`, `SC(adm=19,rej=0,sup=0)`）。
  2. `cholec_v26_01935`（前 40 帧，`"tool"`，含前段/中段缺席及第 32 帧 EMA 刷新，`experiments/integration/results/smoke_clip2_v26_01935.json`）：
     - 全部 8 组运行通过，峰值分配显存 `5.481–5.484 GiB`（预留 `5.766–5.857 GiB`）；
     - 原始 SAM3 模式 `M000_baseline` 正常输出 `27/40` 非空掩码；`M111_full` 同时触发 2 次 CPPC 探测（第 0 帧与第 32 帧 EMA 刷新）、DH-SMS 四组件（`b=9,r=12,s=5,d=22`）及 SC-AMG 自适应门控与缺席抑制（`adm=24,rej=3,sup=1`）。
  3. **基线往返逐位一致性校验：** 在同一已加载模型上连续运行 `M000_baseline → M111_full → M000_baseline`（`cholec_v12_19500`, `"tool"`, 16 帧），前后两次 `M000` 输出的 `16 × 480 × 854` 布尔掩码**逐位完全相等**（`np.array_equal == True`），验证切换开关零状态污染。

---

## 6. AutoDL 正式 2³ 八组消融实验运行指南

### 6.1 拉取整合分支

```bash
git fetch origin
git switch --track -c integration/cppc-dhsms-scamg origin/integration/cppc-dhsms-scamg
git rev-parse --short HEAD   # 确认与本地提交一致
```

### 6.2 环境与数据检查

- 模型权重：`checkpoints/sam3.pt`（SHA256 = `9999E2341CEEF5E136DAA386EECB55CB414446A00AC2B55EB2DFD2F7C3CF8C9E`）
- 推理精度：脚本内部固定采用 **FP32 权重 + `torch.autocast("cuda", dtype=torch.bfloat16)`**（禁止 `model.to(torch.bfloat16)`）。
- 显存卸载策略：`--offload-mode auto` 会在显存 `> 10 GiB`（如 AutoDL 24G/40G/80G GPU）自动关闭 CPU 卸载以获取最高吞吐；如需强制全 GPU 运行可显式传 `--offload-mode gpu`。

### 6.3 完整 2³ 八组消融运行命令

```bash
# 1) 在完整筛选集（13 唯一视频 / 9 手术）上运行 2^3 = 8 组消融（支持断点续跑 --resume）：
python experiments/integration/run_integrated_ablation.py \
  --config experiments/integration/configs/cppc_dhsms_scamg_ablation.yaml \
  --offload-mode auto \
  --resume

# 2) 按需只跑核心正例 + 硬负提示词或拆分多卡/多任务：
python experiments/integration/run_integrated_ablation.py \
  --config experiments/integration/configs/cppc_dhsms_scamg_ablation.yaml \
  --prompts "tool" "surgical instrument" "surgical tool" "surgical grasper" "scissors" "cat" \
  --offload-mode gpu \
  --resume \
  --out experiments/integration/results/autodl_screening_2x2x2.json

# 3) 可选对照：追加对比机器人安全版 M111_full_dhsmsA5（关闭 A4）或 1-probe M111_full_cppcA2：
python experiments/integration/run_integrated_ablation.py \
  --config experiments/integration/configs/cppc_dhsms_scamg_ablation.yaml \
  --variants M000_baseline M111_full M111_full_dhsmsA5 M111_full_cppcA2 \
  --prompts "tool" "surgical instrument" \
  --offload-mode gpu \
  --out experiments/integration/results/autodl_optional_variants.json

# 4) 迁移至其他数据集清单（例如独立盲测或新手术视频，保持同一 CSV 列格式）：
python experiments/integration/run_integrated_ablation.py \
  --config experiments/integration/configs/cppc_dhsms_scamg_ablation.yaml \
  --manifest path/to/your_manifest.csv \
  --offload-mode gpu \
  --resume \
  --out experiments/integration/results/autodl_external_2x2x2.json
```
