# SAM 3 图片推理阶段成果整理

本阶段保留两个代表性图片实验，均使用本地 `checkpoints/sam3.pt`，batch size 为 1，CUDA + BF16 autocast，不修改官方 `sam3/` 源码或模型分辨率。

## 1. 多目标文本分割

### 输入与命令

- 图片：`experiments/multiDog.png`
- 文本提示：`dog`
- 置信度阈值：`0.5`

```powershell
.\.venv\python.exe experiments\test_multi_instance.py `
  --image experiments\multiDog.png `
  --text-prompt dog `
  --confidence-threshold 0.5 `
  --output-root experiments/outputs/multi_instance
```

### 代表性结果

目录：

```text
experiments/outputs/final_verification_multi_instance/multiDog_20261029_150653/
```

包含：

- `visualization.png`：三个实例用不同颜色叠加显示
- `predictions.json`：每个实例的 Mask 文件、BBox、Score、颜色和面积
- `masks/text_instance_000.png` 至 `masks/text_instance_002.png`

观察到的现象：SAM 3 从单条文本提示 `dog` 中检测出 3 个空间上分离的狗实例；每个实例都有独立的 Mask、BBox 和 Score。该实验验证了文本提示触发多实例 grounding 与分割的完整流程。

## 2. 正负 Exemplar Box 对比

### 输入与命令

- 图片：`assets/images/test_image.jpg`
- 原图尺寸检查：`1280×720`
- 文本提示：`player in red jersey`
- 正例框：红衣男孩，`350,277,131,383`
- 负例框：蓝衣男孩，`988,305,168,276`

```powershell
.\.venv\python.exe experiments\test_exemplar.py `
  --image assets/images/test_image.jpg `
  --expected-size 1280x720 `
  --text-prompt "player in red jersey" `
  --positive-box 350,277,131,383 `
  --negative-box 988,305,168,276 `
  --output-root experiments/outputs/exemplar_B_red_jersey
```

像素框使用 `x,y,width,height` 格式。脚本会先检查图片尺寸，再转换为官方 API 需要的归一化 `center_x,center_y,width,height` 格式。

### 代表性结果

目录：

```text
experiments/outputs/exemplar_B_red_jersey/test_image_20261029_194747/
```

包含：

- `text_only.png` / `text_only.json`
- `text_positive.png` / `text_positive.json`
- `text_positive_negative.png` / `text_positive_negative.json`
- `prompt_boxes.png`：绿色正例框、红色负例框，用于人工确认
- `summary.json`：三组实例数、Score 摘要和基于 BBox IoU 的集合变化对比
- `masks/`

三组对比均使用独立 inference state，避免提示累积。

| 提示组合                   | 检测数 | 主要现象                                   |
| -------------------------- | -----: | ------------------------------------------ |
| Text only                  |      0 | 该较具体文本提示在阈值 0.5 下没有检出目标  |
| Text + Positive            |      1 | 红衣男孩正例框使模型得到一个高置信度目标   |
| Text + Positive + Negative |      1 | 蓝衣男孩负例未移除红衣目标，目标仍稳定保留 |

观察到的现象：Exemplar Box 是图像级视觉条件提示，不是硬过滤规则。正例可以补充文本提示并帮助检索目标；负例不保证强制删除目标。在此实验中，正例是让检测集合从 0 变为 1 的关键，负例主要提供额外视觉约束。

## 通用脚本

- `experiments/test_multi_instance.py`：多实例文本引导分割
- `experiments/test_exemplar.py`：Text / Positive / Negative Exemplar 对比
- `experiments/sam3_experiment_utils.py`：本地模型加载、计时、显存统计、JSON 与可视化工具
- `experiments/test_exemplar_unit.py`：尺寸检查、提示框预览与结果变化记录的轻量回归检查

脚本会记录推理时间和 GPU 峰值显存。若 CUDA OOM，会明确输出错误并退出，不会自动降低分辨率、修改模型结构或切换 CPU。

## 输出清理说明

`experiments/outputs/` 的图片结果已清理，仅保留上述两个代表性图片目录。鞋子 Exemplar 实验、空结果检查和重复图片验证输出已删除；通用实验脚本继续保留，后续可按命令重新生成结果。

## 3. 视频文本引导分割

### 输入与命令

- 视频来源：MP4 文件，或按 `0.jpg` / `00000.jpg` 这类整数帧号命名的 JPEG 目录
- 初次测试：独立复制或解码 4–8 帧，避免官方 `start_session` 加载完整长视频
- 脚本：`experiments/test_video_text.py`
- 本地权重：`checkpoints/sam3.pt`

```powershell
.\.venv\python.exe experiments\test_video_text.py `
  --video assets\videos\0001 `
  --text-prompt person `
  --max-frames 6 `
  --output-dir experiments\outputs\video_text\person_6frames_initial
```

MP4 示例：

```powershell
.\.venv\python.exe experiments\test_video_text.py `
  --video experiments\face-demographics-walking.mp4 `
  --text-prompt person --start-frame 240 --max-frames 6 `
  --output-dir experiments\outputs\video_text\face_demographics_person_6frames_start240
```

MP4 输入会先用 torchvision 的流式 `VideoReader` 解码出短片段；JPEG 目录会复制出独立短片段。随后按官方 SAM 3 API 执行：

```text
build_sam3_video_predictor
→ start_session
→ add_prompt(text)
→ propagate_in_video
→ close_session
→ predictor.shutdown()
```

当前 Windows 环境已验证 torchvision `0.25.0+cu128` 配合 PyAV `15.1.0` 解码 MP4；PyAV `19.x` 与该 torchvision 调用接口不兼容。

### 代表性结果

目录：

```text
experiments/outputs/video_text/person_6frames_initial/
```

包含：

- `results.json`：每帧实例 ID、Score、BBox、Mask 文件、颜色和运行指标
- `visualizations/frame_00000.png` 至 `frame_00005.png`
- `masks/frame_XXXXXXXX_obj_XXX.png`
- `input_short_clip/`：实际送入官方 predictor 的 6 帧独立片段

本次 `person` 提示在 6 帧中均跟踪到 4 个实例，ID 保持为 `0, 1, 2, 3`。同一 ID 在所有帧使用同一颜色，便于观察跨帧跟踪。

## 后续

图片和短视频文本推理均已跑通。后续如继续视频实验，优先改变输入片段或提示词并保持 4–8 帧规模，避免立即加载长视频。
