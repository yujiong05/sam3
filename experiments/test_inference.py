from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# 当前脚本位于 sam3/experiments/test_inference.py
# 基于脚本路径解析文件，避免因 PowerShell 工作目录不同而找不到图片或权重
EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam3.pt"
INPUT_IMAGE = EXPERIMENT_DIR / "dog.png"
OUTPUT_IMAGE = EXPERIMENT_DIR / "result.png"

# 1. 加载模型
print("Loading SAM 3...")
model = build_sam3_image_model(
    checkpoint_path=str(CHECKPOINT),
    load_from_HF=False,
    device="cuda",
    compile=False,
)
processor = Sam3Processor(model, device="cuda")
print("Model loaded!")

# 2. 加载图片
image = Image.open(INPUT_IMAGE).convert("RGB")

# 3. 执行推理
print("Running inference...")
with torch.inference_mode():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt="dog")

# 4. 输出结果
print("Inference success!")
print("Masks:", output["masks"].shape)
print("Boxes:", output["boxes"].shape)
print("Scores:", output["scores"].shape)
print(
    "Peak GPU memory:",
    round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    "GiB",
)

# 5. 将第一个检测目标的 Mask 以绿色叠加在原图上
if len(output["masks"]) == 0:
    print("No matching objects found; result.png was not generated.")
else:
    mask = output["masks"][0, 0].detach().cpu().numpy() > 0.5
    img = np.array(image).copy()
    img[mask] = (
        0.5 * img[mask] + 0.5 * np.array([0, 255, 0])
    ).astype(np.uint8)
    Image.fromarray(img).save(OUTPUT_IMAGE)
    print(f"Saved {OUTPUT_IMAGE}")
