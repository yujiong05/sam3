"""Shared helpers for dataset/collator tests (kept out of test files)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402

from sam3.train.data.sam3_image_dataset import Sam3ImageDataset  # noqa: E402
from sam3.train.data.collator import collate_fn_api  # noqa: E402
from sam3.train.transforms.basic_for_api import (  # noqa: E402
    ComposeAPI,
    NormalizeAPI,
    ToTensorAPI,
)


def minimal_transforms():
    return [ComposeAPI(transforms=[ToTensorAPI(),
                                   NormalizeAPI(mean=[0.5] * 3, std=[0.5] * 3)])]


def make_dataset(transforms=None):
    return Sam3ImageDataset(
        img_folder=str(fc.DATASET_ROOT),
        ann_file=str(fc.MANIFEST_DIR / "coco" / "joint" / "train_fewshot_seed300.json"),
        transforms=transforms or minimal_transforms(),
        load_segmentation=False,
        max_ann_per_img=500000,
        multiplier=1,
        training=True,
        use_caching=False,
    )


def build_two_datapoints():
    """Collate one positive + one negative through the OFFICIAL collator."""
    random.seed(0)
    torch.manual_seed(0)
    dataset = make_dataset()
    positive_id = negative_id = None
    for dp_id in dataset.ids.tolist():
        _, annotations = dataset.coco.loadQueriesAndAnnotationsFromDatapoint(dp_id)
        if len(annotations) == 0 and negative_id is None:
            negative_id = dp_id
        if len(annotations) > 0 and positive_id is None:
            positive_id = dp_id
    ids = dataset.ids.tolist()
    batch = [dataset[ids.index(positive_id)], dataset[ids.index(negative_id)]]
    return collate_fn_api(batch, dict_key="all", with_seg_masks=False)
