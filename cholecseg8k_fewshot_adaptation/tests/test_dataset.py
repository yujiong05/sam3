"""Smoke test: our COCO JSON through the OFFICIAL SAM 3 training data path.

Instantiates sam3.train.data.sam3_image_dataset.Sam3ImageDataset with the
exact transform pipeline from configs/grasper_10shot_box.yaml (built here
programmatically because hydra is not part of the local prep environment),
then checks positives, negatives, box coordinates and collation.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402

from sam3.train.data.sam3_image_dataset import Sam3ImageDataset  # noqa: E402
from sam3.train.data.collator import collate_fn_api  # noqa: E402
from sam3.train.transforms.basic import (  # noqa: E402
    get_random_resize_max_size,
    get_random_resize_scales,
)
from sam3.train.transforms.basic_for_api import (  # noqa: E402
    ComposeAPI,
    NormalizeAPI,
    PadToSizeAPI,
    RandomResizeAPI,
    ToTensorAPI,
)
from sam3.train.transforms.filter_query_transforms import (  # noqa: E402
    FilterCrowds,
    FilterEmptyTargets,
    FilterFindQueriesWithTooManyOut,
    FlexibleFilterFindGetQueries,
)
from sam3.train.transforms.point_sampling import RandomizeInputBbox  # noqa: E402
from sam3.train.transforms.segmentation import DecodeRle  # noqa: E402

RESOLUTION = 1008


def get_random_resize_sizes(size, min_size, rounded):
    """Small indirection so the resolver-style call is explicit in the test."""
    return get_random_resize_scales(size=size, min_size=min_size, rounded=rounded)


def training_transforms():
    """Mirror of grasper_train.train_transforms in the YAML."""
    return [
        ComposeAPI(
            transforms=[
                FlexibleFilterFindGetQueries(query_filter=FilterCrowds()),
                RandomizeInputBbox(box_noise_std=0.1, box_noise_max=20),
                DecodeRle(),
                RandomResizeAPI(
                    sizes=get_random_resize_sizes(RESOLUTION, 480, False),
                    max_size=get_random_resize_max_size(RESOLUTION),
                    square=True,
                    consistent_transform=False,
                ),
                PadToSizeAPI(size=RESOLUTION, consistent_transform=False),
                ToTensorAPI(),
                FlexibleFilterFindGetQueries(query_filter=FilterEmptyTargets()),
                NormalizeAPI(mean=[0.5] * 3, std=[0.5] * 3),
                FlexibleFilterFindGetQueries(query_filter=FilterEmptyTargets()),
            ]
        ),
        FlexibleFilterFindGetQueries(
            query_filter=FilterFindQueriesWithTooManyOut(max_num_objects=200)
        ),
    ]


def minimal_transforms():
    """No geometric change - lets the test check exact box coordinates."""
    return [ComposeAPI(transforms=[ToTensorAPI(),
                                   NormalizeAPI(mean=[0.5] * 3, std=[0.5] * 3)])]


def make_dataset(transforms, training=True):
    return Sam3ImageDataset(
        img_folder=str(fc.DATASET_ROOT),
        ann_file=str(fc.MANIFEST_DIR / "coco" / "joint" / "train_fewshot_seed300.json"),
        transforms=transforms,
        load_segmentation=False,
        max_ann_per_img=500000,
        multiplier=1,
        training=training,
        use_caching=False,
    )


def find_pos_neg_ids(dataset):
    positive_id = negative_id = None
    positive_ann = None
    for dp_id in dataset.ids.tolist():
        queries, annotations = dataset.coco.loadQueriesAndAnnotationsFromDatapoint(dp_id)
        assert len(queries) == 1, "single category -> exactly one query"
        if len(annotations) == 0 and negative_id is None:
            negative_id = dp_id
        if len(annotations) > 0 and positive_id is None:
            positive_id = dp_id
            positive_ann = annotations[0]
    assert positive_id is not None and negative_id is not None
    return positive_id, negative_id, positive_ann


def test_dataset_loads_positive_and_negative():
    random.seed(0)
    torch.manual_seed(0)
    dataset = make_dataset(minimal_transforms())
    assert len(dataset) == 20, f"expected 20 datapoints, got {len(dataset)}"
    positive_id, negative_id, _ = find_pos_neg_ids(dataset)

    index = dataset.ids.tolist().index(positive_id)
    positive = dataset[index]
    assert positive.find_queries[0].query_text == "grasper"
    assert len(positive.find_queries[0].object_ids_output) == 1
    assert len(positive.images[0].objects) == 1

    index = dataset.ids.tolist().index(negative_id)
    negative = dataset[index]
    # The negative query MUST survive: this is what trains Presence toward
    # absence (FilterEmptyTargets only drops zero-AREA objects, not queries).
    assert negative.find_queries[0].query_text == "grasper"
    assert len(negative.find_queries[0].object_ids_output) == 0
    assert len(negative.images[0].objects) == 0


def test_bbox_coordinates_exact():
    random.seed(0)
    torch.manual_seed(0)
    dataset = make_dataset(minimal_transforms())
    positive_id, _, annotation = find_pos_neg_ids(dataset)
    index = dataset.ids.tolist().index(positive_id)
    positive = dataset[index]

    with open(dataset.annFile, "r", encoding="utf-8") as f:
        coco = json.load(f)
    image = next(img for img in coco["images"] if img["id"] == coco_image_id(dataset, positive_id))
    ann = next(a for a in coco["annotations"] if a["image_id"] == image["id"])
    x, y, w, h = ann["bbox"]
    width, height = image["width"], image["height"]
    expected = torch.tensor(
        [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height],
        dtype=torch.float32,
    )
    box = positive.images[0].objects[0].bbox  # normalized cxcywh after NormalizeAPI
    assert torch.allclose(box, expected, atol=1e-5), f"{box} vs {expected}"
    assert ann["bbox"][0] >= 0 and ann["bbox"][1] >= 0
    assert ann["bbox"][0] + ann["bbox"][2] <= width
    assert ann["bbox"][1] + ann["bbox"][3] <= height


def coco_image_id(dataset, datapoint_id):
    images = dataset.coco.loadImagesFromDatapoint(datapoint_id)
    return images[0]["coco_img_id"]


def test_full_training_pipeline_and_collate():
    random.seed(0)
    torch.manual_seed(0)
    dataset = make_dataset(training_transforms())
    positive_id, negative_id, _ = find_pos_neg_ids(dataset)
    pos_index = dataset.ids.tolist().index(positive_id)
    neg_index = dataset.ids.tolist().index(negative_id)
    positive = dataset[pos_index]
    negative = dataset[neg_index]

    assert positive.images[0].data.shape == (3, RESOLUTION, RESOLUTION)
    assert negative.images[0].data.shape == (3, RESOLUTION, RESOLUTION)
    assert positive.images[0].objects[0].bbox.min() >= 0
    assert positive.images[0].objects[0].bbox.max() <= 1

    batch = collate_fn_api([positive, negative], dict_key="all", with_seg_masks=False)
    batched = batch["all"]
    assert batched.img_batch.shape == (2, 3, RESOLUTION, RESOLUTION)
    # The official collator DEDUPLICATES identical query texts; each query
    # keeps a pointer via text_ids.  Both our queries are "grasper".
    assert list(batched.find_text_batch) == ["grasper"]
    assert batched.find_inputs[0].text_ids.tolist() == [0, 0]
    assert batched.find_targets[0].num_boxes.tolist() == [1, 0]
    assert batched.find_targets[0].boxes_padded.shape == (2, 1, 4)
    assert (batched.find_targets[0].object_ids_padded[1] == -1).all()


if __name__ == "__main__":
    test_dataset_loads_positive_and_negative()
    print("PASS test_dataset_loads_positive_and_negative")
    test_bbox_coordinates_exact()
    print("PASS test_bbox_coordinates_exact")
    test_full_training_pipeline_and_collate()
    print("PASS test_full_training_pipeline_and_collate")
    print("test_dataset: ALL TESTS PASSED")
