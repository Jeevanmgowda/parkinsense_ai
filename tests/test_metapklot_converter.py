import importlib.util
from pathlib import Path
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "integrate_metapklot.py"
spec = importlib.util.spec_from_file_location("parksense_metapklot_converter", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_coco_bbox_to_yolo_coordinates():
    assert module.normalized_yolo_bbox([10, 20, 30, 40], 100, 100) == "0 0.250000 0.400000 0.300000 0.400000"


def test_invalid_or_outside_bbox_is_skipped():
    assert module.normalized_yolo_bbox([100, 100, 10, 10], 100, 100) is None
    assert module.normalized_yolo_bbox([0, 0, 0, 5], 100, 100) is None


def test_group_split_has_distinct_splits():
    splits = module.deterministic_group_splits([f"camera1/day{i}" for i in range(20)])
    assert set(splits.values()) == {"train", "val", "test"}
    assert len(splits) == 20


def test_polygon_crop_masks_outside_area():
    image = np.full((200, 300, 3), 120, dtype=np.uint8)
    ann = {
        "bbox": [50, 50, 100, 80],
        "segmentation": [[55, 55, 140, 55, 140, 120, 55, 120]],
    }
    crop, masked = module.polygon_crop(image, ann)
    assert crop is not None
    assert crop.size > 0
    assert masked is True
