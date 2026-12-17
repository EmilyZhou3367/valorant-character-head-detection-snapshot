"""CPU-only geometry and scoring self-tests for Qin's Stage-2 and tiling modules."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))

from body_crop_head import backproject_crop_box, padded_crop_window, project_head_to_crop_yolo
from multiscale_tiling import class_aware_nms, compute_tiles
from qin_structural_fusion import coco_ap50, iou


def test_tile_coverage():
    tiles = compute_tiles(1920, 1080, grid=2, overlap=0.20)
    assert len(tiles) == 4
    # Every pixel in 1920x1080 must be covered and adjacent tiles must overlap
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 1920
    assert min(t[1] for t in tiles) == 0 and max(t[3] for t in tiles) == 1080
    assert tiles[0][2] > tiles[1][0], "Horizontal tiles do not overlap"
    assert tiles[0][3] > tiles[2][1], "Vertical tiles do not overlap"


def test_crop_roundtrip():
    img_w, img_h = 1920, 1080
    body = [820.0, 410.0, 96.0, 220.0]
    head = [854.0, 412.0, 28.0, 30.0]
    win = padded_crop_window(body, img_w, img_h)
    mapped = project_head_to_crop_yolo(head, win)
    assert mapped is not None
    bcx, bcy, bw, bh = mapped
    cw, ch = win[2] - win[0], win[3] - win[1]
    crop_xyxy = [
        (bcx - bw / 2.0) * cw,
        (bcy - bh / 2.0) * ch,
        (bcx + bw / 2.0) * cw,
        (bcy + bh / 2.0) * ch,
    ]
    recovered = backproject_crop_box(crop_xyxy, win)
    assert recovered is not None
    err = max(abs(a - b) for a, b in zip(head, recovered))
    assert err < 1e-6, f"Roundtrip error {err}"
    assert iou(head, recovered) > 0.999999


def test_nms_and_ap():
    dets = [
        {"category_id": 1, "bbox": [100.0, 100.0, 30.0, 30.0], "score": 0.9},
        {"category_id": 1, "bbox": [102.0, 101.0, 30.0, 30.0], "score": 0.7},
        {"category_id": 0, "bbox": [90.0, 95.0, 60.0, 140.0], "score": 0.8},
    ]
    kept = class_aware_nms(dets, iou_thr=0.50)
    assert len(kept) == 2
    frames = [{"id": "f0", "gt": [{"category_id": 1, "bbox": [100.0, 100.0, 30.0, 30.0]}]}]
    assert abs(coco_ap50(frames, {"f0": kept}, 1) - 1.0) < 1e-9


def main():
    test_tile_coverage()
    test_crop_roundtrip()
    test_nms_and_ap()
    print("STAGE2 SELF-TEST PASS (tiling, crop roundtrip <1e-6 px, NMS, AP50)")


if __name__ == "__main__":
    main()
