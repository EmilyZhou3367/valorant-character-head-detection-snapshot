"""Multi-scale (416 / 640 / 1280) and 2x2 tiled inference for archived checkpoints.

Fulfills the November 5 proposal's planned two-resolution comparison without
retraining the four Phase-6 checkpoints. Uses the exact model loader from
src/model7.py and evaluates with the identical COCO AP@50 protocol.

Requires:
  - Zhou's trained checkpoint(s): YOLO_Combined/best.pt (and optionally FasterRCNN_Combined/best.pt)
  - Markov test JPEGs (G and H, 100 images) matching data/images.csv.gz

Example:
  python multiscale_tiling.py \
      --repo /path/to/valorant-snapshot \
      --images-root /path/to/phase5 \
      --weights /path/to/weights/YOLO_Combined/best.pt \
      --model-name YOLO_Combined \
      --scales 416 640 1280 \
      --tile-grid 2 --tile-overlap 0.20 --tile-side 640 \
      --out-dir ./outputs_multiscale
"""

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from qin_structural_fusion import (  # noqa: E402
    coco_ap50,
    iou,
    load_annotations,
    load_split,
    score_at_threshold,
)


def compute_tiles(width, height, grid=2, overlap=0.20):
    """Return list of (x1, y1, x2, y2) integer pixel tiles covering the frame."""
    if grid <= 1:
        return [(0, 0, width, height)]
    step_x = width / (grid - (grid - 1) * overlap)
    step_y = height / (grid - (grid - 1) * overlap)
    stride_x = step_x * (1.0 - overlap)
    stride_y = step_y * (1.0 - overlap)
    tiles = []
    for row in range(grid):
        for col in range(grid):
            x1 = int(round(col * stride_x))
            y1 = int(round(row * stride_y))
            x2 = width if col == grid - 1 else min(width, int(round(x1 + step_x)))
            y2 = height if row == grid - 1 else min(height, int(round(y1 + step_y)))
            if col == grid - 1:
                x1 = max(0, width - int(round(step_x)))
            if row == grid - 1:
                y1 = max(0, height - int(round(step_y)))
            tiles.append((x1, y1, x2, y2))
    return tiles


def class_aware_nms(dets, iou_thr=0.50, max_det=100):
    """Class-wise greedy NMS matching protocol.json (IoU 0.50, max 100/class)."""
    out = []
    for category in (0, 1):
        pool = sorted(
            [d for d in dets if d["category_id"] == category],
            key=lambda item: -item["score"],
        )
        kept = []
        for det in pool:
            if all(iou(det["bbox"], other["bbox"]) < iou_thr for other in kept):
                kept.append(det)
                if len(kept) >= max_det:
                    break
        out.extend(kept)
    return out


def letterbox_prepare(img_bgr, side):
    import cv2
    import torch

    h, w = img_bgr.shape[:2]
    scale = side / max(h, w)
    rw, rh = round(w * scale), round(h * scale)
    pad_x, pad_y = (side - rw) // 2, (side - rh) // 2
    resized = (
        cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        if (w, h) != (rw, rh)
        else img_bgr
    )
    canvas = cv2.copyMakeBorder(
        resized,
        pad_y,
        side - rh - pad_y,
        pad_x,
        side - rw - pad_x,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb)[None].permute(0, 3, 1, 2).float().div_(255.0)
    return tensor, (pad_x, pad_y, rw / w, rh / h, w, h)


def unproject_boxes(raw_xyxy_score_cls, meta, offset_x=0, offset_y=0):
    pad_x, pad_y, sx, sy, w, h = meta
    dets = []
    for row in raw_xyxy_score_cls:
        x1, y1, x2, y2, score, cls_id = [float(v) for v in row]
        ox1 = max(0.0, min(w, (x1 - pad_x) / sx)) + offset_x
        oy1 = max(0.0, min(h, (y1 - pad_y) / sy)) + offset_y
        ox2 = max(0.0, min(w, (x2 - pad_x) / sx)) + offset_x
        oy2 = max(0.0, min(h, (y2 - pad_y) / sy)) + offset_y
        if ox2 > ox1 and oy2 > oy1:
            dets.append(
                {
                    "category_id": int(cls_id),
                    "bbox": [ox1, oy1, ox2 - ox1, oy2 - oy1],
                    "score": score,
                }
            )
    return dets


def load_detector(model_name, weights_path, side, device):
    import torch

    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    assert state["name"] == model_name, f"Expected {model_name}, got {state['name']}"
    if model_name.startswith("YOLO"):
        from ultralytics.nn.tasks import DetectionModel

        model = DetectionModel("yolov8n.yaml", ch=3, nc=2, verbose=False)
        model.load(DetectionModel("yolov8n.yaml", ch=3, nc=80, verbose=False), verbose=False)
    else:
        from torchvision.models.detection import FasterRCNN
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        from torchvision.ops.misc import FrozenBatchNorm2d

        backbone = resnet_fpn_backbone(
            backbone_name="resnet50", weights=None, norm_layer=FrozenBatchNorm2d, trainable_layers=3
        )
        model = FasterRCNN(
            backbone,
            num_classes=3,
            min_size=side,
            max_size=side,
            box_score_thresh=0.001,
            box_nms_thresh=0.5,
            box_detections_per_img=100,
        )
        for layer in model.modules():
            if isinstance(layer, FrozenBatchNorm2d):
                layer.eps = 0.0
    model.load_state_dict(state["model"], strict=True)
    return model.float().eval().to(device)


def infer_tensor(model_name, net, tensor, device):
    import torch

    with torch.inference_mode():
        x = tensor.to(device)
        if model_name.startswith("YOLO"):
            from ultralytics.utils.nms import non_max_suppression

            raw = net(x)
            pred = non_max_suppression(
                raw[0] if isinstance(raw, tuple) else raw,
                conf_thres=0.001,
                iou_thres=0.5,
                nc=2,
                max_det=100,
                multi_label=True,
                max_time_img=3.0,
            )[0]
            return pred.cpu().tolist()
        out = net(list(x))[0]
        cat = torch.cat([out["boxes"], out["scores"][:, None], out["labels"][:, None] - 1], dim=1)
        return cat.cpu().tolist()


def run_benchmark(args):
    import cv2
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, by_image = load_annotations(args.repo)
    frames = load_split(images, by_image, "markov", "test")
    rel_paths = {r["id"]: r["image"] for r in images if r["domain"] == "markov" and r["split"] == "test"}

    summary = []
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full-frame multi-scale runs
    for side in args.scales:
        net = load_detector(args.model_name, args.weights, side, device)
        preds = {}
        t0 = time.perf_counter()
        for frame in frames:
            img_path = args.images_root / rel_paths[frame["id"]]
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"Missing frame: {img_path}")
            tensor, meta = letterbox_prepare(img, side)
            raw = infer_tensor(args.model_name, net, tensor, device)
            preds[frame["id"]] = unproject_boxes(raw, meta)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        b_ap = coco_ap50(frames, preds, 0) * 100.0
        h_ap = coco_ap50(frames, preds, 1) * 100.0
        st = score_at_threshold(frames, preds, 0.25)
        tag = f"{args.model_name}_scale{side}"
        with gzip.open(args.out_dir / f"{tag}.json.gz", "wt") as handle:
            json.dump(preds, handle)
        summary.append(
            {
                "mode": f"full_{side}",
                "body_AP50": f"{b_ap:.2f}",
                "head_AP50": f"{h_ap:.2f}",
                "mAP50": f"{0.5 * (b_ap + h_ap):.2f}",
                "tp_025": st["tp"],
                "fp_025": st["fp"],
                "head_tp_025": st["head_tp"],
                "f1_025": f"{st['f1']:.2f}",
                "fps": f"{len(frames) / max(elapsed, 1e-9):.2f}",
            }
        )

    # 2. Overlapping tiled inference (+ optional full-frame global pass)
    if args.tile_grid > 1:
        net = load_detector(args.model_name, args.weights, args.tile_side, device)
        preds_tile = {}
        t0 = time.perf_counter()
        for frame in frames:
            img_path = args.images_root / rel_paths[frame["id"]]
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            pool = []
            for x1, y1, x2, y2 in compute_tiles(w, h, args.tile_grid, args.tile_overlap):
                crop = img[y1:y2, x1:x2]
                tensor, meta = letterbox_prepare(crop, args.tile_side)
                raw = infer_tensor(args.model_name, net, tensor, device)
                pool.extend(unproject_boxes(raw, meta, offset_x=x1, offset_y=y1))
            if args.include_global:
                tensor, meta = letterbox_prepare(img, args.tile_side)
                raw = infer_tensor(args.model_name, net, tensor, device)
                pool.extend(unproject_boxes(raw, meta))
            preds_tile[frame["id"]] = class_aware_nms(pool, iou_thr=0.50, max_det=100)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        b_ap = coco_ap50(frames, preds_tile, 0) * 100.0
        h_ap = coco_ap50(frames, preds_tile, 1) * 100.0
        st = score_at_threshold(frames, preds_tile, 0.25)
        tag = f"{args.model_name}_tile{args.tile_grid}x{args.tile_grid}_s{args.tile_side}"
        with gzip.open(args.out_dir / f"{tag}.json.gz", "wt") as handle:
            json.dump(preds_tile, handle)
        summary.append(
            {
                "mode": f"tile_{args.tile_grid}x{args.tile_grid}_s{args.tile_side}",
                "body_AP50": f"{b_ap:.2f}",
                "head_AP50": f"{h_ap:.2f}",
                "mAP50": f"{0.5 * (b_ap + h_ap):.2f}",
                "tp_025": st["tp"],
                "fp_025": st["fp"],
                "head_tp_025": st["head_tp"],
                "f1_025": f"{st['f1']:.2f}",
                "fps": f"{len(frames) / max(elapsed, 1e-9):.2f}",
            }
        )

    out_csv = args.out_dir / f"{args.model_name}_multiscale_summary.csv"
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row)
    print("Wrote", out_csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-name", default="YOLO_Combined")
    parser.add_argument("--scales", type=int, nargs="+", default=[416, 640, 1280])
    parser.add_argument("--tile-grid", type=int, default=2)
    parser.add_argument("--tile-overlap", type=float, default=0.20)
    parser.add_argument("--tile-side", type=int, default=640)
    parser.add_argument("--include-global", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "stage2_head/outputs_multiscale")
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
