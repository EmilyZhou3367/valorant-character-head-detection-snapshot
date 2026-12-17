"""Stage-2 Body-Guided Crop-and-Zoom Head Specialist (Yutong Qin).

Motivation (verified on archived data):
  - 100.0% of Markov heads (326/326) and 99.4% of Public train heads lie inside
    a ground-truth body box.
  - 82.2% (37/45) of Markov test heads already lie inside a Stage-1 detected
    body box from Combined Faster R-CNN at confidence 0.25, whereas full-frame
    416x416 detection finds only 7-8/45 heads because the median resized head
    is 6.07 px wide.
  - Cropping each Stage-1 body box from the original 1920x1080 frame and
    upscaling to 160x160 or 256x256 turns a ~28 px original head into a
    40-80 px target without paying 1280x1280 full-frame compute cost.

Subcommands:
  1. build-crops : Extract padded body crops + single-class head YOLO labels
                   from train/valid splits (supports markov-only or combined).
  2. train       : Fine-tune a dedicated single-class YOLOv8n head specialist
                   on the cropped body dataset (seed 42, imgsz 192).
  3. evaluate    : Run Stage-2 head detection on either:
                     - GT body boxes (--proposal-source gt) -> Oracle upper bound
                     - Stage-1 detected body boxes (--proposal-source preds) -> End-to-end
                   Back-project head boxes to full-frame COCO xywh, optionally
                   fuse with Stage-1 via WBF + BodyGate, and report COCO AP@50.
"""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from qin_structural_fusion import (  # noqa: E402
    body_context_gate,
    coco_ap50,
    containment,
    iou,
    load_annotations,
    load_split,
    score_at_threshold,
    weighted_boxes_fusion,
)


def padded_crop_window(body_xywh, img_w, img_h, pad_x=0.15, pad_top=0.20, pad_bot=0.05):
    """Expand a body box with extra top margin to preserve partially protruding heads."""
    bx, by, bw, bh = body_xywh
    x1 = max(0, int(round(bx - bw * pad_x)))
    y1 = max(0, int(round(by - bh * pad_top)))
    x2 = min(img_w, int(round(bx + bw * (1.0 + pad_x))))
    y2 = min(img_h, int(round(by + bh * (1.0 + pad_bot))))
    if x2 <= x1 + 2:
        x1 = max(0, min(x1, img_w - 4))
        x2 = min(img_w, x1 + 4)
    if y2 <= y1 + 2:
        y1 = max(0, min(y1, img_h - 4))
        y2 = min(img_h, y1 + 4)
    return x1, y1, x2, y2


def project_head_to_crop_yolo(head_xywh, crop_xyxy):
    """Map full-frame head box [x,y,w,h] into normalized YOLO [cx,cy,w,h] inside crop."""
    cx1, cy1, cx2, cy2 = crop_xyxy
    cw, ch = float(cx2 - cx1), float(cy2 - cy1)
    hx, hy, hw, hh = head_xywh
    nx1 = max(0.0, min(cw, hx - cx1))
    ny1 = max(0.0, min(ch, hy - cy1))
    nx2 = max(0.0, min(cw, hx + hw - cx1))
    ny2 = max(0.0, min(ch, hy + hh - cy1))
    if nx2 <= nx1 + 0.5 or ny2 <= ny1 + 0.5:
        return None
    bw = (nx2 - nx1) / cw
    bh = (ny2 - ny1) / ch
    bcx = (nx1 + nx2) / (2.0 * cw)
    bcy = (ny1 + ny2) / (2.0 * ch)
    return bcx, bcy, bw, bh


def backproject_crop_box(det_xyxy_in_crop, crop_xyxy):
    """Map crop-local [x1,y1,x2,y2] back to full-frame COCO [x,y,w,h]."""
    cx1, cy1, cx2, cy2 = crop_xyxy
    cw, ch = float(cx2 - cx1), float(cy2 - cy1)
    x1 = max(0.0, min(cw, float(det_xyxy_in_crop[0]))) + cx1
    y1 = max(0.0, min(ch, float(det_xyxy_in_crop[1]))) + cy1
    x2 = max(0.0, min(cw, float(det_xyxy_in_crop[2]))) + cx1
    y2 = max(0.0, min(ch, float(det_xyxy_in_crop[3]))) + cy1
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def nms_heads(dets, iou_thr=0.50, max_det=100):
    pool = sorted(dets, key=lambda item: -item["score"])
    kept = []
    for det in pool:
        if all(iou(det["bbox"], other["bbox"]) < iou_thr for other in kept):
            kept.append(det)
            if len(kept) >= max_det:
                break
    return kept


def cmd_build_crops(args):
    import cv2

    images, by_image = load_annotations(args.repo)
    rel_by_id = {r["id"]: r["image"] for r in images}
    domains = ["markov"] if args.markov_only else ["public", "markov"]

    counts = {}
    for split in ("train", "valid"):
        img_dir = args.crop_dir / split / "images"
        lbl_dir = args.crop_dir / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        n_crops = n_pos = 0
        for domain in domains:
            # Keep public validation as model-selection split; include markov train in train
            if split == "valid" and not args.markov_only and domain == "markov":
                continue
            for frame in load_split(images, by_image, domain, split):
                bodies = [g["bbox"] for g in frame["gt"] if g["category_id"] == 0]
                heads = [g["bbox"] for g in frame["gt"] if g["category_id"] == 1]
                if not bodies:
                    continue
                img_path = args.images_root / rel_by_id[frame["id"]]
                img = cv2.imread(str(img_path))
                if img is None:
                    raise FileNotFoundError(f"Missing image: {img_path}")
                h, w = img.shape[:2]
                for idx, body in enumerate(bodies):
                    win = padded_crop_window(body, w, h)
                    x1, y1, x2, y2 = win
                    crop = img[y1:y2, x1:x2]
                    stem = f"{frame['id']}_b{idx:02d}"
                    cv2.imwrite(str(img_dir / f"{stem}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    lines = []
                    for head in heads:
                        if containment(head, [x1, y1, x2 - x1, y2 - y1]) >= 0.5:
                            mapped = project_head_to_crop_yolo(head, win)
                            if mapped is not None:
                                lines.append(
                                    f"0 {mapped[0]:.6f} {mapped[1]:.6f} {mapped[2]:.6f} {mapped[3]:.6f}"
                                )
                    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    n_crops += 1
                    if lines:
                        n_pos += 1
        counts[split] = (n_crops, n_pos)

    yaml_text = (
        f"path: {args.crop_dir.resolve()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "names:\n"
        "  0: head\n"
    )
    (args.crop_dir / "head_crops.yaml").write_text(yaml_text)
    print("Built crop dataset:", counts, "->", args.crop_dir / "head_crops.yaml")


def cmd_train(args):
    from ultralytics import YOLO

    model = YOLO(args.base_weights)
    model.train(
        data=str(args.crop_dir / "head_crops.yaml"),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        seed=42,
        deterministic=True,
        project=str(args.run_dir),
        name=args.name,
        exist_ok=True,
        patience=8,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.10,
        fliplr=0.5,
        mosaic=0.0,
    )


def cmd_evaluate(args):
    import cv2
    from ultralytics import YOLO

    images, by_image = load_annotations(args.repo)
    rel_by_id = {r["id"]: r["image"] for r in images}
    frames = load_split(images, by_image, "markov", "test")
    stage2 = YOLO(str(args.stage2_weights))

    stage1_preds = None
    if args.stage1_preds is not None:
        opener = gzip.open if str(args.stage1_preds).endswith(".gz") else open
        stage1_preds = json.load(opener(args.stage1_preds, "rt"))

    out_preds = {}
    for frame in frames:
        img_path = args.images_root / rel_by_id[frame["id"]]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Missing frame: {img_path}")
        h, w = img.shape[:2]

        if args.proposal_source == "gt":
            proposals = [
                {"bbox": g["bbox"], "score": 1.0}
                for g in frame["gt"]
                if g["category_id"] == 0
            ]
            body_out = [{"category_id": 0, "bbox": p["bbox"], "score": 1.0} for p in proposals]
        else:
            assert stage1_preds is not None, "--stage1-preds required when --proposal-source=preds"
            all_bodies = [d for d in stage1_preds[frame["id"]] if d["category_id"] == 0]
            proposals = [d for d in all_bodies if d["score"] >= args.body_conf]
            body_out = all_bodies

        head_pool = []
        for prop in proposals:
            win = padded_crop_window(prop["bbox"], w, h)
            x1, y1, x2, y2 = win
            crop = img[y1:y2, x1:x2]
            res = stage2.predict(
                crop, imgsz=args.imgsz, conf=0.001, iou=0.50, max_det=10, verbose=False
            )[0]
            for box, sc in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                full_box = backproject_crop_box(box, win)
                if full_box is None:
                    continue
                # Calibrate head score by its supporting body confidence
                combined_score = float(sc) * (0.5 + 0.5 * float(prop["score"]))
                head_pool.append({"category_id": 1, "bbox": full_box, "score": combined_score})

        out_preds[frame["id"]] = body_out + nms_heads(head_pool, iou_thr=0.50, max_det=100)

    b_ap = coco_ap50(frames, out_preds, 0) * 100.0
    h_ap = coco_ap50(frames, out_preds, 1) * 100.0
    st = score_at_threshold(frames, out_preds, 0.25)
    print(
        f"Stage-2 ({args.proposal_source}): body={b_ap:.2f} head={h_ap:.2f} "
        f"mAP50={0.5*(b_ap+h_ap):.2f} @0.25 TP={st['tp']}({st['body_tp']}B+{st['head_tp']}H) FP={st['fp']}"
    )

    if stage1_preds is not None and args.proposal_source == "preds":
        fused = body_context_gate(weighted_boxes_fusion(stage1_preds, out_preds, iou_thr=0.55))
        fb = coco_ap50(frames, fused, 0) * 100.0
        fh = coco_ap50(frames, fused, 1) * 100.0
        fst = score_at_threshold(frames, fused, 0.25)
        print(
            f"Stage-1 + Stage-2 WBF+BG: body={fb:.2f} head={fh:.2f} "
            f"mAP50={0.5*(fb+fh):.2f} @0.25 TP={fst['tp']}({fst['body_tp']}B+{fst['head_tp']}H) FP={fst['fp']}"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out_json, "wt") as handle:
        json.dump(out_preds, handle)
    print("Wrote", args.out_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-crops")
    p_build.add_argument("--repo", type=Path, required=True)
    p_build.add_argument("--images-root", type=Path, required=True)
    p_build.add_argument("--crop-dir", type=Path, default=ROOT / "stage2_head/crop_dataset")
    p_build.add_argument("--markov-only", action="store_true")

    p_train = sub.add_parser("train")
    p_train.add_argument("--crop-dir", type=Path, default=ROOT / "stage2_head/crop_dataset")
    p_train.add_argument("--base-weights", default="yolov8n.pt")
    p_train.add_argument("--imgsz", type=int, default=192)
    p_train.add_argument("--epochs", type=int, default=30)
    p_train.add_argument("--batch", type=int, default=32)
    p_train.add_argument("--run-dir", type=Path, default=ROOT / "stage2_head/runs")
    p_train.add_argument("--name", default="head_specialist_192")

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--repo", type=Path, required=True)
    p_eval.add_argument("--images-root", type=Path, required=True)
    p_eval.add_argument("--stage2-weights", type=Path, required=True)
    p_eval.add_argument("--proposal-source", choices=("gt", "preds"), default="preds")
    p_eval.add_argument("--stage1-preds", type=Path, default=None)
    p_eval.add_argument("--body-conf", type=float, default=0.15)
    p_eval.add_argument("--imgsz", type=int, default=192)
    p_eval.add_argument("--out-json", type=Path, default=ROOT / "stage2_head/stage2_preds.json.gz")

    args = parser.parse_args()
    if args.cmd == "build-crops":
        cmd_build_crops(args)
    elif args.cmd == "train":
        cmd_train(args)
    else:
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
