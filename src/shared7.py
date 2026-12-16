"""Shared file layout and the original Phase 7 COCO evaluator."""

import contextlib
import csv
import gzip
import hashlib
import io
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO = Path(__file__).resolve().parents[1]
META = REPO / "data"
REF = REPO / "reference"
W = Path(os.environ.get("VD_WORK", REPO / "work")).expanduser().resolve()
B = Path(os.environ.get("VD_INPUT", REPO / "inputs")).expanduser().resolve()
D = W / "phase5"
O = W / os.environ.get("VD_MODE", "fresh")
V = O / "verification"
M = O / "metrics"
T = O / "speed_benchmark"
U = O / "predictions"
F = O / "figures"
C = O / "comparison_tables"
E = O / "error_analysis"
for folder in [V, M, T, U, F, C, E]:
    folder.mkdir(exist_ok=True, parents=True)
NAMES = ["YOLO_Public", "YOLO_Combined", "FasterRCNN_Public", "FasterRCNN_Combined"]
DOM = ["Markov", "Public"]
CLS = ["body", "head"]


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def dumps(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, default=lambda v: v.tolist())


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".writing")
    tmp.write_text(dumps(obj) + "\n")
    tmp.replace(p)


def csvread(p):
    with Path(p).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def both(p, rows):
    assert rows
    p = Path(p)
    save(p.with_suffix(".json"), rows)
    with p.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for row in rows:
            w.writerow({k: dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def now():
    return datetime.now(timezone.utc).isoformat()


def iou(a, b):
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return w * h / max(1e-20, a[2] * a[3] + b[2] * b[3] - w * h)


def ratios(tp, fp, fn):
    return dict(
        TP=tp,
        FP=fp,
        FN=fn,
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        F1=2 * tp / max(2 * tp + fp + fn, 1),
    )


def coco(frames, preds):
    # Use positive COCO annotation IDs. Stable image order breaks ties.
    images = []
    anns = []
    dt = []
    assert set(preds) == set(f["id"] for f in frames)
    for j, f in enumerate(frames):
        images.append(dict(id=j, width=f["width"], height=f["height"]))
        for b in f["gt"]:
            xy = b["bbox"]
            anns.append(
                dict(
                    id=len(anns) + 1,
                    image_id=j,
                    category_id=b["category_id"],
                    bbox=xy,
                    area=xy[2] * xy[3],
                    iscrowd=0,
                )
            )
        for p in preds[f["id"]]:
            dt.append(dict(image_id=j, **p))
    gt = COCO()
    gt.dataset = dict(
        info={},
        images=images,
        annotations=anns,
        categories=[dict(id=i, name=n) for i, n in enumerate(CLS)],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if dt:
            result = gt.loadRes(dt)
        else:
            result = COCO()
            result.dataset = {**gt.dataset, "annotations": []}
            result.createIndex()
        ev = COCOeval(gt, result, "bbox")
        ev.params.iouThrs = np.linspace(0.5, 0.95, 10)
        ev.params.maxDets = [1, 10, 100]
        ev.params.areaRng = [[0.0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
    v = ev.eval["precision"][:, :, :, 0, -1]
    assert v.shape == (10, 101, 2) and (v >= 0).all()
    res = dict(mAP50=float(v[0].mean()), mAP50_95=float(v.mean()))
    for c, n in enumerate(CLS):
        res[n + "_AP50"] = float(v[0, :, c].mean())
        res[n + "_AP50_95"] = float(v[:, :, c].mean())
        tp = fp = ng = 0
        for k in ev.evalImgs:
            if k and k["category_id"] == c:
                keep = (np.asarray(k["dtScores"]) >= 0.25) & ~k["dtIgnore"][0]
                tp += int(((k["dtMatches"][0] > 0) & keep).sum())
                fp += int(((k["dtMatches"][0] == 0) & keep).sum())
                ng += int((k["gtIgnore"] == 0).sum())
        res.update({n + "_" + k: val for k, val in ratios(tp, fp, ng - tp).items()})
    res.update(ratios(*[sum(res[n + "_" + k] for n in CLS) for k in ("TP", "FP", "FN")]))
    neg = [len([p for p in preds[f["id"]] if p["score"] >= 0.25]) for f in frames if not f["gt"]]
    res.update(
        images=len(frames),
        positive_images=len(frames) - len(neg),
        negatives=len(neg),
        GT=len(anns),
        negative_FP=sum(neg),
        negative_with_FP=sum(x > 0 for x in neg),
        negative_FP_rate=sum(x > 0 for x in neg) / len(neg) if neg else None,
        FP_per_negative=sum(neg) / len(neg) if neg else None,
    )
    return res, v[0].T.tolist()


def predictions(domain, name):
    return read(U / (domain + "_" + name + ".json"))


def annotations(domain):
    return read(U / (domain + "_ground_truth.json"))


def compressed_rows(p):
    with gzip.open(p, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_bundle():
    for fn, h in read(REPO / "checksums.json").items():
        if sha(REPO / fn) != h:
            raise ValueError(f"Corrupt or changed reference file: {fn}")


def metadata():
    """Recreate the original ordered views from the archived inclusion decisions."""
    rows = compressed_rows(META / "images.csv.gz")
    boxes = compressed_rows(META / "boxes_xyxy.csv.gz")
    assert (
        len(rows) == len({r["image_sha256"] for r in rows}) == len({r["id"] for r in rows}) == 5440
    )
    assert len(boxes) == 11250
    by_file = {r["image"]: r for r in rows}
    targets = defaultdict(list)
    for b in boxes:
        r = by_file[b["image"]]
        c = int(b["yolo_id"])
        assert c in (0, 1) and c + 1 == int(b["torchvision_id"]) and b["label"] == CLS[c]
        assert r["split"] == b["split"] and r["domain"] == b["domain"]
        x, y, a, z = [float(b[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
        assert 0 <= x < a <= int(r["width"]) and 0 <= y < z <= int(r["height"])
        targets[b["image"]].append(dict(category_id=c, bbox=[x, y, a - x, z - y]))
    views = {}
    for row in csvread(META / "splits.csv"):
        key = row["view"]
        split, domain = key.split("_")
        subset = [
            r
            for r in rows
            if r["split"] == ("valid" if split == "val" else split)
            and domain in ("combined", r["domain"])
        ]
        assert len(subset) == int(row["images"])
        for label in CLS + ["empty"]:
            assert sum(int(r["negative" if label == "empty" else label]) for r in subset) == int(
                row[label]
            )
        views[key] = [r["image"] for r in subset]
        manifest = "".join("./" + f + "\n" for f in views[key]).encode()
        assert (
            hashlib.sha256(manifest).hexdigest() == read(META / "split_hashes.json")[key + ".txt"]
        )
    assert views["train_combined"] == views["train_public"] + views["train_markov"]
    for subset, letters in [("train", "ABCDE"), ("val", "F"), ("test", "GH")]:
        assert {by_file[f]["group"] for f in views[subset + "_markov"]} == set(letters)
    assert len({r["workflow_id"] for r in rows if r["domain"] == "markov"}) == 8
    for r in rows:
        a = targets[r["image"]]
        assert int(r["negative"]) == int(not a) and all(
            sum(b["category_id"] == i for b in a) == int(r[label]) for i, label in enumerate(CLS)
        )
    return by_file, targets, views


def write_ground_truth():
    records, targets, views = metadata()
    for domain in DOM:
        frames = []
        for f in views["test_" + domain.lower()]:
            r = records[f]
            frames.append(
                {
                    **r,
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "file": "phase5/" + f,
                    "gt": targets[f],
                }
            )
        save(U / (domain + "_ground_truth.json"), frames)
