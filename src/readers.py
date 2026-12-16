"""Phase 5 dataset and reader checks. Never save trained weights or score test frames."""

import contextlib
import csv
import gc
import hashlib
import io
import json
import platform
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torchvision
import ultralytics
from torchvision.io import ImageReadMode, decode_image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from ultralytics.cfg import get_cfg
from ultralytics.data.base import BaseDataset
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset, img2label_paths
from ultralytics.nn.tasks import DetectionModel


def read(file):
    with open(file, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def view(root, filename):
    return [Path(s).as_posix() for s in (root / filename).read_text().splitlines()]


def tables(root):
    images = {r["image"]: r for r in read(root / "images.csv")}
    coords = defaultdict(list)
    for b in read(root / "boxes_xyxy.csv"):
        assert b["image"] in images
        coords[b["image"]].append(b)
    return images, coords


def verify(root):
    root = Path(root).resolve()
    images, coords = tables(root)
    assert len(images) == 5440 and sum(map(len, coords.values())) == 11250
    assert len(set(r["image_sha256"] for r in images.values())) == len(images)
    assert len(set(r["decoded_sha256"] for r in images.values())) == len(images)
    assert {p.relative_to(root).as_posix() for p in root.glob("*/*/images/*.jpg")} == set(images)
    assert {p.relative_to(root).as_posix() for p in root.glob("*/*/labels/*.txt")} == {
        r["label_file"] for r in images.values()
    }
    for path, row in images.items():
        label = root / row["label_file"]
        assert digest(root / path) == row["image_sha256"] and digest(label) == row["label_sha256"]
        lines = label.read_text().splitlines()
        assert len(lines) == len(coords[path]) == int(row["head"]) + int(row["body"])
        assert (not lines) == bool(int(row["negative"]))
        w, h = int(row["width"]), int(row["height"])
        for line, box in zip(lines, coords[path]):
            c, x, y, bw, bh = map(float, line.split())
            assert (
                c in (0, 1)
                and int(box["torchvision_id"]) == c + 1
                and int(box["yolo_id"]) == c
                and box["label"] == ("body", "head")[int(c)]
            )
            xyxy = [float(box[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
            x1, y1, x2, y2 = xyxy
            assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
            assert (
                max(
                    abs(a - b)
                    for a, b in zip(
                        xyxy,
                        [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h],
                    )
                )
                < 1e-5
            )
    lists = {}
    for stats in read(root / "splits.csv"):
        k = stats["view"]
        subset = view(root, k + ".txt")
        lists[k] = set(subset)
        split, domain = k.split("_")
        if split == "val":
            split = "valid"
        assert lists[k] == {
            p
            for p, r in images.items()
            if r["split"] == split and (domain == "combined" or r["domain"] == domain)
        }
        assert len(lists[k]) == len(subset) == int(stats["images"])
        for tag in ("body", "head", "empty"):
            assert sum(
                int(images[p]["negative" if tag == "empty" else tag]) for p in subset
            ) == int(stats[tag])
    assert lists["train_combined"] == lists["train_public"] | lists["train_markov"]
    assert set.union(*lists.values()) == set(images)
    for sp, groups in [("train", "ABCDE"), ("val", "F"), ("test", "GH")]:
        assert {images[p]["group"] for p in lists[sp + "_markov"]} == set(groups)
    assert len({r["workflow_id"] for r in images.values() if r["domain"] == "markov"}) == 8
    for variant in ["public", "combined", "markov/data"]:
        data = check_det_dataset(str(root / (variant + ".yaml")), autodownload=False)
        assert data["names"] == {0: "body", 1: "head"}
        for sp, expect in [
            ("train", "train_" + variant),
            ("val", "val_public"),
            ("test", "test_markov"),
        ]:
            if variant == "markov/data":
                expect = sp + "_markov"
            paths = BaseDataset.get_img_files(
                SimpleNamespace(prefix="check ", fraction=1.0), data[sp]
            )
            assert (
                len(paths) == len(lists[expect])
                and {Path(i).relative_to(root).as_posix() for i in paths} == lists[expect]
            )
            for img, lab in zip(paths, img2label_paths(paths)):
                assert (
                    Path(lab) == root / images[Path(img).relative_to(root).as_posix()]["label_file"]
                )
    return {k: len(v) for k, v in lists.items()}


class Frames(torch.utils.data.Dataset):
    """Read from the image list so that images with zero boxes stay in the dataset."""

    def __init__(self, root, filename):
        self.root = Path(root)
        self.names = view(self.root, filename)
        self.rows, self.boxdata = tables(self.root)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        key = self.names[index]
        row = self.rows[key]
        im = decode_image(str(self.root / key), mode=ImageReadMode.RGB).float() / 255.0
        assert list(im.shape) == [3, int(row["height"]), int(row["width"])]
        b = self.boxdata[key]
        xy = torch.tensor(
            [[float(r[t]) for t in ("xmin", "ymin", "xmax", "ymax")] for r in b],
            dtype=torch.float32,
        ).reshape(-1, 4)
        labels = torch.tensor([int(r["torchvision_id"]) for r in b], dtype=torch.int64)
        assert (xy[:, 2:] > xy[:, :2]).all() and len(xy) == len(labels)
        return im, dict(boxes=xy, labels=labels, image_id=torch.tensor(index, dtype=torch.int64))


def check_train_readers(root):
    # Use only on an extracted working copy. Ultralytics writes cache files next to the labels.
    root = Path(root).resolve()
    out = {}
    for variant in ("public", "combined"):
        conf = check_det_dataset(str(root / (variant + ".yaml")), autodownload=False)
        ds = Frames(root, "train_" + variant + ".txt")
        cfg = get_cfg(
            overrides=dict(imgsz=256, batch=3, workers=0, mosaic=0.0, mixup=0.0, device="cpu")
        )
        native = build_yolo_dataset(cfg, conf["train"], 3, conf, mode="val")
        index = {Path(p).relative_to(root).as_posix(): k for k, p in enumerate(native.im_files)}
        assert len(native) == len(index) == len(ds) and set(index) == set(ds.names)
        counts = Counter()
        for path in ds.names:
            annot = native.labels[index[path]]
            classes = sorted(annot["cls"].flatten().astype(int).tolist())
            expected = sorted(int(i["torchvision_id"]) - 1 for i in ds.boxdata[path])
            assert classes == expected and len(annot["bboxes"]) == len(expected)
            if len(expected):
                assert (annot["bboxes"][:, 2:] > 0).all()
            counts.update(classes if classes else [-1])
        # Decode samples using the torchvision path for both domains and every train workflow.
        sample = {}
        for j, path in enumerate(ds.names):
            row = ds.rows[path]
            sample[(row["source"], row["group"], row["negative"])] = j
        for j in sample.values():
            ds[j]
        out[variant] = dict(
            images=len(ds),
            body=counts[0],
            head=counts[1],
            empty=counts[-1],
            torchvision_decode_sample=len(sample),
        )
    return out


def collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def yolo_inputs(root, paths, config, tmp):
    data = check_det_dataset(str(root / config), autodownload=False)
    for path, label in zip(paths, img2label_paths(paths)):
        for name, kind in [(path, "images"), (label, "labels")]:
            folder = tmp / kind
            folder.mkdir(exist_ok=True)
            shutil.copyfile(root / name, folder / Path(name).name)
    cfg = get_cfg(
        overrides=dict(imgsz=256, batch=len(paths), workers=0, mosaic=0.0, mixup=0.0, device="cpu")
    )
    # Use deterministic resize and padding for this test. Backprop runs in training mode.
    ds = build_yolo_dataset(cfg, str(tmp / "images"), len(paths), data, mode="val")
    items = [ds[i] for i in range(len(ds))]
    assert len(items) == len(paths)
    for item in items:
        source = tmp / "labels" / (Path(item["im_file"]).stem + ".txt")
        expected = sorted(int(s.split()[0]) for s in source.read_text().splitlines())
        assert sorted(item["cls"].flatten().int().tolist()) == expected
    batch = ds.collate_fn(items)
    batch["img"] = batch["img"].float() / 255.0
    return batch, cfg


def one_step(root, run):
    seed = run["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    combined = run["train"] == "train_combined.txt"
    names = (
        ["qadoor_v1_007454", "mkv_A_0166", "mkv_A_0068"]
        if combined
        else ["qadoor_v1_007454", "gea_v2_001083", "gea_v2_001084"]
    )
    train = view(root, run["train"])
    paths = {Path(p).stem: p for p in train}
    chosen = [paths[n] for n in names]
    assert all("/train/images/" in p for p in chosen)
    yolo = run["detector"] == "YOLOv8n"
    if yolo:
        with tempfile.TemporaryDirectory() as work:
            batch, cfg = yolo_inputs(root, chosen, run["yaml"], Path(work))
        model = DetectionModel("yolov8n.yaml", ch=3, nc=2, verbose=False)
        model.args = cfg
        count = len(batch["cls"])
        empty = len(chosen) - len(batch["batch_idx"].unique())
    else:
        dataset = Frames(root, run["train"])
        ids = [dataset.names.index(p) for p in chosen]
        inputs, targets = next(
            iter(
                torch.utils.data.DataLoader(
                    torch.utils.data.Subset(dataset, ids),
                    batch_size=3,
                    collate_fn=collate,
                    num_workers=0,
                )
            )
        )
        count = sum(len(t["labels"]) for t in targets)
        empty = sum(t["boxes"].shape == (0, 4) for t in targets)
        model = fasterrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            num_classes=3,
            min_size=160,
            max_size=256,
            rpn_pre_nms_top_n_train=200,
            rpn_post_nms_top_n_train=96,
            box_batch_size_per_image=64,
        )
    assert empty == int(combined) and count > 0
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.0001)
    opt.zero_grad(set_to_none=True)
    if yolo:
        losses, components = model(batch)
        loss = losses.sum()
        parts = components.values() if isinstance(components, dict) else (components,)
        assert all(torch.isfinite(v).all() for v in parts)
    else:
        losses = model(inputs, targets)
        loss = sum(losses.values())
    assert torch.isfinite(loss).all()
    loss.backward()
    trainable = [p for p in model.parameters() if p.grad is not None]
    assert trainable and all(torch.isfinite(p.grad).all() for p in trainable)
    p = next(p for p in trainable if p.grad.abs().max() > 0)
    before = p.detach().clone()
    opt.step()
    assert not torch.equal(before, p.detach()) and all(torch.isfinite(x).all() for x in trainable)
    return dict(
        run=run["name"],
        sample_ids=names,
        targets=count,
        empty=empty,
        optimizer_steps=1,
        loss=round(loss.detach().item(), 6),
        finite_gradients=True,
        parameters_changed=True,
    )


def smoke(root):
    root = Path(root).resolve()
    spec = json.loads((root / "experiments.json").read_text())
    old_threads = torch.get_num_threads()
    torch.set_num_threads(min(4, old_threads))
    results = []
    try:
        for run in spec["runs"]:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                row = one_step(root, run)
            print(
                row["run"],
                "PASS | images",
                len(row["sample_ids"]),
                "| boxes",
                row["targets"],
                "| empty",
                row["empty"],
                "| 1 optimizer update",
            )
            results.append(row)
            gc.collect()
    finally:
        torch.set_num_threads(old_threads)
    for a, b in zip(results[:2], results[2:]):
        assert (
            a["sample_ids"] == b["sample_ids"]
            and a["targets"] == b["targets"]
            and a["empty"] == b["empty"]
        )
    return dict(
        purpose="pipeline test, random initialization, reduced sizes, no task metrics",
        hardware=platform.machine(),
        device="cpu",
        python=platform.python_version(),
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        ultralytics=ultralytics.__version__,
        seed=42,
        saved_weights=False,
        test_inference=False,
        results=results,
    )


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1]).resolve()
    print(verify(root))
    print(json.dumps(smoke(root), indent=2))
