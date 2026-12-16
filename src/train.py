"""Training loop adapted from the recorded Colab experiments."""

import contextlib
import csv
import gc
import hashlib
import importlib.metadata as md
import io
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import zipfile
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.torch_utils import ModelEMA

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("VD_WORK", REPO / "work")).expanduser().resolve()
ROOT.mkdir(exist_ok=True, parents=True)
os.chdir(ROOT)
BASE = ROOT / "archives"
BASE.mkdir(exist_ok=True)
DRIVE = Path(os.environ.get("VD_BACKUP", ROOT / "backup")).expanduser().resolve()
if os.environ.get("VD_BACKUP"):
    DRIVE.mkdir(exist_ok=True, parents=True)
DATA = ROOT / "phase5"
P = json.loads((REPO / "protocol.json").read_text())
S = P["side"]
SEED = P["seed"]
CLASSES = P["classes"]
RUNS = {r["name"]: r for r in json.loads((DATA / "experiments.json").read_text())["runs"]}
assert set(RUNS) == {a + "_" + s for a in ("YOLO", "FasterRCNN") for s in ("Public", "Combined")}
assert torch.cuda.is_available(), "Choose a CUDA runtime for formal training"
from shared7 import check_bundle

check_bundle()
for filename, checksum in json.loads((REPO / "data/split_hashes.json").read_text()).items():
    with (DATA / filename).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == checksum
assert SEED == 42 and CLASSES == ["body", "head"]
cv2.setNumThreads(0)
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_pt(path, data):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def info():
    return dict(
        gpu=torch.cuda.get_device_name(),
        vram=torch.cuda.get_device_properties(0).total_memory,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        python=platform.python_version(),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        packages={
            k: md.version(k)
            for k in ["torch", "torchvision", "ultralytics", "pycocotools", "numpy", "matplotlib"]
        },
        opencv=cv2.__version__,
    )


def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def state_sha(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# Define the allowlist before looking up any ground-truth rows.
counts = {"train_public": 3280, "train_combined": 3530, "val_public": 1249, "val_markov": 50}
lists = {k: [str(Path(x)) for x in (DATA / (k + ".txt")).read_text().splitlines()] for k in counts}
for k, files in lists.items():
    assert len(files) == len(set(files)) == counts[k]
    assert all(
        (DATA / f).is_file() and "/test/" not in f and (DATA / f).resolve().is_relative_to(DATA)
        for f in files
    )
assert set(lists["train_public"]) < set(lists["train_combined"])
allowed = set().union(*lists.values())
assert len(allowed) == 4829
meta = {
    r["image"]: r for r in csv.DictReader((DATA / "images.csv").open()) if r["image"] in allowed
}
boxes = defaultdict(list)
for r in csv.DictReader((DATA / "boxes_xyxy.csv").open()):
    f = r["image"]
    if f not in allowed:
        continue
    c = int(r["yolo_id"])
    assert c + 1 == int(r["torchvision_id"]) and CLASSES[c] == r["label"]
    boxes[f].append([float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")] + [c])
assert set(meta) == allowed and sum(len(boxes[f]) for f in lists["train_public"]) == 6847
assert sum(len(boxes[f]) for f in lists["train_combined"]) == 7396
assert sum(not boxes[f] for f in lists["train_combined"]) == 107
assert sum(not boxes[f] for f in lists["val_markov"]) == 27


class Frames(Dataset):
    def __init__(self, files, epoch=0):
        self.files = files
        self.epoch = epoch

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = cv2.imread(str(DATA / f), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        assert (W, H) == (int(meta[f]["width"]), int(meta[f]["height"]))
        # Per-image seeds keep augmentation identical for shared frames at each epoch.
        r = random.Random(SEED + 10000000000 * self.epoch + zlib.crc32(f.encode()))
        a = P["augment"]
        scale = S / max(W, H)
        if self.epoch:
            scale *= r.uniform(*a["scale_range"])
        w, h = max(1, round(W * scale)), max(1, round(H * scale))
        x = r.randint(0, S - w) if self.epoch else (S - w) // 2
        y = r.randint(0, S - h) if self.epoch else (S - h) // 2
        if (w, h) != (W, H):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.epoch:
            d = a["brightness_delta"]
            img = cv2.add(img, (r.randint(-d, d),) * 3 + (0,))
            if r.random() < a["mild_blur_probability"]:
                img = cv2.GaussianBlur(img, (3, 3), 0.65)
        img = cv2.copyMakeBorder(
            img, y, S - h - y, x, S - w - x, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        # Use the actual rounded dimensions. All original pixels remain in view.
        b = np.array(boxes[f], np.float32).reshape(-1, 5)
        b[:, [0, 2]] = b[:, [0, 2]] * (w / W) + x
        b[:, [1, 3]] = b[:, [1, 3]] * (h / H) + y
        assert np.all(b[:, 2:4] > b[:, :2]) and np.all(
            (b[:, :4] >= -0.001) & (b[:, :4] <= S + 0.001)
        )
        return (
            torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
            b,
            (i, x, y, w / W, h / H, W, H),
        )


def collate(rows):
    imgs, b, geom = zip(*rows)
    targets = np.concatenate(
        [np.column_stack([z, np.full(len(z), i, np.float32)]) for i, z in enumerate(b)]
    )
    return torch.stack(imgs), torch.from_numpy(targets), [len(z) for z in b], geom


def loader(files, batch, epoch=0, workers=2):
    return DataLoader(
        Frames(files, epoch),
        batch_size=batch,
        shuffle=epoch > 0,
        drop_last=False,
        generator=torch.Generator().manual_seed(SEED + epoch),
        pin_memory=True,
        num_workers=workers,
        collate_fn=collate,
    )


def batch_gpu(batch):
    img, b, lens, geom = batch
    return (
        img.cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255),
        b.cuda(non_blocking=True),
        lens,
        geom,
    )


def build(arch):
    cfg = P[arch]
    known = json.loads((REPO / "reference/initialization.json").read_text())[arch + "_Public"][
        "identity"
    ]["coco_sha256"]
    reset(SEED)
    if arch == "YOLO":
        p = ROOT / "yolov8n.pt"
        if not p.is_file():
            torch.hub.download_url_to_file(cfg["source"], str(p), hash_prefix=known, progress=False)
        if digest(p) != known:
            raise ValueError("Unexpected YOLO COCO checkpoint")
        coco = YOLO(str(p)).model
        assert len(coco.names) == 80
        reset(SEED)
        net = DetectionModel("yolov8n.yaml", ch=3, nc=2, verbose=False)
        net.load(coco, verbose=False)
        assert torch.equal(net.model[0].conv.weight, coco.model[0].conv.weight)
        net.args = get_cfg(overrides=dict(imgsz=S, batch=cfg["batch"], device="0", task="detect"))
        net.names = dict(enumerate(CLASSES))
        for n, v in net.named_parameters():
            v.requires_grad_(".dfl." not in n)
        net = net.cuda()
        # Avoid weight decay for biases and normalization parameters.
        groups = [
            dict(params=[v for v in net.parameters() if v.requires_grad and v.ndim > 1]),
            dict(
                params=[v for v in net.parameters() if v.requires_grad and v.ndim <= 1],
                weight_decay=0.0,
            ),
        ]
        opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        ema = ModelEMA(net)
    else:
        # The compiled deterministic ROIAlign backward exhausted 14.56 GiB on a T4.
        # Both FPN experiments keep fixed seeds and use the same native CUDA kernel.
        torch.use_deterministic_algorithms(False)
        weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        assert weights.url == cfg["source"], weights.url
        p = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        if not p.is_file():
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(cfg["source"], str(p), hash_prefix=known, progress=False)
        if digest(p) != known:
            raise ValueError("Unexpected torchvision COCO checkpoint")
        net = fasterrcnn_resnet50_fpn(
            weights=weights,
            progress=False,
            trainable_backbone_layers=3,
            min_size=S,
            max_size=S,
            box_score_thresh=P["score_floor"],
            box_nms_thresh=P["nms_iou"],
            box_detections_per_img=P["max_detections"],
        )
        reset(SEED)
        net.roi_heads.box_predictor = FastRCNNPredictor(
            net.roi_heads.box_predictor.cls_score.in_features, 3
        )
        net = net.cuda()
        opt = torch.optim.SGD(
            [v for v in net.parameters() if v.requires_grad],
            lr=cfg["lr"],
            momentum=cfg["momentum"],
            weight_decay=cfg["weight_decay"],
        )
        ema = None
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    identity = dict(
        coco_sha256=digest(p),
        initial_state=state_sha(net),
        params=sum(t.numel() for t in net.parameters()),
    )
    reset(SEED)
    return net, opt, ema, scaler, identity


def train_step(arch, net, opt, ema, scaler, batch, lr):
    img, b, lens, _ = batch_gpu(batch)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        if arch == "YOLO":
            xywh = torch.cat([(b[:, :2] + b[:, 2:4]) * 0.5, b[:, 2:4] - b[:, :2]], 1) / S
            loss, items = net(dict(img=img, cls=b[:, 4:5], bboxes=xywh, batch_idx=b[:, 5].long()))
            total = loss.sum() / len(img)
        else:
            targets = [dict(boxes=u[:, :4], labels=u[:, 4].long() + 1) for u in b.split(lens)]
            items = net(list(img), targets)
            total = sum(items.values())
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite training loss")
    scaler.scale(total).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = scaler.get_scale() < before
    if ema is not None and not skipped:
        ema.update(net)
    if isinstance(items, dict):
        detail = {k: float(v.detach()) for k, v in items.items()}
    else:
        detail = dict(zip(["box", "cls", "dfl"], items.detach().flatten().tolist()))
    return {"loss": float(total.detach()), **detail}, skipped


def ground(files):
    images, ann = [], []
    for i, f in enumerate(files):
        images.append(dict(id=i, width=int(meta[f]["width"]), height=int(meta[f]["height"])))
        for x, y, x2, y2, c in boxes[f]:
            ann.append(
                dict(
                    id=len(ann) + 1,
                    image_id=i,
                    category_id=c,
                    bbox=[x, y, x2 - x, y2 - y],
                    area=(x2 - x) * (y2 - y),
                    iscrowd=0,
                )
            )
    gt = COCO()
    gt.dataset = dict(
        images=images,
        annotations=ann,
        categories=[dict(id=i, name=n) for i, n in enumerate(CLASSES)],
        info={},
    )
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    return gt


def score(gt, preds):
    # COCO's 101 recall points and greedy matching include negatives.
    with contextlib.redirect_stdout(io.StringIO()):
        if preds:
            dt = gt.loadRes(preds)
        else:
            dt = COCO()
            dt.dataset = {**gt.dataset, "annotations": []}
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.params.maxDets = [1, 10, P["max_detections"]]
        ev.params.areaRng = [[0.0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
    out = {}
    for i, n in enumerate(CLASSES):
        v = ev.eval["precision"][0, :, i, 0, -1]
        assert (v >= 0).all(), "Missing category in reference set"
        out[n + "_AP50"] = float(v.mean())
        tp = pos = det = 0
        for m in ev.evalImgs:
            if not m or m["category_id"] != i:
                continue
            chosen = (np.asarray(m["dtScores"]) >= P["pr_score"]) & ~m["dtIgnore"][0]
            det += int(chosen.sum())
            tp += int(((m["dtMatches"][0] > 0) & chosen).sum())
            pos += int((m["gtIgnore"] == 0).sum())
        out.update(
            {
                n + "_precision": tp / max(det, 1),
                n + "_recall": tp / max(pos, 1),
                n + "_TP": tp,
                n + "_FP": det - tp,
                n + "_FN": pos - tp,
            }
        )
    out["map50"] = (out["body_AP50"] + out["head_AP50"]) / 2
    return out


@torch.no_grad()
def validate(arch, net, val, gt):
    net.eval()
    preds = []
    seen = []
    for batch in val:
        img, _, _, geom = batch_gpu(batch)
        # Use FP32 at validation. NMS remains class-aware for nested boxes.
        if arch == "YOLO":
            raw = net(img)
            det = non_max_suppression(
                raw[0] if isinstance(raw, tuple) else raw,
                conf_thres=P["score_floor"],
                iou_thres=P["nms_iou"],
                nc=2,
                multi_label=True,
                max_det=P["max_detections"],
                max_time_img=3.0,
            )
        else:
            det = [
                torch.cat([d["boxes"], d["scores"][:, None], d["labels"][:, None] - 1], 1)
                for d in net(list(img))
            ]
        for d, (i, x, y, sx, sy, w, h) in zip(det, geom):
            seen.append(i)
            if not len(d):
                continue
            a = d.cpu().numpy().copy()
            assert np.isfinite(a).all()
            a[:, [0, 2]] = np.clip((a[:, [0, 2]] - x) / sx, 0, w)
            a[:, [1, 3]] = np.clip((a[:, [1, 3]] - y) / sy, 0, h)
            for x1, y1, x2, y2, s, c in a.tolist():
                if x1 < x2 and y1 < y2:
                    preds.append(
                        dict(
                            image_id=i, category_id=int(c), bbox=[x1, y1, x2 - x1, y2 - y1], score=s
                        )
                    )
    assert seen == list(range(len(gt.imgs)))
    return score(gt, preds)


def snapshots(net, opt, ema, scaler):
    return dict(
        model=net.state_dict(),
        opt=opt.state_dict(),
        scaler=scaler.state_dict(),
        ema=ema.ema.state_dict() if ema else None,
        ema_updates=ema.updates if ema else 0,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),
        random_rng=random.getstate(),
    )


def hydrate(saved, net, opt, ema, scaler):
    net.load_state_dict(saved["model"])
    opt.load_state_dict(saved["opt"])
    scaler.load_state_dict(saved["scaler"])
    if ema:
        ema.ema.load_state_dict(saved["ema"])
        ema.updates = saved["ema_updates"]
    torch.set_rng_state(saved["torch_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    random.setstate(saved["random_rng"])


def preflight():
    print("PREFLIGHT", info())
    # Ground truth replicated as predictions must score 1.0. A higher ranked
    # false alarm on an empty image lowers AP for exactly one class.
    single = next(f for f in lists["train_public"] if sorted(b[-1] for b in boxes[f]) == [0, 1])
    neg = next(f for f in lists["train_combined"] if not boxes[f])
    pair = [single, neg]
    gt = ground(pair)
    perfect = [
        dict(image_id=0, category_id=b["category_id"], bbox=b["bbox"], score=0.8)
        for b in gt.anns.values()
    ]
    assert abs(score(gt, perfect)["map50"] - 1) < 1e-8
    fp = dict(image_id=1, category_id=0, bbox=[0, 0, 5, 5], score=0.9)
    assert abs(score(gt, perfect + [fp])["map50"] - 0.75) < 1e-8
    assert score(gt, [])["map50"] == 0
    print("COCO AP50 fixtures and background false positives passed")
    res = {}
    for arch in ["YOLO", "FasterRCNN"]:
        print("Checking", arch)
        net, opt, ema, scaler, ident = build(arch)
        b = P[arch]["batch"]
        names = pair + lists["train_public"][60 : 60 + b - 2]
        batch = next(iter(loader(names, b, 1, 0)))
        assert sorted(batch[2]) == sorted(len(boxes[f]) for f in names) and 0 in batch[2]
        net.train()
        for j in range(6):
            vals, skip = train_step(arch, net, opt, ema, scaler, batch, P[arch]["lr"] * 0.1)
            if not skip:
                break
        assert not skip and state_sha(net) != ident["initial_state"]
        ev = ema.ema if ema else net
        _ = validate(arch, ev, loader(pair, 2, workers=0), gt)
        check = ROOT / (arch + "_probe.pt")
        save_pt(check, snapshots(net, opt, ema, scaler))
        sig = state_sha(net)
        with torch.no_grad():
            next(v for v in net.parameters() if v.requires_grad).zero_()
        hydrate(load_pt(check), net, opt, ema, scaler)
        assert state_sha(net) == sig and len(opt.state) > 0
        res[arch] = ident
        print(
            "PASS",
            arch,
            "full batch",
            b,
            "mixed labels, AMP, validation, restore, peak GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "init",
            ident["initial_state"],
        )
        del net, ev, opt, ema, scaler, batch
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    save_json(
        ROOT / "preflight.json",
        dict(
            states=res,
            environment=info(),
            code=digest(__file__),
            protocol=digest(REPO / "protocol.json"),
        ),
    )
    print("PREFLIGHT PASS. No probe weights enter training.")


def chart(out, h):
    x = [r["epoch"] for r in h]
    best = max(h, key=lambda r: r["public_map50"])["epoch"]
    f, ax = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    f.suptitle(out.name + "  |  selected epoch " + str(best))
    for a, keys, title in zip(
        ax.flat,
        [
            ["loss"],
            ["lr_end"],
            ["public_map50", "public_body_AP50", "public_head_AP50"],
            ["markov_map50", "markov_body_AP50", "markov_head_AP50"],
        ],
        [
            "Training loss",
            "Learning rate",
            "Public validation • selection",
            "Markov validation • diagnostic",
        ],
    ):
        for k in keys:
            a.plot(x, [r[k] for r in h], ".-", label=k.split("_", 1)[-1])
        if len(keys) > 1:
            a.set_ylim(0, 1.03)
            a.legend(fontsize=8)
        a.axvline(best, color="0.5", ls=":", lw=1)
        a.set_title(title, fontsize=10)
        a.set_xlabel("Epoch")
        a.set_xticks(x[:: max(1, len(x) // 8)])
        a.grid(alpha=0.18)
    f.savefig(out / "curves.png", dpi=135)
    plt.close(f)


def check_zip(z):
    files = json.loads(z.read("SHA256SUMS.json"))
    assert set(z.namelist()) == set(files) | {"SHA256SUMS.json"}
    assert {
        "best.pt",
        "resume.pt",
        "last.pt",
        "metrics.csv",
        "state.json",
        "config.json",
        "curves.png",
        "run.log",
    } <= set(files)
    for f, v in files.items():
        assert Path(f).name == f and f not in (".", "..")
        with z.open(f) as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == v
    return files


def publish(out, state):
    # A ZIP is published by atomic rename. Never expose a partial archive as resumable.
    name = out.name
    for fn in ["protocol.json", "README.md", "preflight.json", "train.py"]:
        src = {"train.py": Path(__file__), "preflight.json": ROOT / "preflight.json"}.get(
            fn, REPO / fn
        )
        shutil.copyfile(src, out / fn)
    console = ROOT / (name + "_console.log")
    if console.exists():
        shutil.copyfile(console, out / "console.log")
    files = {
        p.name: digest(p)
        for p in sorted(out.iterdir())
        if p.is_file() and p.name != "SHA256SUMS.json" and not p.name.endswith(".tmp")
    }
    save_json(out / "SHA256SUMS.json", files)
    tmp = BASE / (name + ".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for fn in [*files, "SHA256SUMS.json"]:
            z.write(out / fn, fn)
    target = BASE / (name + ".zip")
    tmp.replace(target)
    e = state["epoch"]
    if DRIVE.is_dir():
        remote = DRIVE / name
        remote.mkdir(exist_ok=True)
        path = remote / target.name
        buf = remote / tmp.name
        shutil.copyfile(target, buf)
        assert digest(buf) == digest(target)
        buf.replace(path)
    if state["complete"] or e % 5 == 0 or e == 1:
        # Immutable milestone names allow direct transfer during continued training.
        dest = target if state["complete"] else BASE / f"{name}_e{e:02}.zip"
        if dest != target and not dest.exists():
            os.link(target, dest)
        print("ARCHIVE", dest.name, dest.stat().st_size, "SHA256", digest(dest))
    if state["complete"]:
        with zipfile.ZipFile(target) as z:
            check_zip(z)


def restore(name, out, config, net, opt, ema, scaler):
    local = BASE / (name + ".zip")
    remote = DRIVE / name / local.name
    choices = [v for v in (local, remote, *BASE.glob(name + "_e[0-9][0-9].zip")) if v.is_file()]
    if not choices:
        return []
    matches = []
    for file in choices:
        with zipfile.ZipFile(file) as z:
            assert json.loads(z.read("config.json")) == config, (
                "Incompatible source, data or architecture"
            )
            matches.append((json.loads(z.read("state.json"))["epoch"], file))
    path = max(matches, key=lambda t: t[0])[1]
    with zipfile.ZipFile(path) as z:
        check_zip(z)
        z.extractall(out)
    state = json.loads((out / "state.json").read_text())
    h = json.loads((out / "history.json").read_text())
    saved = load_pt(out / "resume.pt")
    assert saved["name"] == name and saved["epoch"] == state["epoch"] == len(h)
    assert saved["config"] == config
    hydrate(saved, net, opt, ema, scaler)
    print("RESTORED", name, len(h), path.name)
    if state["complete"]:
        if path != local:
            shutil.copyfile(path, local)
        print("Already complete, preserved", state)
        return None
    return h


def lr_at(step, steps, cfg):
    peak = cfg["lr"]
    if step < steps:
        return peak * (0.05 + 0.95 * step / max(1, steps - 1))
    frac = (step - steps) / max(1, steps * (cfg["epochs"] - 1) - 1)
    return peak * (0.05 + 0.95 * (1 + math.cos(math.pi * frac)) / 2)


def train(name):
    arch = name.split("_")[0]
    cfg = P[arch]
    run = RUNS[name]
    assert run["seed"] == SEED and run["validation"] == "val_public.txt"
    key = "train_" + name.split("_")[1].lower()
    assert run["train"] == key + ".txt"
    trainfiles = lists[key]
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    net, opt, ema, scaler, ident = build(arch)
    checks = json.loads(Path("preflight.json").read_text())
    assert (
        ident == checks["states"][arch]
        and checks["code"] == digest(__file__)
        and checks["protocol"] == digest(REPO / "protocol.json")
    )
    config = dict(
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        name=name,
        source=digest(__file__),
        protocol=P,
        identity=ident,
        n_train=len(trainfiles),
        data_sha256={k: digest(DATA / k) for k in ["images.csv", "boxes_xyxy.csv"]},
        split_sha256={k: digest(DATA / (k + ".txt")) for k in [key, "val_public", "val_markov"]},
    )
    h = restore(name, out, config, net, opt, ema, scaler)
    if h is None:
        return
    if not h:
        assert not (out / "state.json").exists(), "Unarchived progress exists"
    save_json(out / "config.json", config)
    save_json(out / f"environment_e{len(h):02}.json", info())
    (out / "requirements.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "list", "--format=freeze"], text=True)
    )

    def log(*args):
        line = stamp() + " " + " ".join(map(str, args))
        print(line, flush=True)
        with (out / "run.log").open("a") as f:
            print(line, file=f)

    log(
        "START",
        name,
        ident,
        "train",
        len(trainfiles),
        "batch",
        cfg["batch"],
        "GPU",
        torch.cuda.get_device_name(),
    )
    vals = {
        key: (loader(lists["val_" + key], cfg["batch"]), ground(lists["val_" + key]))
        for key in ["public", "markov"]
    }
    best = max([r["public_map50"] for r in h], default=-1)
    best_ep = next((r["epoch"] for r in h if r["public_map50"] == best), 0)
    for epoch in range(len(h) + 1, cfg["epochs"] + 1):
        t0 = time.monotonic()
        reset(SEED + epoch)
        net.train()
        torch.cuda.reset_peak_memory_stats()
        batches = loader(trainfiles, cfg["batch"], epoch)
        sums = defaultdict(float)
        seen = skips = 0
        lr_hist = []
        for j, batch in enumerate(batches):
            lr = lr_at((epoch - 1) * len(batches) + j, len(batches), cfg)
            metrics, skip = train_step(arch, net, opt, ema, scaler, batch, lr)
            n = len(batch[0])
            seen += n
            skips += int(skip)
            lr_hist.append((epoch, j + 1, lr, int(skip)))
            for k, v in metrics.items():
                sums[k] += n * v
            if j == 0 and epoch == 1 or (j + 1) % max(1, len(batches) // 2) == 0:
                log(
                    "train",
                    epoch,
                    j + 1,
                    "/",
                    len(batches),
                    "loss",
                    round(sums["loss"] / seen, 5),
                    "lr",
                    round(lr, 7),
                    "skipped",
                    skips,
                    "sec",
                    round(time.monotonic() - t0, 1),
                )
        assert seen == len(trainfiles) and skips <= max(4, len(batches) * 0.05)
        res = dict(
            epoch=epoch,
            **{k: v / seen for k, v in sums.items()},
            lr_start=lr_hist[0][2],
            lr_end=lr,
            skipped=skips,
        )
        ev = ema.ema if ema else net
        for split, (val, gt) in vals.items():
            metrics = validate(arch, ev, val, gt)
            res.update({split + "_" + k: v for k, v in metrics.items()})
        res.update(
            seconds=time.monotonic() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2**30
        )
        h.append(res)
        # Strict greater-than ensures the first winner survives ties.
        if res["public_map50"] > best:
            best = res["public_map50"]
            best_ep = epoch
            save_pt(
                out / "best.pt",
                dict(
                    name=name, epoch=epoch, model=ev.state_dict(), public_map50=best, config=config
                ),
            )
        done = epoch == cfg["epochs"] or (
            epoch >= cfg["min_epochs"] and epoch - best_ep >= cfg["patience"]
        )
        state = dict(
            name=name,
            epoch=epoch,
            best_epoch=best_ep,
            best_public_map50=best,
            selected=h[best_ep - 1],
            complete=done,
            stop=("max_epochs" if epoch == cfg["epochs"] else "patience") if done else "running",
            gpu=torch.cuda.get_device_name(),
            training_validation_seconds=sum(r["seconds"] for r in h),
            timestamp=stamp(),
            heldout_inference=False,
        )
        save_pt(out / "last.pt", dict(name=name, epoch=epoch, model=ev.state_dict(), config=config))
        save_pt(
            out / "resume.pt",
            dict(name=name, epoch=epoch, config=config, **snapshots(net, opt, ema, scaler)),
        )
        save_json(out / "history.json", h)
        save_json(out / "state.json", state)
        with (out / "metrics.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=h[0].keys())
            writer.writeheader()
            writer.writerows(h)
        with (out / "learning_rates.csv").open("a" if epoch > 1 else "w") as f:
            writer = csv.writer(f)
            if epoch == 1:
                writer.writerow(["epoch", "batch", "lr", "skipped"])
            writer.writerows(lr_hist)
        chart(out, h)
        log(
            "EPOCH",
            epoch,
            "loss %.5f public %.6f (body %.5f head %.5f) markov %.6f best %.6f @%d %.1fs"
            % (
                res["loss"],
                res["public_map50"],
                res["public_body_AP50"],
                res["public_head_AP50"],
                res["markov_map50"],
                best,
                best_ep,
                res["seconds"],
            ),
        )
        if done:
            log(
                "COMPLETE",
                state["stop"],
                "elapsed train + validation",
                round(state["training_validation_seconds"], 1),
            )
        publish(out, state)
        if done:
            break


def summary():
    results = {}
    ids = {}
    for name in RUNS:
        with zipfile.ZipFile(BASE / (name + ".zip")) as z:
            check_zip(z)
            cfg = json.loads(z.read("config.json"))
            h = json.loads(z.read("history.json"))
            st = json.loads(z.read("state.json"))
            expected = digest(__file__)
            assert (
                cfg["source"] == expected
                and cfg["protocol"] == P
                and hashlib.sha256(z.read("train.py")).hexdigest() == expected
            )
            assert st["complete"] and not st["heldout_inference"] and st["epoch"] == len(h)
            winner = max(h, key=lambda r: r["public_map50"])
            assert winner == st["selected"]
            for fn in ["best", "last", "resume"]:
                ck = torch.load(
                    io.BytesIO(z.read(fn + ".pt")), map_location="cpu", weights_only=True
                )
                assert ck["epoch"] == (winner["epoch"] if fn == "best" else len(h))
                assert ck["name"] == name and ck["config"] == cfg
                del ck
            arch = name.split("_")[0]
            assert ids.setdefault(arch, cfg["identity"]) == cfg["identity"]
            results[name] = dict(
                state=st, sha256=digest(BASE / (name + ".zip")), identity=cfg["identity"]
            )
            print(
                name,
                "best",
                st["best_epoch"],
                "of",
                len(h),
                "AP50 public",
                round(winner["public_map50"], 6),
                "diagnostic",
                round(winner["markov_map50"], 6),
            )
    save_json(BASE / "Phase6_Summary.json", results)
    print("PASS: four archives, matching pair initializations, earliest maxima, no test inference.")


if __name__ == "__main__":
    job = sys.argv[1]
    if job == "preflight":
        preflight()
    elif job == "summary":
        summary()
    else:
        assert job in RUNS
        train(job)
