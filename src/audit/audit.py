"""Local staging and QC utility. Receives two unmodified Roboflow YOLOv8 zip exports.
"""

import csv
import hashlib
import json
import math
import random
import shutil
import stat
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from pathlib import PurePosixPath as P

import imagehash
import matplotlib
import numpy as np
import yaml
from overlap import pair_check
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("body", "head")
SPLITS = ("train", "valid", "test")
COLORS = ("#167989", "#C34832")
TOL = 1e-5


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def catalog(root):
    with (root / "02_Data/manifests/sources.csv").open() as f:
        return {r["source"]: r for r in csv.DictReader(f)}


def unpack(src, dest, meta):
    with zipfile.ZipFile(src) as archive:
        members = archive.infolist()
        seen = set()
        if sum(m.file_size for m in members) > 8_000_000_000:
            raise ValueError("Archive too large")
        for m in members:
            p = P(m.filename)
            if (
                ".." in p.parts
                or p.is_absolute()
                or "\\" in m.filename
                or stat.S_ISLNK(m.external_attr >> 16)
                or m.flag_bits & 1
            ):
                raise ValueError("Unexpected archive entry")
            if m.is_dir() or "__MACOSX" in p.parts:
                continue
            if m.file_size > 64_000_000 or str(p).casefold() in seen:
                raise ValueError("Large or duplicate path")
            seen.add(str(p).casefold())
            path = dest.joinpath(*p.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(m) as f, path.open("xb") as fo:
                shutil.copyfileobj(f, fo)
    files = list(dest.rglob("data.yaml"))
    if len(files) != 1:
        raise ValueError("Expected a single YOLOv8 data.yaml")
    info = yaml.safe_load(files[0].read_text())
    rf = info.get("roboflow", {})
    for k in ("project", "workspace", "version"):
        if k in rf and str(rf[k]).casefold() != meta[k].casefold():
            raise ValueError(f"Wrong archive, {k} = {rf[k]}")
    names = info["names"]
    names = (
        dict(enumerate(names)) if isinstance(names, list) else {int(i): v for i, v in names.items()}
    )
    m = {i: str(v).strip().casefold() for i, v in names.items()}
    if set(m) != {0, 1} or set(m.values()) != set(NAMES) or int(info.get("nc", 2)) != 2:
        raise ValueError(f"Check class meanings manually: {m}")
    return files[0].parent, {i: NAMES.index(v) for i, v in m.items()}, names


def parse(labels, mapping):
    if not labels.is_file():
        return [], "missing_label", []
    boxes = []
    notes = []
    try:
        lines = labels.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeError:
        return [], "label_encoding", []
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            cls, x, y, w, h = map(float, line.split())
            if cls not in mapping:
                raise ValueError("class_id")
            if not all(math.isfinite(a) for a in (x, y, w, h)):
                raise ValueError("non_finite")
            if w <= 0 or h <= 0:
                raise ValueError("non_positive")
            a, b, c, d = x - w / 2, y - h / 2, x + w / 2, y + h / 2
            if min(a, b) < -TOL or max(c, d) > 1 + TOL:
                raise ValueError("out_of_image")
            aa, bb, cc, dd = max(0, a), max(0, b), min(1, c), min(1, d)
            if cc - aa < 1e-9 or dd - bb < 1e-9:
                raise ValueError("degenerate")
            if (aa, bb, cc, dd) != (a, b, c, d):
                notes.append("subpixel_clip")
            box = (mapping[int(cls)], (aa + cc) / 2, (bb + dd) / 2, cc - aa, dd - bb)
            if box in boxes:
                notes.append("repeated_box")
            else:
                boxes.append(box)
        except (ValueError, OverflowError) as e:
            return [], "invalid_label", [f"line {i} {str(e)[:70]}"]
    return boxes, "usable" if boxes else "empty_needs_review", notes


def scan(source, path, base, mapping):
    split = path.relative_to(base).parts[0]
    label = base / split / "labels" / path.relative_to(base / split / "images").with_suffix(".txt")
    b, status, notes = parse(label, mapping)
    r = dict(
        source=source,
        split=split,
        original=str(path.relative_to(base)),
        status=status,
        notes=" | ".join(notes),
        width=0,
        height=0,
        bytes_sha256=digest(path),
        decoded_sha256="",
        phash="",
        basename="",
        duplicate_of="",
        n_body=sum(t[0] == 0 for t in b),
        n_head=sum(t[0] == 1 for t in b),
    )
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            if im.getexif().get(274, 1) != 1:
                r["status"] = "check_orientation"
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            r["width"], r["height"] = rgb.size
            r["decoded_sha256"] = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            r["phash"] = str(imagehash.phash(rgb))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        r["status"] = "corrupt_image"
    return r, b, path


def fingerprint_match(items):
    groups = defaultdict(list)
    families = []
    for i, (r, _, _) in enumerate(items):
        if r["decoded_sha256"]:
            groups[r["decoded_sha256"]].append(i)
    for g in groups.values():
        ok = [i for i in g if items[i][0]["status"] == "usable"]
        if not ok:
            continue
        variants = {tuple(sorted(tuple(round(c, 7) for c in b) for b in items[i][1])) for i in ok}
        if len(variants) > 1 or any(items[i][0]["status"] == "empty_needs_review" for i in g):
            for i in ok:
                items[i][0]["status"] = "conflicting_copy"
            continue
        keep = max(ok, key=lambda i: SPLITS.index(items[i][0]["split"]))
        a = items[keep][0]
        for i in ok:
            r = items[i][0]
            if i != keep:
                r["status"] = "exact_copy"
                r["duplicate_of"] = a["source"] + "/" + a["original"]
        families.append(keep)
    # 64-bit pHash Hamming distance <= 4. Only flag candidates, never delete by pHash alone.
    codes = np.array([int(items[i][0]["phash"], 16) for i in families], dtype=np.uint64)
    near = []
    for j, i in enumerate(families):
        dist = np.bitwise_count(codes[:j] ^ codes[j])
        for k in np.flatnonzero(dist <= 4):
            a, b = items[i][0], items[families[k]][0]
            cross = a["split"] != b["split"]
            near.append(
                dict(
                    left=a["source"] + "/" + a["original"],
                    right=b["source"] + "/" + b["original"],
                    bits=int(dist[k]),
                    cross_split=cross,
                )
            )
            if cross:
                lower = min((a, b), key=lambda r: SPLITS.index(r["split"]))
                lower["status"] = "near_cross_split_review"
    return near


def export(items, output):
    for sp in SPLITS:
        for slot in ("labels", "images"):
            (output / sp / slot).mkdir(parents=True, exist_ok=True)
    boxes = []
    seen = set()
    for idx, (r, b, path) in enumerate(items):
        if r["status"] != "usable":
            continue
        assert r["decoded_sha256"] not in seen
        seen.add(r["decoded_sha256"])
        name = f"{r['source']}_{idx:06d}"
        r["basename"] = name
        folder = output / r["split"]
        image = folder / "images" / (name + path.suffix.lower())
        shutil.copyfile(path, image)
        labels = folder / "labels" / (name + ".txt")
        labels.write_text(
            "".join(str(cls) + " " + " ".join(f"{v:.12g}" for v in vals) + "\n" for cls, *vals in b)
        )
        W, H = r["width"], r["height"]
        for c, x, y, w, h in b:
            xyxy = (W * (x - w / 2), H * (y - h / 2), W * (x + w / 2), H * (y + h / 2))
            boxes.append(
                dict(
                    image=image.name,
                    source=r["source"],
                    split=r["split"],
                    label=NAMES[c],
                    yolo_id=c,
                    torchvision_id=c + 1,
                    xmin=max(0, xyxy[0]),
                    ymin=max(0, xyxy[1]),
                    xmax=min(W, xyxy[2]),
                    ymax=min(H, xyxy[3]),
                    area_fraction=w * h,
                    aspect_ratio=w * W / (h * H),
                )
            )
        restored, status, _ = parse(labels, {0: 0, 1: 1})
        assert status == "usable" and np.allclose(restored, b, atol=1e-9, rtol=0)
    if not boxes:
        raise ValueError("No validated annotations")
    table(output / "boxes_xyxy.csv", boxes)
    cfg = dict(
        train="train/images", val="valid/images", test="test/images", nc=2, names=list(NAMES)
    )
    (output / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return boxes


def plots(items, boxes, folder, fixture):
    folder.mkdir(parents=True, exist_ok=True)
    title = "SYNTHETIC TEST ONLY" if fixture else "VALORANT  /  PUBLIC DATA  •  QC"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#BAC6CD",
            "text.color": "#142D40",
            "axes.labelcolor": "#142D40",
            "xtick.color": "#425D6B",
            "ytick.color": "#425D6B",
        }
    )

    def save(fig, k, name, main):
        fig.suptitle(
            title + "     /     0" + str(k) + "     " + main,
            fontsize=13,
            fontweight="bold",
            x=0.05,
            ha="left",
        )
        fig.savefig(folder / f"{k:02d}_{name}.png", bbox_inches="tight", dpi=140)
        plt.close(fig)

    used = [x for x in items if x[0]["status"] == "usable"]
    rng = random.Random(42)
    bysource = sorted({r["source"] for r, _, _ in items})
    samples = []
    for src in bysource:
        pool = [x for x in used if x[0]["source"] == src and x[0]["split"] == "train"]
        rng.shuffle(pool)
        samples += pool[:6]
    if not samples:
        raise ValueError("No train sample to inspect")
    fig, axes = plt.subplots(
        math.ceil(len(samples) / 4),
        4,
        figsize=(13, 3.45 * math.ceil(len(samples) / 4)),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (r, b, path) in zip(axes.flat, samples):
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        for c, x, y, w, h in b:
            ax.add_patch(
                Rectangle(
                    ((x - w / 2) * r["width"], (y - h / 2) * r["height"]),
                    w * r["width"],
                    h * r["height"],
                    fill=False,
                    edgecolor=("#44f2e6", "#ffc343")[c],
                    lw=1.15,
                )
            )
        ax.set_title(r["basename"], fontsize=9)
    save(fig, 1, "samples", "Training annotations   ·   turquoise body / gold head")
    for k, v, vals, group, labels in [
        (
            2,
            "source",
            [[sum(x[0]["source"] == s for x in part) for s in bysource] for part in (items, used)],
            ["Original", "Kept"],
            bysource,
        ),
        (
            3,
            "classes",
            [
                [sum(b["label"] == n and b["source"] == s for b in boxes) for n in NAMES]
                for s in bysource
            ],
            bysource,
            NAMES,
        ),
    ]:
        fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
        for i, y in enumerate(vals):
            bars = ax.bar(
                np.arange(len(labels)) + (i - 0.5) * 0.33,
                y,
                width=0.32,
                color=COLORS[i],
                label=group[i],
            )
            ax.bar_label(bars, padding=4)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel("Images" if k == 2 else "Annotations")
        ax.set_ylim(0, max(1, np.max(vals) * 1.32))
        ax.legend(frameon=False, ncol=2, loc="upper right")
        save(fig, k, v, "Images by source" if k == 2 else "Retained boxes by class")
    for k, field, name in [
        (4, "area_fraction", "Box area / image area"),
        (5, "aspect_ratio", "Box width / height in pixels"),
    ]:
        fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
        values = np.array([b[field] for b in boxes])
        edges = np.geomspace(values.min() * 0.95, values.max() * 1.05, 36)
        for c, n in enumerate(NAMES):
            ax.hist(
                [b[field] for b in boxes if b["label"] == n],
                bins=edges,
                label=n,
                alpha=0.72,
                color=COLORS[c],
            )
        ax.set_xscale("log")
        ax.set_ylabel("Annotations")
        ax.set_xlabel(name + " (log scale)")
        ax.legend(frameon=False)
        save(fig, k, field, name)
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    cnt = Counter(len(b) for _, b, _ in used)
    ax.bar(list(cnt), list(cnt.values()), color=COLORS[0])
    ax.set_xlabel("Annotations per retained image (head and body counted separately)")
    ax.set_ylabel("Images")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    save(fig, 6, "objects", "Annotations per image")


def run(root=ROOT, fixture=False):
    root = Path(root).resolve()
    if fixture and root == ROOT:
        raise ValueError("Test data must be separate")
    meta = catalog(root)
    raw = root / "02_Data/public_raw"
    files = {key: raw / (key + ".zip") for key in meta}
    missing = [f.name for f in files.values() if not f.is_file()]
    if missing:
        raise FileNotFoundError("Missing official exports: " + ", ".join(missing))
    items = []
    unpaired = []
    info = {}
    with tempfile.TemporaryDirectory(dir=root / "local_audit") as d:
        w = Path(d)
        for src, f in files.items():
            base, mapping, names = unpack(f, w / src, meta[src])
            info[src] = dict(
                archive=f.name,
                sha256=digest(f),
                original_names=names,
                source_to_yolo=mapping,
                counts={},
            )
            for sp in SPLITS:
                images = sorted(
                    p
                    for p in (base / sp / "images").rglob("*")
                    if p.is_file()
                    and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
                )
                info[src]["counts"][sp] = len(images)
                if not fixture and len(images) != int(meta[src][sp]):
                    raise ValueError(
                        f"Check source {src} {sp} count {len(images)} vs {meta[src][sp]} before merging"
                    )
                if len({p.stem for p in images}) != len(images):
                    raise ValueError("Ambiguous file stems")
                need = {p.relative_to(base / sp / "images").with_suffix(".txt") for p in images}
                labroot = base / sp / "labels"
                for p in labroot.rglob("*.txt"):
                    if p.relative_to(labroot) not in need:
                        unpaired.append(dict(source=src, orphan=str(p.relative_to(base))))
                items.extend(scan(src, p, base, mapping) for p in images)
        matches = pair_check(items)
        near = fingerprint_match(items)
        dest = w / "clean"
        boxes = export(items, dest)
        result = w / "run"
        result.mkdir()
        table(result / "manifest.csv", [r for r, _, _ in items])
        table(
            result / "source_overlap.csv",
            matches,
            [
                "frame",
                "gea",
                "qadoor",
                "cross_split",
                "gray_corr_64",
                "max_xywh_diff_px",
                "preferred_before_similarity_check",
            ],
        )
        table(
            result / "held.csv",
            [r for r, _, _ in items if r["status"] != "usable"],
            list(items[0][0]),
        )
        table(result / "orphan_labels.csv", unpaired, ["source", "orphan"])
        table(result / "similarity_review.csv", near, ["left", "right", "bits", "cross_split"])
        rows = []
        for src in [*meta, "combined"]:
            sel = [r for r, _, _ in items if src == "combined" or r["source"] == src]
            cnt = Counter(r["status"] for r in sel)
            used = [r for r in sel if r["status"] == "usable"]
            row = {
                "source": src,
                "original": len(sel),
                "kept": len(used),
                "held_or_duplicate": len(sel) - len(used),
            }
            row.update({sp: sum(r["split"] == sp for r in used) for sp in SPLITS})
            row.update({n: sum(r["n_" + n] for r in used) for n in NAMES})
            row.update({k: cnt[k] for k in sorted({r["status"] for r, _, _ in items} - {"usable"})})
            rows.append(row)
        table(result / "summary.csv", rows)
        plots(items, boxes, result / "figures", fixture)
        (result / "audit.json").write_text(
            json.dumps(
                dict(
                    synthetic=fixture,
                    sources=info,
                    summary=rows,
                    near_pairs=len(near),
                    near_cross_split=sum(p["cross_split"] for p in near),
                    orphans=len(unpaired),
                    box_count=len(boxes),
                    shared_frame_ids=len(matches),
                    shared_cross_split=sum(m["cross_split"] for m in matches),
                    split_rule="One verified VDG source copy per frame. Prefer qadoor when valid. Test > valid > train for exact and near matches across splits.",
                    caution="pHash <= 4 is a candidate screen only. Review empty labels, near pairs and semantic consistency.",
                ),
                indent=2,
            )
        )
        out = root / "02_Data/public_cleaned"
        report = root / "05_Results/public_audit"
        if (out.exists() and any(out.iterdir())) or report.exists():
            raise FileExistsError(
                "Existing audit preserved. Use a fresh working copy for another run."
            )
        if out.exists():
            out.rmdir()
        report.parent.mkdir(parents=True, exist_ok=True)
        dest.rename(out)
        result.rename(report)
        return rows, info, near


if __name__ == "__main__":
    try:
        print(run()[0])
    except FileNotFoundError as e:
        raise SystemExit(str(e))
