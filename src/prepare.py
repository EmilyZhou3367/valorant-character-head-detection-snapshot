"""Rebuild the final views from licensed exports, reviewed boxes and pinned MP4s."""

import csv
import gzip
import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import imagehash
import requests
from PIL import Image

from shared7 import (
    META,
    REPO,
    B,
    D,
    W,
    check_bundle,
    csvread,
    metadata,
    read,
    save,
    sha,
)

PACKS = {
    "57477c6e47e8fcdc290e687e7caa572685cbf87059ed3d5dd10b746595be6f85",
    "ff6e0b4dfd860dd2405af85c239c07c22eb243979c9577d84077bd193077a7b7",
}


def recordings(groups="ABCDEFGH"):
    """A local copy takes precedence. Never write back to the input folder."""
    paths = {}
    for r in csvread(META / "recordings.csv"):
        g = r["group"]
        if g not in groups:
            continue
        name = r["workflow_id"] + ".mp4"
        dest = B / name
        if not dest.is_file():
            dest = W / "media" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_file():
                tmp = dest.with_suffix(".partial")
                print("Downloading recording", g, flush=True)
                for attempt in range(3):
                    try:
                        with requests.get(r["mp4"], stream=True, timeout=(30, 180)) as response:
                            response.raise_for_status()
                            with tmp.open("wb") as f:
                                for chunk in response.iter_content(2**20):
                                    f.write(chunk)
                        if sha(tmp) != r["sha256"]:
                            raise IOError("Incomplete or changed recording " + g)
                        tmp.replace(dest)
                        break
                    except (OSError, requests.RequestException):
                        if attempt == 2:
                            raise
                        time.sleep(2**attempt)
        if dest.stat().st_size != int(r["bytes"]) or sha(dest) != r["sha256"]:
            raise ValueError("Recording mismatch " + g)
        paths[g] = dest
    assert set(paths) == set(groups)
    return paths


def public_audit(at, views, targets):
    """Reapply the original overlap screen and timestamp buffer in a clean workspace."""
    root = at / "audit"
    raw = root / "02_Data/public_raw"
    raw.mkdir(parents=True)
    (raw.parent / "manifests").mkdir()
    shutil.copyfile(META / "exports.csv", raw.parent / "manifests/sources.csv")
    for key in ["gea_v2", "qadoor_v1"]:
        p = B / (key + ".zip")
        if not p.is_file():
            raise FileNotFoundError(f"Provide the Roboflow YOLOv8 export at {p}")
        shutil.copyfile(p, raw / p.name)
    tools = root / "local_audit/tools"
    shutil.copytree(REPO / "src/audit", tools, ignore=shutil.ignore_patterns("__pycache__"))
    for script in ["self_test", "audit", "buffer", "verify_release"]:
        subprocess.run([sys.executable, "-Bu", str(tools / (script + ".py"))], cwd=root, check=True)
    clean = raw.parent / "public_cleaned"
    for key, folder in [("train", "train"), ("val", "valid"), ("test", "test")]:
        src = (clean / f"buffered_{folder}.txt").read_text().splitlines()
        assert {"public/" + Path(f).as_posix() for f in src} == set(views[key + "_public"]), (
            "Export changed, check dataset versions"
        )
    # Check every retained source box against the experimental annotations.
    rows = defaultdict(list)
    for r in csvread(clean / "boxes_xyxy.csv"):
        key = "public/" + r["split"] + "/images/" + r["image"]
        x, y, a, b = [float(r[k]) for k in ["xmin", "ymin", "xmax", "ymax"]]
        rows[key].append((int(r["yolo_id"]), [x, y, a - x, b - y]))
    for k in ("train_public", "val_public", "test_public"):
        for f in views[k]:
            src = rows[f]
            if f.endswith("/qadoor_v1_007454.jpg"):
                c, box = src.pop(2)
                assert c == 0 and abs(box[2] - 0.5) < 1e-6 and abs(box[3] - 1) < 1e-6
            assert len(src) == len(targets[f])
            for (c, b), ref in zip(src, targets[f]):
                assert (
                    c == ref["category_id"]
                    and max(abs(a - z) for a, z in zip(b, ref["bbox"])) < 1e-5
                )
    return clean


def write_frame(at, r, buf, targets):
    f = r["image"]
    p = at / f
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(buf)
    actual = sha(p)
    w, h = int(r["width"]), int(r["height"])
    with Image.open(p) as im:
        assert im.size == (w, h)
        if actual != r["image_sha256"]:
            if r["domain"] == "public":
                raise ValueError("Public pixels changed " + f)
            # Different FFmpeg/JPEG builds can change chroma rounding. Check visual identity too.
            distance = int(str(imagehash.phash(im)), 16) ^ int(r["phash"], 16)
            if distance.bit_count() > 4:
                raise ValueError("Decoded frame mismatch " + f)
        r["decoded_sha256"] = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
    r["reviewed_sha256"] = r["image_sha256"]
    r["image_sha256"] = actual
    lab = at / r["label_file"]
    lab.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in targets[f]:
        x, y, b, c = t["bbox"]
        values = ((x + b / 2) / w, (y + c / 2) / h, b / w, c / h)
        lines.append(str(t["category_id"]) + " " + " ".join(f"{q:.14g}" for q in values) + "\n")
    lab.write_text("".join(lines))
    r["label_sha256"] = sha(lab)


def rebuild(tmp):
    rows, targets, views = metadata()
    clean = public_audit(tmp, views, targets)
    stage = tmp / "phase5"
    for r in rows.values():
        if r["domain"] == "public":
            write_frame(
                stage, r, (clean / Path(r["image"]).relative_to("public")).read_bytes(), targets
            )
    for g, p in recordings().items():
        frames = {int(r["frame_index_zero"]): r for r in rows.values() if r["group"] == g}
        cap = cv2.VideoCapture(str(p), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - 30) < 0.001
        try:
            for n in range(max(frames) + 1):
                assert cap.grab()
                if n in frames:
                    ok, im = cap.retrieve()
                    assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC) - n * 1000 / 30) < 40
                    ok, encoded = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 96])
                    assert ok
                    write_frame(stage, frames[n], encoded.tobytes(), targets)
        finally:
            cap.release()
        print(g, len(frames), "reviewed frames restored", flush=True)
    with (stage / "images.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    diff = [r["id"] for r in rows.values() if r["image_sha256"] != r["reviewed_sha256"]]
    save(stage / "decode_differences.json", diff)
    print("Re-encoded JPEGs differing from the original bytes:", len(diff))
    (stage / "boxes_xyxy.csv").write_bytes(
        gzip.decompress((META / "boxes_xyxy.csv.gz").read_bytes())
    )
    for fn in ["experiments.json", "splits.csv"]:
        shutil.copyfile(META / fn, stage / fn)
    for key, files in views.items():
        (stage / (key + ".txt")).write_text("".join("./" + p + "\n" for p in files))
    for view in ["public", "combined"]:
        (stage / (view + ".yaml")).write_text(
            f"train: train_{view}.txt\nval: val_public.txt\ntest: test_markov.txt\nnc: 2\nnames: [body, head]\n"
        )
    (stage / "markov/data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\nnc: 2\nnames: [body, head]\n"
    )
    shutil.copytree(tmp / "audit/05_Results/public_audit", stage / "audit_public")
    return stage


def check(path):
    for name, h in read(META / "split_hashes.json").items():
        if sha(path / name) != h:
            raise ValueError("Unexpected data selection: " + name)
    from readers import check_train_readers, smoke, verify

    print("Views", verify(path))
    print("Reader checks", check_train_readers(path))
    smoke(path)


if __name__ == "__main__":
    check_bundle()
    if D.exists():
        check(D)
    else:
        with tempfile.TemporaryDirectory(dir=W) as temp:
            tmp = Path(temp)
            ready = B / "VALORANT_Phase5_Ready.zip"
            if ready.exists():
                if sha(ready) not in PACKS:
                    raise ValueError("Unrecognized Phase 5 package")
                with zipfile.ZipFile(ready) as z:
                    for f in z.namelist():
                        if f.startswith("phase5/") and Path(f).suffix in (
                            ".csv",
                            ".json",
                            ".txt",
                            ".yaml",
                            ".jpg",
                        ):
                            z.extract(f, tmp)
                stage = tmp / "phase5"
            else:
                stage = rebuild(tmp)
            check(stage)
            stage.rename(D)
    print("DATA CHECKS PASSED", D)
