"""Isolated test fixture. No game images or dataset results are used here."""

import csv
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from audit import ROOT, catalog, run, unpack


def grid(key):
    raw = np.random.default_rng(key).integers(20, 225, (12, 12, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(raw).resize((192, 192))).copy()


def pack(arr):
    f = io.BytesIO()
    Image.fromarray(arr).save(f, format="PNG")
    return f.getvalue()


with tempfile.TemporaryDirectory(dir=ROOT / "local_audit") as temp:
    root = Path(temp)
    (root / "local_audit").mkdir()
    raw = root / "02_Data/public_raw"
    raw.mkdir(parents=True)
    shutil.copytree(ROOT / "02_Data/manifests", root / "02_Data/manifests")
    body = "0 .5 .5 .5 .8\n"
    head = "1 .5 .25 .15 .18\n"
    for i, src in enumerate(catalog(root)):
        with zipfile.ZipFile(raw / (src + ".zip"), "w") as z:
            names = ["Body", "Head"] if i == 0 else {0: "Head", 1: "Body"}
            z.writestr("export/data.yaml", yaml.safe_dump(dict(names=names, nc=2)))

            def add(split, f, a, b):
                z.writestr(
                    "export/" + split + "/images/" + f + ".png", pack(a) if type(a) != bytes else a
                )
                if b is not None:
                    z.writestr("export/" + split + "/labels/" + f + ".txt", b)

            lab = body + head if i == 0 else "1 .5 .5 .5 .8\n0 .5 .25 .15 .18\n"
            for sp, seed in [("train", 1), ("valid", 2), ("test", 3)]:
                add(sp, sp, grid(seed + i * 20), lab)
            if i == 0:
                add("train", "broken", b"broken", body)
                add("train", "empty", grid(5), "")
                add("train", "missing", grid(6), None)
                add("train", "bad_class", grid(7), "5 .5 .5 .4 .4")
                add("train", "bad_width", grid(8), "1 .5 .5 0 .5")
                add("train", "oob", grid(9), "1 .95 .95 .5 .5")
                add("train", "nan", grid(10), "1 nan .5 .3 .3")
                add("train", "conflict", grid(11), body)
                add("train", "copy", grid(23), lab)
                add("train", "near", grid(22) + 1, lab)
                add("train", "repeated", grid(14), body * 2)
                z.writestr("export/train/labels/orphan.txt", lab)
            else:
                add("valid", "conflict_2", grid(11), body)
    rows, info, near = run(root, fixture=True)
    agg = rows[-1]
    print("SYNTHETIC FIXTURE ONLY", agg, flush=True)
    assert agg["original"] == 18 and agg["kept"] == 7
    assert agg["invalid_label"] == 4 and agg["missing_label"] == 1 and agg["corrupt_image"] == 1
    assert (
        agg["empty_needs_review"] == 1
        and agg["conflicting_copy"] == 2
        and agg["near_cross_split_review"] == 1
        and agg["exact_copy"] == 1
    )
    assert info["qadoor_v1"]["source_to_yolo"] == {0: 1, 1: 0}
    assert (agg["body"], agg["head"]) == (7, 6) and len(near) == 1
    report = root / "05_Results/public_audit"
    assert json.loads((report / "audit.json").read_text())["orphans"] == 1
    assert len(list((report / "figures").glob("*.png"))) == 6
    with (root / "02_Data/public_cleaned/boxes_xyxy.csv").open() as f:
        boxes = list(csv.DictReader(f))
    assert len(boxes) == 13
    for b in boxes:
        assert int(b["torchvision_id"]) == int(b["yolo_id"]) + 1
        if b["label"] == "body":
            assert np.allclose(
                [float(b[k]) for k in ("xmin", "ymin", "xmax", "ymax")], [48, 19.2, 144, 172.8]
            )
    with zipfile.ZipFile(root / "bad.zip", "w") as z:
        z.writestr("../forbidden.txt", "x")
    try:
        unpack(root / "bad.zip", root / "check", {})
    except ValueError:
        pass
    else:
        raise AssertionError("Traversal accepted")
    from verify_release import verify

    verify(root, fixture=True)
    print(
        "PASS: archive paths, malformed labels, decode failures, duplicate conflicts, leakage screen, inverse mapping, xyxy, 6 charts. Temporary fixture removed at exit."
    )
