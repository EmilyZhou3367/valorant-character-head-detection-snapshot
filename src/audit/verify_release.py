"""Re-open actual output files and cross-check labels against both exported formats."""

import csv
import json
from collections import Counter, defaultdict

import yaml
from overlap import key
from PIL import Image

from audit import NAMES, ROOT, SPLITS, digest, parse


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(root=ROOT, fixture=False):
    out = root / "02_Data/public_cleaned"
    qa = root / "05_Results/public_audit"
    audit = json.loads((qa / "audit.json").read_text())
    assert audit["synthetic"] == fixture
    meta = audit["sources"]
    rows = read_csv(qa / "manifest.csv")
    assert len(rows) == sum(sum(v["counts"].values()) for v in meta.values())
    for name, m in meta.items():
        assert digest(root / "02_Data/public_raw" / m["archive"]) == m["sha256"]
        assert Counter(r["split"] for r in rows if r["source"] == name) == Counter(m["counts"])
    usable = {r["basename"]: r for r in rows if r["status"] == "usable"}
    assert (
        len(usable)
        == len(set(r["decoded_sha256"] for r in usable.values()))
        == audit["summary"][-1]["kept"]
    )
    assert list(NAMES) == yaml.safe_load((out / "data.yaml").read_text())["names"]
    boxes = defaultdict(list)
    for r in read_csv(out / "boxes_xyxy.csv"):
        boxes[r["image"]].append(r)
    assert len(boxes) == len(usable)
    {r["original"] for r in rows}
    n = 0
    peak = 0
    for split in SPLITS:
        imgs = list((out / split / "images").glob("*"))
        assert len(imgs) == sum(r["split"] == split for r in usable.values())
        assert {f.stem for f in imgs} == {f.stem for f in (out / split / "labels").glob("*.txt")}
        for f in imgs:
            meta = usable[f.stem]
            assert meta["split"] == split and digest(f) == meta["bytes_sha256"]
            W, H = int(meta["width"]), int(meta["height"])
            recs, status, _ = parse(out / split / "labels" / (f.stem + ".txt"), {0: 0, 1: 1})
            assert status == "usable"
            assert len(boxes[f.name]) == len(recs) == int(meta["n_body"]) + int(meta["n_head"])
            for (label, cx, cy, w, h), r in zip(recs, boxes[f.name]):
                assert (
                    r["label"] == NAMES[label]
                    and int(r["yolo_id"]) == label
                    and int(r["torchvision_id"]) == label + 1
                )
                assert r["source"] == meta["source"] and r["split"] == split
                x1, y1, x2, y2 = [float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
                assert 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H
                err = max(
                    abs(cx * W - (x1 + x2) / 2),
                    abs(cy * H - (y1 + y2) / 2),
                    abs(w * W - (x2 - x1)),
                    abs(h * H - (y2 - y1)),
                )
                assert err < 1e-5
                peak = max(peak, err)
                n += 1
    assert n == audit["box_count"]
    valid = {r["source"] + "/" + r["original"] for r in usable.values()}
    keys = [key(r["original"]) for r in usable.values() if key(r["original"])]
    assert len(keys) == len(set(keys))
    shared = read_csv(qa / "source_overlap.csv")
    assert len(shared) == audit["shared_frame_ids"]
    assert all(float(r["gray_corr_64"]) >= 0.999 for r in shared)
    # Recheck each remaining pair across splits independently of the candidate log.
    split_hashes = {
        sp: [int(r["phash"], 16) for r in usable.values() if r["split"] == sp] for sp in SPLITS
    }
    for i, sp in enumerate(SPLITS):
        for other in SPLITS[:i]:
            assert all(
                (x ^ y).bit_count() > 4 for x in split_hashes[sp] for y in split_hashes[other]
            )
    pairs = read_csv(qa / "similarity_review.csv")
    assert not any(
        p["cross_split"] == "True" and p["left"] in valid and p["right"] in valid for p in pairs
    )
    figures = list((qa / "figures").glob("*.png"))
    assert len(figures) == 6
    for p in figures:
        with Image.open(p) as im:
            im.verify()
    print(
        json.dumps(
            dict(
                fixture=fixture,
                images=len(usable),
                annotations=n,
                peak_error_px=peak,
                figures=len(figures),
                archive_hashes_match=True,
                exact_duplicates=0,
                repeated_vdg_ids=0,
                flagged_cross_split_pairs_remaining=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    verify()
