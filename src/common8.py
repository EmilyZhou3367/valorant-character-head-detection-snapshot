"""Offline video comparisons. No retraining, tracking or re-scoring."""

import cv2

from shared7 import META, NAMES, REPO, O, V, hashlib, read, sha

cv2.setNumThreads(0)
from prepare import recordings

media = recordings("GH")
ANCH = read(META / "scenes.json")
LOCK = read(V / "gate.json")
P = read(REPO / "protocol.json")
U = O / "segments"
U.mkdir(exist_ok=True)


def signature():
    return {
        "best": LOCK["best"],
        "scripts": {
            p: sha(REPO / "src" / p) for p in ["infer8.py", "common8.py", "model7.py", "shared7.py"]
        },
        "scenes": sha(META / "scenes.json"),
        "protocol": sha(REPO / "protocol.json"),
    }


# Each scene is centered on a reviewed frame. The crop is fixed throughout
# each cut, and identical for both panels. It is used for viewing only.
SC = {
    "G470": ("Close subject", 1000, 445),
    "H693": ("Overlapping figures", 856, 420),
    "G268": ("Translucent barrier", 1026, 530),
    "H81": ("Small, distant figures", 365, 515),
    "G540": ("Partial visibility", 1255, 396),
    "H334": ("Crowded scene", 1000, 443),
    "H165": ("Distant doorway", 960, 545),
    "H382": ("Empty reference frame", 930, 470),
    "G244": ("Small head behind a barrier", 985, 485),
    "H444": ("Heavy occlusion", 1230, 670),
}
yp, yc, fp, fc = NAMES
EDIT = [
    (
        "01_Original_vs_YOLO_Combined",
        "Original and predictions",
        [None, yc],
        ["G470", "H693", "G268", "H81"],
        150,
    ),
    (
        "02_YOLO_vs_FasterRCNN",
        "Comparing architectures",
        [yc, fc],
        ["G540", "H334", "H693", "G470"],
        150,
    ),
    (
        "03_YOLO_Public_vs_Combined",
        "Effect of the training data",
        [yp, yc],
        ["H81", "H165", "H382"],
        150,
    ),
    ("04_Failure_Cases", "Detection limits", [yp, yc, fp, fc], ["G244", "H382", "H444"], 120),
]
assert set(SC) == set(ANCH) == {a for _, _, _, q, _ in EDIT for a in q}


def video(g):
    return media[g]


def window(a):
    return range(int(ANCH[a]["frame_index_zero"]) - 60, int(ANCH[a]["frame_index_zero"]) + 90)


def frames(a, n=150):
    stream = cv2.VideoCapture(str(video(a[0])))
    assert stream.isOpened() and stream.set(cv2.CAP_PROP_POS_FRAMES, window(a)[0])
    try:
        for idx in window(a)[:n]:
            assert round(stream.get(cv2.CAP_PROP_POS_FRAMES)) == idx
            ok, im = stream.read()
            assert ok and im.shape == (1080, 1920, 3)
            yield idx, im
    finally:
        stream.release()


def visible(lst):
    return [x for x in lst if x["score"] >= P["pr_score"]]


def counts(lst):
    return [sum(d["category_id"] == i for d in visible(lst)) for i in (0, 1)]


def segment(a):
    return U / (a + ".json")


def fingerprint(im):
    return hashlib.sha256(im.data).hexdigest()


def filecode(i):
    return "%02d:%02d.%02d" % (i // 1800, i // 30 % 60, i % 30)
