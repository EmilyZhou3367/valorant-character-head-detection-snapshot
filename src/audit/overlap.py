"""Check a source-specific frame ID with actual pixels and labels before deduplication."""

import re
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def key(name):
    m = re.match(r"^(\d+vdg-)(?:_png)?(?:_jpg)?\.rf\.", name.split("/")[-1].lower())
    return m[1] if m else None


def norm(path):
    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    a = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float64)
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-10)


def pair_check(items):
    ids = defaultdict(dict)
    for r, boxes, path in items:
        k = key(r["original"])
        if not k:
            continue
        if r["source"] in ids[k]:
            raise ValueError("Non-unique frame ID: " + k)
        ids[k][r["source"]] = (r, boxes, path)
    rows = []
    for k, group in sorted(ids.items()):
        if set(group) != {"gea_v2", "qadoor_v1"}:
            continue
        (a, u, p), (b, v, q) = group["gea_v2"], group["qadoor_v1"]
        corr = float((norm(p) * norm(q)).sum())
        if corr < 0.999 or (a["width"], a["height"]) != (b["width"], b["height"]):
            raise ValueError("Inspect frame ID collision " + k)
        delta = None
        if a["status"] == b["status"] == "usable":
            A, B = np.array(sorted(u)), np.array(sorted(v))
            if A.shape == B.shape and (A[:, 0] == B[:, 0]).all():
                cost = (
                    np.abs(A[:, None, :] - B[None, :, :])
                    * [10000, a["width"], a["height"], a["width"], a["height"]]
                ).max(axis=2)
                delta = float(cost[linear_sum_assignment(cost)].max())
            if delta is None or delta > 0.51:
                raise ValueError("Inspect differing boxes " + k)
            # qadoor preserves the more restrictive split for every cross-split pair in this export.
            assert ("train", "valid", "test").index(b["split"]) >= ("train", "valid", "test").index(
                a["split"]
            )
            a["status"] = "reencoded_copy"
            a["duplicate_of"] = b["source"] + "/" + b["original"]
            pick = b
        elif (
            a["status"] == "usable" and b["status"] == "invalid_label" and a["split"] == b["split"]
        ):
            pick = a
        else:
            raise ValueError("Inspect labels for " + k)
        rows.append(
            dict(
                frame=k,
                gea=a["original"],
                qadoor=b["original"],
                cross_split=a["split"] != b["split"],
                gray_corr_64=corr,
                max_xywh_diff_px=delta,
                preferred_before_similarity_check=pick["source"],
            )
        )
    return rows
