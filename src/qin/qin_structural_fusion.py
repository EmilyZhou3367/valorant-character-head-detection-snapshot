"""Yutong Qin's post-hoc error diagnosis, cross-architecture WBF, and BodyGate.

Reads the public snapshot's ground-truth annotations and archived test
predictions (COCO xywh), verifies baseline parity with Tables 1 and 3, and
computes:
  1. TIDE-style error decomposition on Markov test (loc, dup, cls, bg, all-score recall).
  2. Anatomical body-head containment across train/valid/test and Stage-2 body proposal ceiling.
  3. Predeclared Weighted Boxes Fusion (Solovyev et al., 2021; equal weights, IoU 0.55)
     and zero-parameter Body-Context Head Gating (score_h' = score_h * (0.5 + 0.5 * sup_b)).
  4. Matched false-positive operating points (FP <= 47 and FP <= 26).
  5. Optional ICML-style 2-panel ablation figure (PDF).

No model weights are trained and no hyperparameters are tuned on test splits.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO = ROOT


def iou(a, b):
    width = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = width * height
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / max(union, 1e-20)


def containment(head, body):
    width = max(0.0, min(head[0] + head[2], body[0] + body[2]) - max(head[0], body[0]))
    height = max(0.0, min(head[1] + head[3], body[1] + body[3]) - max(head[1], body[1]))
    return (width * height) / max(head[2] * head[3], 1e-20)


def load_annotations(repo):
    images = list(csv.DictReader(gzip.open(repo / "data/images.csv.gz", "rt")))
    boxes = list(csv.DictReader(gzip.open(repo / "data/boxes_xyxy.csv.gz", "rt")))
    by_image = {}
    for box in boxes:
        by_image.setdefault(box["image"], []).append(box)
    return images, by_image


def load_split(images, by_image, domain, split, group=None):
    frames = []
    for row in images:
        if row["domain"] != domain or row["split"] != split:
            continue
        if group is not None and row["group"] != group:
            continue
        truth = []
        for box in by_image.get(row["image"], []):
            x1, y1, x2, y2 = (float(box[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
            truth.append({"category_id": int(box["yolo_id"]), "bbox": [x1, y1, x2 - x1, y2 - y1]})
        frames.append(
            {
                "id": row["id"],
                "group": row["group"],
                "width": int(row["width"]),
                "height": int(row["height"]),
                "gt": truth,
            }
        )
    return frames


def load_predictions(repo, domain_title, model_name):
    path = repo / "reference/predictions" / f"{domain_title}_{model_name}.json.gz"
    return json.load(gzip.open(path, "rt"))


def coco_ap50(frames, predictions, category, max_dets=100):
    """Standard COCO 101-point interpolated AP at IoU 0.50."""
    all_dets = []
    gt_by_image = {}
    n_gt = 0
    for frame in frames:
        gts = [g["bbox"] for g in frame["gt"] if g["category_id"] == category]
        gt_by_image[frame["id"]] = gts
        n_gt += len(gts)
        dts = [d for d in predictions[frame["id"]] if d["category_id"] == category]
        dts = sorted(dts, key=lambda item: -item["score"])[:max_dets]
        for det in dts:
            all_dets.append((det["score"], frame["id"], det["bbox"]))
    if n_gt == 0:
        return 0.0
    all_dets.sort(key=lambda item: -item[0])
    used = {fid: set() for fid in gt_by_image}
    tps, fps = [], []
    for _, fid, bbox in all_dets:
        best_i, best_ov = -1, 0.0
        for idx, gt_box in enumerate(gt_by_image[fid]):
            if idx in used[fid]:
                continue
            ov = iou(bbox, gt_box)
            if ov > best_ov:
                best_ov, best_i = ov, idx
        if best_ov >= 0.5:
            used[fid].add(best_i)
            tps.append(1)
            fps.append(0)
        else:
            tps.append(0)
            fps.append(1)
    ctp = cfp = 0
    precs, recs = [], []
    for tp_i, fp_i in zip(tps, fps):
        ctp += tp_i
        cfp += fp_i
        precs.append(ctp / (ctp + cfp))
        recs.append(ctp / n_gt)
    for idx in range(len(precs) - 2, -1, -1):
        if precs[idx] < precs[idx + 1]:
            precs[idx] = precs[idx + 1]
    ap = 0.0
    for step in range(101):
        target_r = step / 100.0
        prec = 0.0
        for pr, rc in zip(precs, recs):
            if rc >= target_r - 1e-12:
                prec = pr
                break
        ap += prec
    return ap / 101.0


def score_at_threshold(frames, predictions, threshold=0.25):
    tp = fp = fn = body_tp = head_tp = neg_frames_fp = neg_fp_boxes = 0
    for frame in frames:
        if not frame["gt"]:
            nf = sum(1 for d in predictions[frame["id"]] if d["score"] >= threshold)
            neg_fp_boxes += nf
            if nf > 0:
                neg_frames_fp += 1
        for category in (0, 1):
            gts = [g["bbox"] for g in frame["gt"] if g["category_id"] == category]
            dts = sorted(
                [
                    d
                    for d in predictions[frame["id"]]
                    if d["category_id"] == category and d["score"] >= threshold
                ],
                key=lambda item: -item["score"],
            )
            used = set()
            hits = 0
            for det in dts:
                best_i, best_ov = -1, 0.0
                for idx, gt_box in enumerate(gts):
                    if idx in used:
                        continue
                    ov = iou(det["bbox"], gt_box)
                    if ov > best_ov:
                        best_ov, best_i = ov, idx
                if best_ov >= 0.5:
                    used.add(best_i)
                    hits += 1
                else:
                    fp += 1
            tp += hits
            fn += len(gts) - hits
            if category == 0:
                body_tp += hits
            else:
                head_tp += hits
    precision = 100.0 * tp / max(tp + fp, 1)
    recall = 100.0 * tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "body_tp": body_tp,
        "head_tp": head_tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "neg_frames_fp": neg_frames_fp,
        "neg_fp_boxes": neg_fp_boxes,
    }


def lowest_threshold_for_fp(frames, predictions, fp_limit):
    for step in range(250, 1001):
        thr = step / 1000.0
        stats = score_at_threshold(frames, predictions, thr)
        if stats["fp"] <= fp_limit:
            return thr, stats
    raise RuntimeError(f"No threshold achieved FP <= {fp_limit}")


def weighted_boxes_fusion(pred_a, pred_b, iou_thr=0.55):
    """Standard equal-weight two-model WBF (Solovyev et al., 2021)."""
    merged = {}
    for fid in pred_a:
        out = []
        for category in (0, 1):
            pool = [d for d in pred_a[fid] if d["category_id"] == category] + [
                d for d in pred_b[fid] if d["category_id"] == category
            ]
            pool.sort(key=lambda item: -item["score"])
            clusters = []
            for det in pool:
                best_i, best_ov = -1, 0.0
                for idx, (wbox, _, _) in enumerate(clusters):
                    ov = iou(det["bbox"], wbox)
                    if ov > best_ov:
                        best_ov, best_i = ov, idx
                if best_ov >= iou_thr:
                    wbox, sum_w, scores = clusters[best_i]
                    w = det["score"]
                    new_w = sum_w + w
                    new_box = [(wbox[k] * sum_w + det["bbox"][k] * w) / new_w for k in range(4)]
                    scores.append(w)
                    clusters[best_i] = (new_box, new_w, scores)
                else:
                    clusters.append((list(det["bbox"]), det["score"], [det["score"]]))
            for wbox, _, scores in clusters:
                out.append(
                    {
                        "category_id": category,
                        "bbox": wbox,
                        "score": min(sum(scores) / 2.0, 1.0),
                    }
                )
        merged[fid] = out
    return merged


def agreement_fusion(pred_a, pred_b, iou_thr=0.5):
    """Keep only boxes where both models overlap at >= iou_thr."""
    merged = {}
    for fid in pred_a:
        out = []
        for category in (0, 1):
            first = sorted(
                [d for d in pred_a[fid] if d["category_id"] == category],
                key=lambda item: -item["score"],
            )
            second = [d for d in pred_b[fid] if d["category_id"] == category]
            used = set()
            for det in first:
                best_i, best_ov = -1, 0.0
                for idx, other in enumerate(second):
                    if idx in used:
                        continue
                    ov = iou(det["bbox"], other["bbox"])
                    if ov > best_ov:
                        best_ov, best_i = ov, idx
                if best_ov < iou_thr:
                    continue
                used.add(best_i)
                other = second[best_i]
                denom = det["score"] + other["score"]
                box = [
                    (det["score"] * det["bbox"][k] + other["score"] * other["bbox"][k]) / denom
                    for k in range(4)
                ]
                out.append(
                    {
                        "category_id": category,
                        "bbox": box,
                        "score": 0.5 * (det["score"] + other["score"]),
                    }
                )
        merged[fid] = out
    return merged


def body_context_gate(predictions, contain_thr=0.5):
    """Zero-parameter anatomical prior: rescale head score by best containing body."""
    gated = {}
    for fid, dets in predictions.items():
        bodies = [d for d in dets if d["category_id"] == 0]
        out = list(bodies)
        for det in dets:
            if det["category_id"] != 1:
                continue
            support = max(
                (b["score"] for b in bodies if containment(det["bbox"], b["bbox"]) >= contain_thr),
                default=0.0,
            )
            out.append(
                {
                    "category_id": 1,
                    "bbox": det["bbox"],
                    "score": det["score"] * (0.5 + 0.5 * support),
                }
            )
        gated[fid] = out
    return gated


def error_decomposition(frames, predictions, threshold=0.25):
    """TIDE-style breakdown of FPs and all-score recall per class."""
    rows = []
    for category, cname in ((0, "body"), (1, "head")):
        tp = fp_loc = fp_dup = fp_cls = fp_bg = 0
        tp_all_50 = tp_all_25 = n_gt = 0
        for frame in frames:
            gts_same = [g["bbox"] for g in frame["gt"] if g["category_id"] == category]
            gts_other = [g["bbox"] for g in frame["gt"] if g["category_id"] != category]
            n_gt += len(gts_same)
            dts_thr = sorted(
                [
                    d
                    for d in predictions[frame["id"]]
                    if d["category_id"] == category and d["score"] >= threshold
                ],
                key=lambda item: -item["score"],
            )
            used = set()
            for det in dts_thr:
                best_i, best_ov = -1, 0.0
                best_any = max((iou(det["bbox"], g) for g in gts_same), default=0.0)
                for idx, gt_box in enumerate(gts_same):
                    if idx in used:
                        continue
                    ov = iou(det["bbox"], gt_box)
                    if ov > best_ov:
                        best_ov, best_i = ov, idx
                if best_ov >= 0.5:
                    used.add(best_i)
                    tp += 1
                else:
                    best_other = max((iou(det["bbox"], g) for g in gts_other), default=0.0)
                    if best_any >= 0.5:
                        fp_dup += 1
                    elif best_any >= 0.1:
                        fp_loc += 1
                    elif best_other >= 0.1:
                        fp_cls += 1
                    else:
                        fp_bg += 1
            dts_all = sorted(
                [d for d in predictions[frame["id"]] if d["category_id"] == category],
                key=lambda item: -item["score"],
            )
            for iou_cut, is_50 in ((0.5, True), (0.25, False)):
                used_all = set()
                hits = 0
                for det in dts_all:
                    best_i, best_ov = -1, 0.0
                    for idx, gt_box in enumerate(gts_same):
                        if idx in used_all:
                            continue
                        ov = iou(det["bbox"], gt_box)
                        if ov > best_ov:
                            best_ov, best_i = ov, idx
                    if best_ov >= iou_cut:
                        used_all.add(best_i)
                        hits += 1
                if is_50:
                    tp_all_50 += hits
                else:
                    tp_all_25 += hits
        rows.append(
            {
                "class": cname,
                "gt": n_gt,
                "tp_025": tp,
                "fp_loc": fp_loc,
                "fp_dup": fp_dup,
                "fp_cls": fp_cls,
                "fp_bg": fp_bg,
                "all_score_tp_iou50": tp_all_50,
                "all_score_tp_iou25": tp_all_25,
            }
        )
    return rows


def body_containment_stats(images, by_image, mkv_test, py_c, pf_c, pw_c):
    rows = []
    for domain, split in (
        ("public", "train"),
        ("markov", "train"),
        ("markov", "valid"),
        ("markov", "test"),
    ):
        frames = load_split(images, by_image, domain, split)
        total = inside50 = inside80 = 0
        for frame in frames:
            bodies = [g["bbox"] for g in frame["gt"] if g["category_id"] == 0]
            heads = [g["bbox"] for g in frame["gt"] if g["category_id"] == 1]
            for head in heads:
                total += 1
                best_c = max((containment(head, b) for b in bodies), default=0.0)
                if best_c >= 0.5:
                    inside50 += 1
                if best_c >= 0.8:
                    inside80 += 1
        rows.append(
            {
                "subset": f"{domain}_{split}_gt_body",
                "heads": total,
                "covered_050": inside50,
                "covered_080": inside80,
                "coverage_050_pct": f"{100.0 * inside50 / max(total, 1):.2f}",
            }
        )
    for label, preds in (("Y/C_det_body@0.25", py_c), ("F/C_det_body@0.25", pf_c), ("WBF_det_body@0.25", pw_c)):
        total = inside50 = inside80 = 0
        for frame in mkv_test:
            bodies = [d["bbox"] for d in preds[frame["id"]] if d["category_id"] == 0 and d["score"] >= 0.25]
            heads = [g["bbox"] for g in frame["gt"] if g["category_id"] == 1]
            for head in heads:
                total += 1
                best_c = max((containment(head, b) for b in bodies), default=0.0)
                if best_c >= 0.5:
                    inside50 += 1
                if best_c >= 0.8:
                    inside80 += 1
        rows.append(
            {
                "subset": f"markov_test_{label}",
                "heads": total,
                "covered_050": inside50,
                "covered_080": inside80,
                "coverage_050_pct": f"{100.0 * inside50 / max(total, 1):.2f}",
            }
        )
    return rows


def render_figure(ablation_rows, fig_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # Compact two-panel ICML figure matching clean academic styling
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    lookup = {r["run"]: r for r in ablation_rows if r["domain"] == "Markov"}
    keys = ["Y / C", "F / C", "WBF", "WBF + BG"]
    labels = ["Y / C", "F / C", "WBF", "WBF + BG"]
    map_vals = [float(lookup[k]["mAP50"]) for k in keys]
    body_vals = [float(lookup[k]["body_AP50"]) for k in keys]
    head_vals = [float(lookup[k]["head_AP50"]) for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.35), dpi=300)

    # Panel A: Markov AP progression
    x = np.arange(len(keys))
    w = 0.26
    ax1.bar(x - w, body_vals, w, label="Body AP@50", color="#1b6ca8")
    ax1.bar(x, head_vals, w, label="Head AP@50", color="#d97706")
    ax1.bar(x + w, map_vals, w, label="mAP@50", color="#0f766e")
    for idx in range(len(keys)):
        ax1.text(x[idx], head_vals[idx] + 1.3, f"{head_vals[idx]:.1f}", ha="center", va="bottom", fontsize=6.9, color="#92400e")
        ax1.text(x[idx] + w, map_vals[idx] + 1.3, f"{map_vals[idx]:.2f}", ha="center", va="bottom", fontsize=6.8, color="#0f766e", fontweight="bold")
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("AP@50 (%)")
    ax1.set_ylim(0, 80)
    ax1.set_title("(a) Markov Test AP@50 Ablation")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left", ncol=3, columnspacing=0.75, handlelength=0.95)

    # Panel B: Head Recall vs Stage-2 Body-Containment Ceiling (45 Markov test heads)
    cats = ["Y/C\nHead@0.25", "F/C\nHead@0.25", "WBF+BG\nHead@0.25", "Y/C Body\nCovers Head", "F/C Body\nCovers Head", "GT Body\nCovers Head"]
    counts = [8, 7, 9, 27, 37, 45]
    pcts = [100.0 * c / 45.0 for c in counts]
    colors = ["#d97706", "#d97706", "#0f766e", "#60a5fa", "#1b6ca8", "#64748b"]
    y = np.arange(len(cats))
    ax2.barh(y, pcts, height=0.58, color=colors)
    for idx, (c, p) in enumerate(zip(counts, pcts)):
        ax2.text(p + 1.6, y[idx], f"{c}/45 ({p:.1f}%)", va="center", ha="left", fontsize=7.2)
    ax2.set_yticks(y, cats)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 122)
    ax2.set_xlabel("Share of 45 Markov Test Heads (%)")
    ax2.set_title("(b) Head Hits vs. Body-Box Coverage Ceiling")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout(pad=0.7)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "work/qin")
    parser.add_argument("--fig", type=Path, default=ROOT / "work/qin/11_qin_fusion.pdf")
    parser.add_argument("--no-fig", action="store_true")
    args = parser.parse_args()

    images, by_image = load_annotations(args.repo)
    mkv_all = load_split(images, by_image, "markov", "test")
    mkv_g = load_split(images, by_image, "markov", "test", "G")
    mkv_h = load_split(images, by_image, "markov", "test", "H")
    pub_all = load_split(images, by_image, "public", "test")

    py_p = load_predictions(args.repo, "Markov", "YOLO_Public")
    py_c = load_predictions(args.repo, "Markov", "YOLO_Combined")
    pf_p = load_predictions(args.repo, "Markov", "FasterRCNN_Public")
    pf_c = load_predictions(args.repo, "Markov", "FasterRCNN_Combined")

    ppy_c = load_predictions(args.repo, "Public", "YOLO_Combined")
    ppf_c = load_predictions(args.repo, "Public", "FasterRCNN_Combined")

    # Sanity assertions against archived paper numbers
    assert round(coco_ap50(mkv_all, py_c, 0) * 100, 2) == 53.26
    assert round(coco_ap50(mkv_all, py_c, 1) * 100, 2) == 13.02
    assert round(coco_ap50(mkv_all, pf_c, 1) * 100, 2) == 7.03
    c_yc = score_at_threshold(mkv_all, py_c, 0.25)
    c_fp = score_at_threshold(mkv_all, pf_p, 0.25)
    assert (c_yc["tp"], c_yc["fp"]) == (33, 26), c_yc
    assert (c_fp["tp"], c_fp["fp"]) == (29, 47), c_fp

    pw_p = weighted_boxes_fusion(py_p, pf_p)
    pw_c = weighted_boxes_fusion(py_c, pf_c)
    pw_c_bg = body_context_gate(pw_c)
    pa_c = agreement_fusion(py_c, pf_c)

    ppw_c = weighted_boxes_fusion(ppy_c, ppf_c)
    ppw_c_bg = body_context_gate(ppw_c)

    # 1. Ablation table across Markov (All, G, H) and Public
    ablation_rows = []
    specs = [
        ("Markov", mkv_all, "Y / P", py_p),
        ("Markov", mkv_all, "F / P", pf_p),
        ("Markov", mkv_all, "WBF (P)", pw_p),
        ("Markov", mkv_all, "WBF + BG (P)", body_context_gate(pw_p)),
        ("Markov", mkv_all, "Y / C", py_c),
        ("Markov", mkv_all, "Y / C + BG", body_context_gate(py_c)),
        ("Markov", mkv_all, "F / C", pf_c),
        ("Markov", mkv_all, "F / C + BG", body_context_gate(pf_c)),
        ("Markov", mkv_all, "Agree", pa_c),
        ("Markov", mkv_all, "WBF", pw_c),
        ("Markov", mkv_all, "WBF + BG", pw_c_bg),
        ("Markov_G", mkv_g, "Y / C", py_c),
        ("Markov_G", mkv_g, "F / C", pf_c),
        ("Markov_G", mkv_g, "WBF", pw_c),
        ("Markov_G", mkv_g, "WBF + BG", pw_c_bg),
        ("Markov_H", mkv_h, "Y / C", py_c),
        ("Markov_H", mkv_h, "F / C", pf_c),
        ("Markov_H", mkv_h, "WBF", pw_c),
        ("Markov_H", mkv_h, "WBF + BG", pw_c_bg),
        ("Public", pub_all, "Y / C", ppy_c),
        ("Public", pub_all, "Y / C + BG", body_context_gate(ppy_c)),
        ("Public", pub_all, "F / C", ppf_c),
        ("Public", pub_all, "F / C + BG", body_context_gate(ppf_c)),
        ("Public", pub_all, "WBF", ppw_c),
        ("Public", pub_all, "WBF + BG", ppw_c_bg),
    ]
    for domain, frames, label, preds in specs:
        b_ap = coco_ap50(frames, preds, 0) * 100.0
        h_ap = coco_ap50(frames, preds, 1) * 100.0
        m_ap = 0.5 * (b_ap + h_ap)
        st = score_at_threshold(frames, preds, 0.25)
        ablation_rows.append(
            {
                "domain": domain,
                "run": label,
                "body_AP50": f"{b_ap:.2f}",
                "head_AP50": f"{h_ap:.2f}",
                "mAP50": f"{m_ap:.2f}",
                "tp_025": st["tp"],
                "fp_025": st["fp"],
                "body_tp_025": st["body_tp"],
                "head_tp_025": st["head_tp"],
                "precision_025": f"{st['precision']:.2f}",
                "recall_025": f"{st['recall']:.2f}",
                "f1_025": f"{st['f1']:.2f}",
                "neg_frames_fp": st["neg_frames_fp"],
                "neg_fp_boxes": st["neg_fp_boxes"],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "qin_ablation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    # 2. Error decomposition
    err_rows = []
    for label, preds in (("Y / C", py_c), ("F / C", pf_c), ("WBF", pw_c), ("WBF + BG", pw_c_bg)):
        for item in error_decomposition(mkv_all, preds, 0.25):
            err_rows.append({"run": label, **item})
    with (args.out_dir / "qin_error_decomp.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(err_rows[0].keys()))
        writer.writeheader()
        writer.writerows(err_rows)

    # 3. Containment ceiling
    cont_rows = body_containment_stats(images, by_image, mkv_all, py_c, pf_c, pw_c)
    with (args.out_dir / "qin_containment.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cont_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cont_rows)

    # 4. Matched-FP operating points (extends earlier operating_points.csv)
    thr_fc_47, st_fc_47 = lowest_threshold_for_fp(mkv_all, pf_c, c_fp["fp"])
    thr_fc_26, st_fc_26 = lowest_threshold_for_fp(mkv_all, pf_c, c_yc["fp"])
    thr_wbg_26, st_wbg_26 = lowest_threshold_for_fp(mkv_all, pw_c_bg, c_yc["fp"])
    ops_rows = [
        ("F / P", 0.250, score_at_threshold(mkv_all, pf_p, 0.25)),
        ("F / C", 0.250, score_at_threshold(mkv_all, pf_c, 0.25)),
        ("F / C", thr_fc_47, st_fc_47),
        ("Y / C", 0.250, c_yc),
        ("F / C", thr_fc_26, st_fc_26),
        ("Agree", 0.250, score_at_threshold(mkv_all, pa_c, 0.25)),
        ("WBF + BG", 0.250, score_at_threshold(mkv_all, pw_c_bg, 0.25)),
        ("WBF + BG", thr_wbg_26, st_wbg_26),
    ]
    with (args.out_dir / "operating_points.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "score", "tp", "fp", "fn", "recall", "f1", "body_tp", "head_tp"])
        for label, thr, st in ops_rows:
            writer.writerow(
                [
                    label,
                    f"{thr:.3f}",
                    st["tp"],
                    st["fp"],
                    st["fn"],
                    f"{st['recall']:.2f}",
                    f"{st['f1']:.2f}",
                    st["body_tp"],
                    st["head_tp"],
                ]
            )

    if not args.no_fig:
        render_figure(ablation_rows, args.fig)

    print("=== Summary (Markov All) ===")
    for row in ablation_rows:
        if row["domain"] == "Markov" and row["run"] in ("Y / C", "F / C", "WBF", "WBF + BG"):
            print(
                f"{row['run']:10s} body={row['body_AP50']} head={row['head_AP50']} "
                f"mAP50={row['mAP50']} F1@0.25={row['f1_025']} (TP={row['tp_025']}, FP={row['fp_025']})"
            )
    print(f"WBF+BG @ FP<=26: thr={thr_wbg_26:.3f}, TP={st_wbg_26['tp']} ({st_wbg_26['body_tp']}B+{st_wbg_26['head_tp']}H), FP={st_wbg_26['fp']}, R={st_wbg_26['recall']:.2f}%")
    print("Wrote CSVs to", args.out_dir, "and figure to", args.fig)


if __name__ == "__main__":
    main()
