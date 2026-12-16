"""Diagnostics on frozen predictions. Precision is micro-averaged at 0.25."""

import matplotlib

from shared7 import (
    CLS,
    DOM,
    NAMES,
    C,
    F,
    M,
    O,
    T,
    V,
    annotations,
    both,
    coco,
    iou,
    np,
    predictions,
    ratios,
    read,
    save,
    sha,
)

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

colors = ["#36648B", "#008375", "#A74A28", "#7C4C99"]
labels = [
    "YOLOv8n · Public",
    "YOLOv8n · Combined",
    "Faster R-CNN · Public",
    "Faster R-CNN · Combined",
]
short = ["Y / P", "Y / C", "F / P", "F / C"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#172b3c",
        "axes.labelcolor": "#30435a",
        "axes.edgecolor": "#bdc8d0",
        "xtick.color": "#30435a",
        "ytick.color": "#30435a",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
    }
)


def match_one(f, ps, threshold=0.5):
    # Use original-order, same-class one-to-one matching. Resolve equal IoUs like COCO.
    used = set()
    records = []
    for j, p in sorted(enumerate(ps), key=lambda x: -x[1]["score"]):
        same = [
            (iou(g["bbox"], p["bbox"]), i)
            for i, g in enumerate(f["gt"])
            if g["category_id"] == p["category_id"]
        ]
        v, k = max(((s, i) for s, i in same if i not in used), default=(0.0, -1))
        closest, nearest = max(same, default=(0.0, -1))
        ok = v >= threshold
        if ok:
            used.add(k)
        tag = (
            "TP"
            if ok
            else (
                "duplicate"
                if closest >= threshold
                else "localization"
                if closest >= 0.1
                else "other FP"
            )
        )
        records.append(
            dict(
                pred_index=j,
                score=p["score"],
                category=CLS[p["category_id"]],
                bbox=p["bbox"],
                best_iou=closest,
                nearest_gt=nearest,
                match_iou=v if ok else 0.0,
                match_gt=k if ok else -1,
                status=tag,
                kept=p["score"] >= 0.25,
            )
        )
    return records


def independent(frames, preds, threshold=0.5):
    allr = []
    data = {}
    rows = []
    for f in frames:
        r = match_one(f, preds[f["id"]], threshold)
        data[f["id"]] = r
        allr += r
    for c, label in enumerate(CLS):
        ranked = sorted([r for r in allr if r["category"] == label], key=lambda x: -x["score"])
        n = sum(g["category_id"] == c for f in frames for g in f["gt"])
        assert n > 0
        tp = np.cumsum([r["status"] == "TP" for r in ranked], dtype=float)
        prec = tp / np.arange(1, len(tp) + 1)
        rec = tp / n
        # Stable confidence order. Independent right-side envelope on 101 recall levels.
        env = np.maximum.accumulate(prec[::-1])[::-1]
        q = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
        ap = np.append(env, 0.0)[q]
        operating = [r for r in ranked if r["kept"]]
        good = sum(r["status"] == "TP" for r in operating)
        rows.append(
            dict(
                AP50=float(ap.mean()),
                curve=ap.tolist(),
                **ratios(good, len(operating) - good, n - good),
            )
        )
    return rows, data


def iou_after_2px_shift(width, height):
    # At 6 px the shifted IoU is exactly 0.5. Subtracting box coordinates
    # can turn 6 into 5.999999999999972, which would incorrectly count as a miss.
    if abs(width - 6.0) <= 1e-12:
        return 0.5
    return iou([0, 0, width, height], [2, 0, width, height])


def stats():
    timings = read(T / "raw.json")
    speed = {(r["domain"], r["name"]): r for r in read(T / "summary.json")}
    before = (
        {(r["domain"], r["name"]): r for r in read(M / "original_metrics.json")}
        if O.name == "fresh"
        else {}
    )
    metrics = []
    groups = []
    curves = []
    data = []
    frame_info = []
    size_rows = []
    gt_rows = []
    errors = []
    gt_dist = []
    for domain in DOM:
        frames = annotations(domain)
        for f in frames:
            s = 416 / max(f["width"], f["height"])
            sx, sy = round(f["width"] * s) / f["width"], round(f["height"] * s) / f["height"]
            for q, b in enumerate(f["gt"]):
                x, y, w, h = b["bbox"]
                area = w * h * sx * sy
                size = "tiny" if area < 16**2 else ("small" if area < 32**2 else "larger")
                gt_rows.append(
                    dict(
                        domain=domain,
                        id=f["id"],
                        group=f["group"],
                        gt_index=q,
                        category=CLS[b["category_id"]],
                        area_original=w * h,
                        area416=area,
                        width416=w * sx,
                        height416=h * sy,
                        size=size,
                        iou_shift2=iou_after_2px_shift(w * sx, h * sy),
                    )
                )
        for m in NAMES:
            pred = predictions(domain, m)
            stats, pr = coco(frames, pred)
            recomputed, by_id = independent(frames, pred)
            assert all(
                abs(stats[cl + "_" + k] - recomputed[i][k]) < 1e-10
                for i, cl in enumerate(CLS)
                for k in ["AP50", "precision", "recall", "F1", "TP", "FP", "FN"]
            )
            assert all(
                np.allclose(recomputed[i]["curve"], pr[i], rtol=0, atol=1e-9) for i in range(2)
            )
            for k, v in stats.items() if before else []:
                q = before[(domain, m)][k]
                assert q == v or abs(q - v) < 1e-10
            assert abs((stats["body_AP50"] + stats["head_AP50"]) / 2 - stats["mAP50"]) < 1e-12
            for i, cl in enumerate(CLS):
                for r, p in zip(np.linspace(0, 1, 101), pr[i]):
                    curves.append(dict(domain=domain, name=m, category=cl, recall=r, precision=p))
            perf = speed[(domain, m)]
            row = dict(
                name=m,
                domain=domain,
                **stats,
                FPS=perf["end_to_end_fps"],
                detector_FPS=perf["detector_fps"],
            )
            metrics.append(row)
            print(
                domain,
                m,
                "AP50",
                round(row["mAP50"], 5),
                "FP",
                row["FP"],
                "FN",
                row["FN"],
                "FPS",
                round(row["FPS"], 2),
            )
            for f in frames:
                ident = f["id"]
                kept = [r for r in by_id[ident] if r["kept"]]
                hit = {r["match_gt"] for r in kept if r["status"] == "TP"}
                counts = {}
                missing = []
                for cat, cl in enumerate(CLS):
                    ng = sum(g["category_id"] == cat for g in f["gt"])
                    correct = sum(k["status"] == "TP" and k["category"] == cl for k in kept)
                    counts.update(
                        {
                            cl + "_TP": correct,
                            cl + "_FP": sum(k["category"] == cl for k in kept) - correct,
                            cl + "_FN": ng - correct,
                        }
                    )
                for j, g in enumerate(f["gt"]):
                    if j not in hit:
                        missing.append(j)
                    data.append(dict(name=m, domain=domain, id=ident, gt_index=j, matched=j in hit))
                frame_info.append(
                    dict(
                        name=m,
                        domain=domain,
                        id=ident,
                        group=f["group"],
                        timestamp=f["timestamp"],
                        source=f["source"],
                        workflow_id=f["workflow_id"],
                        GT=len(f["gt"]),
                        TP=len(hit),
                        FP=len(kept) - len(hit),
                        FN=len(missing),
                        missing=missing,
                        **counts,
                    )
                )
                for r in by_id[ident]:
                    errors.append(dict(domain=domain, name=m, id=ident, **r))
            for cl in CLS:
                for b in ["tiny", "small", "larger", "all"]:
                    gs = [
                        g
                        for g in gt_rows
                        if g["domain"] == domain
                        and g["category"] == cl
                        and (b == "all" or g["size"] == b)
                    ]
                    hits = {
                        (a["id"], a["gt_index"])
                        for a in data
                        if a["domain"] == domain and a["name"] == m and a["matched"]
                    }
                    correct = sum((g["id"], g["gt_index"]) in hits for g in gs)
                    size_rows.append(
                        dict(
                            name=m,
                            domain=domain,
                            category=cl,
                            size=b,
                            GT=len(gs),
                            hits=correct,
                            recall=correct / len(gs) if gs else None,
                        )
                    )
            if domain == "Markov":
                for g in "GH":
                    sub = [f for f in frames if f["group"] == g]
                    assert len(sub) == 50
                    a, _ = coco(sub, {f["id"]: pred[f["id"]] for f in sub})
                    groups.append(dict(name=m, group=g, **a))
    for d in DOM:
        for cl in CLS:
            members = [g for g in gt_rows if g["domain"] == d and g["category"] == cl]
            summary = dict(
                domain=d,
                category=cl,
                n=len(members),
                tiny=sum(g["size"] == "tiny" for g in members),
                small=sum(g["size"] == "small" for g in members),
                larger=sum(g["size"] == "larger" for g in members),
                fraction_2px_shift_below_IoU50=float(
                    np.mean([g["iou_shift2"] < 0.5 for g in members])
                ),
            )
            for k in ["area_original", "area416", "width416", "height416"]:
                summary.update(
                    {
                        k + "_" + q: float(np.percentile([g[k] for g in members], v))
                        for q, v in [("p25", 25), ("median", 50), ("p75", 75)]
                    }
                )
            gt_dist.append(summary)
    for fn, rows in [
        ("overall", metrics),
        ("by_recording", groups),
        ("pr_101", curves),
        ("size_recall", size_rows),
        ("targets", gt_rows),
        ("size_distribution", gt_dist),
        ("gt_matches", data),
        ("per_frame", frame_info),
        ("candidate_matches", errors),
    ]:
        both(M / fn, rows)
    per_round = []
    for d in DOM:
        for m in NAMES:
            for trial in (1, 2, 3):
                t = [
                    r
                    for r in timings
                    if r["domain"] == d and r["name"] == m and r["round"] == trial
                ]
                per_round.append(
                    dict(
                        domain=d,
                        name=m,
                        trial=trial,
                        n=len(t),
                        e2e_FPS=1000 / np.mean([r["end_to_end_ms"] for r in t]),
                        detector_FPS=1000 / np.mean([r["detector_ms"] for r in t]),
                    )
                )
    both(T / "per_round", per_round)
    save(
        V / "independent_AP.json",
        dict(
            verified=True,
            checks=len(metrics),
            tolerance=1e-9,
            source="Saved predictions at score floor 0.001",
            threshold=0.25,
        ),
    )


def tabledraw(key, title, rows, cols, note):
    raw = [{k: r[k] for k, _, _ in cols} for r in rows]
    both(C / key, raw)

    def fmt(v, kind):
        if v is None:
            return "—"
        if kind == "model":
            return "YOLOv8n" if v == "YOLO" else "Faster R-CNN"
        if kind == "name":
            return labels[NAMES.index(v)]
        if kind == "pc":
            return f"{v * 100:.2f}"
        if kind == "pp":
            return f"{v:+.2f}"
        if kind == "delta":
            return f"{v:+d}"
        if kind == "m":
            return f"{v / 1e6:.2f}"
        if kind == "ms":
            return f"{v:.2f}"
        return str(v)

    vals = [[fmt(r[k], typ) for k, caption, typ in cols] for r in rows]
    colw = [
        max([len(caption), *(len(r[i]) for r in vals)]) + 3.8
        for i, (_, caption, _) in enumerate(cols)
    ]
    colw = np.array(colw) / sum(colw)
    fig = plt.figure(figsize=(max(12, len(cols) * 1.38), 2.2 + 0.43 * len(rows)))
    ax = fig.add_axes([0.025, 0.17, 0.95, 0.67])
    ax.axis("off")
    fig.text(0.026, 0.90, title, fontsize=17, fontweight="bold", ha="left")
    t = ax.table(
        cellText=vals,
        colLabels=[v[1] for v in cols],
        colWidths=colw,
        bbox=[0, 0, 1, 1],
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    for (i, j), cell in t.get_celld().items():
        cell.set_linewidth(0.6)
        cell.set_edgecolor("white")
        cell.set_facecolor("#183949" if i == 0 else "#eef3f7" if i % 2 else "#fafbfc")
        if i == 0:
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif j == 0 and "name" in rows[i - 1]:
            cell.get_text().set_color(colors[NAMES.index(rows[i - 1]["name"])])
            cell.get_text().set_weight("bold")
    fig.text(0.026, 0.066, note, fontsize=10, color="#415366")
    export(fig, C / key)


def export(fig, base):
    for ext in ["png", "pdf"]:
        path = base.with_suffix("." + ext)
        fig.savefig(path, facecolor="white", dpi=250, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def tables():
    metrics = read(M / "overall.json")
    lookup = {(v["domain"], v["name"]): v for v in metrics}
    for d, key, title in [
        ("Markov", "T1_primary", "01    Held-out Markov recordings  /  100 frames"),
        ("Public", "T2_public", "02    Public test set  /  511 frames"),
    ]:
        rows = [
            {**r, "model": r["name"].split("_")[0], "train": r["name"].split("_")[1]}
            for r in metrics
            if r["domain"] == d
        ]
        tabledraw(
            key,
            title,
            rows,
            [
                ("model", "Model", "model"),
                ("train", "Training", ""),
                ("mAP50", "mAP50", "pc"),
                ("body_AP50", "Body AP50", "pc"),
                ("head_AP50", "Head AP50", "pc"),
                ("precision", "Precision", "pc"),
                ("recall", "Recall", "pc"),
                ("F1", "F1", "pc"),
                ("FPS", "FPS", "ms"),
            ],
            "Scores in %. Micro precision, recall and F1 at confidence 0.25. End-to-end FPS on the benchmark GPU, batch 1. CSV and JSON retain proportions.",
        )
    rows = [
        dict(
            name=r["name"],
            domain=r["domain"],
            category=c.title(),
            **{k: r[c + "_" + k] for k in ["AP50", "precision", "recall", "F1", "TP", "FP", "FN"]},
        )
        for r in metrics
        for c in CLS
    ]
    tabledraw(
        "T3_classes",
        "03    Class performance at IoU 0.50",
        rows,
        [
            ("name", "Detector and training", "name"),
            ("domain", "Test", ""),
            ("category", "Class", ""),
            ("AP50", "AP50", "pc"),
            ("precision", "Precision", "pc"),
            ("recall", "Recall", "pc"),
            ("F1", "F1", "pc"),
            ("TP", "TP", ""),
            ("FP", "FP", ""),
            ("FN", "FN", ""),
        ],
        "Scores in %. AP uses confidence-ranked detections. Precision, recall and counts use confidence ≥ 0.25.",
    )
    rows = []
    for d in DOM:
        for arch in ["YOLO", "FasterRCNN"]:
            a, b = lookup[d, arch + "_Public"], lookup[d, arch + "_Combined"]
            rows.append(
                dict(
                    model=arch,
                    domain=d,
                    **{
                        k + "_pp": 100 * (b[k] - a[k])
                        for k in ["mAP50", "body_AP50", "head_AP50", "precision", "recall", "F1"]
                    },
                    FP_change=b["FP"] - a["FP"],
                )
            )
    tabledraw(
        "T4_changes",
        "04    Combined minus Public training",
        rows,
        [
            ("model", "Model", "model"),
            ("domain", "Test", ""),
            ("mAP50_pp", "Δ mAP50", "pp"),
            ("body_AP50_pp", "Δ Body AP", "pp"),
            ("head_AP50_pp", "Δ Head AP", "pp"),
            ("precision_pp", "Δ Precision", "pp"),
            ("recall_pp", "Δ Recall", "pp"),
            ("F1_pp", "Δ F1", "pp"),
            ("FP_change", "Δ FP", "delta"),
        ],
        "Changes in percentage points, except Δ FP in detections. Positive Δ FP means more false alarms. Changes are descriptive.",
    )
    timing = {r["name"]: r for r in read(T / "summary.json") if r["domain"] == "All611"}
    params = read(V / "model_hashes.json")
    rows = [
        dict(
            name=m,
            params=params[m]["identity"]["params"],
            input_size="416 × 416",
            detector_ms=timing[m]["detector_mean_ms"],
            e2e_ms=timing[m]["end_to_end_mean_ms"],
            FPS=timing[m]["end_to_end_fps"],
            Markov=lookup["Markov", m]["mAP50"],
            Public=lookup["Public", m]["mAP50"],
        )
        for m in NAMES
    ]
    tabledraw(
        "T5_efficiency",
        "05    Accuracy and efficiency on the benchmark GPU",
        rows,
        [
            ("name", "Detector and training", "name"),
            ("params", "Params (M)", "m"),
            ("input_size", "Input", ""),
            ("detector_ms", "Detector ms", "ms"),
            ("e2e_ms", "E2E ms", "ms"),
            ("FPS", "E2E FPS", "ms"),
            ("Markov", "Markov AP", "pc"),
            ("Public", "Public AP", "pc"),
        ],
        "Mean time across 611 images × 3 passes. Batch 1, FP32. Both accuracy columns show mAP50 in % on separate test sets.",
    )
    neg = [r for r in metrics if r["domain"] == "Markov"]
    tabledraw(
        "T6_negatives",
        "06    False detections on 62 negative Markov frames",
        neg,
        [
            ("name", "Detector and training", "name"),
            ("negative_FP", "False detections", ""),
            ("negative_with_FP", "Affected frames", ""),
            ("negative_FP_rate", "Affected (%)", "pc"),
            ("FP_per_negative", "FP per frame", "ms"),
        ],
        "Confidence ≥ 0.25. The Public test set contains no empty frames. Negative-frame rates are undefined there.",
    )
    tabledraw(
        "T7_recordings",
        "07    Results by held-out recording",
        read(M / "by_recording.json"),
        [
            ("name", "Detector and training", "name"),
            ("group", "Group", ""),
            ("positive_images", "Positive", ""),
            ("mAP50", "mAP50", "pc"),
            ("body_AP50", "Body AP", "pc"),
            ("head_AP50", "Head AP", "pc"),
            ("precision", "Precision", "pc"),
            ("recall", "Recall", "pc"),
            ("negative_FP", "FP on empty", ""),
        ],
        "Scores in %. Each recording contributes 50 frames. Within-video dependence limits interpretation. Pooled AP cannot be obtained by averaging these rows.",
    )


def figures():
    metrics = read(M / "overall.json")
    rows = {(r["domain"], r["name"]): r for r in metrics}

    def arr(d, k):
        return [rows[d, m][k] for m in NAMES]

    title = {"Markov": "Markov  ·  primary", "Public": "Public  ·  secondary"}

    def start(heading, subtitle, cols=2, lines=1, width=12.2, height=5.6, legend=True):
        fig, axes = plt.subplots(lines, cols, figsize=(width, height), squeeze=False)
        fig.subplots_adjust(
            left=0.08,
            right=0.976,
            bottom=0.205 if legend else 0.155,
            top=0.755 if lines == 1 else 0.84,
            wspace=0.22,
            hspace=0.43,
        )
        fig.text(0.035, 0.942, heading, fontsize=17, fontweight="bold", ha="left")
        fig.text(
            0.036,
            0.887 if lines == 1 else 0.901,
            subtitle,
            fontsize=10.5,
            ha="left",
            color="#465d6c",
        )
        if legend:
            fig.legend(
                [Patch(facecolor=c) for c in colors],
                labels,
                ncol=4,
                frameon=False,
                loc="lower center",
                fontsize=10,
                bbox_to_anchor=(0.5, 0.014),
            )
        for ax in axes.flat:
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)
            ax.set_ylim(0, 1.06)
        return fig, list(axes.flat)

    def bars(ax, ds, keys, titles, lab="AP at IoU 0.50", pct=True):
        loc = np.arange(len(keys))
        for i, m in enumerate(NAMES):
            vals = [rows[d, m][k] for d, k in zip(ds, keys)]
            bar = ax.bar(loc + 0.196 * (i - 1.5), vals, 0.18, color=colors[i])
            ax.bar_label(bar, fmt="%.3f" if pct else "%d", padding=3, fontsize=9)
        ax.set_xticks(loc, titles)
        ax.set_ylabel(lab)

    fig, axs = start(
        "01    Test mAP at IoU 0.50",
        "Four frozen checkpoints. The dashed line marks the original target for held-out footage.",
        1,
    )
    bars(axs[0], DOM, ["mAP50"] * 2, [title[d] for d in DOM], "mAP@50")
    axs[0].hlines(0.7, -0.42, 0.42, ls="--", color="#25394a", lw=1.3)
    axs[0].text(-0.42, 0.735, "0.70", fontsize=9)
    export(fig, F / "01_map50")
    for j, keys, caps, label, head, file in [
        (
            2,
            ["body_AP50", "head_AP50"],
            ["Body", "Head"],
            "AP@50",
            "Detection by class",
            "02_body_head",
        ),
        (
            5,
            ["precision", "recall"],
            ["Precision", "Recall"],
            "Micro score",
            "Precision and recall",
            "05_precision_recall",
        ),
    ]:
        fig, axs = start(
            f"{j:02}    " + head,
            "COCO AP uses the full ranked candidate list."
            if j == 2
            else "Confidence ≥ 0.25 and IoU ≥ 0.50. Each image contributes its full set of detections.",
            width=14,
        )
        for ax, d in zip(axs, DOM):
            ax.set_title(title[d], loc="left")
            bars(ax, [d, d], keys, caps, label)
        export(fig, F / file)
    fig, axs = start(
        "03    Effect of adding 250 training frames",
        "Signed changes in percentage points. All changes are Combined minus Public within each architecture.",
    )
    for ax, d in zip(axs, DOM):
        ax.set_title(title[d], loc="left")
        mvals = read(C / "T4_changes.json")
        ax.axhline(0, c="#303d42", lw=1.0)
        for j, c in enumerate([1, 3]):
            r = next(q for q in mvals if q["domain"] == d and q["model"] == NAMES[c].split("_")[0])
            vals = [r[k + "_pp"] for k in ("mAP50", "body_AP50", "head_AP50")]
            for i, x in enumerate(vals):
                q = ax.bar(i + 0.34 * (j - 0.5), x, 0.31, color=colors[c])
                ax.bar_label(q, fmt="%+.2f", padding=3, fontsize=9)
        ax.set_ylim(
            min(
                [-2]
                + [
                    v
                    for row in mvals
                    for k, v in row.items()
                    if k in ["mAP50_pp", "body_AP50_pp", "head_AP50_pp"]
                ]
            )
            * 1.3,
            max(
                [2]
                + [
                    v
                    for row in mvals
                    for k, v in row.items()
                    if k in ["mAP50_pp", "body_AP50_pp", "head_AP50_pp"]
                ]
            )
            * 1.3,
        )
        ax.set_xticks([0, 1, 2], ["mAP50", "Body AP50", "Head AP50"])
        ax.set_ylabel("Change (pp)")
    fig.legends.clear()
    fig.legend(
        [Patch(facecolor=colors[i]) for i in [1, 3]],
        ["YOLOv8n", "Faster R-CNN"],
        ncol=2,
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
    )
    export(fig, F / "03_change")
    fig, axs = start(
        "04    Performance across test sources",
        "The two datasets differ in image quality, content, scale and negative-frame prevalence.",
        1,
    )
    ax = axs[0]
    for i, m in enumerate(NAMES):
        v = [rows[d, m]["mAP50"] for d in DOM]
        ax.plot(v, [i, i], lw=3, color=colors[i], alpha=0.75)
        for j, x in enumerate(v):
            ax.scatter(
                x,
                i,
                s=88,
                marker="o" if not j else "s",
                edgecolors=colors[i],
                facecolors="white" if not j else colors[i],
                lw=2,
                zorder=4,
            )
            ax.annotate(
                f"{x:.3f}",
                (x, i),
                xytext=(-11 if not j else 11, 0),
                textcoords="offset points",
                ha="right" if not j else "left",
                va="center",
                fontsize=10,
            )
    ax.set(xlim=(0, 1), ylim=(-0.5, 3.5), xlabel="mAP@50")
    ax.set_yticks(range(4), short)
    ax.invert_yaxis()
    ax.set_title("Open circles · Markov       Filled squares · Public", fontsize=10, loc="left")
    export(fig, F / "04_domains")
    curve = read(M / "pr_101.json")
    fig, axs = start(
        "06    Confidence-ranked precision and recall",
        "101-point interpolated precision at IoU 0.50. A zero tail reflects unattained recall.",
        2,
        2,
        12.8,
        8.7,
    )
    for ax, (d, c) in zip(axs, itertools.product(DOM, CLS)):
        for i, m in enumerate(NAMES):
            q = [a for a in curve if a["domain"] == d and a["category"] == c and a["name"] == m]
            ax.step(
                [r["recall"] for r in q],
                [r["precision"] for r in q],
                where="pre",
                c=colors[i],
                lw=1.9,
                ls="--" if i % 2 == 0 else "-",
            )
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1))
        ax.set_title(d + "  /  " + c.title(), loc="left")
    export(fig, F / "06_pr")
    fig, axs = start(
        "07    Accuracy and end-to-end speed",
        "the benchmark GPU, batch 1, FP32. Throughput includes JPEG decoding and conversion back to original pixels.",
    )
    for ax, d in zip(axs, DOM):
        ax.set_title(title[d], loc="left")
        for i, m in enumerate(NAMES):
            ax.scatter(
                rows[d, m]["FPS"],
                rows[d, m]["mAP50"],
                s=66 if i % 2 else 185,
                edgecolor=colors[i],
                facecolor=colors[i] if i % 2 else "none",
                linewidth=2,
                marker="o" if i % 2 else "s",
            )
        ax.set(xlabel="Frames per second", ylabel="mAP@50", xlim=(0, max(arr(d, "FPS")) * 1.16))
    export(fig, F / "07_speed")
    fig, axs = start(
        "08    Validation history and selected epochs",
        "Dots mark the same Public-selected checkpoint on both panels. Markov validation is diagnostic only.",
    )
    for d, ax in zip(DOM, axs):
        ax.set_title(title[d].split("  ·")[0] + " validation", loc="left")
        for j, m in enumerate(NAMES):
            p = V / "training" / m
            h = read(p / "history.json")
            b = read(p / "state.json")["best_epoch"]
            v = [r[d.lower() + "_map50"] for r in h]
            ax.plot(range(1, len(v) + 1), v, color=colors[j], ls="--" if not j % 2 else "-", lw=2)
            ax.scatter(b, v[b - 1], s=62, color=colors[j], edgecolor="white", zorder=5)
        ax.set_xticks([1, 4, 8, 12, 16, 20])
        ax.set(xlabel="Epoch", ylabel="mAP@50")
    export(fig, F / "08_validation")
    fig, axs = start(
        "09    False alarms on empty Markov frames",
        "62 empty frames. The first panel counts boxes and the second counts affected frames as a proportion.",
    )
    for ax, k, heading in zip(
        axs,
        ["negative_FP", "negative_FP_rate"],
        ["False detections", "Share of frames with ≥1 false detection"],
    ):
        v = arr("Markov", k)
        ax.set_title(heading, loc="left")
        ax.set_xticks(range(4), short)
        if k == "negative_FP":
            ax.set_ylim(0, 1.24 * max(1, max(v)))
        b = ax.bar(range(4), v, 0.63, color=colors)
        ax.bar_label(b, fmt="%d" if k == "negative_FP" else "%.3f", padding=3)
    export(fig, F / "09_negatives")
    sizes = read(M / "size_recall.json")
    fig, axs = start(
        "10    Recall by target area at input resolution",
        "Boxes are grouped by square root of area after resizing to 416 × 416. Dashes indicate no targets. Sizes do not establish distance.",
        2,
        2,
        13.8,
        8.9,
    )
    for ax, (d, c) in zip(axs, itertools.product(DOM, CLS)):
        ticks = []
        for j, b in enumerate(["tiny", "small", "larger"]):
            q = [r for r in sizes if r["category"] == c and r["domain"] == d and r["size"] == b]
            ticks.append(["<16 px", "16–<32 px", "≥32 px"][j] + "   n=" + str(q[0]["GT"]))
            if q[0]["GT"] == 0:
                ax.text(j, 0.08, "—", ha="center")
            else:
                ax.bar(
                    j + 0.193 * (np.arange(4) - 1.5),
                    [row["recall"] for row in q],
                    0.18,
                    color=colors,
                )
        ax.set_xlim(-0.5, 2.5)
        ax.set_xticks(range(3), ticks, fontsize=9)
        ax.set_ylabel("Recall at 0.25")
        ax.set_title(d + "  /  " + c.title(), loc="left")
    export(fig, F / "10_size")
    inputs = [
        M / "overall.json",
        M / "size_recall.json",
        M / "pr_101.json",
        C / "T4_changes.json",
    ] + [V / "training" / m / f for m in NAMES for f in ("history.json", "state.json")]
    save(V / "chart_sources.json", {str(f.relative_to(O)): sha(f) for f in inputs})
    print("Ten figures and seven tables rendered from full-precision records.")


if __name__ == "__main__":
    stats()
    tables()
    figures()
