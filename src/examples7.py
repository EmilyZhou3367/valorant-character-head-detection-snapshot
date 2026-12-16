"""Private diagnostic case selection. No modification of labels or of the frozen scoring protocol."""

import shutil
from collections import Counter
from functools import lru_cache

import matplotlib.font_manager as fm
from PIL import Image, ImageDraw, ImageFont

from results7 import labels, match_one
from shared7 import (
    DOM,
    META,
    NAMES,
    D,
    E,
    M,
    W,
    annotations,
    both,
    csvread,
    defaultdict,
    predictions,
    read,
    save,
    sha,
)


@lru_cache(maxsize=12)
def font(n, bold=False):
    return ImageFont.truetype(
        fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")), n
    )


bg = "#122634"
ink = "#f4f8fa"
boxcolors = ["#46e0ed", "#ffb342"]


def text(im, xy, s, sz=19, col=ink, bold=False):
    ImageDraw.Draw(im).text(xy, s, font=font(sz, bold), fill=col, anchor="lm")


def draw(img, items, width, height, thumb=False):
    scale = min(width / img.width, height / img.height)
    w, h = round(img.width * scale), round(img.height * scale)
    t = Image.new("RGB", (width, height), "#14202d")
    a, b = (width - w) // 2, (height - h) // 2
    t.paste(img.resize((w, h), Image.Resampling.LANCZOS), (a, b))
    mark = ImageDraw.Draw(t)
    used = []
    for item in items:
        cat = item["category_id"]
        col = boxcolors[cat]
        x, y, r, s = item["bbox"]
        l = max(a, min(a + w - 2, round(x * scale) + a))
        top = max(b, min(b + h - 2, round(y * scale) + b))
        p = max(l + 1, min(a + w - 1, round((x + r) * scale) + a))
        q = max(top + 1, min(b + h - 1, round((y + s) * scale) + b))
        k = 1 if thumb or min(p - l, q - top) < 7 else 2
        mark.rectangle([l, top, p, q], outline=col, width=k)
        if thumb:
            continue
        st = ("B" if not cat else "H") + (f" {item['score']:.2f}" if "score" in item else "")
        tw = round(font(15, True).getlength(st)) + 10
        pot = [
            (p + 6, top if cat else q - 21),
            (l - tw - 6, top if cat else q - 21),
            (l, top - 26),
            (l, q + 4),
        ]
        pot += [(x0, y0 + dy) for dy in (23, -23, 46, -46, 69, -69) for x0, y0 in pot[:2]]

        def bounds(x0, y0):
            return max(1, min(width - 1 - tw, x0)), max(1, min(height - 24, y0))

        def penalty(pos):
            x0, y0 = bounds(*pos)
            return sum(
                max(0, min(x0 + tw, x1) - max(x0, x2)) * max(0, min(y0 + 21, y1) - max(y0, y2))
                for x2, y2, x1, y1 in used + [(l, top, p, q)]
            )

        x0, y0 = bounds(*min(pot, key=penalty))
        used.append((x0, y0, x0 + tw, y0 + 21))
        mark.line(
            [(min(max(x0, l), p), min(max(y0 + 10, top), q)), (min(max(l, x0), x0 + tw), y0 + 10)],
            fill=col,
            width=1,
        )
        mark.rounded_rectangle(used[-1], radius=3, fill=bg, outline=col)
        text(t, (x0 + 5, y0 + 10), st, 15, col, True)
    return t


def kept(p):
    return [r for r in p if r["score"] >= 0.25]


def err(r):
    return r["FP"] + r["FN"]


def collect():
    allf = {(d, f["id"]): f for d in DOM for f in annotations(d)}
    pred = {(d, n): predictions(d, n) for d in DOM for n in NAMES}
    per = {(r["domain"], r["id"], r["name"]): r for r in read(M / "per_frame.json")}

    def rows(k):
        return [per[k + (n,)] for n in NAMES]

    def hits(x):
        return set(range(x["GT"])) - set(x["missing"])

    chosen = defaultdict(list)
    index = []

    def choose(tag, desc, fn):
        candidates = [(k, fn(rows(k))) for k in allf]
        candidates = [(k, s) for k, s in candidates if s > 0]
        if candidates:
            key = sorted(
                candidates, key=lambda p: (p[0][0] != "Markov", -p[1], p[0] in chosen, p[0][1])
            )[0][0]
            chosen[key].append(tag)
            index.append(
                dict(
                    case=tag,
                    criterion=desc,
                    domain=key[0],
                    id=key[1],
                    available=True,
                    eligible_Markov=sum(k[0] == "Markov" for k, s in candidates),
                    eligible_Public=sum(k[0] == "Public" for k, s in candidates),
                )
            )
        else:
            index.append(
                dict(
                    case=tag,
                    criterion=desc,
                    domain=None,
                    id=None,
                    available=False,
                    eligible_Markov=0,
                    eligible_Public=0,
                )
            )

    choose(
        "both_correct",
        "Both Combined models have zero errors on a positive image.",
        lambda r: r[1]["TP"] if not err(r[1]) + err(r[3]) else 0,
    )
    choose(
        "all_correct",
        "All four have zero errors on a positive image.",
        lambda r: r[0]["TP"] if not sum(map(err, r)) else 0,
    )
    for a, b in [(1, 3), (3, 1), (0, 2), (2, 0)]:
        choose(
            NAMES[a] + "_wins",
            NAMES[a]
            + " is fully correct on a positive frame and "
            + NAMES[b]
            + " misses a target.",
            lambda r: r[b]["FN"] if r[a]["TP"] and not err(r[a]) else 0,
        )
        choose(
            NAMES[a] + "_unique_hit",
            NAMES[a] + " finds a target missed by " + NAMES[b] + ". Other objects may have errors.",
            lambda r: len(hits(r[a]) - hits(r[b])),
        )
    for j in (0, 2):
        for sign, tag in [(1, "improved"), (-1, "declined")]:
            choose(
                NAMES[j].split("_")[0] + "_" + tag,
                "Combined training "
                + ("reduces" if sign == 1 else "increases")
                + " FP + FN on this frame.",
                lambda r: sign * (err(r[j]) - err(r[j + 1])),
            )
    choose(
        "body_hit_head_miss",
        "Single body and head pair. At least one model matches the body but misses the head.",
        lambda r: sum(v["body_TP"] == 1 and v["head_FN"] == 1 and v["GT"] == 2 for v in r),
    )
    choose(
        "negative_false_alarms",
        "No annotated target and at least one prediction at 0.25.",
        lambda r: 0 if r[0]["GT"] else sum(t["FP"] for t in r),
    )
    choose(
        "multiple",
        "Three or more body boxes.",
        lambda r: (
            r[0]["body_TP"] + r[0]["body_FN"] if r[0]["body_TP"] + r[0]["body_FN"] >= 3 else 0
        ),
    )
    for tag in ["localization", "duplicate"]:
        counts = Counter(
            (r["domain"], r["id"])
            for r in read(M / "candidate_matches.json")
            if r["kept"] and r["status"] == tag
        )
        choose(
            tag,
            (
                "Best same-class IoU in [0.10,0.50). Possible localization error."
                if tag == "localization"
                else "Unmatched prediction overlaps a previously matched target of the same class at IoU >= 0.50."
            ),
            lambda r: counts[r[0]["domain"], r[0]["id"]],
        )
    reviews = read(META / "reviewed7.json")
    for i, desc in reviews.items():
        key = ("Markov", i)
        assert key in allf, i
        chosen[key].append("visual_review")
        index.append(
            dict(case="visual_review", criterion=desc, domain="Markov", id=i, available=True)
        )
    cases = E / "cases"
    cases.mkdir(exist_ok=True)
    both(E / "index", index)
    gallery = []
    hashes = {r["image"]: r["image_sha256"] for r in csvread(D / "images.csv")}
    for k, tags in chosen.items():
        d, i = k
        f = allf[k]
        work = cases / i
        work.mkdir(exist_ok=True)
        path = W / f["file"]
        assert sha(path) == hashes[f["image"]]
        shutil.copy(path, work / "original.jpg")
        img = Image.open(path).convert("RGB")
        assert img.size == (f["width"], f["height"])
        w, h = (1040, 585) if img.width / img.height >= 1.4 else (855, 795)
        panel = Image.new("RGB", (2 * w + 36, 3 * (h + 52) + 116), bg)
        text(panel, (14, 26), d + "   /   " + i + "    " + str(f["timestamp"] or ""), 24, ink, True)
        text(
            panel,
            (14, 60),
            "B = body      H = head      Confidence ≥ 0.25      Matching IoU ≥ 0.50      TP / FP / FN by box",
            18,
        )
        meta = dict(domain=d, frame=f, selection=tags, note=reviews.get(i, ""), models={})
        for j, title in enumerate(["Original", "Ground truth"] + labels):
            x = 12 + j % 2 * (w + 12)
            y = 79 + j // 2 * (h + 52)
            if j == 0:
                items = []
            elif j == 1:
                items = f["gt"]
            else:
                n = NAMES[j - 2]
                r = per[k + (n,)]
                title += f"     {r['TP']} / {r['FP']} / {r['FN']}"
                ps = pred[d, n][i]
                items = kept(ps)
                meta["models"][n] = dict(summary=r, matches=match_one(f, ps))
                gallery.append({**r, "case_tags": tags})
            text(panel, (x + 5, y + 22), title, 20, ink if j < 2 else "#ecf2ff", True)
            im = draw(img, items, w, h)
            panel.paste(im, (x, y + 46))
        panel.save(work / "comparison.jpg", quality=96, subsampling=0)
        save(work / "evidence.json", meta)
    both(E / "case_counts", gallery)
    print(
        "Diagnostic frames",
        len(chosen),
        "categories with no match",
        [a["case"] for a in index if not a["available"]],
    )
    (E / "NOTES.md").write_text("""# Private review notes

Open index.csv for selection rules and eligible counts. Original JPEGs and six-panel comparisons appear in cases/<id>. See evidence.json for original-pixel xywh boxes, class, score, nearest same-class IoU, accepted match and all candidates down to 0.001. Ground-truth indices start at zero and -1 means no association. The match status of a candidate below 0.25 is for ranked AP only. Displayed rounded scores never control selection.

The examples deliberately show both improvements and regressions. Selection favors the primary dataset, then stronger contrasts and unused examples. Use the main tables for prevalence. A localization flag uses same-class IoU from 0.10 up to 0.50, so it is an overlap diagnostic and cannot establish the cause. Empty-frame false positives are defined relative to the reviewed annotations. Partial visibility, interface effects, pose, team identity and class conventions can create ambiguity. A box is a proxy for image scale only. The visibility example has an overlay. Motion blur was not independently established.

Successive frames are a separate, unscored inspection. Confidence crossing 0.25 changes the displayed count. A count change alone cannot establish a missed target or identity switch. Review consecutive images against the archived anchor and the source recording.
""")


if __name__ == "__main__":
    collect()
