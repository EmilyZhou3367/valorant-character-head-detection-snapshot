"""Render synchronized, silent, offline comparisons. All labels are generated from cached predictions."""

import subprocess
from functools import lru_cache

import cv2
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from common8 import (
    EDIT,
    SC,
    counts,
    fc,
    filecode,
    fingerprint,
    fp,
    frames,
    segment,
    signature,
    visible,
    yc,
    yp,
)
from shared7 import O, V, W, both, np, read

assert read(V / "inference.json")["eval_mode"]
assert read(V / "inference.json")["signature"] == signature()
VID = O / "videos"
VID.mkdir(exist_ok=True)
refdir = W / "render_checks"
refdir.mkdir(exist_ok=True)
c0 = (25, 19, 13)
paper = (247, 246, 238)
muted = (194, 183, 163)
mint = (186, 236, 99)
edge = (66, 57, 43)
colors = [(245, 218, 39), (74, 178, 255)]
faces = {
    kind: font_manager.findfont(
        font_manager.FontProperties(
            family="DejaVu Sans Mono" if kind == "mono" else "DejaVu Sans",
            weight="bold" if kind == "bold" else "normal",
        )
    )
    for kind in ("regular", "bold", "mono")
}


@lru_cache(None)
def font(sz, k):
    return ImageFont.truetype(faces[k], sz)


def text(im, x, y, s, sz=22, col=paper, k="regular", right=False):
    f = font(sz, k)
    w = round(f.getlength(s)) + 2
    if right:
        x -= w
    assert x >= 0 and x + w <= im.shape[1], (x, y, s, w, im.shape)
    region = im[y : y + sz + 9, x : x + w]
    # Pillow writes in three-channel order. Both canvas and palette are BGR.
    patch = Image.fromarray(region)
    ImageDraw.Draw(patch).text((0, 0), s, font=f, fill=col)
    region[:] = np.asarray(patch)


caption = {
    None: "Original recording",
    yp: "YOLOv8n   /   Public",
    yc: "YOLOv8n   /   Combined",
    fp: "Faster R-CNN   /   Public",
    fc: "Faster R-CNN   /   Combined",
}


def bline(im, p, q, c, n=1):
    cv2.line(im, p, q, c, n, cv2.LINE_AA)


def styledplate(number, title, a, models, j, total):
    im = np.full((1080, 1920, 3), c0, np.uint8)
    grid = len(models) == 4
    if not grid:
        text(im, 36, 15, "%02d    /    %s" % (number, title), 35, paper, "bold")
        text(
            im,
            36,
            69,
            "SCENE  %02d / %02d     %s   ·   %s" % (j, total, a, SC[a][0]),
            21,
            muted,
            "regular",
        )
        text(
            im,
            1882,
            19,
            "OFFLINE    /    30 FPS    /    SCORE ≥ 0.25    /    NMS 0.50",
            19,
            muted,
            "mono",
            True,
        )
        for x, c, label in [(1580, colors[0], "Body"), (1750, colors[1], "Head")]:
            im[72:89, x : x + 17] = c
            text(im, x + 28, 64, label, 22, paper, "bold")
        for x, m in zip([36, 972], models):
            text(im, x, 108, caption[m], 23, mint if m else paper, "bold")
            text(im, x, 665, "DETAIL   /   2.1×", 19, mint, "mono")
            text(
                im,
                x + 912,
                665,
                "Same fixed crop throughout this scene",
                18,
                muted,
                "regular",
                True,
            )
        text(
            im,
            36,
            1017,
            "Markov AI   /   gaming-500-hours   ·   CC BY-NC 4.0   ·   Edited excerpts",
            19,
            muted,
        )
        text(
            im,
            1884,
            1017,
            "416 × 416   /   FP32   /   Unsmoothed predictions",
            19,
            muted,
            "regular",
            True,
        )
        bline(im, (36, 1064), (1884, 1064), edge, 4)
    else:
        text(im, 36, 7, "04    /    " + title, 28, paper, "bold")
        text(im, 515, 12, "%02d   ·   %s   /   %s" % (j, a, SC[a][0]), 22, paper)
        text(im, 1500, 12, "Body", 20, colors[0], "bold")
        text(im, 1580, 12, "Head", 20, colors[1], "bold")
        text(im, 1884, 13, "Score ≥ 0.25", 19, muted, "mono", True)
        for i, m in enumerate(models):
            x, y = 164 + 808 * (i % 2), 48 + 481 * (i // 2)
            text(im, x, y, caption[m], 21, mint, "bold")
        note = {
            "G244": "Look for missing head boxes on the small figure behind the barrier.",
            "H382": "The reviewed frame has no labeled objects. Extra boxes there indicate false positives.",
            "H444": "Look near the right edge of the wall. The reviewed figure is partly hidden.",
        }[a]
        text(im, 36, 1014, note, 22, paper)
        text(im, 1884, 1015, "30 FPS   /   NMS 0.50   /   FP32", 18, muted, "mono", True)
        text(
            im,
            36,
            1049,
            "Markov AI   /   gaming-500-hours   ·   CC BY-NC 4.0   ·   Edited excerpts",
            16,
            muted,
        )
        text(im, 1884, 1049, "Reference frame at +2.0 s in each scene", 16, muted, "regular", True)
    return im


@lru_cache(300)
def tag(c, p):
    s = str(p) + "%"
    im = np.full((21, 49, 3), colors[c], np.uint8)
    f = font(14, "bold")
    x = max(0, int((49 - f.getlength(s)) * 0.5))
    text(im, x, 1, s, 14, c0, "bold")
    return im


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def overlay(img, ds, s=1.0, dx=0, dy=0, labels=True):
    h, w = img.shape[:2]
    boxes = []
    for d in ds:
        x, y, bw, bh = d["bbox"]
        x, y, X, Y = (
            round(x * s - dx),
            round(y * s - dy),
            round((x + bw) * s - dx),
            round((y + bh) * s - dy),
        )
        if X <= 0 or Y <= 0 or x >= w - 1 or y >= h - 1:
            continue
        boxes.append((x, y, X, Y, d["category_id"], d["score"]))
    for x, y, X, Y, c, p in sorted(boxes, key=lambda b: b[4]):
        # Draw with uncut corners so crop edges do not create artificial box edges.
        cv2.rectangle(img, (x, y), (X, Y), c0, 4 if X - x > 14 else 2, cv2.LINE_AA)
        cv2.rectangle(img, (x, y), (X, Y), colors[c], 2 if X - x > 14 else 1, cv2.LINE_AA)
    if not labels:
        return
    occupied = []
    for x, y, X, Y, c, p in sorted(boxes, key=lambda b: -b[5]):
        options = [
            (x, y - 24),
            (X + 5, y),
            (x - 54, y),
            (x, Y + 3),
            (X - 49, y - 24),
            (X + 6, Y - 20),
            (x - 54, Y - 20),
            (X + 5, y - 24),
            (x - 54, y - 24),
        ]
        candidates = []
        for k, (i, j) in enumerate(options):
            l, t = np.clip(i, 0, w - 49).item(), np.clip(j, 0, h - 21).item()
            b = (l, t, l + 49, t + 21)
            if any(overlap(b, v) for v in occupied):
                continue
            cost = k * 0.5 + abs(i - l) + abs(j - t) + sum(overlap(b, v) for v in boxes)
            candidates.append((cost, l, t, b))
        if candidates:
            _, l, t, b = min(candidates)
            occupied.append(b)
            img[t : t + 21, l : l + 49] = tag(c, round(p * 100))


@lru_cache(600)
def countlabel(b, h):
    a = np.full((29, 210, 3), c0, np.uint8)
    text(a, 0, 0, "Body %02d" % b, 18, colors[0], "mono")
    text(a, 208, 0, "Head %02d" % h, 18, colors[1], "mono", True)
    return a


def panel(base, im, row, models, a, idx, length, frame):
    z = base.copy()
    grid = len(models) == 4
    w, h = (784, 441) if grid else (912, 513)
    small = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    if not grid:
        _, cx, cy = SC[a]
        sx = min(1920 - 912, max(0, cx - 456))
        sy = min(1080 - 294, max(0, cy - 147))
    for i, m in enumerate(models):
        if grid:
            x, y = 164 + 808 * (i % 2), 81 + 481 * (i // 2)
        else:
            x, y = 36 + 936 * i, 145
        patch = z[y : y + h, x : x + w]
        patch[:] = small
        ds = visible(row[m]) if m else []
        if m:
            overlay(patch, ds, w / 1920, labels=True)
            z[y - 32 : y - 3, x + w - 210 : x + w] = countlabel(*counts(ds))
        if not grid:
            zoom = z[703:997, x : x + 912]
            zoom[:] = im[sy : sy + 294, sx : sx + 912]
            overlay(zoom, ds, 1.0, sx, sy, labels=False)
    atext = "%s   %s   F%05d" % (a[0], filecode(frame), frame)
    text(
        z,
        1450 if grid else 1260,
        12 if grid else 68,
        atext,
        18 if grid else 19,
        muted,
        "mono",
        True,
    )
    if not grid:
        bline(z, (36, 1064), (round(36 + 1848 * (idx + 1) / length), 1064), mint, 4)
    else:
        z[80:995, 122:126] = edge
        z[80 : 80 + round(915 * (idx + 1) / length), 122:126] = mint
        bline(
            z,
            (107, 80 + round(915 * ((idx // 120) * 120 + 61) / length)),
            (141, 80 + round(915 * ((idx // 120) * 120 + 61) / length)),
            paper,
            3,
        )
    return z


def render(number, spec):
    name, title, models, scenes, n = spec
    dest = VID / (name + ".mp4")
    stage = W / (name + ".tmp.mp4")
    mapping = []
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1080",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "3",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=" + title,
        "-metadata",
        "artist=Markov AI - edited excerpts and inference overlays",
        str(stage),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for j, a in enumerate(scenes, 1):
            assert read(segment(a))["signature"] == signature()
            preds = read(segment(a))["frames"]
            base = styledplate(number, title, a, models, j, len(scenes))
            for k, (frame, im) in enumerate(frames(a, n)):
                row = preds[k]
                assert row["frame"] == frame and row["sha256"] == fingerprint(im)
                z = panel(base, im, row, models, a, len(mapping), n * len(scenes), frame)
                if k in [0, 60, n - 1]:
                    assert cv2.imwrite(str(refdir / (name + "_" + str(len(mapping)) + ".png")), z)
                proc.stdin.write(memoryview(z))
                mapping.append(
                    dict(
                        output_frame=len(mapping),
                        scene=a,
                        recording=a[0],
                        source_frame=frame,
                        source_time_s=round(frame / 30, 6),
                        sha256=row["sha256"],
                        anchor=k == 60,
                    )
                )
            print(
                "%02d" % number,
                a,
                "source checked, encoded",
                len(mapping),
                "/",
                n * len(scenes),
                flush=True,
            )
    finally:
        proc.stdin.close()
        code = proc.wait()
    assert code == 0 and len(mapping) == n * len(scenes)
    stage.replace(dest)
    both(V / name, mapping)
    print("Rendered", dest.name, dest.stat().st_size)


for index, spec in enumerate(EDIT, 1):
    render(index, spec)
print("RENDER COMPLETE. Four synchronized videos.")
