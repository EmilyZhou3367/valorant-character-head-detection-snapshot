"""One predeclared measurement protocol. No optimizer or test-dependent decisions."""

import cv2
import torch

import train as ref
from model7 import DEVICE, detect, get_model, prepare, restore, transfer
from shared7 import (
    DOM,
    NAMES,
    D,
    M,
    T,
    U,
    V,
    W,
    annotations,
    both,
    coco,
    now,
    np,
    read,
    save,
    sha,
    write_ground_truth,
)

assert DEVICE.type == "cuda"
gate = read(V / "gate.json")
env = ref.info()
save(V / "environment.json", env)
write_ground_truth()
from time import perf_counter_ns


def microsummary(vals):
    return dict(
        mean_ms=float(np.mean(vals)),
        median_ms=float(np.median(vals)),
        p95_ms=float(np.percentile(vals, 95)),
        fps=1000 / float(np.mean(vals)),
    )


gpu_id = env["gpu"]
spec = dict(
    env,
    device=gpu_id,
    precision="FP32, TF32 disabled",
    batch=1,
    input_size=[416, 416],
    warmup=30,
    warmup_source="first 30 Public training images per model before timing",
    rounds=3,
    detector_scope="Ready GPU tensor through forward and class-aware NMS, includes conversion of Faster output to the common GPU layout. Device synchronized before and after.",
    end_to_end_scope="In-memory compressed JPEG through CPU decode, centered preprocessing, H2D, synchronized detector including NMS, D2H, clipping and conversion to original coordinates. Disk I/O, rendering, model load, metric computation and result serialization excluded.",
    headline="end-to-end frames per second from 1000 / mean latency, scoped to each split",
    order="All 611 examples each round. Same order for all models within a round. Rotate model order by one each round. First round frozen for scoring.",
    clock="time.perf_counter_ns and torch.cuda.synchronize",
    micro="Aggregate TP FP FN across images and classes",
    AP="COCO 101 recall samples, max 100, no filtering at the 0.25 operating point before AP",
)
save(T / "method.json", spec)
files = {s: annotations(s) for s in DOM}
payload = {
    f["id"]: np.frombuffer((W / f["file"]).read_bytes(), np.uint8)
    for fs in files.values()
    for f in fs
}
assert len(payload) == 611


def geometry_refs():
    for fs in files.values():
        for f in fs:
            ref.meta[f["image"]] = f
            ref.boxes[f["image"]] = [
                [x, y, x + w, y + h, b["category_id"]]
                for b in f["gt"]
                for x, y, w, h in [b["bbox"]]
            ]


geometry_refs()
models = {m: get_model(m) for m in NAMES}
torch.use_deterministic_algorithms(False)


@torch.no_grad()
def single(name, buf):
    # Nest both clocks in the same batch-one invocation. Sync before transferring any result.
    torch.cuda.synchronize()
    t0 = perf_counter_ns()
    x, g = prepare(cv2.imdecode(buf, cv2.IMREAD_COLOR))
    x = transfer(x)
    torch.cuda.synchronize()
    t1 = perf_counter_ns()
    det = detect(name, models[name], x)
    torch.cuda.synchronize()
    t2 = perf_counter_ns()
    row = restore(det, g)
    torch.cuda.synchronize()
    t3 = perf_counter_ns()
    return row, (t2 - t1) / 1e6, (t3 - t0) / 1e6


print("Benchmark", gpu_id, flush=True)
warm = [np.frombuffer((D / f).read_bytes(), np.uint8) for f in ref.lists["train_public"][:30]]
for m in NAMES:
    for buf in warm:
        single(m, buf)
    print("Warm-up complete", m, len(warm))
timing = []
headline = []
for trial in range(3):
    for m in NAMES[trial:] + NAMES[:trial]:
        for d in DOM:
            preds = {}
            for i, f in enumerate(files[d]):
                fid = f["id"]
                p, det, total = single(m, payload[fid])
                assert 0 < det <= total and all(0.001 <= b["score"] <= 1 for b in p)
                timing.append(
                    dict(
                        name=m,
                        domain=d,
                        round=trial + 1,
                        index=i,
                        id=fid,
                        detector_ms=det,
                        end_to_end_ms=total,
                    )
                )
                preds[fid] = p
            if trial == 0:
                path = U / (d + "_" + m + ".json")
                if path.exists():
                    assert read(path) == preds, "Frozen predictions already exist and differ"
                else:
                    save(path, preds)
                scores, pr = coco(files[d], preds)
                old = ref.score(
                    ref.ground([f["image"] for f in files[d]]),
                    [dict(image_id=j, **p) for j, f in enumerate(files[d]) for p in preds[f["id"]]],
                )
                for k, v in old.items():
                    assert abs(scores["mAP50" if k == "map50" else k] - v) < 1e-10, (m, d, k)
                headline.append(dict(name=m, domain=d, **scores))
                print(
                    "Scored",
                    m,
                    d,
                    len(preds),
                    "AP50",
                    round(scores["mAP50"], 6),
                    "P/R",
                    round(scores["precision"], 4),
                    round(scores["recall"], 4),
                )
            print(
                "Round",
                trial + 1,
                m,
                d,
                "frames",
                len(preds),
                "end-to-end ms",
                round(float(np.mean([row["end_to_end_ms"] for row in timing[-len(preds) :]])), 3),
            )
    both(T / ("round_" + str(trial + 1)), [r for r in timing if r["round"] == trial + 1])
both(M / "original_metrics", headline)
both(T / "raw", timing)
assert len(timing) == 7332
speed = []
for m in NAMES:
    for d in [*DOM, "All611"]:
        a = [r for r in timing if r["name"] == m and d in ("All611", r["domain"])]
        row = dict(name=m, domain=d, unique_frames=len(a) // 3, n=len(a), warmup=30, batch=1)
        for s in ["detector", "end_to_end"]:
            row.update({s + "_" + k: v for k, v in microsummary([r[s + "_ms"] for r in a]).items()})
        speed.append(row)
        print(
            m,
            d,
            "e2e FPS",
            round(row["end_to_end_fps"], 2),
            "detector FPS",
            round(row["detector_fps"], 2),
        )
both(T / "summary", speed)
save(
    V / "measured.json",
    dict(
        finished=now(),
        counts=[len(headline), len(timing)],
        weight_files=gate["best"],
        predictions={f.name: sha(f) for f in U.glob("*.json")},
        reference_equivalence=True,
        env=env,
    ),
)
print("MEASUREMENTS LOCKED. Eight sets of scores, 7332 timed frames, no tuning.")
