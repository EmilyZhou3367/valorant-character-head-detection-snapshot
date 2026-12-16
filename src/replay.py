"""Recompute the measured results from the frozen candidates and latency samples on CPU."""

import gzip

import results7
from shared7 import (
    DOM,
    META,
    NAMES,
    REF,
    REPO,
    C,
    M,
    O,
    T,
    U,
    V,
    annotations,
    both,
    check_bundle,
    compressed_rows,
    csvread,
    np,
    read,
    save,
    write_ground_truth,
)


def load_histories():
    init = read(REF / "initialization.json")
    summary = csvread(REF / "training_summary.csv")
    assert [r["name"] for r in summary] == NAMES
    protocol = read(REPO / "protocol.json")
    for row in summary:
        m = row["name"]
        hist = [
            {k: float(v) for k, v in r.items()} for r in csvread(REF / "training" / (m + ".csv"))
        ]
        assert len(hist) == int(row["epochs"])
        selected = max(hist, key=lambda x: x["public_map50"])
        best = int(selected["epoch"])
        assert best == int(row["best"]) and selected["public_map50"] == float(row["map50"])
        cfg = protocol[m.split("_")[0]]
        winner = -1
        for i, h in enumerate(hist, 1):
            assert i == h["epoch"] and np.isfinite(list(h.values())).all()
            if h["public_map50"] > winner:
                winner, ep = h["public_map50"], i
            stop = i == cfg["epochs"] or i >= cfg["min_epochs"] and i - ep >= cfg["patience"]
            assert stop == (i == len(hist))
        assert ep == best
        assert init[m]["identity"] == init[m.split("_")[0] + "_Public"]["identity"]
        for key, digest in init[m]["split_hashes"].items():
            assert read(META / "split_hashes.json")[key + ".txt"] == digest
        folder = V / "training" / m
        save(folder / "history.json", hist)
        save(folder / "state.json", dict(best_epoch=best))
        print(
            m, "selected epoch", best, "of", len(hist), "Public validation mAP50", round(winner, 6)
        )
    save(V / "model_hashes.json", init)
    save(V / "environment.json", read(REF / "environment.json"))


def load_timing():
    timing = compressed_rows(REF / "timing.csv.gz")
    assert len(timing) == 7332
    for t in timing:
        for key in ["round", "index"]:
            t[key] = int(t[key])
        for key in ["end_to_end_ms", "detector_ms"]:
            t[key] = float(t[key])
        assert 0 < t["detector_ms"] <= t["end_to_end_ms"]
    speed = []
    for m in NAMES:
        for d in [*DOM, "All611"]:
            items = [t for t in timing if t["name"] == m and d in ("All611", t["domain"])]
            if d in DOM:
                ids = [f["id"] for f in annotations(d)]
                for i in [1, 2, 3]:
                    assert [(t["index"], t["id"]) for t in items if t["round"] == i] == list(
                        enumerate(ids)
                    )
            vals = dict(name=m, domain=d, n=len(items))
            for k in ["end_to_end", "detector"]:
                ms = np.array([t[k + "_ms"] for t in items])
                vals.update(
                    {
                        k + "_mean_ms": ms.mean(),
                        k + "_fps": 1000 / ms.mean(),
                        k + "_p95_ms": np.percentile(ms, 95),
                    }
                )
            speed.append(vals)
    both(T / "raw", timing)
    both(T / "summary", speed)


def main():
    assert O.name == "replay"
    check_bundle()
    write_ground_truth()
    load_histories()
    load_timing()
    for domain in DOM:
        for m in NAMES:
            fn = domain + "_" + m + ".json"
            (U / fn).write_bytes(gzip.decompress((REF / "predictions" / (fn + ".gz")).read_bytes()))
    results7.stats()
    # Report Table 7 uses ground-truth geometry, separate from T7_recordings.
    column = "fraction_2px_shift_below_IoU50"
    expected = csvread(REF / "size_distribution.csv")
    observed = csvread(M / "size_distribution.csv")
    assert len(expected) == len(observed) == 4
    for ref, row in zip(expected, observed):
        assert all(ref[k] == row[k] for k in ("domain", "category", "n"))
        assert abs(float(ref[column]) - float(row[column])) < 1e-12, row
    results7.tables()
    results7.figures()
    # These historical tables serve only as final checks. No score is read from them upstream.
    for key in sorted(p.stem for p in REF.glob("T*.csv")):
        expected = csvread(REF / (key + ".csv"))
        actual = csvread(C / (key + ".csv"))
        assert len(expected) == len(actual) > 0
        for a, b in zip(expected, actual):
            for k in a:
                assert a[k] == b[k] or abs(float(a[k]) - float(b[k])) < 1e-9, (key, k, a[k], b[k])
    print("PASS | 4 selections, 8 test rows, 7,332 timings, independent AP50 check, 7 tables")
    print("Analysis files:", O)


if __name__ == "__main__":
    main()
