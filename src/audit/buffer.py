"""Create a stricter, optional manifest with a temporal gap, retaining the public split assignments."""

from itertools import combinations

import numpy as np
import pandas as pd
import yaml
from overlap import norm

from audit import ROOT

qa = ROOT / "05_Results/public_audit"
out = ROOT / "02_Data/public_cleaned"
d = pd.read_csv(qa / "manifest.csv")
d = d[d.status == "usable"].copy().reset_index(drop=True)
f = (
    d.original.str.split("/")
    .str[-1]
    .str.extract(r"^(?:vlcsnap-)?(\d{4}-\d\d-\d\d)[-_](\d\d)[h-](\d\d)[m-](\d\d)[s-](\d\d\d)")
)
d["time"] = pd.to_datetime(
    f[0] + " " + f[1] + ":" + f[2] + ":" + f[3] + "." + f[4], errors="coerce"
)
d["file"] = "./" + d.split + "/images/" + d.basename + ".jpg"
assert all((out / p).exists() for p in d.file)
d["buffered"] = True
d["hold_reason"] = ""
splits = ["test", "valid", "train"]
print("Stamped images:", d.time.notna().sum(), flush=True)
G = np.array([norm(out / p).ravel() for p in d.file], dtype="float32")
ts = d.time.to_numpy()


def compute(a, b):
    dt = np.abs(ts[a, None] - ts[b][None, :]) / np.timedelta64(1, "s")
    sim = G[a] @ G[b].T
    return dt, sim


records = []
for s in splits[1:]:
    a = d.index[d.split == s].values
    b = d.index[d.split.isin(splits[: splits.index(s)]) & d.buffered].values
    dt, sim = compute(a, b)
    time = dt < 2
    close = sim >= 0.995
    for i, j in zip(*np.where(time | close)):
        records.append((d.basename[a[i]], d.basename[b[j]], dt[i, j], sim[i, j]))
    for mask, reason in [(time, "time_gap"), (close, "visual_corr")]:
        x = a[np.any(mask, axis=1)]
        d.loc[x, "buffered"] = False
        d.loc[x, "hold_reason"] += reason + " "
    print(
        s,
        "time",
        np.any(time, axis=1).sum(),
        "high corr",
        np.any(close, axis=1).sum(),
        "union",
        np.any(time | close, axis=1).sum(),
    )
d["hold_reason"] = d.hold_reason.str.strip()
pd.DataFrame(records, columns=["held", "retained", "seconds_between", "gray_corr_64"]).to_csv(
    qa / "buffer_flags.csv", index=False
)
d[["basename", "file", "split", "source", "time", "buffered", "hold_reason"]].to_csv(
    out / "buffered.csv", index=False
)
x = d[d.buffered].copy()
print(
    x.groupby(["split", "source"]).size().to_string(),
    x.groupby("split").size().to_dict(),
    len(x),
    x.n_body.sum(),
    x.n_head.sum(),
    flush=True,
)
cfg = yaml.safe_load((out / "data.yaml").read_text())
for sp in splits:
    paths = x.loc[x.split == sp, "file"]
    p = out / ("buffered_" + sp + ".txt")
    p.write_text("\n".join(paths) + "\n")
    cfg["val" if sp == "valid" else sp] = p.name
    assert len(paths) > 0 and p.read_text().splitlines() == paths.tolist()
(out / "buffered.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
for s, t in combinations(splits, 2):
    dt, sim = compute(x.index[x.split == s].values, x.index[x.split == t].values)
    assert not (dt < 2).any() and not (sim >= 0.995).any()
    print(s, t, "minimum stamped gap", np.nanmin(dt), "maximum correlation", sim.max())
