"""Single-frame inference from the four locked detectors. Reuse cached segments only when hashes match."""

import time

import torch

from common8 import ANCH, SC, counts, fingerprint, frames, segment, window
from common8 import signature as fingerprint_run
from model7 import detect, get_model, prepare, restore, transfer
from shared7 import NAMES, V, both, now, np, read, save

start = time.perf_counter()
networks = {n: get_model(n) for n in NAMES}
print("Verified best checkpoint hashes and loaded all parameters.")
signature = fingerprint_run()
summary = []
with torch.no_grad():
    for a in SC:
        if segment(a).exists() and read(segment(a)).get("signature") == signature:
            batch = read(segment(a))["frames"]
        else:
            batch = []
            for idx, im in frames(a):
                h = fingerprint(im)
                if idx == window(a)[60]:
                    assert idx == ANCH[a]["frame_index_zero"]
                cpu, geom = prepare(im)
                x = transfer(cpu)
                one = dict(frame=idx, sha256=h)
                for n, net in networks.items():
                    ds = restore(detect(n, net, x), geom)
                    assert all(k["category_id"] in (0, 1) and 0.0 <= k["score"] <= 1.0 for k in ds)
                    one[n] = ds
                batch.append(one)
            save(segment(a), dict(signature=signature, source=a[0], frames=batch))
        assert [r["frame"] for r in batch] == list(window(a))
        for n in NAMES:
            v = np.array([counts(x[n]) for x in batch])
            summary.append(
                dict(
                    scene=a,
                    model=n,
                    start=window(a)[0],
                    end=window(a)[-1],
                    frames=len(batch),
                    frames_with_body=int((v[:, 0] > 0).sum()),
                    frames_with_head=int((v[:, 1] > 0).sum()),
                    adjacent_pairs=len(batch) - 1,
                    count_changed=int(np.any(v[1:] != v[:-1], axis=1).sum()),
                    anchor_body=int(v[60, 0]),
                    anchor_head=int(v[60, 1]),
                )
            )
        print(
            a,
            "150 frames. Anchor counts (body,head)",
            [counts(batch[60][n]) for n in NAMES],
            "%ds" % (time.perf_counter() - start),
        )
for n, net in networks.items():
    assert not net.training
both(V / "count_changes", summary)
save(
    V / "inference.json",
    dict(
        signature=signature,
        eval_mode=True,
        elapsed_s=time.perf_counter() - start,
        frames=150 * len(SC),
        outputs=len(NAMES) * 150 * len(SC),
        finished=now(),
    ),
)
print("INFERENCE COMPLETE. Evaluation mode, no optimizer.")
