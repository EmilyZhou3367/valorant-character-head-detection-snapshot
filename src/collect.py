"""Verify complete training records and freeze all four checkpoints before inference."""

import shutil
import zipfile

from shared7 import NAMES, REF, REPO, D, V, W, check_bundle, json, read, save, sha


def collect():
    check_bundle()
    summary = read(W / "archives/Phase6_Summary.json")
    assert set(summary) == set(NAMES)
    hashes, identities = {}, {}
    for m in NAMES:
        path = W / "archives" / (m + ".zip")
        record = summary[m]
        assert sha(path) == record["sha256"]
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read("SHA256SUMS.json"))
            cfg = json.loads(z.read("config.json"))
            hist = json.loads(z.read("history.json"))
            st = json.loads(z.read("state.json"))
            assert cfg["protocol"] == read(REPO / "protocol.json")
            assert st == record["state"] and st["complete"] and not st["heldout_inference"]
            assert cfg["name"] == m and cfg["identity"] == record["identity"]
            assert (
                st["epoch"] == len(hist)
                and st["best_epoch"] == max(hist, key=lambda h: h["public_map50"])["epoch"]
            )
            assert cfg["split_sha256"] == {
                k: sha(D / (k + ".txt"))
                for k in ("train_" + m.split("_")[1].lower(), "val_public", "val_markov")
            }
            if "data_sha256" in cfg:
                assert cfg["data_sha256"] == {
                    k: sha(D / k) for k in ("images.csv", "boxes_xyxy.csv")
                }
            else:
                assert record["sha256"] == read(REF / "checkpoints.json")["archives"][m]
            hashes[m] = manifest["best.pt"]
            identities[m] = {"identity": cfg["identity"]}
            for f in ["best.pt", "history.json", "state.json"]:
                dest = (W / "weights" if f == "best.pt" else V / "training") / m / f
                dest.parent.mkdir(exist_ok=True, parents=True)
                with z.open(f) as stream, dest.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                assert sha(dest) == manifest[f]
    for a, b in zip(NAMES[::2], NAMES[1::2]):
        assert identities[a] == identities[b]
    save(V / "model_hashes.json", identities)
    save(V / "gate.json", dict(best=hashes, complete=True))
    print("Verified all four winners before opening test images.")


if __name__ == "__main__":
    collect()
