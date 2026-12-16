"""Colab and command-line entry point for the offline reproduction package."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ["YOLO_Public", "YOLO_Combined", "FasterRCNN_Public", "FasterRCNN_Combined"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["replay", "prepare", "preflight", "train", "evaluate", "video", "full"]
    )
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument(
        "--backup", type=Path, help="Optional persistent directory for training archives"
    )
    parser.add_argument("--model", choices=MODELS, help="Limit the train stage to one experiment")
    args = parser.parse_args()
    if args.model and args.stage != "train":
        parser.error("--model applies to train only")
    work = args.work.expanduser().resolve()
    work.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ)
    env.update(
        VD_WORK=str(work),
        VD_INPUT=str(args.inputs.expanduser().resolve()),
        VD_MODE="replay" if args.stage == "replay" else "fresh",
        PYTHONHASHSEED="42",
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        YOLO_CONFIG_DIR=str(work / "ultralytics"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    if args.backup:
        env["VD_BACKUP"] = str(args.backup.expanduser().resolve())

    def launch(script, *params):
        print("Running", script, *params, flush=True)
        command = [sys.executable, "-Bu", str(ROOT / "src" / (script + ".py")), *params]
        subprocess.run(command, cwd=work, env=env, check=True)

    stages = ["prepare", "train", "evaluate", "video"] if args.stage == "full" else [args.stage]
    for stage in stages:
        if stage in ["prepare", "replay"]:
            launch(stage)
        if stage in ["preflight", "train"]:
            launch("train", "preflight")
            if stage == "train":
                for name in [args.model] if args.model else MODELS:
                    launch("train", name)
                if not args.model:
                    launch("train", "summary")
        if stage == "evaluate":
            launch("train", "summary")
            for script in ["collect", "measure7", "results7", "examples7"]:
                launch(script)
        if stage == "video":
            if not shutil.which("ffmpeg"):
                raise RuntimeError("Install FFmpeg with libx264 support.")
            for script in ["collect", "infer8", "render8", "demo"]:
                launch(script)


if __name__ == "__main__":
    main()
