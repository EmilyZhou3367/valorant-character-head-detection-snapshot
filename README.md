# Character and head detection in recorded VALORANT gameplay

[Recorded results](reference/README.md) · [Data and credits](data/README.md) · [Experiment settings](protocol.json) · [Follow-up](#follow-up-by-yutong-qin)

**Does adding 250 reviewed frames from a second source improve detection on unseen recordings?** We compared YOLOv8n and Faster R-CNN with a ResNet-50-FPN backbone. For each detector, we trained one model on cleaned public images and a second on those same images plus frames from five recordings. Two separate recordings supplied the primary test set.

Adding the reviewed frames increased held-out mAP50 by **9.35 percentage points for YOLOv8n** and **6.75 points for Faster R-CNN**. Most of the improvement came from detecting bodies. Head AP50 remained low, and neither detector reached the proposed 0.70 mAP50 target on held-out footage.

![The four detectors scored 0.238 to 0.354 mAP50 on held-out Markov recordings and 0.671 to 0.786 on the public test split.](results.png)

## Quick start

**Check the reported results on a CPU.** Replay uses saved predictions and timings. You can skip the dataset downloads and GPU setup. To train four new models and measure speed on your own hardware, follow [Full experiment](#full-experiment).

**In Colab**, open [Reproduce.ipynb](Reproduce.ipynb), keep `MODE = "replay"` and `USE_DRIVE = False`, then choose **Runtime → Run all**.

**From a shell**, use Python 3.11 or later in a clean environment.

```bash
git clone https://github.com/EmilyZhou3367/valorant-character-head-detection-snapshot.git
cd valorant-character-head-detection-snapshot
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py replay
```

Look for `PASS` in the output. Replay compares all seven tables with the archived results. Under `work/replay/`, open `comparison_tables/` for the tables and `figures/` for the plots.

## Results

The first four metrics use 100 test frames from two held-out Markov recordings. FPS includes image decoding and postprocessing. The last column gives mAP50 on the 511 public test images.

| Detector | Training | mAP50 | Body AP50 | Head AP50 | FPS on T4 | Public mAP50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | Public | 23.79% | 35.89% | 11.69% | 35.20 | 75.65% |
| YOLOv8n | Combined | 33.14% | 53.26% | **13.02%** | **42.56** | **78.60%** |
| Faster R-CNN | Public | 28.62% | 50.18% | 7.05% | 19.94 | 67.27% |
| Faster R-CNN | Combined | **35.37%** | **63.71%** | 7.03% | 19.89 | 67.05% |

At a confidence threshold of 0.25, adding the 250 training frames reduced the number of empty frames with a false alarm from **20 to 4** for YOLOv8n. For Faster R-CNN, the count rose from **14 to 19** on the same 62 empty frames, even though its mAP50 improved.

After resizing, 35 of the 45 annotated heads in the Markov test set covered fewer than 256 pixels each. We used one seed per run and tested on only two held-out recordings, so these results may vary on other videos.

See the [empty-frame counts](reference/T6_negatives.csv), [per-class scores](reference/T3_classes.csv) and [results by recording](reference/T7_recordings.csv).

## Full experiment

Choose this path to rebuild the data, train four new models, run inference, measure your own GPU and render the demo. The public repository contains code, numeric annotations and measurements. Raw media and trained weights are excluded.

### 1. Obtain the inputs

Download **YOLOv8** exports from [Gea Retar, Valorant Detection v2](https://universe.roboflow.com/gea-retar-vdt9f/valorant-detection-c4irg/dataset/2) and [qadoor, Valorant v1](https://universe.roboflow.com/qadoor/valorant-x0fdy/dataset/1). Roboflow may require an account and acceptance of its terms. Keep both ZIPs intact. Rename them as shown below.

```text
inputs/
├── gea_v2.zip
└── qadoor_v1.zip
```

The pipeline downloads eight pinned MP4s from [Markov AI](https://huggingface.co/datasets/markov-ai/gaming-500-hours/tree/0e84517002c33b030e0aff30c8afc7714a8fc8cb/valorant) as needed, about 2.68 GB in total. For a local cache, put the videos next to the ZIPs using the workflow IDs in [recordings.csv](data/recordings.csv) as filenames, with the extension `.mp4`. Each file must pass its SHA-256 check. Markov material is licensed for [noncommercial use with attribution](https://creativecommons.org/licenses/by-nc/4.0/).

If you already have the verified `VALORANT_Phase5_Ready.zip`, place it in the same input directory. It takes priority over rebuilding from the two exports. Only the two recorded archive hashes in [prepare.py](src/prepare.py) are accepted. The video stage still requires recordings G and H. A clean run from the original sources needs no private archive or shared Drive link.

### 2. Run in Colab

1. Select **Runtime → Change runtime type → T4 GPU** or another compatible CUDA GPU. Allow roughly 20 GB of free runtime disk space for source videos, intermediate files, snapshots and outputs. The original four training and validation runs took about 93 minutes in total on a T4, excluding data preparation, archive transfers, testing and video rendering.
2. With `USE_DRIVE = False`, place your inputs in `/content/inputs/`. For recovery across sessions, set `USE_DRIVE = True` and use `MyDrive/ValorantReproduction/inputs/`. Mount only your own trusted Drive.
3. Set `MODE = "full"` and choose **Run all**. For a shorter test, choose `"prepare"` for data and CPU reader checks or `"preflight"` to include one GPU update, validation and weight restoration for each architecture. These checks discard the probe state.
4. The notebook prints the Git revision and a fresh working directory. With Drive enabled it stores recovery archives in `MyDrive/ValorantReproduction/<BACKUP_NAME>/archives/` and saves the analysis and video ZIPs in a separate session folder. Keep sufficient free Drive space for the four archives and temporary copies. Without Drive, download the outputs before closing the runtime.

### 3. Run from the command line

Use a Linux environment with a working [PyTorch CUDA installation](https://pytorch.org/get-started/locally/), its matching torchvision build, and FFmpeg with libx264. Colab already provides a matching torch and torchvision pair. The CPU replay requires none of these three tools.

```bash
python -m pip install -r requirements-full.txt
python run.py full --inputs ./inputs --work ./work
```

The equivalent stages can run separately. Use the same working directory throughout.

```bash
python run.py prepare
python run.py train
python run.py evaluate
python run.py video
```

For a single training job, use `python run.py train --model YOLO_Public`. The other valid names are `YOLO_Combined`, `FasterRCNN_Public` and `FasterRCNN_Combined`. Both evaluation and video rendering require all four completed archives and their verified summary. After four separate training calls, run `evaluate` before `video`.

### 4. Resume and inspect outputs

Pass `--backup /path/to/persistent/storage` to `train` or `full` for a second copy of each run archive. The trainer writes an archive after each epoch and checks the copied bytes before replacing the previous backup. To resume after a disconnect, use the same Git revision, data preparation path, environment and backup directory. In Colab, set `REVISION` to the previous printed commit, reuse `BACKUP_NAME` and run again. Recovery starts at the next epoch after the latest compatible saved state. Rebuilding the input workspace may still be necessary. Use a new work and backup directory for a separate experiment.

| Location under the work directory | Contents |
| --- | --- |
| `phase5/` | Images, labels, ordered splits, boxes, and the public audit for a raw rebuild |
| `runs/<experiment>/` | Best, last and resume checkpoints, environment, config, learning rates, losses, metrics, curves and log |
| `archives/` | Verified ZIPs and the four-run summary |
| `fresh/metrics/` and `fresh/speed_benchmark/` | New detections scored per image and class, and synchronized timing records |
| `fresh/comparison_tables/` and `fresh/figures/` | Tables and charts for the new experiments |
| `fresh/error_analysis/` | Selected successes, misses and false positives with selection criteria |
| `fresh/videos/` | Four silent comparisons and `VALORANT_Demo_40s.mp4` at 30 fps |

## Experimental protocol

### Data and split integrity

The two Roboflow exports contain 8,808 entries. Overlap checks, label validation and cross-split filtering retained 6,341 public images. A two-second buffer where timestamps were available, plus a visual similarity check, left 5,040. The original public split assignments are preserved for retained frames. Public video independence cannot be established from filenames alone.

The proposal anticipated personal recordings. The experiment used third-party Markov footage when personal recordings were unavailable. The 400 frames came from eight recording IDs. An AI assistant and a pose model provided initial boxes, followed by human review and eight corrections. The release uses the final reviewed annotations. See [data provenance, label conventions and credits](data/README.md).

| Source | Train | Validation | Test | Role |
| --- | ---: | ---: | ---: | --- |
| Public | 3,280 | 1,249 | 511 | Shared validation and secondary test |
| Markov | 250 from A–E | 50 from F | 100 from G and H | Diagnostic validation and primary test |

Combined training contains 3,530 images, including 107 empty frames. The complete release has 5,440 unique images and 11,250 boxes. The readers preserve negative examples. YOLO uses body 0 and head 1. Torchvision reserves class 0 for background and uses body 1 and head 2.

### Training and checkpoint selection

Each run starts independently from the corresponding COCO checkpoint with seed 42. The trainer checks paired initial states. Each image is resized proportionally and padded to 416 × 416. Training uses a shared per-image random scale of 0.85–1.00, a random placement, a brightness offset of up to 18 intensity levels and mild blur with probability 0.10. Boxes follow the rounded resize and placement. Validation and test use centered padding.

| Architecture | Optimizer | Batch | Peak LR | Weight decay | Max / min epochs | Patience |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | AdamW, EMA | 32 | 0.001 | 0.0005 | 20 / 12 | 5 |
| Faster R-CNN ResNet-50-FPN | SGD, momentum 0.9 | 8 | 0.005 | 0.0001 | 12 / 8 | 4 |

Both use mixed precision, one warm-up epoch, cosine decay to 5% of peak LR and gradient clipping. Matched epoch budgets give the larger dataset more optimizer updates per epoch. **The first epoch with the highest Public validation mAP50 wins.** Markov validation is diagnostic. Neither test split controls optimization, early stopping or checkpoint selection.

| Run | Selected epoch | Epochs completed | Public validation mAP50 |
| --- | ---: | ---: | ---: |
| YOLO Public | 9 | 14 | 82.55% |
| YOLO Combined | 18 | 20 | 83.98% |
| Faster R-CNN Public | 11 | 12 | 75.67% |
| Faster R-CNN Combined | 11 | 12 | 75.86% |

### Evaluation and reproducibility

The evaluator retains candidates at a score floor of 0.001 with class-aware NMS at IoU 0.50 and up to 100 detections per image. It uses COCO's 101 recall levels and averages the two class APs at IoU 0.50. Precision, recall and F1 pool counts at score 0.25. Empty frames count toward false positives. A second matcher checks AP50 and operating-point counts.

The GPU benchmark uses FP32, batch one, 30 warm-up frames per detector and three timed passes over 611 frames. Model order rotates. The first pass supplies the accuracy measurements. FPS is 1,000 divided by mean end-to-end latency in milliseconds, excluding disk I/O and rendering. The recorded speed is specific to the hardware, software and split.

The archived [environment](reference/environment.json) used Python 3.13.18, PyTorch 2.14.1 with CUDA 13.0, torchvision 0.29.1, Ultralytics 8.4.239 and pycocotools 2.0.11. The original deterministic ROIAlign backward pass exceeded T4 memory, so both Faster R-CNN runs used native CUDA ROIAlign. Seeds and hashes constrain the experiment, but GPU kernels, decoding and library versions can change fresh results. The raw rebuild records any accepted JPEG encoding differences in `decode_differences.json`. A source, split or checkpoint mismatch stops the run.

**Release checks.** The default notebook ran from the public GitHub URL on a Colab CPU runtime. A separate local check rebuilt the inputs from both exports and eight original videos, verified the archive restore path, tested the four readers and loaded all four original best checkpoints. The replay reproduced all seven archived tables. The public package has not undergone a second complete four-model GPU training run.

## Code and attribution

- [run.py](run.py) launches isolated stages. [src/audit](src/audit), [prepare.py](src/prepare.py) and [readers.py](src/readers.py) implement filtering, extraction and dataset checks.
- [train.py](src/train.py) and [collect.py](src/collect.py) handle training, recovery and verification. [protocol.json](protocol.json) records the common settings and original archive identifier.
- [replay.py](src/replay.py), [shared7.py](src/shared7.py), [measure7.py](src/measure7.py) and [results7.py](src/results7.py) implement replay, COCO scoring, benchmarking and plots. [examples7.py](src/examples7.py) selects diagnostic cases.
- [model7.py](src/model7.py) restores the full detector state. [infer8.py](src/infer8.py), [render8.py](src/render8.py) and [demo.py](src/demo.py) process recorded video offline. The selected scenes illustrate behavior and have no role in the test metrics.

This repository adapts the Colab reference scripts used to train and evaluate the four original models. Those scripts use Torchvision’s Faster R-CNN and Ultralytics’ YOLOv8n. The public version adds configurable paths, [a Colab notebook](Reproduce.ipynb) and a CPU replay. During replay, [results7.py](src/results7.py) uses a second matching algorithm to check the COCO evaluator’s AP50 for each class on the saved predictions. The repository excludes raw videos, exported images, private Drive links and trained weights.

### References and software

- Ren et al., [Faster R-CNN](https://arxiv.org/abs/1506.01497), 2015. Lin et al., [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144), 2017. He et al., [Deep Residual Learning](https://arxiv.org/abs/1512.03385), 2016.
- [Torchvision Faster R-CNN](https://github.com/pytorch/vision/blob/main/torchvision/models/detection/faster_rcnn.py) and [COCO V1 weights](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth).
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) and [YOLOv8n COCO weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt). See [Ultralytics licensing](https://www.ultralytics.com/license) for the upstream terms.
- Lin et al., [Microsoft COCO](https://arxiv.org/abs/1405.0312), 2014, and the [COCO evaluator](https://github.com/cocodataset/cocoapi/tree/master/PythonAPI/pycocotools). Video processing uses [OpenCV](https://opencv.org/) and [FFmpeg](https://ffmpeg.org/).
- [Dataset links, attribution, modifications and noncommercial terms](data/README.md). The archived metrics and file formats are documented in [reference](reference/README.md).
- Solovyev, Wang, and Gabruseva, [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302), *Image and Vision Computing*, 2021.

## Follow-up by Yutong Qin

Baseline scripts, `protocol.json`, and the tables already in `reference/` are unchanged. The link above and this section are the only edits to the original README.

### What was added

Code is in `src/qin/`. Archived numbers are in `reference/qin/`.

1. Matched-FP comparison, an error split into localization, background, and class mistakes, and a body-head containment check. Every Markov test head lies inside a body box. At 416, Faster R-CNN bodies cover 37 of 45 test heads.
2. Weighted Boxes Fusion with equal model weights and cluster IoU 0.55, plus BodyGate with a predeclared factor of 0.5. These values were not searched on recordings G and H. At 416, Markov mAP@50 goes from 35.37% to 41.55%, and Head AP@50 from 7.03% to 20.04%.
3. Inference at 416, 640, 800, and 1280, plus 2×2 tiling, with no retraining. Full-frame 1280 beats tiling on both detectors. WBF + BodyGate at 1280 reaches 60.33%.
4. A Stage-2 head specialist. Body crops are resized to 192×192 and trained as a single-class YOLOv8n, without recordings G and H. Fusing stage-1 and stage-2 heads reaches 51.73% mAP@50 at 416 and 64.89% at 1280 (Head AP@50 54.33%). G244 stays a miss: IoU rises from 0.174 to 0.433.

```bash
python src/qin/qin_structural_fusion.py --repo . --out-dir work/qin --no-fig
python src/qin/self_test.py
python src/qin/multiscale_tiling.py --repo . --images <phase5_dir> --model YOLO_Combined --weights <yolo_best.pt> --scales 416 640 800 1280 --tile-grid 2 --tile-size 640 --out-dir work/multiscale
python src/qin/body_crop_head.py build-crops --repo . --images <phase5_dir> --out-dir work/crop_dataset
```

The first two commands use saved predictions and do not need images or weights. The last two need the Phase 5 images and the Combined checkpoints, which this repository does not contain. Output under `work/` is gitignored.

The demo renderer is not in this repository. It depends on local weight and video paths.

### What changed

No baseline script, split, or archived baseline number was edited. The new files are only under `src/qin/` and `reference/qin/`.
