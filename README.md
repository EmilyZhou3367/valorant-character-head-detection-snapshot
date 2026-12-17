# Character and head detection in recorded VALORANT gameplay

[Recorded results](reference/README.md) · [Data and credits](data/README.md) · [Experiment settings](protocol.json) · [Zhou: data preparation & 416×416 experiments](#quick-start) · [Qin: follow-up](#reproduce-the-follow-up)

**Does adding 250 reviewed frames from a second source improve detection on unseen recordings?** We compared YOLOv8n and Faster R-CNN with a ResNet-50-FPN backbone. For each detector, we trained one model on cleaned public images and a second on those same images plus frames from five recordings. Two separate recordings supplied the primary test set.

Adding the reviewed frames increased held-out mAP50 by **9.35 percentage points for YOLOv8n** and **6.75 points for Faster R-CNN**. Most of the improvement came from detecting bodies. Head AP50 remained low, and neither detector reached the proposed 0.70 mAP50 target on held-out footage.

![The four detectors scored 0.238 to 0.354 mAP50 on held-out Markov recordings and 0.671 to 0.786 on the public test split.](results.png)

## Two experiments

**Shiyu Zhou** cleaned and split the data, trained the four 416×416 detectors, ran the error analysis, built the replay check, and rendered the 40-second demo. [Quick start](#quick-start) checks those archived numbers on a CPU with `python run.py replay`. [Full experiment](#full-experiment) rebuilds the data, retrains the four models, and renders the demo. Raw images and weights are not in this repository.

**Yutong Qin** continued from those Combined checkpoints and the saved test predictions: diagnosis, Weighted Boxes Fusion with BodyGate, multi-scale inference, and a Stage-2 head specialist. [Reproduce the follow-up](#reproduce-the-follow-up). The fusion check uses the predictions already in `reference/predictions/`. Multi-scale inference and Stage-2 need the Phase 5 images and the two Combined weights from Zhou's full run.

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

## Reproduce the follow-up

Yutong Qin's scripts are in `src/qin/`. Archived tables are in `reference/qin/`. Install the same environment as the full experiment before the image and training steps:

```bash
python -m pip install -r requirements-full.txt
```

After `python run.py full`, or after `prepare` plus `evaluate`, the images are in `work/phase5/` and the checkpoints are `work/weights/YOLO_Combined/best.pt` and `work/weights/FasterRCNN_Combined/best.pt`.

### 1. Diagnosis, WBF, and BodyGate

This step reads the annotations and the eight prediction files in `reference/predictions/`. It does not load images or weights. It checks the 416 baseline numbers, then writes the matched-FP, error-split, containment, and WBF + BodyGate tables. WBF uses equal weights and cluster IoU 0.55. BodyGate uses the predeclared factor 0.5. On the Markov test set this is the step that moves mAP@50 from 35.37% to 41.55%.

```bash
python src/qin/qin_structural_fusion.py --repo . --out-dir work/qin
python src/qin/self_test.py
```

`self_test.py` checks tile coverage, the crop coordinate round trip, NMS, and AP@50. Tables and `11_qin_fusion.pdf` land in `work/qin/`.

### 2. Multi-scale inference

No retraining. Each command scores one Combined checkpoint at 416, 640, 800, and 1280, then a 2×2 tiling at 640. Compare the printed rows with `reference/qin/qin_multiscale.csv`.

```bash
python src/qin/multiscale_tiling.py \
  --repo . \
  --images-root work/phase5 \
  --weights work/weights/YOLO_Combined/best.pt \
  --model-name YOLO_Combined \
  --scales 416 640 800 1280 \
  --tile-grid 2 \
  --tile-side 640 \
  --out-dir work/qin/multiscale_yolo

python src/qin/multiscale_tiling.py \
  --repo . \
  --images-root work/phase5 \
  --weights work/weights/FasterRCNN_Combined/best.pt \
  --model-name FasterRCNN_Combined \
  --scales 416 640 800 1280 \
  --tile-grid 2 \
  --tile-side 640 \
  --out-dir work/qin/multiscale_faster
```

### 3. Stage-2 head specialist

`build-crops` cuts a padded body window from each full-resolution training frame and writes a single-class head dataset. `train` starts from COCO `yolov8n.pt`, uses image size 192, batch 32, and seed 42. The reported run used 18 epochs; the script default is 30, so pass `--epochs 18`. `evaluate` scores that specialist on the Markov test set. Pass one stage-1 prediction file to also fuse those boxes with the specialist. The recorded end-to-end table, including the fusion of both detectors with the specialist, is `reference/qin/qin_stage2.csv`.

```bash
python src/qin/body_crop_head.py build-crops \
  --repo . \
  --images-root work/phase5 \
  --crop-dir work/qin/crop_dataset

python src/qin/body_crop_head.py train \
  --crop-dir work/qin/crop_dataset \
  --imgsz 192 \
  --epochs 18 \
  --batch 32 \
  --run-dir work/qin/runs \
  --name head_specialist_192

python src/qin/body_crop_head.py evaluate \
  --repo . \
  --images-root work/phase5 \
  --stage2-weights work/qin/runs/head_specialist_192/weights/best.pt \
  --proposal-source preds \
  --stage1-preds reference/predictions/Markov_FasterRCNN_Combined.json.gz
```

Repeat `evaluate` with `reference/predictions/Markov_YOLO_Combined.json.gz` for the YOLOv8n side. Outputs under `work/` are gitignored.
