# Sources and annotation format

This directory holds numeric annotations and experiment metadata. All paths in the manifests are relative to a reconstructed data directory. Raw images and recordings remain with their publishers.

| Source | Terms reported by publisher | Use in this study |
| --- | --- | --- |
| Gea Retar, [Valorant Detection v2](https://universe.roboflow.com/gea-retar-vdt9f/valorant-detection-c4irg/dataset/2) | Public Domain | 6,751 source images, center crop |
| qadoor, [Valorant v1](https://universe.roboflow.com/qadoor/valorant-x0fdy/dataset/1) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 2,057 source images, stretch resize |
| Markov AI, [gaming-500-hours](https://huggingface.co/datasets/markov-ai/gaming-500-hours/tree/0e84517002c33b030e0aff30c8afc7714a8fc8cb/valorant) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | 400 reviewed frames from eight third-party videos |

The public exports share VDG frames. Credit both sources for shared examples. The pipeline matches overlapping frames, removes unusable and cross-split duplicates, buffers timestamps where available, renames files and converts labels. It excludes one 0.5 × 1 pixel annotation on an interface element in training image qadoor_v1_007454. The exclusion applies to both training conditions.

The planned personal recordings were replaced with the pinned third-party recordings when a verified set of personal clips was unavailable. An [Ultralytics YOLO11m pose model](https://github.com/ultralytics/assets/releases/tag/v8.3.0) and visual inspection by an AI assistant supplied draft annotations. A human reviewer confirmed 392 frames and checked the remaining eight after corrections. No independent second review was recorded. Crowded scenes, partial figures and downed poses remain potential sources of label noise. The code starts from these reviewed labels. Repeating the model proposals would not reproduce a human review.

## Files

- [exports.csv](exports.csv) lists the original versions, source links and image counts. Download both as YOLOv8 ZIP exports and keep their internal directory structure.
- [recordings.csv](recordings.csv) pins each MP4 URL, revision, video ID, byte count and SHA-256. Keep local copies as `<workflow_id>.mp4`. Each timestamp is in seconds and the frame index is zero-based. Frames were sampled at 30 fps and encoded at JPEG quality 96. A timestamp in this study does not establish a game patch or capture date.
- `images.csv.gz` contains one row per retained image. The ordered rows reproduce the original split lists, including images with no boxes. `boxes_xyxy.csv.gz` contains absolute pixel edges in the original image. Join on `image`. Body and head have YOLO IDs 0 and 1 and torchvision IDs 1 and 2. ID 0 is background in torchvision.
- [splits.csv](splits.csv) gives all seven views. The combined view contains the two training views in order. [split_hashes.json](split_hashes.json) verifies the exact split lists, box table, counts and archived [experiment definitions](experiments.json).
- [scenes.json](scenes.json) and [reviewed7.json](reviewed7.json) specify illustrative frames for offline comparisons and error analysis. They do not set training or evaluation thresholds.

Source terms also apply to derivatives as applicable. Retain these credits, links and modification notices with reused material. Use Markov-derived material only for noncommercial purposes. VALORANT and its game art belong to Riot Games. Dataset labels do not independently grant rights to game assets. This project is unaffiliated with Riot Games and the data publishers.
