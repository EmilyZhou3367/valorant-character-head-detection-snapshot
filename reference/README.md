# Recorded experiments

The files here come from the four recorded Colab runs. The CPU replay reads the raw measurements, then checks its newly computed results against the seven archived CSV tables. It never loads model weights.

- [training_summary.csv](training_summary.csv) records the selected and final epochs. The four files in [training](training) contain per-epoch losses, learning rates, validation measurements and elapsed times. [initialization.json](initialization.json) records the original COCO hashes, parameter counts, initial states and training/validation split hashes.
- [checkpoints.json](checkpoints.json) gives the original archive, code, checkpoint and tensor digests. These describe the historic runs. Updated source paths and checks in this release change file hashes. Fresh runs write their own manifest.
- [predictions](predictions) contains eight gzip-compressed JSON objects indexed by image ID. Each detection has a zero-based class ID, score and original-pixel box in left, top, width, height order. An empty list indicates no surviving candidate. Only first-pass predictions enter the accuracy tables.
- `timing.csv.gz` contains the original 7,332 batch-one timing samples. Times are milliseconds. The benchmark machine is documented in [environment.json](environment.json).
- [T1](T1_primary.csv) and [T2](T2_public.csv) summarize the test sets. [T3](T3_classes.csv) separates classes, [T4](T4_changes.csv) compares the training conditions, [T5](T5_efficiency.csv) pools timing across all images, [T6](T6_negatives.csv) isolates empty frames and [T7](T7_recordings.csv) breaks down the primary results by recording.

Fractions use the interval 0 to 1. Columns ending in `_pp` are differences in percentage points. The [source and modification notices](../data/README.md) also apply to this material. The Markov-derived results are for noncommercial research.
