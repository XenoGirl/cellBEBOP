# Data and models

> **Coming soon.** The files described here are being uploaded to the BioImage Archive and Zenodo and are not available yet. The accession number, DOI and download script will be filled in once they are published.

The analyses in the paper use six time-lapse recordings of *Xenopus laevis* animal cap explants: three controls and three Has1 morpholino (MO) knockdowns, from two independent experiments.

| Dataset | Condition | Experiment | Frames | Use in the division CNN |
|---|---|---|---|---|
| CTRL1-EXP1 | Control | 1 | 1149 | training/validation |
| MO1-EXP1 | Has1 MO | 1 | 1149 | training/validation |
| MO2-EXP1 | Has1 MO | 1 | 1149 | training/validation |
| CTRL1-EXP2 | Control | 2 | 1184 | training/validation |
| CTRL2-EXP2 | Control | 2 | 1184 | held-out test |
| MO1-EXP2 | Has1 MO | 2 | 1184 | not annotated |

Two archives hold the files:

- **BioImage Archive, [S-BIADXXXX]**: images, segmentations, per-nucleus tables and manual annotations.
- **Zenodo, [DOI]**: the trained division CNN, the fine-tuned Cellpose-SAM models, and the CNN training and test annotations.

## Quick start

Download what a notebook needs, from the repository root:

```bash
python scripts/download_data.py --notebook 03
```

| Notebook | Downloads | Approx. size |
|---|---|---|
| `00_train_classifier` | Images of the 5 CNN datasets, CNN annotations and test patches, model | 35 GB |
| `00_train_classifier`, testing only (`--parts model cnn_test`) | Published model and test patches | 0.05 GB |
| `01_apply_classifier` | Images, labels, prediction tables and model (choose datasets with `--datasets`) | 13 GB per dataset |
| `02_division_rates` | CNN prediction tables | 0.5 GB |
| `03_stability_density` | CNN prediction tables, nucleus and membrane labels | [X] GB |
| `04_track_events` | TrackMate tables, labels, prediction tables, annotations | [X] GB |

Other useful options:

```bash
python scripts/download_data.py --list                          # parts, datasets and sizes
python scripts/download_data.py --notebook 01 --datasets CTRL2-EXP2
python scripts/download_data.py --parts predictions labels --dry-run
```

The script skips files that are already complete, so you can rerun it after an interruption. Files with a checksum in [`configs/data_manifest.tsv`](../configs/data_manifest.tsv) are verified after download, and zip files are unpacked.

## Downloading by hand

You can also download files from the study page in a browser, or with any FTP or Aspera client, using the links on the BioImage Archive study page. Save them with the same folder structure under `data/bia/`. Zenodo files go flat into `data/zenodo/`; unpack `cnn_annotations.zip` into `data/zenodo/cnn_annotations/`.

## Folder layout

The configuration files in `configs/` expect this layout:

```
data/
  bia/
    datasets/<dataset>/
      <dataset>_image.tif             two-channel max projection
      <dataset>_nuclei_labels.tif     nucleus segmentation
      <dataset>_membrane_labels.tif   membrane segmentation
      <dataset>_cnn_predictions.csv   division-CNN probabilities per nucleus and frame
      <dataset>_trackmate_spots.csv   TrackMate spot table
    annotations/
      appearance_disappearance_ground_truth/   CTRL1-EXP1, MO1-EXP1
      manual_review/                           CTRL1-EXP1, MO1-EXP1
  zenodo/
    action_classifier.h5              division CNN
    MODEL_CARD.md                     model inputs, classes, training and evaluation
    cnn_annotations/<dataset>_<class>.csv
    cnn_train_patches.h5              all training-recording patches (training + validation), each with one augmented copy
    cnn_val_patches.h5                validation split (20% per recording, stratified, random_state 42)
    cnn_test_patches.h5               held-out test recording CTRL2-EXP2
    cellpose_nuclei_spinningdisk, cellpose_membrane_spinningdisk
outputs/                              created by the notebooks
```

To keep the data elsewhere, for example on a larger drive, change `local_dir` in [`configs/data_sources.json`](../configs/data_sources.json) before downloading. Then change the `../data/...` paths in the analysis configs to match.

## File formats

- **Images.** TIFF, axes T, C, Y, X, uint16. Channel 1 is mem-mNeonGreen (membranes) and channel 2 is H2B-RFP (nuclei). Pixel size is 0.5503341 µm and the frame interval is 60 s. Each image is a maximum intensity projection of the 7 z-planes that capture the basal cell layer. The original 3D stacks are available from the authors on request.
- **Labels.** TIFF, axes T, Y, X, uint16, 0 = background, with lossless zlib compression. Open them with `tifffile` in Python or with Bio-Formats in Fiji. Labels are separate in every frame, so a label number does not identify the same nucleus over time. Tracking is in the TrackMate table.
- **CNN prediction tables.** One row per segmented nucleus and frame:
  - `T`, `Y`, `X` (frame and pixel position of the centroid);
  - `object_id` (label number);
  - the most probable class;
  - one probability column per class: `prob_cell_fragments`, `prob_metaphase`, `prob_daughter_cell`, `prob_normal`.
- **TrackMate tables.** TrackMate 7 spot exports with track ID, frame, position (µm), area and mean intensity per channel.
- **Annotations.** napari point layers saved as CSV: `axis-0` = frame, `axis-1` = y, `axis-2` = x.
- **Manual review.** `<dataset>_<appearance|disappearance>_review.csv` lists randomly sampled detected events (track ID, frame `T`, position `Y`, `X` in pixels). `<dataset>_<event>_review_labels.tif` (T, Y, X) has the reviewer's decision painted at each sampled position: 1 = true positive, 2 = false positive, 0 = not painted.

## Analysis settings

- **Configs.** [`configs/paper_analysis.json`](../configs/paper_analysis.json) has the settings used in the paper for notebooks 01–04. [`configs/cnn_training.json`](../configs/cnn_training.json) has the CNN training settings for notebook 00. Both point to the downloaded files. Relative paths are read from the folder that contains the config.
- **Time window.** The recordings are 19–20 h long, but the paper analyses only the first 10 h (`analysis_window.max_hours`).
- **Frame timing.** Each frame is taken as 1 minute apart. Experiment 2 was briefly paused, so the interval between frames 40 and 41 is 245 s instead of 60 s. This is not corrected in the hourly bins.

## Citation

If you use these data, please cite [the paper], the BioImage Archive study [S-BIADXXXX] and the Zenodo record [DOI].
