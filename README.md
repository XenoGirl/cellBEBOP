# cellBEBOP

**cellBEBOP** quantifies cell behaviours in time-lapse movies of live-imaged tissue explants. It quantifies control and Has1 morpholino (MO) knockdown *Xenopus laevis* animal cap explants imaged with nuclear (H2B-RFP) and membrane (mem-mNeonGreen) markers.

Starting from 2D max projections of the basal cell layer, their Cellpose nucleus and membrane segmentations, and TrackMate nucleus tracks, cellBEBOP measures:

| Analysis | Paper methods section | Notebook | Code |
|---|---|---|---|
| Division classifier (3D CNN): train (optional) and test | Cell division quantification | [`00_train_classifier`](notebooks/00_train_classifier.ipynb) | `training.py` |
| Division classifier: apply to every nucleus | Cell division quantification | [`01_apply_classifier`](notebooks/01_apply_classifier.ipynb) | `inference.py` |
| Division rates, symmetric and asymmetric divisions | Cell division quantification | [`02_division_rates`](notebooks/02_division_rates.ipynb) | `division_analysis.py` |
| Stable basal and flickering nuclei, nucleus/membrane ratio, densities, tissue growth | Quantification of basal nuclear stability, nuclear and membrane object densities, and tissue growth | [`03_stability_density`](notebooks/03_stability_density.ipynb) | `stability.py` |
| Successful appearances and disappearances from tracks, with validation | Quantification of successful appearances and disappearances | [`04_track_events`](notebooks/04_track_events.ipynb) | `quantification.py`, `gating.py`, `classification.py`, `aggregation.py`, `pipeline.py`, `ground_truth.py`, `review.py` |

Each notebook explains its method in plain terms, describes how each plot is calculated before showing it, and saves the figures and the tables behind them. Check `src/cellbebop/` for more details..

## Installation

cellBEBOP needs Python 3.9 or newer. We recommend a separate conda environment:

```bash
conda create -n cellbebop -c conda-forge python=3.11 jupyterlab ipykernel
conda activate cellbebop
git clone https://github.com/[user]/cellBEBOP.git
cd cellBEBOP
pip install -e .
```

Optional extras:

```bash
pip install -e ".[cnn]"      # TensorFlow, scikit-learn, h5py: notebooks 00 and 01
pip install -e ".[napari]"   # napari: viewing segmentations and classifications
```

**Training on Windows.** TensorFlow 2.11 and newer cannot use the GPU directly on Windows. To train the CNN (notebook 00) with CUDA acceleration on an NVIDIA GPU, install cellBEBOP in a [WSL2](https://learn.microsoft.com/windows/wsl/install) environment, add `pip install "tensorflow[and-cuda]"`, and run the notebook there. Testing the published model works without a GPU.

Notebooks 02–04 need only the base installation. To use the environment in Jupyter or VS Code, register it as a kernel:

```bash
python -m ipykernel install --user --name cellbebop --display-name "Python (cellBEBOP)"
```

## Data

> **Coming soon.** The data and the trained models are being uploaded to the BioImage Archive and Zenodo and are not available yet. The download script and the links below will work once they are published. The code and the tests can be used now.

The images, segmentations, tracks, CNN predictions and manual annotations are in the BioImage Archive ([S-BIADXXXX]). The trained division CNN, the fine-tuned Cellpose-SAM models and the CNN training data are on Zenodo ([DOI]). A script downloads what each notebook needs into `data/`:

```bash
python scripts/download_data.py --notebook 03
```

See [docs/data.md](docs/data.md) for the datasets, download sizes, folder layout and file formats.

## Running the analyses

1. Download the data for a notebook (see above).
2. Start Jupyter in the repository folder (`jupyter lab`) and open the notebook from `notebooks/`.
3. Run all cells. Results are written to `outputs/<notebook name>/`.

Each notebook has a `VERBOSE_RUNNING` setting in its first code cell: `True` shows progress bars and messages during slow steps, `False` keeps the output short.

All parameters are in [`configs/paper_analysis.json`](configs/paper_analysis.json) (notebooks 01–04) and [`configs/cnn_training.json`](configs/cnn_training.json) (notebook 00). They are set to the values in the paper. Relative paths in a config are read from the `configs/` folder. To analyse your own data, copy a config, change the paths in `datasets`, and pass the new file to `AnalysisConfig.from_file` in the notebook.


**Memory.** A full 1200 x 1200 label movie needs about 3 GB. Notebook 03 reads only the analysed frames (about 4 GB per recording in total). Notebook 04 loads the full nucleus segmentation of one recording at a time.

### Command line

The track-based appearance/disappearance analysis (notebook 04) can also run without Jupyter:

```bash
cellbebop-track-events --config configs/paper_analysis.json --ground-truth
```

| Option | Effect |
|---|---|
| `--datasets A B` | Process only these datasets |
| `--ground-truth` | Compare with the manual annotations |
| `--save-colorized-tiffs` | Save area and intensity change ratios painted on the nucleus labels |
| `--save-one-hot-tiffs` | Save the detected events painted on the nucleus labels (1 successful appearance, 2 successful disappearance, 3 fluctuating, 4 unsuccessful appearance, 5 unsuccessful disappearance) |
| `--review-samples` | Draw a new random sample of events for manual review |
| `--no-plots`, `--no-tables` | Skip plots or tables |
| `--output-dir DIR` | Write results to `DIR` |

## Repository layout

```
configs/          analysis settings and the list of published data files
docs/data.md      data description and download instructions
images/           figures shown in the notebooks
notebooks/        one notebook per analysis (00-04)
scripts/          download_data.py, run_track_events.py
src/cellbebop/    the Python package
tests/            tests on small synthetic examples
```

## Tests

The tests use small synthetic movies and tables; no data download is needed.

```bash
pip install pytest
pytest
```

## Citation

If you use cellBEBOP, please cite [paper citation] and this repository ([Zenodo DOI]); see [CITATION.cff](CITATION.cff). If you use the data, please also cite the BioImage Archive study and the Zenodo record listed in [docs/data.md](docs/data.md).

## License

cellBEBOP is released under the GNU General Public License v3.0; see [LICENSE](LICENSE).
