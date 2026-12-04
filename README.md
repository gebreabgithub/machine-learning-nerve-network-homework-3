# CIFAR-10: Neural Network Architecture and Generalization

Four reproducible notebook studies comparing **MLPs, CNNs, regularization, image augmentation, and a CNN–Mixer hybrid** for Homework 3 in Machine Learning & Neural Networks for Neuroscience.

[Explore the notebooks](notebooks/) · [Read the review](docs/REVIEW.md) · [View submitted results](docs/RESULTS.md) · [Inspect original runs](archive/executed/)

## Start here

The `notebooks/` directory contains the **reviewed, runnable edition**. Code issues and several evaluation problems have been corrected, so its outputs are intentionally cleared. The submitted notebooks, including saved plots, metrics, and errors, are preserved byte-for-byte in `archive/executed/` with SHA-256 checksums.

**The reviewed edition has passed small synthetic execution checks, not a complete CIFAR-10 retraining run.** Historical accuracy numbers below belong to the archived notebooks and must not be attributed to the corrected code.

## Experiments

| Task | Study | Notebook | Open in Colab |
|---|---|---|---|
| 1 | MLP versus CNN; cross-validation, performance, memory, interpretability | [MLP vs CNN](notebooks/HW3_Task1_MLP_vs_CNN.ipynb) | [Run](https://colab.research.google.com/github/gebreabgithub/machine-learning-nerve-network-homework-3/blob/main/notebooks/HW3_Task1_MLP_vs_CNN.ipynb) |
| 2 | Larger CNN; overfitting onset, dropout, coupled L2, combined regularization | [Overfitting](notebooks/HW3_Task2_Overfitting.ipynb) | [Run](https://colab.research.google.com/github/gebreabgithub/machine-learning-nerve-network-homework-3/blob/main/notebooks/HW3_Task2_Overfitting.ipynb) |
| 3 | Crop, rotation, resize, horizontal/vertical flips; controlled augmentation comparison | [Augmentation](notebooks/HW3_Task3_Augmentation.ipynb) | [Run](https://colab.research.google.com/github/gebreabgithub/machine-learning-nerve-network-homework-3/blob/main/notebooks/HW3_Task3_Augmentation.ipynb) |
| 4 | CNN–Mixer fusion; local/global branches and branch-removal ablations | [Hybrid](notebooks/HW3_Task4_Hybrid.ipynb) | [Run](https://colab.research.google.com/github/gebreabgithub/machine-learning-nerve-network-homework-3/blob/main/notebooks/HW3_Task4_Hybrid.ipynb) |

**Run Task 1 before Tasks 3 and 4.** They read `task1_final.json` from the same output directory. Task 2 runs independently. Restart the kernel between notebooks to release model and dataset memory.

## Architecture

![CNN–Mixer hybrid: shared convolutional stem, local CNN branch, global token/channel MLP branch, and fusion classifier](docs/images/hybrid_architecture.png)

The diagram is preserved from the submitted Task 4 notebook. The full hybrid architecture is unchanged; the reviewed branch ablations instantiate only the modules they actually use.

## Run locally

Python 3.12 is the tested environment. A GPU is recommended for the full search and training schedule.

```bash
git clone https://github.com/gebreabgithub/machine-learning-nerve-network-homework-3.git
cd machine-learning-nerve-network-homework-3
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab

# Shared output directory for all four notebooks.
export HW3_OUT_DIR="$PWD/results"

# Optional: omit this variable to download official CIFAR-10 automatically.
export HW3_DATA_PATH='/absolute/path/to/cifar-10-python.tar.gz'

jupyter lab
```

On Windows, activate the environment with `.venv\Scripts\activate`; configure paths in each notebook's setup cell or with the shell's environment-variable syntax.

The loader accepts the Python archive, the extracted batch directory, or its parent. An invalid explicit path produces an error instead of silently downloading a different dataset. Archive extraction copies only the six expected regular batch files into a cache keyed by the archive hash.

### Google Colab

1. Open a notebook using the table above and select a GPU runtime.
2. Set `USE_DRIVE = True` in its setup cell if you want persistent artifacts. The default Drive output folder becomes `/content/drive/MyDrive/HW3/results`.
3. Set `DATA_PATH` to your archive or extracted folder, or leave it empty for an official download.
4. Use the same output directory across notebooks. Run all cells from top to bottom.

If Drive writes fail, the notebook prints a warning and saves locally to `results_local/`. Download those files before a Colab runtime reset. Set `HW3_TASK1_RESULTS` to the saved `task1_final.json` path if Tasks 3 or 4 cannot locate it after a fallback.

### Configuration

| Setting | Purpose | Default |
|---|---|---|
| `HW3_DATA_PATH` | CIFAR archive or extracted directory | Download when empty |
| `HW3_OUT_DIR` | Shared artifact directory | `results/` under working directory, or Drive when enabled |
| `HW3_CACHE_DIR` | Download/extraction cache | `data/` under working directory |
| `HW3_DEVICE` | Explicit `cpu`, `cuda`, or `mps` | CUDA, then Apple MPS, then CPU |
| `HW3_WORKERS` | Augmentation DataLoader workers | `0` for notebook portability |
| `HW3_TASK1_RESULTS` | Explicit Task 1 result JSON | Search the configured output directories |

FastLoader stores a complete normalized split on the selected device. The 45,000-image split alone needs about **527 MiB**, before models, optimizer states, activations, and other datasets. On limited hardware, reduce batch size and search budgets or use CPU; training will take longer. Exact reproducibility across devices and library versions is not guaranteed.

## Evaluation protocol in the reviewed edition

- Stratified 45,000/5,000 train/validation split; official 10,000-image test set kept separate.
- Task 1 searches on a stratified 20,000-image subset of the **45,000 training partition**, using three stratified folds and final-epoch fold accuracy.
- Task 1 evaluates 12 MLP and 16 CNN configurations, with eight epochs per fold; selected models train for 30 epochs.
- Task 2 compares six regularization settings on the same larger CNN for 40 epochs.
- Task 3 reads the selected Task 1 architecture and learning rate, then retrains matched augmented/unaugmented models for 30 epochs. Individual-transform ablations are optional.
- Task 4 trains the full hybrid and two branch-removal variants for 30 epochs. Its baseline comparison requires Task 1 results from the reviewed edition.
- Checkpoints are selected by validation accuracy. Train curves now use clean evaluation-mode passes; online training metrics are stored separately.
- Fixed CIFAR-10 normalization constants are retained. They are not estimated separately inside each fold.

See [review notes](docs/REVIEW.md) for measurement definitions and remaining limitations.

## Historical results

Selected test accuracies printed in the **submitted notebooks**:

| Experiment | Test accuracy |
|---|---:|
| Task 1 MLP | 57.15% |
| Task 1 CNN | 85.02% |
| Task 2 dropout 0.5 + weight decay 5e-4 | 86.51% |
| Task 3 matched CNN without augmentation | 84.90% |
| Task 3 matched CNN with augmentation | 86.83% |
| Task 4 full CNN–Mixer hybrid | 83.23% |

These are different experimental settings, not a single controlled ranking. Task 3 originally used dropout 0.3 rather than Task 1's selected dropout 0.0. The original Task 4 also contains artifact-save failures and measurement issues. [Full historical results and caveats](docs/RESULTS.md).

## Validation

```bash
# Notebook schema, Python syntax, shared code, archive checksums.
python tools/validate_notebooks.py

# Twelve focused functional checks; no CIFAR download.
python -m unittest discover -s tests -v

# Execute experiment and plotting cells with tiny synthetic inputs.
# Writes only temporary artifacts; does not produce scientific results.
MPLBACKEND=Agg python tools/smoke_notebooks.py
```

GitHub Actions runs the lightweight notebook checks on pushes and pull requests. Full experiments are deliberately not run in CI.

## Repository layout

```text
notebooks/          Reviewed notebooks; clean execution state
archive/executed/   Exact submitted notebooks with their outputs
archive/manifest.json  Original filenames and SHA-256 checksums
docs/               Review, provenance, historical results, diagram
tests/              Functional checks of notebook definitions
tools/              Validation and synthetic execution scripts
requirements.txt    Versions used for local review and smoke tests
```

Generated datasets, checkpoints, and result directories are ignored by Git. The archival notebooks remain readable on GitHub without downloading the dataset. No dataset or externally generated report is included.
