# IID-GCN

PyTorch implementation of the classifier described in *Identifying major depressive disorder from resting-state fMRI using partial entropy decomposition and graph learning*.

IID-GCN takes three information matrices for each participant. Independent graph encoders process redundancy (R), uniqueness (U) and synergy (S). Six directed cross-attention messages connect the encoders before global, regional and soft-group readout. Channel attention combines the three representations for binary classification.

## Setup

Use Python 3.12 in a clean virtual environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests include a short CPU training and checkpoint round trip on synthetic inputs. No study data or trained weights are distributed.

## Input

Use one NumPy `.npz` archive with one row per participant. Keep the same 90 non-cerebellar AAL ROIs in the same order for every participant, including at prediction time.

| Key | Shape | Contents |
| --- | --- | --- |
| `features` | `[N, 3, 90, 90]` | Full symmetric PED matrices in bits in **R, U, S** order, with zero diagonals. |
| `series` | `[N, T, 90]` | Preprocessed ROI time series, in place of `features`. |
| `lengths` | `[N]` | Optional integer count of valid initial time points per participant for right-padded `series`. |
| `labels` | `[N]` | Integer class labels. HC = 0 and MDD = 1. Required for training. |
| `ids` | `[N]` | Optional unique de-identified strings or integers. Defaults to zero-based row numbers. |

Supply exactly one of `features` and `series`. Use numeric arrays and plain strings, with no pickled objects. For example, given arrays `F`, `y` and `subject_ids` in matching order, save them as follows.

```python
import numpy as np

np.savez("cohort.npz", features=F, labels=y, ids=np.asarray(subject_ids, dtype=str))
```

With `series`, each ROI is thresholded strictly above its own temporal mean. The code computes the shared-exclusion PED for all 4,005 pairs and averages the two unique terms. With either input, the full rows serve as node features. Only the adjacency is sparsified. It retains each original weight selected by either endpoint in its top 30, resolving ties by ROI index.

## Train and evaluate

```bash
python train.py --data cohort.npz --out runs/main
```

Choose a new output directory for each run. Training uses CUDA when available. Use `--device cpu` for CPU training. Run `python train.py --help` for options.

| Setting | Default |
| --- | --- |
| Repeated stratified five-fold CV | 10 repetitions, seed 42 |
| Per-channel encoder | 2 GCN layers, hidden dimension 32 |
| Latent groups | 13 |
| Gate | Initial ρ = 0, η max = 1, regularization λ = 0.001 |
| Optimization | Adam, learning rate 0.001, batch size 32, 200 epochs |

Each class needs at least five participants. In each repetition, each fold serves once as the test set. The next fold cyclically is used for validation and the other three for training. A fresh model is fitted for each split. The earliest epoch with the highest validation accuracy is restored before scoring the test fold.

The objective sums cross-entropy and the weighted gate penalty. The penalty includes every ordered off-diagonal pair in each channel, including pairs excluded from message passing.

| Output | Contents |
| --- | --- |
| `config.json` | Run settings and package versions |
| `checkpoints/r01_f01.pt`, … | Selected model and graph settings for each repeat and fold |
| `predictions.csv` | Held-out scores, labels and predictions by repeat, fold and ID |
| `folds.csv` | Split sizes, selected epoch, validation accuracy and test metrics |
| `summary.json` | Unweighted mean and sample standard deviation of each metric over test folds |

ACC, F1, SEN, SPE and AUC are reported as percentages. AUC uses the continuous class-1 probability. The predicted class is 1 when this probability exceeds 0.5. Keep participant-level files and checkpoints private.

## Predict on new participants

```bash
python predict.py --checkpoint runs/main/checkpoints/r01_f01.pt --data new.npz --out runs/new.csv
```

This applies one saved fold model. The input may omit labels. The new CSV contains `id`, `p_mdd` and `prediction` in input order. For cross-validation performance, use the held-out predictions produced by `train.py`.

For research use only.

