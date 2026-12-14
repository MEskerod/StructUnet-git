# StructUnet

StructUnet is a U-Net-based model for RNA secondary structure prediction.

## Abstract
**Background**: RNA secondary structure prediction remains a central challenge in computational biology. While deep-learning methods have improved predictive accuracy, many approaches retain constraints inherited from traditional thermodynamic models, including restrictions on pseudoknots and non-canonical base pairs. Here we present **StructUnet**, a U‑Net-based convolutional neural network that combines an RNA input representation with post‑processing that permits both pseudoknots and non‑canonical interactions. StructUnet was trained on RNAStrAlign and evaluated on a held-out, cluster-separated at 80\% sequence identity RNAStrAlign test set and the analogous ArchiveII benchmark.

**Results**: Analysis of the RNAStrAlign dataset showed that approximately 5\% of the annotated base pairs were non-canonical, attributable to the substantial representation of 16S rRNA sequences. Allowing these non-canonical base pairs, along with pseudoknots, during decoding improved predictive performance relative to restricted decoding. StructUnet achieved F1‑scores of **0.96** on RNAStrAlign and **0.85** on ArchiveII, outperforming ViennaRNA, CONTRAfold, and CNNfold under the adopted benchmark settings. StructUnet predicted non-canonical interactions with an F1-score of 0.92 and achieved higher pseudoknot-specific performance than CNNfold while maintaining a low pseudoknot-presence error. Performance remained high for RNA families represented in the training data but decreased for unseen families, highlighting limitations in dataset diversity and model generalisation.

**Conclusion**: StructUnet provides evidence that RNA secondary structure prediction can benefit from relaxing historical modelling assumptions that exclude interaction types represented in comparative RNA secondary-structure annotations. By enabling prediction of pseudoknots and non-canonical base pairs while maintaining strong benchmark performance, StructUnet broadens the structural scope of deep learning-based RNA secondary structure prediction and highlights the need for more diverse structural datasets.

## Installation

Run the following from the repository root:

```bash
conda env create -f StructUnet.yml
conda activate StructUnet
```

[StructUnet.yml](StructUnet.yml) includes PyTorch, CUDA 12.1, and `gwf`. It targets NVIDIA GPU systems and does not require editing an installation path.

## Data and models

Download datasets and pretrained checkpoints from the [shared data and model folder](https://drive.google.com/drive/folders/15VAdY8AYT4Z6OosgDE6-HZ-c1UZ5YQeW?usp=sharing). Place datasets in `data/` and checkpoints in `models/`.

**The default checkpoint is `models/StructUnet8_dataA.pth`.** Single-sequence prediction, dataset prediction and evaluation all select a checkpoint based on the input dimension when you omit `-m`.

| Input channels | Command-line option | Automatic checkpoint |
| --- | --- | --- |
| 8 | Omit `--input_dim` or use `--input_dim 8` | `models/StructUnet8_dataA.pth` |
| 16 | `--input_dim 16` | `models/StructUnet16_dataA.pth` |

Both checkpoints use 64 hidden channels. Use the same input dimension for TSV-to-HDF5 conversion, training and inference. To use a different checkpoint, pass its path with `-m` and specify its dimensions if they differ from the defaults. See the [checkpoint guide](models/README.md) for all four workflow models.

## Usage

Run commands from the repository root. Use `--help` for additional options.

### Predict from a sequence or FASTA file

[scripts/predict.py](scripts/predict.py) accepts either a sequence string or a FASTA file:

```bash
python scripts/predict.py -i GGGAAACCC
mkdir -p results
python scripts/predict.py -i input.fasta -o results/prediction.bpseq
```

The first command prints the prediction to the terminal. The second writes a BPSEQ file. Use a `.ct` extension for CT output. For multi-record FASTA files, additional predictions get numbered filenames.

### Prepare a dataset

[scripts/split_data.py](scripts/split_data.py) prepares TSV tables and train/validation/test labels from source CSVs and an existing cluster file. If you already have prepared TSVs, start with conversion below.

The TSV must contain `id`, `sequence`, `pairs`, and `family`. `pairs` is a Python-list literal of zero-based partner indices, with `None` for unpaired bases. A split column such as `split_A` contains `train`, `val`, or `test` labels.

```bash
TMPDIR="$(mktemp -d)" python scripts/convert_data.py data/RNAStrAlign.tsv data/converted/RNAStrAlign8_dataA --split split_A --cores 4 --plot
```

This creates `RNAStrAlign8_dataA_train.h5`, `RNAStrAlign8_dataA_val.h5`, and `RNAStrAlign8_dataA_test.h5` in `data/converted/`. Omit `--split` to create one HDF5 file for the whole dataset. The output prefix should not include `.h5`.

Use a fresh writable `TMPDIR` for each conversion. Temporary files remain there after completion. `--plot` saves dataset distribution plots to `figures/`.

### Train a model

[scripts/training.py](scripts/training.py) takes training and validation HDF5 files followed by a model name:

```bash
mkdir -p models
python scripts/training.py data/converted/RNAStrAlign8_dataA_train.h5 data/converted/RNAStrAlign8_dataA_val.h5 my_run
```

Training runs for up to 150 epochs and stops after 10 consecutive epochs without improvement in validation loss. The defaults are 8 input channels, 64 hidden channels, a learning rate of 0.01, zero weight decay and a random seed of 42.

The example saves the best weights to `models/my_run.pth` and writes logs, history and plots to `steps/training_my_run/`. Choose a new name for each independent run. Reusing a name loads any existing checkpoint and training history.

### Predict or evaluate a dataset

To save predictions without computing metrics:

```bash
python scripts/predict_dataset.py data/converted/RNAStrAlign8_dataA_test.h5 -o results/predictions.h5
```

To predict and evaluate against the reference structures:

```bash
python scripts/evaluate_dataset.py data/converted/RNAStrAlign8_dataA_test.h5 -o StructUnet8_dataA_evaluation
```

For evaluation, `-o` sets the output filename prefix. Predictions and per-sequence, overall, and family-level metric tables go to `results/`. The F1 plot goes to `figures/`. Metrics include precision, recall, F1, shift-tolerant scores, and pseudoknot metrics.

Both dataset scripts accept `--device auto`, `cpu`, or `cuda`. The default is `auto`, which uses CUDA when available and CPU otherwise.

### Post-processing

The default is `--postprocessing unrestricted`.

| Mode | Pairing mask | Pseudoknots |
| --- | --- | --- |
| `unrestricted` | None | Allowed |
| `restricted` | Standard pairs and minimum separation | Allowed |
| `unrestricted_noncrossing` | None | Excluded |
| `restricted_noncrossing` | Standard pairs and minimum separation | Excluded |

The restricted mask permits AU, CG, and GU pairs in either direction, as well as pairs involving N, with separation greater than three positions. Single-sequence prediction supports only `restricted` and `unrestricted`. The dataset scripts support all four modes.

To compare modes, first save raw predictions with `--postprocessing None`:

```bash
python scripts/predict_dataset.py data/converted/RNAStrAlign8_dataA_test.h5 -o results/raw_predictions.h5 --postprocessing None
python scripts/compare_postprocessing.py results/raw_predictions.h5 data/converted/RNAStrAlign8_dataA_test.h5 -o postprocessing_comparison --cores 4
```

This adds decoded matrices to the prediction file and saves comparison tables and plots under `results/postprocessing_comparison/` and `figures/postprocessing_comparison/`, including non-canonical-pair and pseudoknot metrics.

## Additional tools

| Script | Purpose |
| --- | --- |
| [evaluate_and_plot.py](scripts/evaluate_and_plot.py) | Compare saved predictions against a shared reference dataset |
| [plot_combined_evaluation.py](scripts/plot_combined_evaluation.py) | Compare F1 distributions from evaluation CSVs |
| [analysis.py](scripts/analysis.py) | Generate publication analyses and figures from experiment outputs |

## Cluster workflow

[workflow.py](workflow.py) uses `gwf` to connect preparation, training, evaluation, and comparison jobs. Adjust its account, GPU queue, Conda environment, CUDA setup, and input paths for your cluster before running it.

```bash
gwf status
gwf run train_StructUnet8_dataA
gwf run evaluate_model_8_dataA
```

Targets may also schedule upstream dependencies. The optional ViennaRNA, CONTRAfold, and CNNfold targets reference scripts that are not included in this checkout. The current preprocessing template needs its `echo` quote corrected, and the conversion template's declared family-plot filename needs to match the converter output before relying on workflow completion tracking.

## Citation
