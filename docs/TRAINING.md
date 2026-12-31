# Training and evaluation

Follow the [installation steps](../README.md#run-without-downloading-the-dataset).
Run commands from the repository root with the virtual environment active.

## Check the data

Extract the two HAM10000 image archives and keep the original filenames.

```text
data/
  HAM10000_metadata.csv
  HAM10000_images_part_1/
  HAM10000_images_part_2/
```

```bash
make data-check
make smoke
```

The smoke test trains for one epoch on a small subset and checks the full pipeline.
Its scores have no benchmark value. On macOS, if TensorFlow stalls during resizing,
use `make smoke PYTHON='python -m src.local_runtime'` for synchronous input processing.

## Train both models under the same protocol

```bash
make paired
```

The [runner](../scripts/run_paired_training.sh) trains the CNN, reuses its split for
EfficientNetB0 and checks for overlap. It fits the class multipliers and temperature
on validation for both models before evaluating either on the test set. The first
EfficientNetB0 run needs the ImageNet weights in the Keras cache or network access.

Each run writes to a new directory. Set `STAMP` to choose a shared suffix, for example
`STAMP=trial01 make paired`. Existing directories are protected.

| Output | Contents |
|---|---|
| `results/paired_cnn_<stamp>/` | CNN checkpoints, split, training arguments, metrics and predictions |
| `results/paired_effb0_<stamp>/` | Corresponding EfficientNetB0 files |
| `results/paired_report_<stamp>/` | Confusion matrices, learning curves, paired intervals and figures |

[Model settings](../src/config.py) include the optimizer, sampling power and
augmentation strength. The [experiment report](../reports/paired_20261227/README.md)
documents the exact training schedule. For a single run, use `python -m src.train --help`.
`--seed` controls training, while `--split-seed` controls partitioning.
`--split-manifest` reuses a saved partition. `--initial-run-dir` also restores the CNN
weights and metadata encoder with a fresh optimizer.

## Hardware

- On the original Apple silicon CPU setup, use `LOCAL_CPU=1 make paired`.
  The cached training and validation images alone require about 2.44 GiB of RAM.
- For NVIDIA on Linux or WSL2, install `python -m pip install -r requirements-gpu.txt`
  and verify that `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`
  lists the GPU.
- The [Colab notebook](COLAB_TRAINING.md) runs a separate warm-start experiment.

## Reuse a trained model

For a single training run, replace `my_run` with its directory name. Use the same
checkpoints and image views for validation and test. The default is three checkpoints
and six additional views. Changing either setting requires refitting on validation.

```bash
python scripts/finalize_run.py --run-name my_run
python -m src.evaluate --run-name my_run
python scripts/audit_data_integrity.py --run-name my_run --hash-check
```

The [prediction audit](PREDICTION_RIGOR.md) uses saved probabilities to estimate
uncertainty without reloading the model. To test an independent labeled dataset,
supply a CSV with `image_path`, a mapped HAM10000 `dx` or integer `label`, and the
available IDs and metadata (`age`, `sex`, `localization`).

```bash
python scripts/evaluate_external.py --manifest data/external/manifest.csv --run-name my_run
```

The evaluator rejects known ID or path overlap. Renamed images and patients with
missing or inconsistent identifiers still require independent checks.
