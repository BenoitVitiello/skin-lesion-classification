# Optional Colab comparison

The [notebook](../notebooks/colab_model_comparison.ipynb) compares a
warm-started CNN with EfficientNetB0. The GPU workflow is unverified.
No Colab scores are reported.

## Prepare private inputs

A fresh clone contains neither HAM10000 nor a trained CNN. Follow the
[local training guide](TRAINING.md) first. Use a completed 160 px
custom CNN run with tabular metadata and the full HAM10000 split.
Its directory must contain `models/custom_cnn_best.keras`, `run_config.json`,
`splits.csv` and `tabular_preprocessor.json`.

From the repository root, replace `custom_cnn_rtx` with that run's name.

```bash
python3 scripts/package_colab.py --include-data \
  --source-run results/custom_cnn_rtx \
  --output-dir "dist/colab_$(date +%Y%m%d_%H%M%S)"
```

The exporter refuses to overwrite an existing archive. Keep all three files
private. `skin_cancer_colab_code.zip` includes the source model, split paths
and run configuration. `HAM10000_data.zip` contains the images and metadata.
`package_manifest.json` records file names and SHA-256 hashes.

## Run on a GPU

1. Place the three files together in a private Drive folder such as
   `My Drive/skin-lesion-classification`. Only upload data you may use there.
2. Open the notebook in Colab. Select a GPU runtime with Python 3.11 or 3.12.
   Review the Drive permissions, set `DRIVE_PROJECT` to that folder and
   pick a fresh `EXPERIMENT_ID` for each new comparison.
3. Run the cells in order. They verify the archives, extract images to
   temporary storage, install the isolated [GPU dependencies](../requirements-colab.txt)
   and check that TensorFlow sees a GPU and can load the source checkpoint.
4. Results and logs go to `DRIVE_PROJECT/colab_experiments/EXPERIMENT_ID`.
   Finished runs can be reused. An interrupted run is preserved and its
   optimizer does not resume automatically.

## Interpret the comparison

| Model | Initialization | Input | Additional training |
|---|---|---|---|
| Custom CNN | Source weights, new optimizer | 160 px + metadata | Up to 15 epochs at 3e-5 |
| EfficientNetB0 | ImageNet weights | 224 px + metadata | Up to 25 epochs, first 3 with the backbone frozen |

The models share lesion partitions, validation macro-F1 selection,
one checkpoint each and eight views at inference. Post-processing is fitted
on validation. The original source CNN had already trained for 30 epochs.
Record your own source budget when comparing the two pipelines.

The original test split was previously inspected. Comparisons on it are
exploratory. The [prediction audit](PREDICTION_RIGOR.md) explains the
lesion bootstrap, binary grouping and limitations of each estimate.

See the [Colab FAQ](https://research.google.com/colaboratory/faq.html)
for storage and runtime limits.
