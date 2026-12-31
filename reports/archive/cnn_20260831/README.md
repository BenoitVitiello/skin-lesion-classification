# What changed when the CNN prioritized recall?

> This archive describes the August CNN. The [paired comparison](../../paired_20261227/README.md)
> covers two fresh 30-epoch runs under a shared protocol.

The adjusted CNN classified 1,082 of 1,494 internal test images correctly.
It recovered more of the three target categories on average, while assigning
their labels to many other images. The raw ensemble had higher accuracy and
macro-F1. **The preferred output depends on the error being measured.**

This is a retrospective experiment on [HAM10000](https://doi.org/10.1038/sdata.2018.161).
It does not establish safety, diagnostic performance in practice or superiority
over other architectures.

## One ensemble, two outputs

The raw output averages probabilities across three checkpoints of one CNN.
The adjusted output applies class multipliers and a temperature fitted on the
validation split. The optimization score gave 50% weight to mean exact recall
of `mel`, `bcc` and `akiec`, 30% to macro-F1 and 20% to balanced accuracy.
The temperature changes confidence without changing the predicted class.

| Image-level metric | Raw | Adjusted | Adjusted 95% interval |
|---|---:|---:|---:|
| Accuracy | 77.04% | 72.42% | 69.63–75.40% |
| Macro-F1 | 0.5823 | 0.5578 | 0.5032–0.6079 |
| Balanced accuracy | 61.02% | 62.43% | 57.51–67.94% |
| Mean exact recall across the three target classes | 54.65% | 72.32% | 64.89–78.77% |
| Macro ROC AUC, one vs. rest | 0.9365 | 0.9317 | 0.9127–0.9482 |
| Negative log-likelihood, lower is better | 0.667 | 0.804 | 0.731–0.874 |
| Expected calibration error, 15 bins | 6.80% | 3.22% | 2.67–5.75% |

Always predicting `nv`, the most frequent label in training, gets 1,007 images
right. The adjusted CNN improves on that by **75 images** or **5.02 percentage
points** (paired 95% interval from +0.80 to +9.47 points). A lower calibration
error here coincides with a worse log-likelihood. The adjustment did not improve
every measure of probability quality.

## Which errors matter?

![Precision and recall of the seven reference labels, with their image counts](performance.png)

- **Melanoma** (`mel`). The CNN matched 139 of 163 images, a recall of 85.28%
  (95% interval 77.69–91.88%). Of 340 predictions of melanoma, 139 were correct
  (40.88% precision). Nevi accounted for 153 of the 201 false positives.
- **Dermatofibroma** (`df`). Only 5 of 19 images were classified correctly.
  The wide recall interval (4.76–51.73%) illustrates the uncertainty on rare classes.
- **Binary grouping**. Collapsing `mel`, `bcc` and `akiec` into one group gives
  262 true positives, 30 false negatives, 281 false positives and 921 true
  negatives. Group recall was 89.73% and precision was 48.25%. A melanoma
  labeled as basal cell carcinoma counts as a hit under this rule. The
  [dataset definition](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/)
  combines actinic keratoses and intraepithelial carcinoma in `akiec`.
  This project-specific grouping cannot be interpreted as a cancer detection rate.

## Data and uncertainty

| Partition | Images | Distinct lesions |
|---|---:|---:|
| Training | 6,979 | 5,228 |
| Validation | 1,542 | 1,121 |
| Test | 1,494 | 1,121 |
| Total | 10,015 | 7,470 |

The split audit found no shared image IDs, lesion IDs or exact file duplicates
between partitions. Two pairs of byte-identical images remain within partitions,
one in training and one in validation. Patient IDs were unavailable, so multiple
lesions from a single patient may span partitions.

The [audit method](../../../docs/PREDICTION_RIGOR.md) uses 2,000 bootstrap samples
of whole lesions with replacement (seed 20260907). Each sample retains all
images of a selected lesion. Percentile intervals describe image-level scores
conditional on this fitted model and split. They omit variation from retraining,
site changes and previous inspection of the test set.

## What can be reproduced?

The [aggregate confusion matrix](confusion_matrix.csv) contains reference classes
in rows and predicted classes in columns. From the repository root, recompute
the adjusted classification scores and draw the chart without any patient-level files.

```bash
python reports/archive/cnn_20260831/render.py --output /tmp/ham10000-performance.png
```

Raw scores, probability metrics and bootstrap intervals require the original
experiment files. Those files remain private. A local replay with the saved
weights, split and calibration reproduced all 1,494 rows of the prediction CSV
byte for byte. A separate rerun of the bootstrap reproduced the estimates
and intervals.

| Experiment detail | Recorded setting |
|---|---|
| Run | `custom_cnn_20260831_cpu`, schema 7, seed 42 |
| Inputs | Padded 160 × 160 RGB images, age, sex and lesion location |
| Training | Compact CNN, AdamW, initial learning rate 0.0003, cosine schedule, batch size 64, 30 epochs |
| Checkpoints | Epochs 23, 22 and 21, selected on validation |
| Inference | Original image and six additional views under `legacy_v1`, temperature 0.8 |
| Environment | macOS CPU, Python 3.11.9, TensorFlow 2.21.0, Keras 3.14.0, NumPy 2.4.4 |

This run predates the current source snapshot. It was trained with uncommitted
changes and different dependency versions. The legacy view sequence repeats
the 180° rotation. New finalizations use distinct views under `dihedral_v2`.
A fresh training run is a new experiment and may produce different scores.

The [earlier comparison with EfficientNetB0](../comparison_20260827/README.md)
used a different calibration protocol. A fair comparison would freeze the protocol
before evaluation, repeat training with several seeds and evaluate on an independent
dataset with compatible labels.
