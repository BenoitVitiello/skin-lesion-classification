# Compact CNN and EfficientNetB0 on HAM10000

After validation-based adjustment, **EfficientNetB0 classified 72 more test
images correctly**. It gained 59 correct classifications on nevi and 32 on
benign keratosis-like lesions, but identified 30 fewer of the 163 images
labeled melanoma. The two models agreed on the correct label for 995 images.
Only the CNN was correct for 106 images, only EfficientNetB0 for 178, and
both were wrong for 215.

These are results from one 30-epoch run per model on a previously inspected
internal split. The comparison is exploratory and has no clinical validation.
The [August CNN](../archive/cnn_20260831/README.md) and
[earlier comparison](../archive/comparison_20260827/README.md) used different inference protocols.

## Test results after adjustment

All four scores use a 0–100 scale in this table. The difference is
EfficientNetB0 minus the compact CNN, measured in points.

| Metric | CNN | EfficientNetB0 | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|
| Accuracy | 73.69 | 78.51 | +4.82 | +2.30 to +7.56 |
| Macro-F1 | 55.67 | 67.76 | +12.09 | +6.37 to +17.54 |
| Balanced accuracy | 62.30 | 70.70 | +8.39 | +2.52 to +14.33 |
| Mean exact recall for `mel`, `bcc`, `akiec` | 72.54 | 66.59 | −5.96 | −13.07 to +1.55 |

The interval for mean target recall includes zero. This sample leaves
uncertainty about which model has higher recall across those three classes.
The mixed `akiec` category includes actinic keratoses and intraepithelial
carcinoma in the [dataset definition](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/).
The average is specific to this experiment.

### Which mistakes changed?

| Reference label | Images | CNN correct | EfficientNetB0 correct |
|---|---:|---:|---:|
| Melanocytic nevi | 1,007 | 783 | 842 |
| Melanoma | 163 | 139 | 109 |
| Benign keratosis-like lesions | 155 | 74 | 106 |
| Basal cell carcinoma | 79 | 54 | 56 |
| Actinic keratoses and intraepithelial carcinoma | 50 | 32 | 31 |
| Vascular lesions | 21 | 14 | 19 |
| Dermatofibroma | 19 | 5 | 10 |
| **Total** | **1,494** | **1,101** | **1,173** |

For melanoma the CNN achieved 85.28% recall (139/163) and 43.30% precision
(139/321). EfficientNetB0 achieved 66.87% recall (109/163) and 42.91%
precision (109/254). The CNN made 182 false positive melanoma predictions
and EfficientNetB0 made 145. Estimates for rare classes are sensitive to
individual errors. One more correct dermatofibroma classification would
change its recall by 5.26 points.

The [CNN matrix](custom_cnn_matrix.csv) and [EfficientNetB0 matrix](efficientnetb0_matrix.csv)
use rows for reference labels and columns for predictions.

## How class adjustment changed each model

The raw output averages probabilities across checkpoints and image views.
The adjusted output gives extra weight to target-class recall. Both models
gained recall on average across the targets and lost overall accuracy.

| Model and output | Accuracy | Macro-F1 | Balanced accuracy | Mean target recall |
|---|---:|---:|---:|---:|
| Compact CNN, raw | 76.37% | 0.5517 | 58.11% | 56.14% |
| Compact CNN, adjusted | 73.69% | 0.5567 | 62.30% | 72.54% |
| EfficientNetB0, raw | 81.26% | 0.6823 | 68.77% | 56.08% |
| EfficientNetB0, adjusted | 78.51% | 0.6776 | 70.70% | 66.59% |

Calibration also involves trade-offs. Negative log-likelihood increased
from 0.683 to 0.796 for the CNN and from 0.521 to 0.612 for EfficientNetB0.
Lower is better. These adjusted probabilities should be interpreted with care.

## What the two runs share

| Partition | Images | Lesions |
|---|---:|---:|
| Training | 6,979 | 5,228 |
| Validation | 1,542 | 1,121 |
| Test | 1,494 | 1,121 |

Both models use the same seven labels, padded 160 × 160 images, age, sex
and lesion location. EfficientNetB0 reuses the CNN split manifest. Each
metadata encoder is fitted on training rows only. The audit checks the
original metadata, image IDs, lesion IDs and exact file duplicates across
partitions. Patient identifiers are unavailable.

Each run uses one training seed (42) and 30 epochs of 110 batches of 64.
Class-balanced sampling with exponent 0.45 allows repeats, so an epoch
need not contain every training image. Both runs use the same augmentation
policy, cross-entropy with label smoothing, AdamW, cosine learning-rate decay
and an exponential moving average of the weights.

The compact CNN starts from random weights. EfficientNetB0 uses ImageNet
weights and a frozen backbone for five epochs. The next 25 epochs fine-tune
the last 40 eligible weighted layers, keeping batch normalization frozen.
The base learning rate drops from 0.0003 to 0.00003 at that transition.
This compares two training strategies. The effect of pretraining alone
cannot be isolated.

### How checkpoints and class adjustments are selected

![Training and validation loss with the validation selection score for each of the 30 epochs](learning_curves.png)

The [epoch records](learning_curves.csv) use one-based epoch numbers.
The score used for checkpoint selection gives 50% weight to mean exact
recall across `mel`, `bcc` and `akiec`, 30% to macro-F1 and 20% to balanced
accuracy. I gave the three target labels half the weight so that improving recall on them
could outweigh a small drop in global performance. These weights are a modelling
choice. Calling a melanoma a basal cell carcinoma counts as an error.

The CNN ensemble uses epochs 17, 21 and 30. The EfficientNetB0 ensemble
uses epochs 25, 22 and 27. The temperatures fitted on validation were 0.8
and 0.9, respectively. Each of the three checkpoints contributes seven distinct
views of each image under `dihedral_v2`. The ensemble averages the 21
probability vectors. Class multipliers and temperature are fitted separately
for each ensemble using validation predictions. The multipliers can change
the predicted class. Temperature changes the probabilities while preserving
their order.

### What the intervals cover

For each of 2,000 draws, the [paired comparison](../../scripts/paired_comparison.py)
samples 1,121 lesions with replacement and keeps all images of each sampled
lesion. The two models see the same draw. The 2.5th and 97.5th percentiles of
the paired score differences form the interval. Estimates are image-weighted.
The [aggregate JSON](paired_comparison.json) includes the seed (20260907),
individual model intervals and valid draw counts.

These intervals condition on this split and the two fitted models. They omit
variation across training seeds, clinics and devices. Earlier experiments
used the same internal test set, so this is an exploratory comparison.
An independent dataset and repeated training runs would be needed to
assess generalization. There is no clinical validation.

## Reproduce the report

After [installing the project](../../README.md#run-without-downloading-the-dataset),
run the command below from the repository root. It recomputes the four
adjusted point estimates from each confusion matrix, verifies the differences
and redraws both figures. It uses only tracked aggregate files.

```bash
python reports/paired_20261227/render.py --output-dir /tmp/ham10000-paired
```

The [paired runner](../../docs/TRAINING.md#train-both-models-under-the-same-protocol)
exports these files after training both models. Regenerating bootstrap
intervals requires the individual predictions and lesion assignments.
The images, weights and individual records remain outside Git.

Both models used the same training code for the reported runs. The
[current training script](../../src/train.py) has since been refactored.
The [inference code](../../src/inference.py) compares model configurations
and weights so that different archive timestamps cannot give a checkpoint
two votes. The [inference tests](../../tests/test_inference.py) cover this case.

The runs used macOS on Apple silicon, the synchronous CPU runtime, Python
3.11.9, TensorFlow 2.18.1, Keras 3.14.0, NumPy 1.26.4, pandas 3.0.6
and scikit-learn 1.8.0. A fresh run may differ across platforms.
