# Auditing saved predictions

After [training and evaluation](TRAINING.md), run the audit from the repository root.
Use the name of a completed run and a new output directory.

```bash
python -m scripts.audit_prediction_rigor \
  --run-dir results/my_run \
  --output-dir "results/my_run/audit_$(date +%Y%m%d_%H%M%S)" \
  --replicates 2000 --seed 20260907
```

The audit reads saved predictions and split assignments. It writes estimates,
input hashes and valid replicate counts to `audit.json`, a summary to `REPORT.md`,
and subgroup estimates to `subgroups.csv`. It never refits a model or threshold.

## How to read the estimates

Several photos can depict the same lesion. Each bootstrap draw samples whole lesions
with replacement and keeps all their images. Scores are image-weighted. The model
and the baseline use the same draws. The baseline predicts the most common label
in the original training set, before balanced sampling.

The 95% intervals cover resampling variability for this fitted model and split.
They exclude retraining and changes in site or device. Lesion IDs cannot establish
patient independence. The internal test set was inspected during earlier experiments.

| Metric | What counts as a hit |
|---|---|
| `malignant_class_recall` | Exact label, averaged equally across `mel`, `bcc` and `akiec` |
| `malignant_sensitivity` | Any of those three labels given a true label in the group |
| `malignant_precision` | A true label in the group given a prediction in the group |

The group includes the mixed `akiec` class. These are experimental definitions.
The binary metrics cannot establish clinical utility. Undefined ratios are excluded
per metric. Macro-F1 keeps all seven classes and scores undefined class F1 as zero.

## Subgroups

The audit groups predictions by age, sex, location and verification method.
It flags groups with fewer than 30 lesions or fewer than 20 positive or negative
lesions. A single lesion gives no interval. Small groups with no observed errors
can have zero-width intervals. These comparisons are descriptive, with no adjustment
for multiple tests. Different class mixes can also affect the scores.
