# Skin lesion classification on HAM10000

[![CI](https://github.com/BenoitVitiello/skin-lesion-classification/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BenoitVitiello/skin-lesion-classification/actions/workflows/ci.yml)
[Results](reports/paired_20261227/README.md) · [Training](docs/TRAINING.md) · [MIT license](LICENSE)

I compared a small CNN trained from scratch with EfficientNetB0 fine-tuned from ImageNet.
Both use a dermoscopic image, age, sex and lesion location to predict one of seven labels.

**EfficientNetB0 got 72 more images right overall. The CNN got 30 more melanoma images right.**
The CNN also made 37 more false positive melanoma predictions. Both models used the same
1,494 test images and class adjustments fitted on validation data.

| Model | Accuracy | Macro-F1 | Balanced accuracy | Melanoma recall | Melanoma false positives |
|---|---:|---:|---:|---:|---:|
| Compact CNN | 73.69% | 0.5567 | 62.30% | 139/163 (85.28%) | 182 |
| EfficientNetB0 | 78.51% | 0.6776 | 70.70% | 109/163 (66.87%) | 145 |

![Adjusted scores and paired 95% intervals. Target recall averages three classes.](reports/paired_20261227/comparison.png)

## Why these metrics?

Predicting the majority class for every image already gives 67.40% accuracy.
I used macro-F1 to give each class equal weight and checked the errors for each label.
The [full comparison](reports/paired_20261227/README.md) includes the raw scores,
the effect of class adjustments and the [learning curves](reports/paired_20261227/learning_curves.png).

Multiple images can show the same lesion. I kept each lesion in one partition and
resampled whole lesions when estimating uncertainty. Patient IDs were unavailable.

This is an exploratory comparison with one training seed per model and a previously
inspected internal test set. Neither model has external or clinical validation.

## Run without downloading the dataset

Use Python 3.11 or 3.12. The report command checks the scores against the two
confusion matrices and recreates both figures in `results/figures/`.

```bash
git clone https://github.com/BenoitVitiello/skin-lesion-classification.git
cd skin-lesion-classification
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
make report
RUN_TENSORFLOW_TESTS=1 make quality
```

## Train both models

Download [HAM10000](https://doi.org/10.7910/DVN/DBW86T) separately. Put
`HAM10000_metadata.csv`, `HAM10000_images_part_1/` and `HAM10000_images_part_2/`
under `data/`, then run `make paired`. The [training guide](docs/TRAINING.md)
covers the quick check, hardware options and output files.

The [MIT license](LICENSE) applies to the code. Images, weights and individual
predictions stay local. The [dataset](https://doi.org/10.1038/sdata.2018.161)
has its own terms.
