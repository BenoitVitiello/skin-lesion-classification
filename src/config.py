from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_RUN_NAME = None

# Classes
CLASS_TO_INDEX = {
    "nv": 0,
    "mel": 1,
    "bkl": 2,
    "bcc": 3,
    "akiec": 4,
    "vasc": 5,
    "df": 6,
}
INDEX_TO_CLASS = {idx: name for name, idx in CLASS_TO_INDEX.items()}
NUM_CLASSES = len(CLASS_TO_INDEX)
MALIGNANT_CLASSES = ("mel", "bcc", "akiec")
MALIGNANT_INDICES = tuple(CLASS_TO_INDEX[name] for name in MALIGNANT_CLASSES)

# Data split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
MAX_DROPPED_FRACTION = 0.02

# Model defaults
RANDOM_SEED = 42
IMAGE_SIZE = 160
BATCH_SIZE = 64
EPOCHS = 30
MODEL_FAMILY = "custom_cnn"  # custom_cnn | transfer
MODEL_SIZE = "compact"  # compact | base | large
BACKBONE = "efficientnetb0"  # efficientnetb0 | resnet50 | mobilenetv3small
BACKBONE_WEIGHTS = "imagenet"  # imagenet | none
FREEZE_EPOCHS = 5
FINETUNE_LEARNING_RATE = 3e-5
UNFREEZE_LAST_N = 40
FREEZE_BATCH_NORM = True
LEARNING_RATE = 3e-4
OPTIMIZER = "adamw"  # adam | adamw
LR_SCHEDULE = "cosine"  # fixed | cosine
LR_WARMUP_FRACTION = 0.08
WARMUP_START_FACTOR = 0.10
WEIGHT_DECAY = 1e-4
MIN_LR = 1e-6
GRADIENT_CLIPNORM = 1.0
USE_EMA = True
RESIZE_MODE = "pad"  # pad | stretch
AUGMENTATION_STRENGTH = "medium"  # light | medium | strong
CACHE_DATASETS = False

LOSS = "ce"  # ce | focal
LABEL_SMOOTHING = 0.03
FOCAL_GAMMA = 2.0
FOCAL_ALPHA_POWER = 0.35

USE_TABULAR_FEATURES = True
USE_BALANCED_SAMPLING = True
# 0.0 keeps the natural train prior, 1.0 samples classes uniformly.
CLASS_SAMPLING_POWER = 0.45
USE_CLASS_WEIGHTS = False
CLASS_WEIGHT_MAX = 5.0

MIXUP_ALPHA = 0.0

EARLY_STOPPING_PATIENCE = 7
REDUCE_LR_PATIENCE = 4
REDUCE_LR_FACTOR = 0.5
MONITOR_METRIC = "tuned_sensitivity_weighted_score"
SCALE_OBJECTIVE = "sensitivity_weighted_score"
TOP_K_CHECKPOINTS = 3
EPOCH_SCALE_TUNING = True
INFERENCE_SCALE_ROUNDS = 4
TEMPERATURE_SCALE_VALUES = (
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    1.00,
    1.10,
    1.25,
    1.50,
    1.75,
    2.00,
    2.50,
    3.00,
)
CALIBRATION_BINS = 15

# Evaluation
TTA_ROUNDS = 6


def normalize_model_family(model_family: str | None = None) -> str:
    value = str(model_family or MODEL_FAMILY).lower()
    if value == "custom_cnn":
        return "custom_cnn"
    if value == "transfer":
        return "transfer"
    raise ValueError("model_family must be 'custom_cnn' or 'transfer'.")


def is_custom_cnn(model_family: str | None = None) -> bool:
    return normalize_model_family(model_family) == "custom_cnn"


def best_model_filename(model_family: str | None = None) -> str:
    if normalize_model_family(model_family) == "transfer":
        return "transfer_best.keras"
    return "custom_cnn_best.keras"


def resolve_results_paths(
    results_dir: Path,
    run_name: str | None = DEFAULT_RUN_NAME,
    model_family: str | None = None,
) -> dict[str, Path]:
    run_dir = results_dir if run_name in (None, "") else (results_dir / run_name)
    model_dir = run_dir / "models"
    checkpoints_dir = model_dir / "checkpoints"
    plots_dir = run_dir / "plots"
    custom_cnn_best_model_path = model_dir / "custom_cnn_best.keras"
    transfer_best_model_path = model_dir / "transfer_best.keras"
    return {
        "root_results_dir": results_dir,
        "run_name": Path(run_dir).name if run_name else "",
        "run_dir": run_dir,
        "results_dir": results_dir,
        "model_dir": model_dir,
        "checkpoints_dir": checkpoints_dir,
        "plots_dir": plots_dir,
        "best_model_path": model_dir / best_model_filename(model_family),
        "custom_cnn_best_model_path": custom_cnn_best_model_path,
        "transfer_best_model_path": transfer_best_model_path,
        "split_manifest": run_dir / "splits.csv",
        "split_report": run_dir / "split_report.json",
        "history": run_dir / "history.json",
        "run_config": run_dir / "run_config.json",
        "top_k_manifest": run_dir / "top_k_checkpoints.json",
        "val_metrics": run_dir / "val_metrics.json",
        "training_summary": run_dir / "training_summary.json",
        "tabular_preprocessor": run_dir / "tabular_preprocessor.json",
        "inference_scales": run_dir / "inference_scales.json",
        "temperature_calibration": run_dir / "temperature_calibration.json",
        "inference_protocol": run_dir / "inference_protocol.json",
        "postprocessing": run_dir / "postprocessing.json",
        "test_metrics": run_dir / "test_metrics.json",
        "predictions": run_dir / "predictions_test.csv",
        "error_analysis": run_dir / "error_analysis_test.json",
        "confusion_matrix": plots_dir / "confusion_matrix_test.png",
        "latest_run_pointer": results_dir / "latest_run.txt",
    }
