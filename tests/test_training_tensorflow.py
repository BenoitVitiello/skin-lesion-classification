import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock


@unittest.skipUnless(
    os.environ.get("RUN_TENSORFLOW_TESTS") == "1",
    "Set RUN_TENSORFLOW_TESTS=1 to run TensorFlow integration tests.",
)
class TensorFlowTrainingTests(unittest.TestCase):
    def test_cli_accepts_legacy_metric_aliases_but_normalizes_them(self):
        from src.train import parse_args

        args = parse_args(
            [
                "--monitor-metric",
                "tuned_clinical_score",
                "--scale-objective",
                "clinical_score",
            ]
        )
        self.assertEqual(
            args.monitor_metric,
            "tuned_sensitivity_weighted_score",
        )
        self.assertEqual(args.scale_objective, "sensitivity_weighted_score")

    def test_checkpoints_keep_earlier_ties_and_skip_worse_epochs(self):
        from src.callbacks import TopKCheckpoint
        from src.config import resolve_results_paths

        with tempfile.TemporaryDirectory() as tmp:
            paths = resolve_results_paths(Path(tmp), "trial")
            paths["checkpoints_dir"].mkdir(parents=True)
            model = Mock()
            model.save.side_effect = lambda name: Path(name).write_text(Path(name).name)
            callback = TopKCheckpoint(paths, "val_macro_f1", 2)
            callback.set_model(model)

            for epoch, score in enumerate([0.6, 0.8, 0.6, 0.4, float("nan"), 0.8, 0.7]):
                callback.on_epoch_end(epoch, {"val_macro_f1": score})

            saved = json.loads(paths["top_k_manifest"].read_text())["checkpoints"]
            self.assertEqual([entry["epoch"] for entry in saved], [2, 6])
            self.assertEqual(paths["best_model_path"].read_text(), Path(saved[0]["path"]).name)
            self.assertEqual(set(paths["checkpoints_dir"].iterdir()), {Path(entry["path"]) for entry in saved})
            self.assertEqual(model.save.call_count, 3)

    def test_paired_training_defaults(self):
        from src.train import parse_args

        for family in ("custom_cnn", "transfer"):
            with self.subTest(family=family):
                args = parse_args(["--model-family", family])
                self.assertEqual((args.seed, args.split_seed), (42, 42))
                self.assertEqual((args.image_size, args.resize_mode, args.batch_size, args.epochs), (160, "pad", 64, 30))
                self.assertEqual((args.optimizer, args.lr_schedule, args.learning_rate), ("adamw", "cosine", 3e-4))
                self.assertEqual((args.sampling_power, args.loss, args.top_k_checkpoints), (0.45, "ce", 3))
                self.assertTrue(args.augmentation and args.tabular and args.balanced_sampling and args.ema)
                self.assertEqual(args.monitor_metric, "tuned_sensitivity_weighted_score")
                if family == "transfer":
                    self.assertEqual((args.backbone, args.backbone_weights), ("efficientnetb0", "imagenet"))
                    self.assertEqual((args.freeze_epochs, args.finetune_learning_rate, args.unfreeze_last_n), (5, 3e-5, 40))
                    self.assertTrue(args.freeze_batch_norm)


if __name__ == "__main__":
    unittest.main()
