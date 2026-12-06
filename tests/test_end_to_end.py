"""Recorre los tres scripts con imágenes inventadas y una red diminuta."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

import evaluate_trained_model
import run_pipeline
import run_xai_only
from src.model import load_run
from tests.helpers import make_synthetic_dataset


class EndToEndTests(unittest.TestCase):
    def test_train_resume_evaluate_and_explain(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            data, ckpts, results = f"{tmp}/data", f"{tmp}/checkpoints", f"{tmp}/results"
            make_synthetic_dataset(data)

            def train(name, *extra):
                run_pipeline.main(["--data-dir", data, "--checkpoints-dir", ckpts, "--run-name", name,
                                   "--arch", "resnet18", "--no-pretrained", "--img-size", "32",
                                   "--cache-size", "48", "--epochs", "4", "--epoch-size", "128",
                                   "--positive-fraction", "0.5", "--batch-size", "16",
                                   "--lr-backbone", "1e-3", "--ema-decay", "0.5",
                                   "--num-workers", "0", *extra])

            train("a")
            with self.assertRaises(FileExistsError):      # no pisa un entrenamiento previo
                train("a")
            train("b", "--seed", "1")

            # Simula un corte antes de la última época y reanuda.
            last = Path(ckpts) / "b" / "last.pt"
            state = torch.load(last, weights_only=True)
            state["history"] = {k: v[:3] for k, v in state["history"].items()}
            torch.save(state, last)
            train("b", "--seed", "1", "--resume")
            self.assertEqual(len(json.loads((Path(ckpts) / "b" / "history.json").read_text())["val_auc"]), 4)
            with self.assertRaises(ValueError):           # reanudar con otra configuración
                train("b", "--seed", "1", "--resume", "--lr-head", "0.5")

            _, cfg, _ = load_run(Path(ckpts) / "a", torch.device("cpu"))
            self.assertEqual((cfg.arch, cfg.img_size), ("resnet18", 32))

            common = ["--data-dir", data, "--checkpoints-dir", ckpts, "--results-dir", results]
            evaluate = ["--runs", "a", "b", "--num-workers", "0", "--n-bootstrap", "50", *common]
            evaluate_trained_model.main([*evaluate, "--val-only"])
            self.assertFalse(Path(results).exists())      # validación no deja rastro del test
            evaluate_trained_model.main(evaluate)
            report = json.loads((Path(results) / "a+b" / "metrics.json").read_text())
            self.assertEqual(set(report["runs"]), {"a", "b"})
            self.assertGreater(report["test"]["auc_roc"], 0.8)   # tarea trivial: tiene que aprenderla
            for name in ("evaluation.png", "predictions_test.csv", "gradcam_a.png", "gradcam_b.png"):
                self.assertTrue((Path(results) / "a+b" / name).exists(), name)

            run_xai_only.main(["--run", "a", *common])
            self.assertTrue((Path(results) / "a" / "gradcam_val_seed42.png").exists())


if __name__ == "__main__":
    unittest.main()
