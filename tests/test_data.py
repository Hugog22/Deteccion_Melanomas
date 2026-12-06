import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import Config
from src.data_pipeline import (ISICDataset, get_transforms, load_isic2020, make_train_loader,
                               patient_level_split, prepare_data, square_crop_resize)
from tests.helpers import make_synthetic_dataset

REAL_CSV = Config().csv_path


class SplitTests(unittest.TestCase):
    def test_no_patient_appears_in_two_splits(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"patient_id": rng.choice([f"p{i}" for i in range(60)], 500),
                           "label": rng.integers(0, 2, 500)})
        out = patient_level_split(df)
        self.assertEqual(out.groupby("patient_id")["split"].nunique().max(), 1)
        self.assertEqual(set(out["split"]), {"train", "val", "test"})

    def test_missing_patient_id_is_rejected(self):
        df = pd.DataFrame({"patient_id": ["a", None], "label": [0, 1]})
        with self.assertRaises(ValueError):
            patient_level_split(df)

    @unittest.skipUnless(REAL_CSV.exists(), "requiere el CSV de ISIC 2020")
    def test_real_split_matches_published_results(self):
        out = patient_level_split(load_isic2020(REAL_CSV)).groupby("split")["label"].agg(["size", "sum"])
        self.assertEqual(out.loc["train"].tolist(), [23370, 390])
        self.assertEqual(out.loc["val"].tolist(), [5011, 98])
        self.assertEqual(out.loc["test"].tolist(), [4745, 96])


class PreprocessingTests(unittest.TestCase):
    def test_aspect_ratio_leaves_no_trace(self):
        """Misma escena con distinta proporción → misma imagen de entrada."""
        outputs = []
        for width in (400, 532, 712):
            yy, xx = np.mgrid[:400, :width]
            r = np.hypot(yy - 199.5, xx - (width - 1) / 2)
            scene = (127 + 120 * np.cos(r / 25)).astype(np.uint8)
            img = Image.fromarray(np.stack([scene] * 3, -1))
            outputs.append(np.asarray(square_crop_resize(img, 128)).astype(int))
        for other in outputs[1:]:
            self.assertLessEqual(np.abs(outputs[0] - other).max(), 1)

    def test_transforms_have_no_invalid_arguments(self):
        """albumentations solo AVISA si un argumento no existe, y lo ignora."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for train in (True, False):
                t = get_transforms(train, 64)
                out = t(image=np.random.default_rng(0).integers(0, 255, (96, 96, 3), dtype=np.uint8))
                self.assertEqual(tuple(out["image"].shape), (3, 64, 64))


class LoaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        make_synthetic_dataset(tmp.name)
        self.cfg = Config(data_dir=tmp.name, img_size=32, cache_size=48, batch_size=16,
                          epoch_size=400, positive_fraction=0.25, num_workers=0)

    def test_cache_is_reusable_without_originals_and_complete(self):
        first = prepare_data(self.cfg)
        for p in self.cfg.images_dir.glob("*.jpg"):
            p.unlink()
        pd.testing.assert_frame_equal(first, prepare_data(self.cfg))
        Path(first["path"].iloc[0]).unlink()
        with self.assertRaises(FileNotFoundError):   # nunca descarta imágenes en silencio
            prepare_data(self.cfg)

    def test_sampler_reaches_requested_fraction(self):
        loader = make_train_loader(prepare_data(self.cfg), self.cfg)
        labels = torch.cat([y for _, y in loader])
        self.assertAlmostEqual(labels.mean().item(), 0.25, delta=0.08)

    def test_workers_produce_different_augmentations(self):
        df = prepare_data(self.cfg)
        df["path"] = df["path"].iloc[0]             # todas las imágenes iguales
        cfg = Config(**{**self.cfg.__dict__, "num_workers": 2, "epoch_size": 32})
        batches = [x for x, _ in make_train_loader(df, cfg)]   # un lote por worker
        self.assertEqual(len(batches), 2)
        self.assertFalse(torch.allclose(batches[0], batches[1]))

    def test_unreadable_image_fails_loudly(self):
        df = prepare_data(self.cfg)
        df["path"] = "no_existe.jpg"
        with self.assertRaises(OSError):
            ISICDataset(df, "val", 32)[0]


if __name__ == "__main__":
    unittest.main()
