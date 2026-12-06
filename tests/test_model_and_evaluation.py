import unittest

import numpy as np
import torch
import torch.nn as nn

from src.config import Config
from src.evaluation import (PlattScaler, compute_metrics, delong_test, patient_bootstrap,
                            select_threshold, stratified_auc)
from src.model import EMA, MelanomaClassifier, build_optimizer, build_scheduler, d4_views
from src.xai_gradcam import central_disc, gradcam_pp, occlusion_report


class ModelTests(unittest.TestCase):
    def test_whole_network_trains(self):
        for arch in ("efficientnet_b4", "resnet18"):
            model = MelanomaClassifier(arch, pretrained=False)
            out = model(torch.randn(2, 3, 64, 64))
            self.assertEqual(tuple(out.shape), (2,))
            out.sum().backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()), arch)
            optimized = {id(p) for g in build_optimizer(model, Config()).param_groups for p in g["params"]}
            self.assertEqual(optimized, {id(p) for p in model.parameters()})

    def test_ema_averages_weights_and_buffers(self):
        model = nn.BatchNorm1d(3)
        ema = EMA(model, decay=0.9)
        with torch.no_grad():
            model.weight.fill_(2.0)
            model.running_mean.fill_(1.0)
        ema.update(model)
        torch.testing.assert_close(ema.module.weight, torch.full((3,), 1.1))
        torch.testing.assert_close(ema.module.running_mean, torch.full((3,), 0.1))

    def test_learning_rate_warms_up_and_decays(self):
        opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
        sched = build_scheduler(opt, 10, Config(epochs=5, warmup_epochs=1))
        lrs = []
        for _ in range(50):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        self.assertEqual(int(np.argmax(lrs)), 9)
        self.assertLess(lrs[-1], 0.02)

    def test_tta_uses_exactly_the_views_requested(self):
        x = torch.arange(16.0).reshape(1, 1, 4, 4)
        self.assertEqual(len({tuple(v.flatten().tolist()) for v in d4_views(x, 8)}), 8)
        with self.assertRaises(ValueError):
            d4_views(x, 10)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = (rng.random(4000) < 0.05).astype(int)
        # Logits desplazados hacia arriba, como tras sobremuestrear melanomas.
        self.logits = rng.normal(0, 1, 4000) + 2 * self.y + 3
        self.p = PlattScaler().fit(self.y, self.logits)(self.logits)

    def test_threshold_reaches_sensitivity_and_is_tight(self):
        t = select_threshold(self.y, self.p, 0.90)
        self.assertGreaterEqual(compute_metrics(self.y, self.p, t)["sensitivity"], 0.90)
        self.assertLess(compute_metrics(self.y, self.p, np.nextafter(t, 1))["sensitivity"], 0.90 + 1e-9)

    def test_platt_corrects_prevalence_without_changing_ranking(self):
        raw = 1 / (1 + np.exp(-self.logits))
        self.assertGreater(raw.mean(), 0.8)
        self.assertAlmostEqual(self.p.mean(), self.y.mean(), places=3)
        self.assertTrue((np.argsort(raw) == np.argsort(self.p)).all())

    def test_platt_rejects_inverted_model(self):
        with self.assertRaises(ValueError):
            PlattScaler().fit(self.y, -self.logits)

    def test_patient_bootstrap_is_wider_when_images_repeat(self):
        y, p = np.tile(self.y[:600], 5), np.tile(self.p[:600], 5)
        by_image = patient_bootstrap(np.arange(3000), y, p, 0.05, 200)["auc_roc"]
        by_patient = patient_bootstrap(np.tile(np.arange(600), 5), y, p, 0.05, 200)["auc_roc"]
        self.assertGreater(by_patient[1] - by_patient[0], 1.5 * (by_image[1] - by_image[0]))

    def test_delong_matches_auc_difference(self):
        rng = np.random.default_rng(1)
        noisy = self.p + rng.normal(0, 1, len(self.p))
        result = delong_test(self.y, noisy, self.p)
        expected = compute_metrics(self.y, self.p, 0)["auc_roc"]
        from sklearn.metrics import roc_auc_score
        self.assertAlmostEqual(result["delta_auc"], expected - roc_auc_score(self.y, noisy), places=9)
        self.assertLess(result["p_value"], 0.001)

    def test_stratified_auc_unmasks_a_shortcut(self):
        rng = np.random.default_rng(2)
        hospital = rng.integers(0, 2, 4000)
        y = (rng.random(4000) < np.where(hospital, 0.4, 0.02)).astype(int)
        p = hospital + rng.normal(0, 0.01, 4000)     # solo reconoce el hospital
        self.assertGreater(compute_metrics(y, p.clip(0, 1), 0.5)["auc_roc"], 0.75)
        self.assertAlmostEqual(stratified_auc(y, p, hospital), 0.5, delta=0.06)


class BorderModel(nn.Module):
    """Modelo tramposo: solo mira los bordes de la imagen."""

    def features(self, x):
        return x.mean(1, keepdim=True) * ~central_disc(x.shape[-1])

    def forward_head(self, f):
        return f.mean(dim=(2, 3)).squeeze(1) * 10

    def forward(self, x):
        return self.forward_head(self.features(x))


class ShortcutTests(unittest.TestCase):
    def test_central_disc_is_half_the_image(self):
        self.assertAlmostEqual(central_disc(380).float().mean().item(), 0.5, places=2)

    def test_gradcam_shows_activation_on_the_border(self):
        cam, _ = gradcam_pp(BorderModel(), torch.ones(1, 3, 32, 32))
        self.assertGreater(cam[0, 0, 0], 0.9)
        self.assertLess(cam[0, 16, 16], 0.1)

    def test_occlusion_report_catches_a_border_shortcut(self):
        y = torch.tensor([0.0, 1.0] * 50)
        x = torch.randn(100, 3, 32, 32)
        x[:, :, :2] += y[:, None, None, None] * 5
        report = occlusion_report(BorderModel(), [(x, y)], torch.device("cpu"))
        self.assertGreater(report["solo_periferia"], 0.99)
        self.assertLess(report["solo_centro"], 0.75)


if __name__ == "__main__":
    unittest.main()
