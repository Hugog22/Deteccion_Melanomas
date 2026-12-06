"""Explicabilidad: Grad-CAM++ y pruebas de oclusión para detectar atajos.

Los mapas muestran TODA la activación. Una versión anterior ponía a cero los
bordes, justo donde aparecen los atajos (reglas, viñeteo...), de modo que casi
nunca se habría podido detectar un sesgo en la periferia.
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data_pipeline import IMAGENET_MEAN, IMAGENET_STD, ISICDataset
from src.model import MelanomaClassifier, autocast_for


def gradcam_pp(model: MelanomaClassifier, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Grad-CAM++ hacia "melanoma". Devuelve (mapas en [0, 1], logits)."""
    model.eval()
    with torch.no_grad():
        fmap = model.features(x)
    fmap = fmap.detach().requires_grad_(True)
    logits = model.forward_head(fmap)
    grad = torch.autograd.grad(logits.sum(), fmap)[0]

    with torch.no_grad():
        denom = 2 * grad**2 + (fmap * grad**3).sum(dim=(2, 3), keepdim=True)
        alpha = grad**2 / torch.where(denom.abs() > 1e-12, denom, torch.ones_like(denom))
        weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * fmap).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    return cam[:, 0].cpu().numpy(), logits.detach().cpu().numpy()


def central_disc(size: int, device=None) -> torch.Tensor:
    """Disco central que ocupa la mitad de la imagen (máscara booleana)."""
    c = torch.arange(size, device=device) - (size - 1) / 2
    return (c[:, None] ** 2 + c[None, :] ** 2) <= (size**2) * 0.5 / np.pi


def _keep_only(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Tapa lo que queda fuera de `keep` con el color medio de lo visible."""
    mean = (x * keep).sum(dim=(2, 3), keepdim=True) / keep.sum()
    return torch.where(keep, x, mean)


@torch.no_grad()
def occlusion_report(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """AUC con la imagen entera, viendo solo el centro y viendo solo la periferia.

    Cada mitad ocupa el mismo área. Si "solo periferia" se acerca a "completa", el
    modelo apenas necesita la lesión: señal de que usa atajos. (No tiene por qué
    bajar a 0,5: hay lesiones grandes o descentradas que llegan al borde.)
    """
    model.eval()
    labels, scores = [], {"completa": [], "solo_centro": [], "solo_periferia": []}
    for x, y in loader:
        x = x.to(device)
        disc = central_disc(x.shape[-1], device)
        with autocast_for(device):
            for name, view in (("completa", x), ("solo_centro", _keep_only(x, disc)),
                               ("solo_periferia", _keep_only(x, ~disc))):
                scores[name].append(model(view).float().cpu())
        labels.append(y)
    y = torch.cat(labels).numpy()
    return {name: float(roc_auc_score(y, torch.cat(s).numpy())) for name, s in scores.items()}


def plot_gradcam(model: MelanomaClassifier, dataset: ISICDataset, device: torch.device, save_path,
                 n_per_class: int = 4, seed: int = 42) -> None:
    """Imágenes al azar de cada clase (sin escoger las que quedan bien) con su mapa."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    chosen = []
    for label in (1, 0):
        pool = np.flatnonzero(dataset.labels == label)
        chosen += list(rng.choice(pool, min(n_per_class, len(pool)), replace=False))
    x = torch.stack([dataset[i][0] for i in chosen])
    cams, logits = gradcam_pp(model, x.to(device))
    images = x.permute(0, 2, 3, 1).numpy() * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    outside = ~central_disc(x.shape[-1]).numpy()

    fig, axes = plt.subplots(2, len(chosen), figsize=(2.6 * len(chosen), 5.8), squeeze=False)
    for col, i in enumerate(chosen):
        peripheral = cams[col][outside].sum() / max(cams[col].sum(), 1e-12)
        axes[0, col].imshow(images[col].clip(0, 1))
        axes[0, col].set_title("melanoma" if dataset.labels[i] else "benigna", fontsize=9)
        axes[1, col].imshow(images[col].clip(0, 1))
        axes[1, col].imshow(cams[col], cmap="jet", alpha=0.4, vmin=0, vmax=1)
        axes[1, col].set_title(f"logit {logits[col]:.2f}\nperiferia {peripheral:.0%}", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Grad-CAM++ hacia melanoma (una activación uniforme daría periferia 50 %)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
