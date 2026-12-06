"""Modelo y bucle de entrenamiento."""

import copy
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.config import Config


def get_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    # En MPS (Mac), non_blocking=True entrega lotes corruptos a la GPU: solo en CUDA.
    return t.to(device, non_blocking=device.type == "cuda")


# ── Modelo ───────────────────────────────────────────────────────────────────
class MelanomaClassifier(nn.Module):
    """CNN preentrenada en ImageNet + una única neurona de salida (logit)."""

    def __init__(self, arch: str = "efficientnet_b4", pretrained: bool = True, dropout: float = 0.4):
        super().__init__()
        if arch == "efficientnet_b4":
            from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4
            net = efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features, dim = net.features, 1792
        else:
            import timm
            # num_classes=0 y global_pool="" → devuelve el mapa de características (B, C, H, W)
            self.features = timm.create_model(arch, pretrained=pretrained, num_classes=0, global_pool="")
            dim = self.features.num_features
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward_head(self, feature_map: torch.Tensor) -> torch.Tensor:
        return self.head(feature_map.mean(dim=(2, 3))).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.features(x))


class EMA:
    """Media móvil exponencial de pesos Y buffers (BatchNorm incluidas)."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.module = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for avg, new in zip(self.module.state_dict().values(), model.state_dict().values()):
            if avg.dtype.is_floating_point:
                avg.lerp_(new, 1 - self.decay)
            else:
                avg.copy_(new)


# ── Inferencia ───────────────────────────────────────────────────────────────
def autocast_for(device: torch.device):
    """Precisión mixta en CUDA; en MPS/CPU no compensa."""
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)


def d4_views(x: torch.Tensor, n_views: int) -> List[torch.Tensor]:
    """Las simetrías del cuadrado: identidad + 3 rotaciones, y lo mismo reflejado."""
    if n_views not in (1, 4, 8):
        raise ValueError("n_views debe ser 1, 4 u 8.")
    views = [torch.rot90(x, k, dims=(2, 3)) for k in range(min(n_views, 4))]
    if n_views == 8:
        flipped = x.flip(3)
        views += [torch.rot90(flipped, k, dims=(2, 3)) for k in range(4)]
    return views


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device,
                   n_views: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Devuelve (etiquetas, logits), promediando `n_views` vistas (TTA)."""
    model.eval()
    labels, logits = [], []
    for x, y in loader:
        x = to_device(x, device)
        with autocast_for(device):
            out = torch.stack([model(v).float() for v in d4_views(x, n_views)]).mean(0)
        logits.append(out.cpu())
        labels.append(y)
    return torch.cat(labels).numpy().astype(int), torch.cat(logits).numpy().astype(np.float64)


# ── Entrenamiento ────────────────────────────────────────────────────────────
def build_optimizer(model: MelanomaClassifier, cfg: Config) -> torch.optim.Optimizer:
    """AdamW con LR distinto para backbone y cabeza; sin weight decay en sesgos ni normalizaciones."""
    groups = []
    for module, lr in ((model.features, cfg.lr_backbone), (model.head, cfg.lr_head)):
        params = list(module.parameters())
        groups.append({"params": [p for p in params if p.ndim > 1], "lr": lr,
                       "weight_decay": cfg.weight_decay})
        groups.append({"params": [p for p in params if p.ndim <= 1], "lr": lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def build_scheduler(optimizer, steps_per_epoch: int, cfg: Config):
    """Calentamiento lineal y decaimiento coseno, paso a paso."""
    warmup = max(steps_per_epoch * cfg.warmup_epochs, 1)
    total = max(steps_per_epoch * cfg.epochs, warmup + 1)

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / (total - warmup), 1.0)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_run(run_dir, device: torch.device) -> Tuple[MelanomaClassifier, Config, Dict]:
    """Carga el mejor modelo (pesos EMA) de un entrenamiento y su configuración."""
    path = Path(run_dir) / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"No existe '{path}'. Entrena antes con run_pipeline.py.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**ckpt["config"])
    model = MelanomaClassifier(cfg.arch, pretrained=False, dropout=cfg.dropout)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt


def train_model(model: MelanomaClassifier, loaders: Dict[str, DataLoader], cfg: Config,
                device: torch.device, resume: bool = False) -> Dict[str, list]:
    """Entrena y guarda en `cfg.run_dir`:

    best.pt  pesos EMA de la época con mejor AUC en validación (para inferencia)
    last.pt  estado completo, para reanudar si el trabajo se corta
    """
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"

    model = model.to(device)
    ema = EMA(model, cfg.ema_decay)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, len(loaders["train"]), cfg)
    use_scaler = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    history: Dict[str, list] = {"train_loss": [], "val_auc": [], "lr": []}

    if last_path.exists():
        if not resume:
            raise FileExistsError(
                f"'{run_dir}' ya contiene un entrenamiento. Usa --resume para continuarlo "
                "o cambia --run-name."
            )
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        # Cambiar cualquier otra cosa a mitad invalidaría el experimento.
        ignore = {"data_dir", "checkpoints_dir", "num_workers", "pretrained"}
        changed = [k for k, v in asdict(cfg).items() if k not in ignore and state["config"].get(k) != v]
        if changed:
            raise ValueError(f"No se puede reanudar '{run_dir}': ha cambiado la configuración ({changed}).")
        model.load_state_dict(state["model"])
        ema.module.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        print(f"Reanudando tras la época {len(history['val_auc'])}")

    for epoch in range(len(history["val_auc"]), cfg.epochs):
        if history["val_auc"] and epoch - 1 - int(np.argmax(history["val_auc"])) >= cfg.patience:
            print(f"Parada temprana: {cfg.patience} épocas sin mejorar.")
            break

        start = time.time()
        loaders["train"].generator.manual_seed(cfg.seed * 1000 + epoch)
        loss = _train_one_epoch(model, ema, loaders["train"], optimizer, scheduler, scaler, cfg, device)
        labels, logits = predict_logits(ema.module, loaders["val"], device)
        auc = float(roc_auc_score(labels, logits))
        is_best = not history["val_auc"] or auc > max(history["val_auc"])

        history["train_loss"].append(loss)
        history["val_auc"].append(auc)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        print(f"Época {epoch + 1:>2}/{cfg.epochs} | loss {loss:.4f} | val AUC {auc:.4f}"
              f"{' *' if is_best else ''} | {time.time() - start:.0f}s", flush=True)

        if is_best:
            _save({"model": ema.module.state_dict(), "config": asdict(cfg),
                   "epoch": epoch + 1, "val_auc": auc}, run_dir / "best.pt")
        _save({"model": model.state_dict(), "ema": ema.module.state_dict(),
               "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
               "scaler": scaler.state_dict(), "history": history, "config": asdict(cfg)}, last_path)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"Mejor val AUC: {max(history['val_auc']):.4f} (época {int(np.argmax(history['val_auc'])) + 1})")
    return history


def _train_one_epoch(model, ema, loader, optimizer, scheduler, scaler, cfg: Config,
                     device: torch.device) -> float:
    model.train()
    total, seen = 0.0, 0
    for x, y in loader:
        x, y = to_device(x, device), to_device(y, device)
        target = y * (1 - cfg.label_smoothing) + 0.5 * cfg.label_smoothing
        with autocast_for(device):
            logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits.float(), target)
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"La pérdida se ha vuelto {value}: baja el learning rate.")

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model)
        total += value * len(x)
        seen += len(x)
    return total / seen
