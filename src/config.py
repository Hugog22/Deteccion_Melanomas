"""Configuración única del proyecto.

Entrenamiento, evaluación y Grad-CAM la comparten, y se guarda dentro de cada
checkpoint: así es imposible evaluar con un preprocesado distinto al entrenado.
"""

import argparse
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # Rutas
    data_dir: str = "data"
    checkpoints_dir: str = "checkpoints"
    run_name: str = "b4_380"

    # Modelo y entrada
    arch: str = "efficientnet_b4"   # o cualquier CNN de timm
    pretrained: bool = True
    img_size: int = 380
    cache_size: int = 512           # lado de las imágenes preprocesadas en disco
    dropout: float = 0.4

    # Entrenamiento
    epochs: int = 20
    epoch_size: int = 8192          # imágenes por época (muestreo con reemplazo)
    positive_fraction: float = 0.125  # fracción de melanomas en cada época
    batch_size: int = 64
    num_workers: int = 8
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 1e-2
    warmup_epochs: int = 1
    label_smoothing: float = 0.05
    ema_decay: float = 0.995
    patience: int = 6
    seed: int = 42                  # NO afecta al split, que es siempre el mismo

    def __post_init__(self):
        if self.cache_size < self.img_size:
            raise ValueError("cache_size debe ser >= img_size: si no, se ampliarían las imágenes.")
        if not 0 < self.positive_fraction < 1:
            raise ValueError("positive_fraction debe estar entre 0 y 1.")

    @property
    def csv_path(self) -> Path:
        return Path(self.data_dir) / "ISIC_2020_Training_GroundTruth_v2.csv"

    @property
    def images_dir(self) -> Path:
        return Path(self.data_dir) / "isic2020_jpeg"

    @property
    def cache_dir(self) -> Path:
        return Path(self.data_dir) / f"cache_{self.cache_size}"

    @property
    def run_dir(self) -> Path:
        return Path(self.checkpoints_dir) / self.run_name

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Añade una opción de línea de comandos por cada campo."""
        for f in fields(cls):
            flag = "--" + f.name.replace("_", "-")
            if isinstance(f.default, bool):
                parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
            else:
                parser.add_argument(flag, type=type(f.default), default=f.default)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Config":
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})
