"""Datos: carga de ISIC 2020, split por paciente, preprocesado y DataLoaders."""

import os
import random
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Tuple

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # sin consultas a internet

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, get_worker_info
from tqdm import tqdm

from src.config import Config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Fija e independiente de Config.seed: los modelos de un ensemble se entrenan con
# semillas distintas, pero TODOS deben compartir el mismo test.
SPLIT_SEED = 42


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── Carga y split ────────────────────────────────────────────────────────────
def load_isic2020(csv_path) -> pd.DataFrame:
    """Lee el CSV oficial de ISIC 2020 y devuelve una fila por imagen."""
    gt = pd.read_csv(csv_path)
    missing = {"image_name", "patient_id", "target"} - set(gt.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {csv_path}: {sorted(missing)}")
    df = gt.rename(columns={
        "image_name": "isic_id", "target": "label",
        "age_approx": "age", "anatom_site_general_challenge": "site",
    })
    for optional in ("sex", "age", "site"):
        if optional not in df.columns:
            df[optional] = np.nan
    return df[["isic_id", "patient_id", "label", "sex", "age", "site"]]


def patient_level_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15,
                        seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Reparte PACIENTES (no imágenes) en train/val/test.

    Se estratifica por la etiqueta mayoritaria de cada paciente. Estratificar por
    "tiene algún melanoma" sería algo mejor, pero se conserva este criterio para
    que el test sea exactamente el mismo que el de los resultados anteriores
    (las prevalencias ya salen parejas: 1,7 % / 2,0 % / 2,0 %).
    """
    if df["patient_id"].isna().any():
        raise ValueError("Hay imágenes sin patient_id: no se puede garantizar un split sin fugas.")

    fracs = np.array([train_frac, val_frac, 1.0 - train_frac - val_frac])
    if fracs.min() < 0:
        raise ValueError("train_frac + val_frac debe ser <= 1.")

    def counts(n: int) -> np.ndarray:
        if n < 3:
            return np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1]][n])
        scaled = fracs / fracs.sum() * (n - 3)   # uno garantizado por split
        base = np.floor(scaled).astype(int)
        for i in np.argsort(-(scaled - base))[: (n - 3) - base.sum()]:
            base[i] += 1
        return base + 1

    rng = np.random.RandomState(seed)
    mostly_malignant = df.groupby("patient_id")["label"].mean() > 0.5
    assignment = {}
    for flag in (True, False):
        patients = np.array(mostly_malignant.index[mostly_malignant == flag], dtype=object)
        rng.shuffle(patients)
        names = np.repeat(["train", "val", "test"], counts(len(patients)))
        assignment.update(zip(patients, names))

    df = df.copy()
    df["split"] = df["patient_id"].map(assignment)
    return df


# ── Preprocesado ─────────────────────────────────────────────────────────────
def square_crop_resize(img: Image.Image, size: int) -> Image.Image:
    """Recorte cuadrado central + reescalado, SIN deformar.

    En ISIC 2020 la proporción de la foto depende del hospital y predice la
    etiqueta por sí sola (AUC ~0,74). Cualquier preprocesado que la deje entrever
    (estirar a cuadrado, añadir bandas o un círculo) regala un atajo al modelo.
    """
    if img.format == "JPEG":
        img.draft("RGB", (2 * size, 2 * size))   # decodificación rápida a menor escala
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return img.resize((size, size), Image.LANCZOS, box=(left, top, left + side, top + side))


def _cache_one(job: Tuple[str, str, int]) -> Tuple[int, int]:
    src, dst, size = job
    with Image.open(src) as img:
        original_size = img.size
        out = square_crop_resize(img, size)
    tmp = f"{dst}.tmp"                            # escritura atómica: un corte del
    out.save(tmp, "JPEG", quality=95, subsampling=0)  # trabajo no deja JPEG a medias
    os.replace(tmp, dst)
    return original_size


def prepare_data(cfg: Config) -> pd.DataFrame:
    """Devuelve el dataset con split y, si hace falta, genera la caché de imágenes.

    Con la caché completa ya no se necesitan los JPEG originales.
    """
    df = patient_level_split(load_isic2020(cfg.csv_path))
    cache_dir = cfg.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    df["path"] = [str(cache_dir / f"{i}.jpg") for i in df["isic_id"]]

    index_path = cache_dir / "index.csv"          # tamaño original de cada imagen
    index = (pd.read_csv(index_path, index_col="isic_id") if index_path.exists()
             else pd.DataFrame(columns=["width", "height"]))
    on_disk = {p.stem for p in cache_dir.glob("*.jpg")}
    todo = [i for i in df["isic_id"] if i not in index.index or i not in on_disk]

    if todo:
        sources = [cfg.images_dir / f"{i}.jpg" for i in todo]
        absent = [p for p in sources if not p.exists()]
        if absent:
            raise FileNotFoundError(
                f"Faltan {len(absent)} imágenes en '{cfg.images_dir}' (p. ej. {absent[0].name})."
            )
        jobs = [(str(s), str(cache_dir / s.name), cfg.cache_size) for s in sources]
        with ProcessPoolExecutor(max_workers=max(cfg.num_workers, 1)) as pool:
            sizes = list(tqdm(pool.map(_cache_one, jobs, chunksize=16),
                              total=len(jobs), desc="Preprocesando imágenes", mininterval=10))
        new = pd.DataFrame(sizes, columns=["width", "height"], index=pd.Index(todo, name="isic_id"))
        index = new if index.empty else pd.concat([index.drop(todo, errors="ignore"), new])
        index.to_csv(index_path, index_label="isic_id")

    return df.join(index[["width", "height"]].astype(int), on="isic_id")


def get_transforms(train: bool, img_size: int) -> A.Compose:
    to_tensor = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    if not train:
        return A.Compose([A.Resize(img_size, img_size, interpolation=cv2.INTER_AREA), *to_tensor])
    return A.Compose([
        A.RandomResizedCrop((img_size, img_size), scale=(0.5, 1.0), ratio=(0.9, 1.1),
                            interpolation=cv2.INTER_AREA),
        A.D4(p=1.0),
        A.Rotate(limit=45, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.7),
        # Degradaciones de calidad: evitan que el modelo reconozca la cámara u hospital.
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5)),
            A.GaussNoise(std_range=(0.01, 0.05)),
            A.ImageCompression(quality_range=(50, 95)),
            A.Downscale(scale_range=(0.5, 0.9)),
        ], p=0.4),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.05, 0.15),
                        hole_width_range=(0.05, 0.15), fill="random_uniform", p=0.3),
        *to_tensor,
    ])


# ── Dataset y DataLoaders ────────────────────────────────────────────────────
class ISICDataset(Dataset):
    def __init__(self, df: pd.DataFrame, split: str, img_size: int, train: bool = False):
        self.df = df[df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"El split '{split}' está vacío.")
        self.paths = self.df["path"].tolist()
        self.labels = self.df["label"].to_numpy(dtype=np.float32)
        self.transform = get_transforms(train, img_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"No se pudo leer la imagen '{self.paths[idx]}'.")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(image=img)["image"], self.labels[idx]


def _seed_worker(_: int) -> None:
    """Da a cada worker su propia secuencia de augmentaciones."""
    cv2.setNumThreads(0)
    info = get_worker_info()
    info.dataset.transform.set_random_seed(info.seed % 2**32)


def make_eval_loader(df: pd.DataFrame, split: str, cfg: Config) -> DataLoader:
    return DataLoader(
        ISICDataset(df, split, cfg.img_size), batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
    )


def make_train_loader(df: pd.DataFrame, cfg: Config) -> DataLoader:
    """El desbalance (1,7 % de melanomas) se corrige SOLO aquí, con el muestreo.

    Combinarlo con focal loss y pesos de clase lo corregía tres veces y
    descalibraba las probabilidades.
    """
    ds = ISICDataset(df, "train", cfg.img_size, train=True)
    n_pos = ds.labels.sum()
    n_neg = len(ds) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("El split de entrenamiento necesita imágenes de ambas clases.")
    weights = np.where(ds.labels == 1, cfg.positive_fraction / n_pos,
                       (1 - cfg.positive_fraction) / n_neg)
    generator = torch.Generator().manual_seed(cfg.seed)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=cfg.epoch_size, replacement=True,
                                    generator=generator)
    return DataLoader(
        ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(), drop_last=cfg.epoch_size >= cfg.batch_size,
        worker_init_fn=_seed_worker, persistent_workers=cfg.num_workers > 0,
        generator=generator,
    )


def create_dataloaders(df: pd.DataFrame, cfg: Config) -> Dict[str, DataLoader]:
    return {"train": make_train_loader(df, cfg), "val": make_eval_loader(df, "val", cfg)}
