from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def make_synthetic_dataset(data_dir, n_patients: int = 40, per_patient: int = 4) -> None:
    """Imágenes inventadas con la estructura de ISIC 2020. Solo para probar el código."""
    rng = np.random.default_rng(0)
    images = Path(data_dir) / "isic2020_jpeg"
    images.mkdir(parents=True)
    rows = []
    for p in range(n_patients):
        for k in range(per_patient):
            label = int(p % 2 == 0 and k < 3)
            name = f"ISIC_{p:03d}{k}"
            w, h = [(80, 60), (90, 60), (64, 64)][(p + k) % 3]
            arr = rng.integers(150, 200, (h, w, 3), dtype=np.uint8)
            arr[h // 3:2 * h // 3, w // 3:2 * w // 3] = (70, 40, 30) if label else (150, 110, 80)
            Image.fromarray(arr).save(images / f"{name}.jpg")
            rows.append({"image_name": name, "patient_id": f"IP_{p}", "target": label,
                         "sex": ["male", "female"][p % 2], "age_approx": 30 + p,
                         "anatom_site_general_challenge": "torso"})
    pd.DataFrame(rows).to_csv(Path(data_dir) / "ISIC_2020_Training_GroundTruth_v2.csv", index=False)
