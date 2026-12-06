"""Prepara los datos y entrena un modelo.

    python run_pipeline.py                                  # configuración por defecto
    python run_pipeline.py --run-name b4_s1 --seed 1        # otra semilla (ensemble)
    python run_pipeline.py --prepare-only                   # solo caché y pesos (nodo con internet)

El test NO se toca aquí: se evalúa al final con evaluate_trained_model.py.
"""

import argparse

from src.config import Config
from src.data_pipeline import create_dataloaders, prepare_data, set_global_seed
from src.model import MelanomaClassifier, get_device, train_model


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    Config.add_arguments(parser)
    parser.add_argument("--resume", action="store_true",
                        help="continúa el entrenamiento si ya existe (si no, empieza de cero)")
    parser.add_argument("--prepare-only", action="store_true",
                        help="genera la caché de imágenes, descarga los pesos de ImageNet y termina")
    args = parser.parse_args(argv)
    cfg = Config.from_args(args)

    df = prepare_data(cfg)
    print(df.groupby("split")["label"].agg(imagenes="size", melanomas="sum").to_string())

    set_global_seed(cfg.seed)
    model = MelanomaClassifier(cfg.arch, cfg.pretrained, cfg.dropout)
    if args.prepare_only:
        print("Datos y pesos preparados.")
        return

    device = get_device()
    print(f"Entrenando '{cfg.run_name}' ({cfg.arch}, {cfg.img_size} px) en {device}")
    train_model(model, create_dataloaders(df, cfg), cfg, device, resume=args.resume)
    print(f"Modelo guardado en '{cfg.run_dir}'.")


if __name__ == "__main__":
    main()
