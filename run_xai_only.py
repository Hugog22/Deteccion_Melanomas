"""Genera mapas Grad-CAM++ de un modelo ya entrenado.

    python run_xai_only.py --run b4_380 --split val --n-per-class 6
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from src.config import Config
from src.data_pipeline import ISICDataset, prepare_data
from src.model import get_device, load_run
from src.xai_gradcam import plot_gradcam


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=Config.run_name)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--n-per-class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42, help="cambia las imágenes elegidas")
    parser.add_argument("--data-dir", default=Config.data_dir)
    parser.add_argument("--checkpoints-dir", default=Config.checkpoints_dir)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args(argv)

    device = get_device()
    model, cfg, _ = load_run(Path(args.checkpoints_dir) / args.run, device)
    cfg = replace(cfg, data_dir=args.data_dir)
    out_dir = Path(args.results_dir) / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"gradcam_{args.split}_seed{args.seed}.png"
    plot_gradcam(model, ISICDataset(prepare_data(cfg), args.split, cfg.img_size), device, out,
                 args.n_per_class, args.seed)
    print(f"Mapas guardados en '{out}'.")


if __name__ == "__main__":
    main()
