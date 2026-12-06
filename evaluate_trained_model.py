"""Evalúa uno o varios modelos entrenados (si son varios, promedia sus logits).

    python evaluate_trained_model.py --runs b4_380 --val-only     # comparar modelos
    python evaluate_trained_model.py --runs b4_s1 b4_s2 b4_s3     # evaluación final en test

Usa --val-only todas las veces que quieras para elegir modelo, y el test una sola
vez: si eliges mirando el test, la cifra que publiques será optimista.
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import Config
from src.data_pipeline import make_eval_loader, prepare_data
from src.evaluation import (CI_METRICS, PlattScaler, compute_metrics, patient_bootstrap,
                            plot_evaluation, select_threshold, stratified_auc, subgroup_report)
from src.model import get_device, load_run, predict_logits
from src.xai_gradcam import occlusion_report, plot_gradcam


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=[Config.run_name], help="nombres de entrenamiento")
    parser.add_argument("--name", help="carpeta de salida dentro de results/ (por defecto, los runs unidos)")
    parser.add_argument("--val-only", action="store_true", help="no tocar el test")
    parser.add_argument("--data-dir", default=Config.data_dir)
    parser.add_argument("--checkpoints-dir", default=Config.checkpoints_dir)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    parser.add_argument("--tta-views", type=int, choices=(1, 4, 8), default=8)
    parser.add_argument("--sensitivity-target", type=float, default=0.90)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)

    device = get_device()
    splits = ["val"] if args.val_only else ["val", "test"]
    out_dir = Path(args.results_dir) / (args.name or "+".join(args.runs))
    if not args.val_only:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ── Predicciones de cada modelo ──────────────────────────────────────────
    logits = {s: [] for s in splits}
    frames, labels, runs_info, histories = {}, {}, {}, {}
    for run in args.runs:
        run_dir = Path(args.checkpoints_dir) / run
        model, cfg, ckpt = load_run(run_dir, device)
        cfg = replace(cfg, data_dir=args.data_dir, num_workers=args.num_workers)
        df = prepare_data(cfg)
        loaders = {s: make_eval_loader(df, s, cfg) for s in splits}
        for s in splits:
            labels[s], out = predict_logits(model, loaders[s], device, args.tta_views)
            logits[s].append(out)
            frames[s] = loaders[s].dataset.df
        val_auc = float(roc_auc_score(labels["val"], logits["val"][-1]))
        runs_info[run] = {"epoch": ckpt["epoch"], "val_auc_tta": val_auc, "config": asdict(cfg)}
        histories[run] = json.loads((run_dir / "history.json").read_text())
        print(f"{run}: AUC en validación con TTA = {val_auc:.4f}")
        if not args.val_only:
            runs_info[run]["occlusion_auc"] = occlusion_report(model, loaders["test"], device)
            plot_gradcam(model, loaders["test"].dataset, device, out_dir / f"gradcam_{run}.png")

    mean_logits = {s: np.mean(logits[s], axis=0) for s in splits}

    # ── Calibración y umbral: solo con validación ────────────────────────────
    y_val = labels["val"]
    scaler = PlattScaler().fit(y_val, mean_logits["val"])
    p_val = scaler(mean_logits["val"])
    threshold = select_threshold(y_val, p_val, args.sensitivity_target)
    if args.val_only:
        m = compute_metrics(y_val, p_val, threshold)
        print(f"\nConjunto en validación: AUC {m['auc_roc']:.4f} | AP {m['auc_pr']:.4f} | especificidad "
              f"{m['specificity']:.3f} con sensibilidad {m['sensitivity']:.3f}")
        return

    # ── Test ─────────────────────────────────────────────────────────────────
    y, frame = labels["test"], frames["test"]
    p = scaler(mean_logits["test"])
    metrics = compute_metrics(y, p, threshold)
    cis = patient_bootstrap(frame["patient_id"].to_numpy(), y, p, threshold, args.n_bootstrap)
    resolution = (frame["width"].astype(str) + "x" + frame["height"].astype(str)).to_numpy()
    same_resolution_auc = stratified_auc(y, p, resolution)

    print(f"\n{'Métrica (test)':<16}{'Valor':>8}   IC 95 % (por paciente)")
    for k in CI_METRICS:
        print(f"{k:<16}{metrics[k]:>8.4f}   [{cis[k][0]:.4f} – {cis[k][1]:.4f}]")
    print(f"Melanomas detectados: {metrics['tp']}/{metrics['tp'] + metrics['fn']} | "
          f"falsos positivos: {metrics['fp']}/{metrics['fp'] + metrics['tn']}")
    print("\nPruebas de atajos:")
    print(f"  AUC entre fotos de la misma resolución: {same_resolution_auc:.4f} (global {metrics['auc_roc']:.4f})")
    for run, info in runs_info.items():
        print(f"  {run}, AUC según lo que ve: " +
              ", ".join(f"{k} {v:.4f}" for k, v in info["occlusion_auc"].items()))

    (out_dir / "metrics.json").write_text(json.dumps({
        "runs": runs_info, "tta_views": args.tta_views, "platt": {"a": scaler.a, "b": scaler.b},
        "sensitivity_target": args.sensitivity_target, "test": metrics, "ci95": cis,
        "same_resolution_auc": same_resolution_auc,
        "subgroups": subgroup_report(frame, y, p, threshold),
    }, indent=2, ensure_ascii=False))
    frame[["isic_id", "patient_id", "label"]].assign(logit=mean_logits["test"], prob=p).to_csv(
        out_dir / "predictions_test.csv", index=False)
    plot_evaluation(y, p, metrics, cis, out_dir / "evaluation.png", histories)
    print(f"\nResultados en '{out_dir}'.")


if __name__ == "__main__":
    main()
