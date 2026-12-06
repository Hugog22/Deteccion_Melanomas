#!/bin/bash
# Entrena un ensemble de 3 modelos y lo evalúa en validación.   sbatch scripts/train.slurm
#
# Antes, UNA vez y en un nodo con internet:   python run_pipeline.py --prepare-only
#
# Si tu clúster exige partición o cuenta, añade aquí sus líneas, p. ej.:
#   #SBATCH --partition=NOMBRE
#
#SBATCH --job-name=melanoma
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate

WORKERS="${SLURM_CPUS_PER_TASK:-8}"
RUNS=()
for seed in 1 2 3; do
    run="b4_380_s${seed}"
    # --resume: si el trabajo se corta, basta con volver a lanzarlo.
    python -u run_pipeline.py --run-name "$run" --seed "$seed" --num-workers "$WORKERS" --resume
    RUNS+=("$run")
done

# Solo validación: el test se evalúa a mano cuando ya hayas elegido el modelo final.
python -u evaluate_trained_model.py --runs "${RUNS[@]}" --num-workers "$WORKERS" --val-only
