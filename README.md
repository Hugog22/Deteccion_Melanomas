# Detección de melanoma

Proyecto de investigación para entrenar y evaluar un clasificador de melanoma en imágenes dermatoscópicas de ISIC 2020, con especial atención a que el modelo no aprenda atajos (efecto *Clever Hans*).

El software es experimental y no está destinado al diagnóstico ni a la toma de decisiones clínicas.

## Contenido

| Archivo | Para qué sirve |
|---|---|
| `run_pipeline.py` | Prepara los datos y entrena un modelo |
| `evaluate_trained_model.py` | Evalúa uno o varios modelos (ensemble) |
| `run_xai_only.py` | Genera mapas Grad-CAM++ |
| `scripts/train.slurm` | Lanza el entrenamiento en un clúster con SLURM |
| `melanoma_detection.ipynb` | Exploración de datos y resultados |
| `src/` | Configuración, datos, modelo, evaluación y explicabilidad |
| `tests/` | Pruebas automáticas |

`data/`, `checkpoints/` y `results/` no se suben al repositorio.

## Instalación

Requiere Python 3.10 o posterior y, para entrenar, una GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datos

Descarga de la competición [SIIM-ISIC Melanoma Classification](https://www.kaggle.com/c/siim-isic-melanoma-classification/data) el CSV y las imágenes de entrenamiento, y colócalos así:

```
data/
├── ISIC_2020_Training_GroundTruth_v2.csv
└── isic2020_jpeg/ISIC_*.jpg
```

La primera ejecución genera `data/cache_512/` (unos 3 GB) con las imágenes ya recortadas. A partir de ahí los originales no hacen falta: para llevar los datos a otra máquina basta con copiar el CSV y esa carpeta.

Los datos de ISIC tienen sus propias condiciones de uso.

## Uso

### En un clúster con SLURM

```bash
# 1. Una sola vez, en un nodo con internet: caché de imágenes y pesos de ImageNet
python run_pipeline.py --prepare-only

# 2. Entrena 3 modelos (semillas 1, 2 y 3). Si se corta, vuelve a lanzarlo y continúa
sbatch scripts/train.slurm

# 3. Cuando hayas decidido el modelo final, y solo entonces, evalúalo en test
python evaluate_trained_model.py --runs b4_380_s1 b4_380_s2 b4_380_s3
```

Revisa antes las líneas `#SBATCH` de `scripts/train.slurm`: la partición y los límites dependen de cada clúster.

### A mano

```bash
python run_pipeline.py --run-name b4_380                    # entrenar
python evaluate_trained_model.py --runs b4_380 --val-only   # comparar modelos sin tocar el test
python evaluate_trained_model.py --runs b4_380              # evaluación final
python run_xai_only.py --run b4_380                         # mapas Grad-CAM++
```

Todos los campos de `src/config.py` se pueden cambiar desde la línea de comandos (`python run_pipeline.py --help`). Por ejemplo, para probar otra red de timm:

```bash
python run_pipeline.py --run-name convnext_384 --arch convnext_tiny.fb_in22k_ft_in1k_384 --img-size 384
```

Si falta memoria en la GPU, baja `--batch-size`.

### Pruebas

```bash
python -m unittest discover -s tests -t .
```

## Cómo funciona

- **Split por paciente.** 70/15/15, siempre el mismo sea cual sea `--seed`. Ningún paciente está en dos conjuntos.
- **Preprocesado.** Recorte cuadrado central sin deformar. En ISIC 2020 la proporción de la foto predice la etiqueta por sí sola (AUC ≈ 0,74), porque refleja el hospital de origen; estirar la imagen o enmarcarla en un círculo le regala ese atajo al modelo.
- **Modelo.** EfficientNet-B4 preentrenada en ImageNet, a 380 px y con todas las capas entrenables.
- **Desbalance.** Solo un 1,7 % son melanomas. Se corrige únicamente con el muestreo, y las probabilidades se recalibran después (Platt) con validación.
- **Umbral.** El más específico que alcanza un 90 % de sensibilidad en validación. El test no interviene.
- **Intervalos de confianza.** Bootstrap por paciente, ya que las imágenes de una misma persona no son independientes.

### Pruebas de atajos

| Prueba | Señal de alarma |
|---|---|
| AUC entre fotos de la misma resolución | Muy por debajo del AUC global: reconoce la procedencia |
| AUC viendo solo la periferia | Cercano al de la imagen completa: apenas necesita la lesión |
| Grad-CAM++ | Activación sistemática en reglas, tinta o bordes |

## Limitaciones

- Reglas, marcas de tinta y viñeteo forman parte de las fotos y no se eliminan: las pruebas anteriores miden si el modelo se apoya en ellos, pero no lo evitan.
- El test tiene solo 96 melanomas, así que los intervalos son anchos.
- No hay validación externa ni análisis por tono de piel (ISIC 2020 no lo incluye).
- Grad-CAM++ es exploratorio y no demuestra en qué se basa el modelo.
- No es un producto sanitario. Un uso clínico requeriría validación externa y prospectiva, y revisión regulatoria.
