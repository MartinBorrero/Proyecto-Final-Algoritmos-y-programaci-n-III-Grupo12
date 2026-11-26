"""
Configuración central de la fase de PREPARACIÓN DE DATOS (CRISP-DM fase 3).

Todo lo que el grupo pueda querer ajustar está aquí: rutas, taxonomía,
reglas para mapear las etiquetas originales de cada dataset a nuestras
clases, límites de calidad de imagen, tamaño de salida y proporciones del split.
"""
import os
import re
from pathlib import Path

# ----------------------------------------------------------------------------
# RUTAS
# En Colab se define RAIZ_DATOS=/content/drive/MyDrive/ProyectoFrutas/data
# ----------------------------------------------------------------------------
RAIZ = Path(os.environ.get("RAIZ_DATOS", "data")).resolve()
# datasets públicos descomprimidos (NO se tocan). En Colab conviene que estén en
# el disco local (/content/raw) porque descomprimir 40k fotos en Drive es lentísimo.
RAW = Path(os.environ.get("RAW_DATOS", RAIZ / "raw")).resolve()
ANOTADAS = RAIZ / "anotadas"            # fotos propias y de otros grupos (con etiquetas.csv)
INTERIM = RAIZ / "interim"              # resultados intermedios (recortes de mixtas)
MIXTAS_DIR = INTERIM / "mixtas_recortes"
PROCESSED = RAIZ / "processed"          # base de datos LIMPIA final
# Imágenes limpias intermedias (entre "limpiar" y "split"). Son miles de archivos en
# UNA carpeta, y Drive falla (Input/output error) con carpetas así, por eso en Colab
# van al disco local (/content/staging). Son temporales: si se reinicia el entorno,
# se vuelve a correr "limpiar y unificar" antes del split.
STAGING = Path(os.environ.get(
    "STAGING_DATOS",
    RAW.parent / "staging" if "RAW_DATOS" in os.environ else PROCESSED / "_staging")).resolve()
IMG_OUT = PROCESSED / "imagenes"        # FINAL: imagenes/<fruta>/<calidad>/<tamano>/<id>.jpg
REPORTES = RAIZ / "reportes"            # tablas/resúmenes para el informe

# ----------------------------------------------------------------------------
# TAXONOMÍA DEL PROYECTO (definida en la Planeación)
# ----------------------------------------------------------------------------
CLASES = ["mal_estado", "comestible", "inmadura"]
TAMANOS = ["pequena", "promedio", "grande"]
MIXTA = "MIXTA"  # marcador interno: foto con varias frutas -> segmentar + etiquetar a mano

# ----------------------------------------------------------------------------
# FUENTES PÚBLICAS: carpeta dentro de data/raw/  + patrones de rutas a EXCLUIR
# (prioridad: menor número = se conserva primero cuando hay duplicados)
# ----------------------------------------------------------------------------
FUENTES = {
    "kaggle_fq": {   # base de referencia del enunciado
        "carpeta": "kaggle_fruit_quality",
        "ref": "ryandpark/fruit-quality-classification",
        # decisión del grupo: NO se usa la categoría "Mixed Quality" (varias frutas por foto)
        "excluir": [r"mix"],
        "prioridad": 2,
    },
    "agrifresh": {   # Mendeley AgriFreshNET (Fresh / Semi-Fresh / Rotten)
        "carpeta": "agrifreshnet",
        "ref": "https://data.mendeley.com/datasets/42m5tb7yv9 (DOI 10.17632/42m5tb7yv9.1)",
        # Mendeley ofrece "Raw Data" y "Processed Data" (mismas fotos). Se usa la que
        # hayan descargado; si están las dos, se excluye Processed para no duplicar.
        "excluir": [],
        "excluir_si_existe": [(r"processed", r"raw ?data")],
        "prioridad": 3,
    },
    "raghav": {      # fresh / stale de frutas y verduras
        "carpeta": "raghav_fresh_stale",
        "ref": "raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables",
        "excluir": [],
        "prioridad": 4,
    },
    "sriramr": {     # fresh / rotten de manzana, banano y naranja
        "carpeta": "sriramr_fresh_rotten",
        "ref": "sriramr/fruits-fresh-and-rotten-for-classification",
        "excluir": [],
        "prioridad": 5,
    },
    "ripenet": {     # RipeNet 2.0: 6 frutas x (unripe / fresh / rotten)
        "carpeta": "ripenet",
        "ref": "alexcj10/ripenet-2-0-fruit-dataset",
        "excluir": [],
        "prioridad": 6,
        # Este dataset trae un CSV maestro con la etiqueta de cada imagen. Si el CSV
        # está, MANDA el CSV: solo entran las imágenes que lista (así se ignoran
        # carpetas repetidas tipo train/ o train_selected/) y la fruta y la clase
        # salen de sus columnas. Si no se encuentra, se usan los nombres de carpeta.
        "csv": {
            "archivo": "ripenet_v2_master.csv",
            "col_ruta": "relative_path",        # ej: apple\\Unripe\\0.jpg
            "col_fruta": "fruit",
            "col_clase": "stage",
            "mapa_clase": {"unripe": "inmadura", "fresh": "comestible", "rotten": "mal_estado"},
            "col_extra": {"days_remaining": "vida_util_dias"},
        },
    },
}
PRIORIDAD_ANOTADAS = 0   # fotos propias / de otros grupos: máxima prioridad
PRIORIDAD_MIXTAS = 1     # recortes de mixed_quality etiquetados a mano

# ----------------------------------------------------------------------------
# REGLAS DE MAPEO DE ETIQUETAS (se evalúan EN ORDEN, gana la primera)
# Se aplican sobre la ruta relativa (carpetas), con "_" y "-" pasados a espacio.
# Si una carpeta no coincide con ninguna regla queda en reportes/sin_regla.csv
# para que el grupo decida. Guardamos SIEMPRE la etiqueta original.
# ----------------------------------------------------------------------------
REGLAS_CALIDAD = [
    (r"\bmix",                 MIXTA),         # "Mixed Qualitiy_Fruits", "mixed_quality"
    (r"\bsemi ?fresh",         "comestible"),  # AgriFresh: aún apta para consumo
    (r"\bunripe|\binmadur|\bverde|\bgreen", "inmadura"),
    (r"\boverripe|\bover ripe", "mal_estado"), # decisión del grupo: sobremadura = mal estado
    (r"\brotten|\bstale|\bbad|\bspoil|\bdecay|\bpodrid|\bdamag", "mal_estado"),
    (r"\bfresh|\bgood|\bripe|\bmadur",        "comestible"),
]

# fruta: búsqueda por subcadena (sin \b) porque hay carpetas tipo "freshapples"
# el orden importa (pineapple antes que apple, grapefruit antes que grape)
REGLAS_FRUTA = [
    ("pineapple", "pina"), ("apple", "manzana"), ("manzana", "manzana"),
    ("banana", "banano"), ("banano", "banano"), ("guava", "guayaba"),
    ("lime", "lima"), ("lemon", "limon"), ("pomegranate", "granada"),
    ("orange", "naranja"), ("naranja", "naranja"), ("tomato", "tomate"),
    ("tomate", "tomate"), ("capsicum", "pimenton"), ("pepper", "pimenton"),
    ("bitter", "pepino_amargo"), ("cucumber", "pepino"), ("potato", "papa"),
    ("carrot", "zanahoria"), ("okra", "okra"), ("mango", "mango"),
    ("strawberr", "fresa"), ("avocado", "aguacate"), ("grapefruit", "toronja"),
    ("grape", "uva"), ("papaya", "papaya"), ("pear", "pera"), ("onion", "cebolla"),
    ("cauliflower", "coliflor"), ("cabbage", "repollo"), ("brinjal", "berenjena"),
    ("eggplant", "berenjena"), ("jujube", "azufaifa"),
]

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif"}

# ----------------------------------------------------------------------------
# FRUTAS DEL PROYECTO
# None = todas las que aparezcan. Recomendado: fijar la lista de frutas que el grupo
# va a trabajar (las que tienen datos públicos Y que pueden fotografiar en Cali),
# p. ej. ["banano", "manzana", "naranja", "tomate", "guayaba", "lima"]
# ----------------------------------------------------------------------------
FRUTAS_INCLUIDAS = None
# mínimo de imágenes por celda (fruta x calidad) y (fruta x tamaño) para considerar
# que la fruta está bien cubierta; lo que quede por debajo sale en
# reportes/cobertura_faltantes.csv = LISTA DE FOTOS QUE HAY QUE CONSEGUIR
MIN_POR_CELDA = 20

# ----------------------------------------------------------------------------
# LIMPIEZA
# ----------------------------------------------------------------------------
MIN_LADO = 64           # px: imágenes más pequeñas se descartan
MIN_STD = 8.0           # desviación estándar de grises: menor = imagen casi plana/vacía
BRILLO_MIN, BRILLO_MAX = 15, 245   # media de grises fuera de rango = muy oscura/quemada
DHASH_TAM = 8           # dHash de 64 bits para detectar duplicados

# Tamaño de salida: cuadrado con relleno (letterbox) para no deformar la fruta.
# 256 permite que la CNN use 128x128 o 100x100 con un simple resize.
LADO_SALIDA = 256
CALIDAD_JPG = 95

# Tope de imágenes por (fuente, fruta, clase) para que ningún dataset domine
# y el entrenamiento de RF/SVM sea manejable. None = sin tope.
MAX_POR_GRUPO = 300
SEMILLA = 42

# ----------------------------------------------------------------------------
# SPLIT (estratificado por clase y fuente)
# ----------------------------------------------------------------------------
FRAC_VAL = 0.15
FRAC_TEST = 0.15
# fracción de las fotos propias/anotadas que se va obligatoriamente a TEST
# (Planeación: el test debe incluir imágenes propias para medir generalización)
FRAC_TEST_ANOTADAS = 0.5

# ----------------------------------------------------------------------------
# TAMAÑO (pequeña / promedio / grande)
# Se calcula con el diámetro equivalente del contorno normalizado por el lado
# de la imagen; los umbrales son terciles POR FRUTA calculados SOLO en train.
# ----------------------------------------------------------------------------
MIN_MUESTRAS_UMBRAL_FRUTA = 30  # si una fruta tiene menos en train, usa umbrales globales


def borrar_carpeta(carpeta, intentos=3):
    """rmtree tolerante a los errores de E/S de Google Drive: reintenta y, si no
    se deja borrar, la renombra para que no estorbe (se borra luego a mano)."""
    import shutil
    import time
    carpeta = Path(carpeta)
    for i in range(intentos):
        if not carpeta.exists():
            return
        try:
            shutil.rmtree(carpeta)
            return
        except OSError as e:
            print(f"  [Drive] no pude borrar {carpeta.name} (intento {i + 1}): {e.strerror}")
            time.sleep(5)
    viejo = carpeta.with_name(f"{carpeta.name}_viejo_{int(time.time())}")
    carpeta.rename(viejo)
    print(f"  [Drive] la renombré a {viejo.name}; bórrala a mano desde Drive cuando puedas")


def compilar(reglas):
    return [(re.compile(p), v) for p, v in reglas]
