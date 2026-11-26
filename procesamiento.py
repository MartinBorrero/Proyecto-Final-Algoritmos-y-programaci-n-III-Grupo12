"""
Preprocesamiento e inferencia de la app de frutas.

Este archivo lo usan DOS lugares, para garantizar que la app prepara las fotos exactamente igual que
el cuaderno de Colab con el que se entrenaron los modelos:
  1. La app de Streamlit (app.py).
  2. La celda M13 del cuaderno, que verifica que este código reproduce las características y el
     tamaño calculados en Colab.

Flujo de una foto:
  foto -> orientación EXIF -> 256x256 sin deformar -> 128x128 (INTER_AREA)
       -> 78 características de color/textura -> Random Forest de FRUTA y RF / SVM de CALIDAD
       -> imagen 128x128 completa                -> CNN de CALIDAD
  256x256 -> máscara de la fruta -> diámetro normalizado d = sqrt(4A/pi) / 256 -> umbrales de la fruta -> TAMAÑO
"""
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern

LADO_BASE, LADO_MODELO = 256, 128
CLASES = ['comestible', 'mal_estado', 'inmadura']

try:                                    # misma segmentación de la Fase 3 (comun.py copiado por la celda M13)
    from comun import mascara_frutas
    SEGMENTACION = 'Fase 3 (comun.mascara_frutas)'
except Exception:
    mascara_frutas = None
    SEGMENTACION = 'Otsu sobre la saturación (respaldo: no se encontró comun.py)'


# ---------------------------------------------------------------- lectura y tamaño estándar
def leer_imagen(archivo):
    """Archivo (ruta o subido en Streamlit) -> arreglo RGB uint8, respetando la orientación EXIF del celular."""
    im = Image.open(archivo)
    im = ImageOps.exif_transpose(im).convert('RGB')
    return np.asarray(im)


def preparar_256(rgb):
    """Lleva la foto a 256x256 SIN deformar: escala el lado mayor a 256 y rellena el resto repitiendo el borde."""
    h, w = rgb.shape[:2]
    if (h, w) == (LADO_BASE, LADO_BASE):
        return rgb
    s = LADO_BASE / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    arriba, izq = (LADO_BASE - nh) // 2, (LADO_BASE - nw) // 2
    return cv2.copyMakeBorder(r, arriba, LADO_BASE - nh - arriba, izq, LADO_BASE - nw - izq, cv2.BORDER_REPLICATE)


def a_128(rgb256):
    """Igual que la celda M2: reducción por área a 128x128."""
    return cv2.resize(rgb256, (LADO_MODELO, LADO_MODELO), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- características (copia exacta de la celda M3)
def _mascara_cruda(rgb, hsv):
    m = None
    if mascara_frutas is not None:
        try:
            m = mascara_frutas(rgb) > 0
        except Exception:
            m = None
    if m is None:                              # respaldo: Otsu sobre la saturación
        _, m = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = m > 0
    return m


def mascara(rgb, hsv):
    m = _mascara_cruda(rgb, hsv)
    if not 0.02 < m.mean() < 0.95:
        m = np.ones(m.shape, bool)
    return m


def caracteristicas(rgb):
    hsv  = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab  = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = mascara(rgb, hsv); n = max(m.sum(), 1)
    H, S, V = hsv[..., 0][m], hsv[..., 1][m], hsv[..., 2][m]
    f = {}
    for nombre, canal, bins, rango in [('h', H, 18, 180), ('s', S, 8, 256), ('v', V, 8, 256)]:
        hist = np.histogram(canal, bins=bins, range=(0, rango))[0] / n
        f.update({f'{nombre}{i:02d}': v for i, v in enumerate(hist)})
    for i, c in enumerate('RGB'):
        f[f'{c}_media'], f[f'{c}_std'] = rgb[..., i][m].mean(), rgb[..., i][m].std()
    for i, c in enumerate(['L', 'a', 'b']):
        f[f'{c}_media'], f[f'{c}_std'] = lab[..., i][m].mean(), lab[..., i][m].std()
    f['frac_oscuro'] = (V < 60).mean()
    f['frac_pardo']  = ((H >= 5) & (H <= 15) & (S > 60) & (V < 150)).mean()   # OpenCV: H en [0,180)
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(gris, P, R, method='uniform')[m]
        hist = np.histogram(lbp, bins=P + 2, range=(0, P + 2))[0] / n
        f.update({f'lbp{P}_{i:02d}': v for i, v in enumerate(hist)})
    f['contraste_fruta'] = gris[m].std()
    f['nitidez'] = cv2.Laplacian(gris, cv2.CV_64F)[m].var()
    return f


# ---------------------------------------------------------------- tamaño
def medir_tamano(rgb256, umbrales, fruta):
    """Diámetro equivalente normalizado d = sqrt(4A/pi)/L del objeto más grande y su categoría según los
    umbrales (t1, t2) de la fruta calculados en train."""
    hsv = cv2.cvtColor(rgb256, cv2.COLOR_RGB2HSV)
    m = _mascara_cruda(rgb256, hsv)
    frac = float(m.mean())
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return {'diam_norm': None, 'tamano': None, 'seg_dudosa': True, 'toca_borde': False, 'n_objetos': 0,
                't1': None, 't2': None, 'superposicion': rgb256}
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = 1 + int(np.argmax(areas))
    area = float(stats[k, cv2.CC_STAT_AREA])
    x, y, w, h = stats[k, :4]
    L = rgb256.shape[0]
    diam = float(np.sqrt(4 * area / np.pi) / L)
    t1, t2 = umbrales.get(fruta, umbrales.get('_global'))
    tam = 'pequena' if diam < t1 else ('promedio' if diam < t2 else 'grande')
    objeto = (etiquetas == k).astype(np.uint8)
    contornos, _ = cv2.findContours(objeto, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    sup = rgb256.copy()
    cv2.drawContours(sup, contornos, -1, (0, 255, 0), 2)
    return {
        'diam_norm': diam, 'tamano': tam, 't1': float(t1), 't2': float(t2),
        'seg_dudosa': not 0.02 < frac < 0.95,
        'toca_borde': bool(x <= 1 or y <= 1 or x + w >= L - 1 or y + h >= L - 1),
        'n_objetos': int((areas > 0.01 * L * L).sum()),
        'superposicion': sup,
    }


# ---------------------------------------------------------------- consulta a la base de datos
def huella(rgb128):
    """dHash de 64 bits: compara la luminosidad de píxeles vecinos en una miniatura 9x8. Dos imágenes iguales
    (o casi iguales) tienen huellas a pocos bits de distancia."""
    g = cv2.resize(cv2.cvtColor(rgb128, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return f'{int("".join("1" if b else "0" for b in bits), 2):016x}'


def buscar_en_base(h, base, max_bits=3):
    """Fila de la base cuya huella está a <= max_bits bits de h (None si no hay o si es ambigua)."""
    if base is None:
        return None
    x = np.bitwise_xor(base['_h'], np.uint64(int(h, 16)))
    dist = np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1)
    cerca = np.where(dist == dist.min())[0] if dist.min() <= max_bits else []
    if len(cerca) == 0 or base['tabla'].iloc[cerca].fruta.nunique() > 1:
        return None
    fila = base['tabla'].iloc[cerca[0]].to_dict()
    fila['bits_distancia'] = int(dist.min())
    return fila


# ---------------------------------------------------------------- modelos
def cargar_recursos(carpeta):
    """Carga todo lo que exportó la celda M13 (no entrena nada)."""
    carpeta = Path(carpeta)
    conf = json.load(open(carpeta / 'config_app.json', encoding='utf-8'))
    umbr = json.load(open(carpeta / 'umbrales_tamano.json', encoding='utf-8'))
    umbr = umbr.get('umbrales_t1_t2', umbr)
    try:
        import tensorflow as tf
    except Exception as e:                      # sin TensorFlow la app sigue con los modelos de scikit-learn
        tf, conf['error_tf'] = None, str(e)

    calidad = {}
    for nombre, archivo in [('Random Forest', 'random_forest.joblib'), ('SVM RBF', 'svm_rbf.joblib')]:
        calidad[nombre] = joblib.load(carpeta / archivo) if (carpeta / archivo).exists() else None
    calidad['CNN'] = None
    if tf is not None and (carpeta / 'cnn_calidad.keras').exists():
        calidad['CNN'] = tf.keras.models.load_model(carpeta / 'cnn_calidad.keras')

    # fruta: MobileNetV2 + logística (transfer learning); respaldo: Random Forest sobre color y textura
    extractor = None
    if tf is not None and (carpeta / 'fruta_extractor.keras').exists() and (carpeta / 'fruta_logistica.joblib').exists():
        extractor = tf.keras.models.load_model(carpeta / 'fruta_extractor.keras')
        fruta, tipo = joblib.load(carpeta / 'fruta_logistica.joblib'), 'MobileNetV2 + regresión logística'
    else:
        fruta, tipo = joblib.load(carpeta / 'fruta_rf.joblib'), 'Random Forest (color y textura)'
    base = None
    if (carpeta / 'base_imagenes.csv').exists():
        import pandas as pd
        tabla = pd.read_csv(carpeta / 'base_imagenes.csv', dtype=str)
        base = {'tabla': tabla, '_h': np.array([int(v, 16) for v in tabla.huella], dtype=np.uint64)}
    return {'config': conf, 'umbrales': umbr, 'calidad': calidad, 'base': base,
            'fruta': fruta, 'fruta_extractor': extractor, 'fruta_tipo': tipo}


def analizar(rgb, R, fruta_manual=None):
    """Foto RGB -> fruta, calidad (los 3 modelos, siempre con probabilidades) y tamaño.
    La fruta que se usa para el tamaño sale, en este orden, de: la elección del usuario, la base de datos
    (si la foto ya está en ella) o el modelo de fruta."""
    rgb256 = preparar_256(rgb)
    img128 = a_128(rgb256)
    f = caracteristicas(img128)
    x = np.array([[f[c] for c in R['config']['caracteristicas']]], dtype=np.float32)
    lote = img128[None].astype(np.float32)

    entrada_fruta = R['fruta_extractor'].predict(lote, verbose=0) if R['fruta_extractor'] is not None else x
    pf = R['fruta'].predict_proba(entrada_fruta)[0]
    frutas = [(str(R['fruta'].classes_[i]), float(pf[i])) for i in np.argsort(pf)[::-1]]

    calidad = {}
    for nombre, modelo in R['calidad'].items():
        if modelo is None:
            continue
        p = modelo.predict(lote, verbose=0)[0] if nombre == 'CNN' else modelo.predict_proba(x)[0]
        calidad[nombre] = {'clase': CLASES[int(np.argmax(p))], 'probs': dict(zip(CLASES, map(float, p)))}

    en_base = buscar_en_base(huella(img128), R.get('base'))
    if fruta_manual:
        fruta_final, origen = fruta_manual, 'usuario'
    elif en_base:
        fruta_final, origen = en_base['fruta'], 'base'
    else:
        fruta_final, origen = frutas[0][0], 'modelo'
    tam = medir_tamano(rgb256, R['umbrales'], fruta_final)
    return {'imagen_256': rgb256, 'frutas': frutas, 'fruta_final': fruta_final, 'origen_fruta': origen,
            'en_base': en_base, 'calidad': calidad, 'tamano': tam}
