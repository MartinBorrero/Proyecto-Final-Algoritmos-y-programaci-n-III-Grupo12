"""Funciones compartidas: lectura de imágenes, mapeo de etiquetas, hash, segmentación."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import config as C

_REGLAS_CAL = C.compilar(C.REGLAS_CALIDAD)


# ---------------------------------------------------------------- listado
def listar_imagenes(carpeta: Path):
    for p in sorted(carpeta.rglob("*")):
        if p.is_file() and p.suffix.lower() in C.EXTENSIONES and not p.name.startswith("."):
            yield p


def texto_ruta(ruta_rel: Path, incluir_nombre=False) -> str:
    partes = list(ruta_rel.parent.parts)
    if incluir_nombre:
        partes.append(ruta_rel.stem)
    t = " ".join(partes).lower()
    for ch in "_-.":
        t = t.replace(ch, " ")
    return t


def inferir_calidad(ruta_rel: Path):
    """Devuelve (clase_mapeada | None, carpeta_original)."""
    for incluir_nombre in (False, True):   # primero carpetas, luego nombre de archivo
        t = texto_ruta(ruta_rel, incluir_nombre)
        for patron, clase in _REGLAS_CAL:
            if patron.search(t):
                return clase, str(ruta_rel.parent)
    return None, str(ruta_rel.parent)


def inferir_fruta(ruta_rel: Path):
    t = str(ruta_rel).lower()
    for sub, fruta in C.REGLAS_FRUTA:
        if sub in t:
            return fruta
    return "desconocida"


# ---------------------------------------------------------------- imagen
def cargar_rgb(ruta) -> np.ndarray:
    """Abre la imagen corrigiendo la orientación EXIF (fotos de celular) -> RGB uint8."""
    with Image.open(ruta) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            fondo = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(fondo, im)
        return np.array(im.convert("RGB"))


def letterbox(rgb: np.ndarray, lado: int) -> np.ndarray:
    """Redimensiona conservando proporción y rellena replicando el borde (fondo)."""
    h, w = rgb.shape[:2]
    esc = lado / max(h, w)
    nh, nw = max(1, round(h * esc)), max(1, round(w * esc))
    interp = cv2.INTER_AREA if esc < 1 else cv2.INTER_CUBIC
    r = cv2.resize(rgb, (nw, nh), interpolation=interp)
    top = (lado - nh) // 2
    left = (lado - nw) // 2
    return cv2.copyMakeBorder(r, top, lado - nh - top, left, lado - nw - left,
                              cv2.BORDER_REPLICATE)


def dhash(rgb: np.ndarray, n: int = C.DHASH_TAM) -> str:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return "%0*x" % (n * n // 4, int("".join("1" if b else "0" for b in bits), 2))


def md5_archivo(ruta) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def problema_calidad(rgb: np.ndarray):
    """None si la imagen sirve; si no, el motivo de descarte."""
    h, w = rgb.shape[:2]
    if min(h, w) < C.MIN_LADO:
        return f"muy_pequena_{w}x{h}"
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if g.std() < C.MIN_STD:
        return "casi_uniforme"
    m = g.mean()
    if m < C.BRILLO_MIN:
        return "muy_oscura"
    if m > C.BRILLO_MAX:
        return "sobreexpuesta"
    return None


# ---------------------------------------------------------------- segmentación
def mascara_frutas(rgb: np.ndarray) -> np.ndarray:
    """
    Máscara binaria de fruta(s) asumiendo fondo simple (enunciado 1.2).
    1) color de fondo = mediana de los píxeles del borde (espacio Lab)
    2) distancia de cada píxel a ese color + saturación HSV
    3) umbral de Otsu + morfología (cierre/apertura) + relleno de huecos
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(2, min(h, w) // 40)
    borde = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                            lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    fondo = np.median(borde, axis=0)
    dist = np.linalg.norm(lab - fondo, axis=2)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    mapa = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX) * 0.7 + sat * 0.3
    mapa = cv2.GaussianBlur(mapa.astype(np.uint8), (5, 5), 0)
    _, m = cv2.threshold(mapa, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    # rellenar huecos (manchas oscuras dentro de la fruta)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lleno = np.zeros_like(m)
    cv2.drawContours(lleno, cnts, -1, 255, thickness=cv2.FILLED)
    return lleno


def componentes(mascara: np.ndarray, area_min_frac=0.01):
    """Contornos externos con área >= area_min_frac del total, de mayor a menor."""
    cnts, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = mascara.shape[0] * mascara.shape[1]
    cnts = [c for c in cnts if cv2.contourArea(c) >= area_min_frac * total]
    return sorted(cnts, key=cv2.contourArea, reverse=True)


def medidas_fruta(rgb: np.ndarray):
    """Medidas de la fruta principal (contorno más grande) normalizadas por la imagen."""
    m = mascara_frutas(rgb)
    cnts = componentes(m, 0.005)
    h, w = m.shape
    if not cnts:
        return dict(area_frac=np.nan, diam_norm=np.nan, perim_norm=np.nan,
                    n_objetos=0, toca_borde=False, seg_dudosa=True)
    c = cnts[0]
    area = cv2.contourArea(c)
    x, y, bw, bh = cv2.boundingRect(c)
    toca = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
    area_frac = area / (h * w)
    return dict(
        area_frac=area_frac,
        diam_norm=np.sqrt(4 * area / np.pi) / max(h, w),   # diámetro equivalente / lado
        perim_norm=cv2.arcLength(c, True) / max(h, w),
        n_objetos=len(cnts),
        toca_borde=bool(toca),
        seg_dudosa=bool(area_frac < 0.02 or area_frac > 0.92),
    )
