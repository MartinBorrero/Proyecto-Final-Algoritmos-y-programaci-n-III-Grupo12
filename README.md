# App de Streamlit · Calidad y tamaño de frutas

Sube una foto de una fruta y la app dice **qué fruta es**, su **estado** (comestible / mal estado / inmadura) y su
**tamaño relativo** (pequeña / promedio / grande). Solo carga los modelos entrenados en Colab; no entrena nada.

## Estructura final de la carpeta
```
app_frutas/
├── app.py                 <- interfaz (Streamlit)
├── procesamiento.py       <- preparación de la foto, características, tamaño e inferencia
├── comun.py               <- segmentación de la Fase 3 (lo copia la celda M13)
├── requirements.txt       <- versiones exactas de Colab (lo crea la celda M13)
├── LEEME.md
└── modelos/               <- lo llena la celda M13
    ├── random_forest.joblib, svm_rbf.joblib (calibrada), cnn_calidad.keras   (estado)
    ├── fruta_extractor.keras + fruta_logistica.joblib                       (fruta, transfer learning)
    ├── fruta_rf.joblib                                                      (fruta, respaldo sin TensorFlow)
    ├── umbrales_tamano.json                                     (tamaño)
    ├── base_imagenes.csv                                        (huella y etiquetas reales de cada imagen de la base)
    └── config_app.json                                          (características, clases, métricas)
```

## Paso a paso

### 1. Subir el código a Drive
Crear la carpeta `ProyectoFrutas/app_frutas/` (al lado de `data/`) y subir `app.py`, `procesamiento.py` y este `LEEME.md`.

### 2. Exportar los modelos desde Colab
Pegar al final del cuaderno las celdas de `Despliegue_v4_bloques_para_copiar.md` (**M12 v2, M12c, M13 v3, M13b**,
y la M14 opcional) y correr **M12 v2 → M12c → M13 v3 → M13b**.
- Si la sesión se reinició: **M1 → M2 → M3 → M4-5b (cargar RF y SVM) → M12 v2 → M12c → M13 v3 → M13b**. M2 hace falta
  porque el modelo de fruta usa las imágenes; no hace falta M6 (la CNN se copia desde `data/modelos/`).

Revisar la salida de M13:
- `comun.py en la app: funciona sin Drive ✔`
- características con diferencia ≈ 0 y coincidencia ≈ 100 % en calidad y fruta
- la línea de **tamaño** (correlación y % de misma categoría con la Fase 3)
- la versión de **Python de Colab** (para el paso 4)

### 3. Bajar la carpeta al computador
En drive.google.com: clic derecho sobre `app_frutas` → **Descargar** (llega como .zip) → descomprimir, por ejemplo
en `Documentos/app_frutas`.

### 4. Instalar Python (una sola vez)
Instalar desde python.org **la misma versión 3.x que mostró M13** (por ejemplo 3.12). En Windows marcar
**"Add python.exe to PATH"** durante la instalación.

### 5. Crear el entorno e instalar las librerías (una sola vez)
Abrir una terminal **dentro de la carpeta `app_frutas`** (Windows: en el Explorador, escribir `cmd` en la barra de
direcciones y Enter; Mac: clic derecho sobre la carpeta → *Nuevo terminal en la carpeta*).

Windows:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Mac / Linux:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
(La instalación de TensorFlow tarda unos minutos.)

### 6. Ejecutar la app
```
streamlit run app.py
```
Se abre sola en el navegador (`http://localhost:8501`). Para cerrarla: `Ctrl + C` en la terminal.
Las siguientes veces solo hay que activar el entorno (`.venv\Scripts\activate` o `source .venv/bin/activate`) y
correr `streamlit run app.py`.

### 7. Usarla
Subir una foto JPG o PNG de **una** fruta sobre fondo liso. En la barra lateral:
- **Fruta:** *Detectar automáticamente* (modelo de fruta) o elegirla a mano; el tamaño usa los umbrales de esa fruta.
- **Modelo para el estado:** por defecto, el de mejor F1 macro en test.

Si la foto ya está en la base del proyecto, la app lo detecta y muestra sus etiquetas reales (fruta, estado, tamaño,
fuente y partición) y si cada modelo acertó.

## Problemas frecuentes
| Error | Solución |
|---|---|
| `InconsistentVersionWarning` / error al abrir un `.joblib` | Las versiones no coinciden con Colab: reinstalar con `pip install -r requirements.txt` dentro del entorno activado. |
| `No matching distribution found for tensorflow==...` | La versión de Python del computador no es la de Colab. Instalar la versión que mostró M13. Alternativa: borrar la línea de `tensorflow` en `requirements.txt`; la app funciona con RF y SVM y usa el Random Forest de respaldo para la fruta (menos preciso). |
| La barra lateral dice "Segmentación: Otsu (respaldo)" | `comun.py` no está en la carpeta o no se puede importar fuera de Colab (ver salida de M13). La app funciona, pero las características pueden diferir un poco de las del entrenamiento. |
| `streamlit` no se reconoce como comando | El entorno no está activado (paso 6). |

## Opcional: subirla a la nube
Para tener un enlace público: subir la carpeta a GitHub (por ejemplo `06_despliegue/app_frutas/` en el repositorio
del proyecto) y crear la app en share.streamlit.io apuntando a `app.py`. GitHub no acepta archivos de más de
100 MB: si `random_forest.joblib` los supera, usar Git LFS o dejar solo la CNN y el SVM.
