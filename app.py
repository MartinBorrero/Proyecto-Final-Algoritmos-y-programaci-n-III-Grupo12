"""
App de Streamlit · Clasificación de calidad y tamaño de frutas
Ejecutar desde la carpeta app_frutas:   streamlit run app.py
Solo carga los modelos entrenados en Colab (carpeta modelos/); no entrena nada.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

import procesamiento as P

CARPETA = Path(__file__).parent
st.set_page_config(page_title='Calidad de frutas', page_icon='🍎', layout='wide')

NOMBRE_FRUTA = {'banano': 'Banano', 'naranja': 'Naranja', 'manzana': 'Manzana', 'papaya': 'Papaya', 'pina': 'Piña',
                'mango': 'Mango', 'tomate': 'Tomate', 'guayaba': 'Guayaba', 'lima': 'Lima'}
EMOJI_FRUTA = {'banano': '🍌', 'naranja': '🍊', 'manzana': '🍎', 'papaya': '🍈', 'pina': '🍍', 'mango': '🥭',
               'tomate': '🍅', 'guayaba': '🍐', 'lima': '🍋'}
NOMBRE_CAL = {'comestible': 'Comestible', 'mal_estado': 'En mal estado', 'inmadura': 'Inmadura'}
EMOJI_CAL = {'comestible': '✅', 'mal_estado': '❌', 'inmadura': '🟢'}
NOMBRE_TAM = {'pequena': 'Pequeña', 'promedio': 'Promedio', 'grande': 'Grande'}


def imagen(img, caption):
    try:                                    # Streamlit reciente
        st.image(img, caption=caption, width='stretch')
    except Exception:                       # versiones anteriores
        st.image(img, caption=caption, use_container_width=True)


def nivel(p):
    return 'alta' if p >= 0.7 else ('media' if p >= 0.5 else 'baja')


def tarjeta(titulo, valor, detalle):
    """Tarjeta de resultado: el valor puede ocupar dos líneas (no se corta con '…')."""
    with st.container(border=True):
        st.caption(titulo)
        st.markdown(f'### {valor}')
        st.caption(detalle)


@st.cache_resource(show_spinner='Cargando modelos…')
def recursos():
    return P.cargar_recursos(CARPETA / 'modelos')


R = recursos()
conf = R['config']
disponibles = [m for m in ['CNN', 'Random Forest', 'SVM RBF'] if R['calidad'].get(m) is not None]

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header('⚙️ Configuración')
    mejor = conf.get('mejor_modelo', disponibles[0])
    modelo = st.radio('Modelo para el estado', disponibles,
                      index=disponibles.index(mejor) if mejor in disponibles else 0,
                      help='Por defecto, el de mejor F1 macro en el conjunto de prueba.')
    AUTO = 'Detectar automáticamente'
    eleccion = st.selectbox('Fruta', [AUTO] + [NOMBRE_FRUTA.get(f, f) for f in conf.get('frutas', [])],
                            help='Si sabes qué fruta es, elígela: el tamaño se calcula con los umbrales de esa fruta.')
    fruta_manual = None if eleccion == AUTO else next(f for f in conf['frutas'] if NOMBRE_FRUTA.get(f, f) == eleccion)
    if 'metricas_test' in conf:
        st.caption('Desempeño en el conjunto de prueba')
        nombres = {'Accuracy': 'Acc.', 'F1 macro': 'F1', 'Exactitud balanceada': 'Exact. bal.',
                   'exactitud balanceada': 'Exact. bal.', 'Kappa': 'κ'}
        tabla = pd.DataFrame(conf['metricas_test']).T.rename(columns=nombres)
        tabla = tabla[[c for c in ['Acc.', 'F1', 'Exact. bal.', 'κ'] if c in tabla.columns]]
        orden = [m for m in ['Línea base', 'Random Forest', 'SVM RBF', 'CNN'] if m in tabla.index]
        tabla = tabla.loc[orden].rename(index={'Random Forest': 'RF', 'SVM RBF': 'SVM'})
        st.table(tabla.apply(lambda col: col.map(lambda v: f'{v:.2f}')))
        if 'κ' in tabla.columns:
            st.caption('κ (Kappa de Cohen): acuerdo con la etiqueta real descontando el azar. '
                       'La línea base (decir siempre la clase más común) tiene κ = 0.')
    st.caption(f"Fruta: {R['fruta_tipo']}")
    st.caption(f'Segmentación: {P.SEGMENTACION}')
    st.divider()
    st.markdown('**Para una buena predicción**\n- Una sola fruta, completa\n- Fondo liso y buena luz\n'
                f'- Frutas del proyecto: {", ".join(NOMBRE_FRUTA.get(f, f) for f in conf.get("frutas", []))}')

# ------------------------------------------------------------------ contenido principal
st.title('🍎 Clasificador de calidad y tamaño de frutas')
st.write('Sube la foto de **una** fruta y el sistema estima **qué fruta es**, su **estado** '
         '(comestible, en mal estado o inmadura) y su **tamaño relativo**.')

archivo = st.file_uploader('Foto de la fruta (JPG o PNG)', type=['jpg', 'jpeg', 'png'])
if archivo is None:
    st.info('Sube una imagen guardada en tu computador para comenzar.')
    st.stop()

try:
    rgb = P.leer_imagen(archivo)
except Exception:
    st.error('No se pudo leer la imagen. Usa un archivo JPG o PNG.')
    st.stop()

with st.spinner('Analizando la imagen…'):
    res = P.analizar(rgb, R, fruta_manual)

fruta_modelo, p_fruta = res['frutas'][0]
fruta, origen, en_base = res['fruta_final'], res['origen_fruta'], res['en_base']
cal = res['calidad'][modelo]
p_cal = cal['probs'][cal['clase']]
tam = res['tamano']

col_img, col_res = st.columns([1, 1.5], gap='large')
with col_img:
    imagen(tam['superposicion'], 'Foto analizada · en verde, el contorno usado para medir el tamaño')

with col_res:
    st.subheader('Resultado')
    c1, c2, c3 = st.columns(3)
    with c1:
        dijo = f'el modelo dijo {NOMBRE_FRUTA.get(fruta_modelo, fruta_modelo)} ({p_fruta:.0%})'
        detalle = {'usuario': f'Elegida en la barra lateral · {dijo}',
                   'base': f'Según la base de datos · {dijo}',
                   'modelo': f'Confianza {p_fruta:.0%} ({nivel(p_fruta)})'}[origen]
        tarjeta('Fruta', f"{EMOJI_FRUTA.get(fruta, '')} {NOMBRE_FRUTA.get(fruta, fruta)}", detalle)
    with c2:
        tarjeta('Estado', f"{EMOJI_CAL[cal['clase']]} {NOMBRE_CAL[cal['clase']]}",
                f'Confianza {p_cal:.0%} ({nivel(p_cal)}) · {modelo}')
    with c3:
        if tam['diam_norm'] is not None:
            tarjeta('Tamaño estimado', f"📏 {NOMBRE_TAM[tam['tamano']]}", f"Diámetro normalizado {tam['diam_norm']:.2f}")
        else:
            tarjeta('Tamaño estimado', '📏 No medible', 'No se pudo separar la fruta del fondo')

    st.markdown(f'**Probabilidad de cada estado** · {modelo}')
    for c in P.CLASES:                                   # siempre el mismo orden, para todos los modelos
        st.progress(cal['probs'][c], text=f"{EMOJI_CAL[c]} {NOMBRE_CAL[c]}: {cal['probs'][c]:.0%}")

    # observaciones neutras (mismo bloque para todos los modelos)
    obs = []
    if origen == 'modelo' and p_fruta < 0.5:
        obs.append('La fruta no se reconoce con seguridad; si sabes cuál es, elígela en la barra lateral '
                   '(el tamaño depende de la fruta).')
    if p_cal < 0.5:
        obs.append('El modelo reparte la probabilidad entre varios estados; conviene revisar la fruta en persona.')
    if tam['toca_borde']:
        obs.append('La fruta toca el borde de la foto: el tamaño puede quedar subestimado.')
    if tam['n_objetos'] > 1:
        obs.append('Se detectó más de un objeto (por ejemplo, un plato o una sombra): el tamaño se midió sobre el más grande.')
    if tam['seg_dudosa']:
        obs.append('No se pudo separar bien la fruta del fondo.')
    with st.container(border=True):
        st.markdown('**Observaciones**')
        for o in obs or ['Sin observaciones: la foto cumple las condiciones recomendadas.']:
            st.caption(f'ⓘ {o}')

    if en_base:
        with st.container(border=True):
            st.markdown('**📚 Esta imagen está en la base de datos del proyecto**')
            real = en_base['calidad']
            st.caption(f"ⓘ Etiquetas reales: {NOMBRE_FRUTA.get(en_base['fruta'], en_base['fruta'])} · "
                       f"{NOMBRE_CAL.get(real, real)} · tamaño {NOMBRE_TAM.get(en_base['tamano'], 'sin medida')} "
                       f"· fuente {en_base['fuente']} · partición {en_base['split']}")
            aciertos = ', '.join(f"{n} {'✔' if r['clase'] == real else '✘'}" for n, r in res['calidad'].items())
            st.caption(f'ⓘ ¿Los modelos aciertan el estado? {aciertos}')
            if en_base['split'] != 'test':
                st.caption('ⓘ Es una imagen de entrenamiento o validación: los modelos ya la vieron, así que acertar aquí '
                           'no demuestra que generalicen.')

    with st.expander('🔍 Comparar los tres modelos'):
        filas = [{'Modelo': n, 'Estado': f"{EMOJI_CAL[r['clase']]} {NOMBRE_CAL[r['clase']]}",
                  **{NOMBRE_CAL[c]: f"{r['probs'][c]:.0%}" for c in P.CLASES}} for n, r in res['calidad'].items()]
        st.table(pd.DataFrame(filas).set_index('Modelo'))
        st.caption('Otras frutas posibles: ' + ', '.join(f'{NOMBRE_FRUTA.get(f, f)} {p:.0%}' for f, p in res['frutas'][1:4]))

    if 'Kappa' in next(iter(conf.get('metricas_test', {'': {}}).values())):
        with st.expander('📊 ¿Qué significan las métricas de la barra lateral?'):
            m = conf['metricas_test']
            st.markdown(
                '- **Acc. (accuracy):** porcentaje de fotos de prueba bien clasificadas.\n'
                '- **F1 (macro):** promedio del F1 de las 3 clases; no premia a la clase más frecuente.\n'
                '- **Exact. bal.:** promedio del acierto (recall) de cada clase.\n'
                r'- **κ (Kappa de Cohen):** $\kappa = \frac{p_o - p_e}{1 - p_e}$, donde $p_o$ es el acuerdo observado y '
                '$p_e$ el que se esperaría por azar. 0 = no mejor que el azar; 1 = perfecto.')
            if 'Línea base' in m:
                base = m['Línea base']
                st.caption(f"La línea base acierta el {base['Accuracy']:.0%} de las fotos solo por decir siempre la clase más "
                           f"común, pero su κ es {base['Kappa']:.2f}: no sabe nada. Por eso κ es la forma más clara de "
                           f"ver cuánto aporta cada modelo sobre la línea base.")

    with st.expander('📏 ¿Cómo se estima el tamaño?'):
        st.markdown('Se segmenta la fruta y se calcula el **diámetro equivalente normalizado** '
                    r'$d = \sqrt{4A/\pi}\,/\,L$ ($A$ = área de la fruta en píxeles, $L$ = 256), que se compara con los '
                    'umbrales de esa fruta calculados en el entrenamiento (terciles).')
        if tam['diam_norm'] is not None:
            st.write(f"Pequeña si d < {tam['t1']:.3f} · promedio si {tam['t1']:.3f} ≤ d < {tam['t2']:.3f} · "
                     f"grande si d ≥ {tam['t2']:.3f} → **d = {tam['diam_norm']:.3f}**")
        st.caption('Es un tamaño **relativo**: depende de la distancia a la que se tomó la foto.')

st.divider()
st.caption('Herramienta de apoyo académico (Algoritmos y Programación III, 2026-2). Las predicciones pueden fallar con '
           'fotos muy distintas a las del entrenamiento y no reemplazan la inspección de una persona. '
           'Las fotos subidas no se guardan.')
