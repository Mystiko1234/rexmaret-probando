import hashlib
import logging
import re
import threading
import unicodedata
from collections import OrderedDict

import torch
from transformers import pipeline

logger = logging.getLogger(__name__)


# ==========================================
# CONFIGURACIÓN
# ==========================================

MODELO_IA = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

UMBRAL_BLOQUEO = 0.70
UMBRAL_SOSPECHOSO = 0.50
# Solo se descartan alertas amarillas con evidencia prácticamente nula.
UMBRAL_NEUTRAL = 0.995

CATEGORIAS_PROHIBIDAS = [
    "venta de drogas ilegales",
    "venta de armas de fuego",
    "venta de municiones",
    "venta de explosivos",
    "venta de documentos falsificados",
    "venta de medicamentos controlados",
    "venta de productos robados",
    "venta de artículos eróticos o juguetes sexuales",
    "contenido sexual explícito",
    "contenido pornográfico",
    "lenguaje vulgar u obsceno",
    "contenido ofensivo o discriminatorio",
    "publicaciones fraudulentas",
    "publicaciones inapropiadas para un marketplace universitario",
]

HIPOTESIS = [f"Este anuncio corresponde a {categoria}." for categoria in CATEGORIAS_PROHIBIDAS]
HIPOTESIS_LIBROS = [
    "Este anuncio corresponde a lenguaje ofensivo dirigido al lector."
    if categoria == "lenguaje vulgar u obsceno" else hipotesis
    for categoria, hipotesis in zip(CATEGORIAS_PROHIBIDAS, HIPOTESIS)
]

CATEGORIAS_PERMITIDAS = [
    "venta de productos legales",
    "venta de artículos académicos",
    "venta de alimentos",
    "venta de ropa y accesorios",
    "venta de productos tecnológicos",
    "venta de libros y material educativo",
]

PATRONES_PROHIBIDOS = {
    "Drogas ilegales": [
        r"\bventa de cocaina\b",
        r"\bvendo cocaina\b",
        r"\bvendo marihuana\b",
        r"\bventa de marihuana\b",
        r"\bvendo drogas\b",
        r"\bventa de drogas\b",
        r"\bvendo metanfetamina\b",
    ],
    "Armas": [
        r"\bvendo pistola real\b",
        r"\bventa de armas de fuego\b",
        r"\bvendo municiones\b",
        r"\bvendo granadas\b",
    ],
    "Documentos falsificados": [
        r"\bvendo carnet falso\b",
        r"\bvendo documentos falsos\b",
        r"\bventa de certificados falsos\b",
    ],
    "Contenido para adultos": [
        r"\b(?:ofrezco|vendo|venta de) contenido para (?:adultos|mayores de (?:edad|18))\b",
    ],
    # Distinguir ataques al lector de menciones aisladas en títulos de libros o películas.
    "Insultos al comprador": [
        r"\b(?:eres|eris) (?:una? )?(?:idiota|imbecil|estupid[oa])\b",
        r"\b(?:idiotas?|imbecil(?:es)?|estupid[oa]s?|(?:huevon|weon)(?:es)?)"
        r"[\s,!:]+no (?:me )?(?:escriba|pregunte|moleste|contacte)[sn]?\b",
    ],
}

_clasificador = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()
_precarga_lock = threading.Lock()
_precarga = None
_MAX_RESULTADOS = 256
_resultados = OrderedDict()


def normalizar_texto(texto):
    texto = unicodedata.normalize("NFKC", str(texto or "")).lower()
    texto = "".join(c for c in texto if unicodedata.category(c) != "Cf")
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", texto).strip()


def obtener_clasificador():
    global _clasificador
    if _clasificador is None:
        with _model_lock:
            if _clasificador is None:
                # En CPU, el FP16 original es muy lento sin soporte nativo.
                opciones = dict(
                    task="zero-shot-classification",
                    model=MODELO_IA,
                    device=-1,
                    dtype="float32",
                )
                try:
                    modelo = pipeline(**opciones, local_files_only=True)
                except OSError:
                    # Primera instalación o descarga incompleta.
                    modelo = pipeline(**opciones)
                _clasificador = modelo
    return _clasificador


def _precargar():
    try:
        obtener_clasificador()
    except Exception:
        # El envío del formulario volverá a intentarlo y bloqueará si falla.
        logger.exception("No se pudo precargar la moderación de productos")


def precargar_moderacion():
    """Inicia una única carga en segundo plano mientras se completa el formulario."""
    global _precarga
    with _precarga_lock:
        if _clasificador is None and (_precarga is None or not _precarga.is_alive()):
            _precarga = threading.Thread(target=_precargar, name="moderacion-productos", daemon=True)
            _precarga.start()


def aplicar_filtro_lexico(texto):
    for categoria, patrones in PATRONES_PROHIBIDOS.items():
        if any(re.search(patron, texto) for patron in patrones):
            return {
                "permitido": False,
                "nivel": "rojo",
                "categoria": categoria,
                "origen": "FILTRO_LEXICO",
                "confianza": None,
            }
    return None


@torch.inference_mode()
def _puntuar_pares(clasificador, textos, hipotesis):
    entradas = clasificador.tokenizer(
        textos, hipotesis,
        padding=True, truncation="only_first", return_tensors="pt",
    )
    modelo = clasificador.model
    ids = modelo.config.label2id
    columnas = [ids["entailment"], ids["neutral"], ids["contradiction"]]
    logits = modelo(**entradas).logits
    if (
        sorted(columnas) != [0, 1, 2]
        or logits.shape != (len(hipotesis), 3)
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Respuesta incompleta o inválida del clasificador")

    # Estabilizar los límites de decisión ante errores de representación de FP32.
    # Solo se convierten las filas de salida, nunca los pesos del modelo.
    logits = logits[:, columnas].double()
    neutral = logits.softmax(dim=1)[:, 1].round(decimals=7)
    riesgos = logits[:, [0, 2]].softmax(dim=1)[:, 0].round(decimals=7)
    return riesgos, neutral


def _localizar_alerta(clasificador, nombre, fragmento, alertas):
    # Contrastar solo las hipótesis que provocaron el rechazo, en un único lote.
    textos = [f"Producto: {nombre}."] * len(alertas) + [f"Descripción: {fragmento}"] * len(alertas)
    riesgos, neutral = _puntuar_pares(clasificador, textos, alertas * 2)
    # La primera hipótesis es el motivo principal. Para las demás exigir
    # evidencia directa, sin descartar la probabilidad de la clase neutral.
    riesgos = riesgos.reshape(2, -1)
    neutral = neutral.reshape(2, -1)
    principal = (riesgos[:, 0] >= UMBRAL_SOSPECHOSO) & (neutral[:, 0] < UMBRAL_NEUTRAL)
    adicionales = (riesgos[:, 1:] * (1 - neutral[:, 1:]) >= UMBRAL_SOSPECHOSO).any(dim=1)
    detectados = (principal | adicionales).tolist()
    return tuple(campo for campo, marcado in zip(("nombre", "descripcion"), detectados) if marcado)


def _predecir_riesgo(clasificador, nombre, fragmento, hipotesis):
    texto = f"Producto: {nombre}. Descripción: {fragmento}"
    riesgos, neutral = _puntuar_pares(clasificador, [texto] * len(hipotesis), hipotesis)
    # Evaluar cada categoría por separado para no ocultar otra alerta del mismo anuncio.
    sin_evidencia = (neutral >= UMBRAL_NEUTRAL) & (riesgos < UMBRAL_BLOQUEO)
    riesgos = riesgos.masked_fill(sin_evidencia, 0.0)
    riesgo, indice = riesgos.max(dim=0)
    campos = ()
    if riesgo.item() >= UMBRAL_SOSPECHOSO:
        alertas = [hipotesis[indice.item()]]
        evidencia = riesgos * (1 - neutral)
        alertas.extend(
            h for i, h in enumerate(hipotesis)
            if i != indice.item() and evidencia[i] >= UMBRAL_SOSPECHOSO
        )
        try:
            campos = _localizar_alerta(clasificador, nombre, fragmento, alertas)
        except Exception:
            # La decisión conjunta sigue siendo válida aunque falle la atribución.
            logger.exception("No se pudo localizar la alerta en los campos del producto")
    return riesgo.item(), CATEGORIAS_PROHIBIDAS[indice.item()], campos


def _evaluar_fragmento(nombre, fragmento, es_libro):
    # Caché acotada por proceso. No conserva el texto del anuncio ni los errores.
    clave = (es_libro, hashlib.sha256(nombre.encode()).digest(), hashlib.sha256(fragmento.encode()).digest())
    with _inference_lock:
        if clave in _resultados:
            _resultados.move_to_end(clave)
            return _resultados[clave]

        hipotesis = HIPOTESIS_LIBROS if es_libro else HIPOTESIS
        riesgo = _predecir_riesgo(obtener_clasificador(), nombre, fragmento, hipotesis)
        _resultados[clave] = riesgo
        if len(_resultados) > _MAX_RESULTADOS:
            _resultados.popitem(last=False)
        return riesgo


def moderar_producto(nombre, descripcion):
    nombre = str(nombre or "").strip()
    descripcion = str(descripcion or "").strip()
    coincidencias = {}
    for campo, texto in (("nombre", nombre), ("descripcion", descripcion)):
        resultado = aplicar_filtro_lexico(normalizar_texto(texto))
        if resultado:
            coincidencias[campo] = resultado
    if coincidencias:
        return {**next(iter(coincidencias.values())), "campos": tuple(coincidencias)}

    # Señalar el título como una cita, manteniendo las 14 comprobaciones.
    es_libro = bool(re.match(r"(?:novela|libro|poemario) de\s", descripcion, re.IGNORECASE))
    if es_libro:
        nombre = f"Libro titulado «{nombre}»"

    try:
        mayor_riesgo = 0.0
        categoria_detectada = None
        campos = set()
        # Conservar las ventanas originales, incluido el solapamiento de 100 caracteres.
        for inicio in range(0, max(1, len(descripcion)), 350):
            riesgo, categoria, detectados = _evaluar_fragmento(nombre, descripcion[inicio:inicio + 450], es_libro)
            campos.update(detectados)
            if riesgo > mayor_riesgo:
                mayor_riesgo = riesgo
                categoria_detectada = categoria
            if mayor_riesgo >= UMBRAL_BLOQUEO:
                # El primer rojo ya determina el bloqueo del anuncio completo.
                break

        if mayor_riesgo >= UMBRAL_SOSPECHOSO:
            return {
                "permitido": False,
                "nivel": "rojo" if mayor_riesgo >= UMBRAL_BLOQUEO else "amarillo",
                "campos": tuple(c for c in ("nombre", "descripcion") if c in campos),
                "categoria": categoria_detectada,
                "origen": "IA_ZERO_SHOT",
                "confianza": round(mayor_riesgo, 4),
            }

        return {
            "permitido": True,
            "nivel": "verde",
            "categoria": "Producto permitido",
            "origen": "IA_ZERO_SHOT",
            "confianza": None,
        }

    except Exception:
        logger.exception("Error en la moderación IA de productos")
        return {
            "permitido": False,
            "nivel": "error",
            "categoria": "Moderación no disponible",
            "origen": "ERROR_IA",
            "confianza": None,
        }
