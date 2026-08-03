"""
models/persistence.py

Guarda y carga modelos entrenados en formato .joblib.

Por qué esto importa para un portafolio: un modelo entrenado en un script
no sirve de nada si hay que reentrenarlo cada vez que quieres usarlo (por
ejemplo, en una API o un job programado). Persistir el modelo permite
separar "entrenar" (caro, se hace una vez) de "predecir" (barato, se hace
muchas veces).
"""

import logging
from pathlib import Path

import joblib

logger = logging.getLogger(__name__)


def guardar_modelo(modelo, nombre_region: str, directorio: Path) -> Path:
    """
    Guarda un modelo entrenado en disco.

    Parameters
    ----------
    modelo : sklearn estimator
        Modelo ya entrenado (con .fit() ejecutado).
    nombre_region : str
        Identificador de la región, usado en el nombre del archivo.
    directorio : Path
        Carpeta donde guardar el archivo (típicamente params.SAVED_MODELS_DIR).

    Returns
    -------
    Path
        Ruta al archivo .joblib guardado.
    """
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = directorio / f"modelo_{nombre_region}.joblib"
    joblib.dump(modelo, ruta)
    logger.info("Modelo de %s guardado en %s", nombre_region, ruta)
    return ruta


def cargar_modelo(nombre_region: str, directorio: Path):
    """
    Carga un modelo previamente guardado.

    Parameters
    ----------
    nombre_region : str
        Identificador de la región.
    directorio : Path
        Carpeta donde está el archivo .joblib.

    Returns
    -------
    sklearn estimator
        Modelo entrenado, listo para usar con .predict().
    """
    ruta = directorio / f"modelo_{nombre_region}.joblib"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe un modelo guardado en: {ruta}")
    return joblib.load(ruta)
