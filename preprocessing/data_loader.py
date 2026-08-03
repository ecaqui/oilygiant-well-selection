"""
preprocessing/data_loader.py

Responsabilidad única: cargar los datos crudos desde /input y validar su
calidad (nulos, duplicados, tipos). NO entrena modelos, NO calcula negocio.

Principio de diseño: cada módulo hace una sola cosa (Single Responsibility).
Esto facilita testear, reutilizar y depurar cada pieza por separado.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def cargar_region(ruta_csv: Path) -> pd.DataFrame:
    """
    Carga un dataset de una región desde disco.

    Parameters
    ----------
    ruta_csv : Path
        Ruta al archivo CSV de la región.

    Returns
    -------
    pd.DataFrame
        Datos crudos de la región, sin modificar.
    """
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_csv}")

    df = pd.read_csv(ruta_csv)
    logger.info("Cargado %s: %d filas, %d columnas", ruta_csv.name, *df.shape)
    return df


def validar_calidad(df: pd.DataFrame, nombre_region: str) -> dict:
    """
    Ejecuta chequeos de calidad de datos y devuelve un resumen.

    No lanza excepciones ni corrige nada automáticamente: el objetivo es
    dejar evidencia explícita de la calidad de los datos, para que quien
    lea el reporte (o el propio pipeline) decida qué hacer.

    Parameters
    ----------
    df : pd.DataFrame
        Datos de la región a validar.
    nombre_region : str
        Nombre identificador de la región (para logging).

    Returns
    -------
    dict
        Resumen de calidad: nulos, duplicados totales, duplicados de 'id'.
    """
    resumen = {
        "region": nombre_region,
        "n_filas": len(df),
        "n_nulos_total": int(df.isna().sum().sum()),
        "n_duplicados_totales": int(df.duplicated().sum()),
        "n_ids_duplicados": int(df["id"].duplicated().sum()) if "id" in df.columns else None,
    }

    logger.info("Calidad de %s: %s", nombre_region, resumen)

    if resumen["n_nulos_total"] > 0:
        logger.warning("%s contiene %d valores nulos", nombre_region, resumen["n_nulos_total"])
    if resumen["n_duplicados_totales"] > 0:
        logger.warning(
            "%s contiene %d filas duplicadas", nombre_region, resumen["n_duplicados_totales"]
        )

    return resumen


def cargar_todas_las_regiones(rutas: dict) -> dict:
    """
    Carga y valida todas las regiones definidas en params.RUTAS_DATOS.

    Parameters
    ----------
    rutas : dict
        Diccionario {nombre_region: ruta_csv}, típicamente params.RUTAS_DATOS.

    Returns
    -------
    dict
        {nombre_region: DataFrame} con los datos crudos de cada región.
    """
    regiones = {}
    for nombre, ruta in rutas.items():
        df = cargar_region(ruta)
        validar_calidad(df, nombre)
        regiones[nombre] = df

    return regiones
