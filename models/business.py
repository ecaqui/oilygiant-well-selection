"""
models/business.py

Lógica de negocio: cálculo de ganancia y evaluación de riesgo (bootstrap).

Responsabilidad única: convertir predicciones + valores reales en decisiones
de negocio (dinero, riesgo). No entrena modelos — eso vive en models/train.py.

Nota de diseño importante: calcular_ganancia() ordena por PREDICCIONES pero
suma el volumen desde TARGET_VALID (valores reales). Esto evita el sesgo de
selección ("winner's curse"): si sumáramos las predicciones de los pozos
elegidos, el resultado estaría inflado por los errores optimistas del modelo
que precisamente empujaron a esos pozos al top del ranking.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def calcular_ganancia(
    target_valid: pd.Series,
    predicciones: pd.Series,
    num_pozos: int,
    presupuesto: float,
    ingreso_por_unidad: float,
) -> float:
    """
    Calcula la ganancia de seleccionar los `num_pozos` con mayor predicción.

    Ordena por predicción (única información disponible en la vida real antes
    de perforar) pero suma el volumen REAL de esos pozos (única forma honesta
    de medir el resultado en este ejercicio de validación).

    Parameters
    ----------
    target_valid : pd.Series
        Valores reales de producto, indexados igual que `predicciones`.
    predicciones : pd.Series
        Valores predichos de producto.
    num_pozos : int
        Cantidad de pozos a seleccionar (top N por predicción).
    presupuesto : float
        Costo total de desarrollar `num_pozos` pozos, en USD.
    ingreso_por_unidad : float
        Ingreso en USD por unidad de producto (mil barriles).

    Returns
    -------
    float
        Ganancia neta en USD (ingreso - presupuesto).
    """
    idx_top = predicciones.sort_values(ascending=False).head(num_pozos).index
    volumen_total_real = target_valid.loc[idx_top].sum()
    ingreso = volumen_total_real * ingreso_por_unidad
    return ingreso - presupuesto


def bootstrap_ganancias(
    target_valid: pd.Series,
    predicciones: pd.Series,
    n_muestras: int,
    n_puntos_estudio: int,
    n_pozos_seleccion: int,
    presupuesto: float,
    ingreso_por_unidad: float,
    random_state: int,
) -> pd.Series:
    """
    Aplica bootstrapping para estimar la distribución de la ganancia.

    En cada iteración, remuestrea con reemplazo `n_puntos_estudio` pozos del
    set de validación (simulando una exploración alternativa), selecciona los
    `n_pozos_seleccion` mejores por predicción, y calcula la ganancia real.

    Parameters
    ----------
    target_valid, predicciones : pd.Series
        Igual que en calcular_ganancia.
    n_muestras : int
        Número de repeticiones bootstrap (típicamente 1000).
    n_puntos_estudio : int
        Tamaño de cada muestra simulada (típicamente 500).
    n_pozos_seleccion : int
        Pozos elegidos por muestra (típicamente 200).
    presupuesto, ingreso_por_unidad : float
        Igual que en calcular_ganancia.
    random_state : int
        Semilla para reproducibilidad.

    Returns
    -------
    pd.Series
        Serie de `n_muestras` valores de ganancia simulada.
    """
    state = np.random.RandomState(random_state)
    ganancias = np.empty(n_muestras)

    for i in range(n_muestras):
        target_sample = target_valid.sample(n=n_puntos_estudio, replace=True, random_state=state)
        pred_sample = predicciones.loc[target_sample.index]
        ganancias[i] = calcular_ganancia(
            target_sample, pred_sample, n_pozos_seleccion, presupuesto, ingreso_por_unidad
        )

    return pd.Series(ganancias, name="ganancia_simulada")


def resumir_riesgo(ganancias_bootstrap: pd.Series) -> dict:
    """
    Calcula las métricas de negocio a partir de la distribución bootstrap.

    Parameters
    ----------
    ganancias_bootstrap : pd.Series
        Salida de bootstrap_ganancias.

    Returns
    -------
    dict con beneficio_promedio, ic_inferior_95, ic_superior_95, riesgo_perdida_pct.
    """
    return {
        "beneficio_promedio": ganancias_bootstrap.mean(),
        "ic_inferior_95": ganancias_bootstrap.quantile(0.025),
        "ic_superior_95": ganancias_bootstrap.quantile(0.975),
        "riesgo_perdida_pct": (ganancias_bootstrap < 0).mean() * 100,
    }


def elegir_mejor_region(resumen_por_region: dict, riesgo_maximo_pct: float) -> str:
    """
    Aplica la regla de decisión del proyecto: descarta regiones con riesgo de
    pérdida >= riesgo_maximo_pct, y entre las restantes elige la de mayor
    beneficio promedio.

    Parameters
    ----------
    resumen_por_region : dict
        {nombre_region: dict con salida de resumir_riesgo}.
    riesgo_maximo_pct : float
        Umbral de riesgo aceptado (ej. 2.5).

    Returns
    -------
    str
        Nombre de la región recomendada.

    Raises
    ------
    ValueError
        Si ninguna región cumple el criterio de riesgo.
    """
    candidatas = {
        nombre: datos
        for nombre, datos in resumen_por_region.items()
        if datos["riesgo_perdida_pct"] < riesgo_maximo_pct
    }

    if not candidatas:
        raise ValueError(
            f"Ninguna región cumple el criterio de riesgo < {riesgo_maximo_pct}%"
        )

    mejor = max(candidatas, key=lambda nombre: candidatas[nombre]["beneficio_promedio"])
    logger.info("Región recomendada: %s", mejor)
    return mejor
