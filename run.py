"""
run.py — Punto de entrada del proyecto.

Orquesta el pipeline completo:
    1. Cargar y validar datos (preprocessing)
    2. Entrenar y evaluar modelos por región (models.train)
    3. Guardar modelos entrenados (models.persistence)
    4. Calcular ganancia puntual del top 200 (models.business)
    5. Estimar riesgo y beneficio esperado con bootstrap (models.business)
    6. Elegir la mejor región según las reglas de negocio
    7. Guardar reportes en /output

Uso:
    python run.py

Este archivo NO contiene lógica de negocio ni de modelado — solo coordina
las llamadas a los módulos especializados. Así, cada pieza se puede testear
y reutilizar de forma independiente (por ejemplo, en una API o notebook).
"""

import json
import logging

import pandas as pd

import params
from preprocessing.data_loader import cargar_todas_las_regiones
from models.train import entrenar_todas_las_regiones
from models.business import bootstrap_ganancias, calcular_ganancia, elegir_mejor_region, resumir_riesgo
from models.persistence import guardar_modelo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("run")


def ejecutar_pipeline(guardar_en_disco: bool = True) -> dict:
    """
    Ejecuta el pipeline completo y devuelve TODOS los artefactos en memoria.

    Parameters
    ----------
    guardar_en_disco : bool
        Si True (default), además de devolver los artefactos, los escribe en
        /output y /saved_models (comportamiento de `python run.py`). Si False,
        no toca el disco — útil cuando se usa embebido en `app.py`, donde no
        conviene depender de escritura persistente entre despliegues.

    Returns
    -------
    dict con:
        - reporte_modelos: DataFrame (RMSE, volumen medio por región)
        - reporte_riesgo: DataFrame (beneficio, IC 95%, riesgo por región)
        - recomendacion: dict (región elegida y sus métricas)
        - modelos: dict {region: modelo sklearn entrenado}
    """
    if guardar_en_disco:
        params.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------
    # 1. Cargar y validar datos
    # -------------------------------------------------------------------
    logger.info("=== Paso 1/6: Cargando datos ===")
    regiones = cargar_todas_las_regiones(params.RUTAS_DATOS)

    # -------------------------------------------------------------------
    # 2. Entrenar y evaluar modelos
    # -------------------------------------------------------------------
    logger.info("=== Paso 2/6: Entrenando modelos ===")
    resultados = entrenar_todas_las_regiones(
        regiones,
        features=params.FEATURES,
        target=params.TARGET,
        test_size=params.TEST_SIZE,
        random_state=params.RANDOM_STATE,
    )

    reporte_modelos = pd.DataFrame(
        [
            {
                "region": nombre,
                "rmse": r["rmse"],
                "volumen_medio_predicho": r["volumen_medio_predicho"],
                "volumen_medio_real": r["volumen_medio_real"],
            }
            for nombre, r in resultados.items()
        ]
    )
    logger.info(
        "Volumen medio mínimo rentable por pozo: %.2f mil barriles",
        params.VOLUMEN_MINIMO_RENTABLE,
    )

    modelos_entrenados = {nombre: r["modelo"] for nombre, r in resultados.items()}

    if guardar_en_disco:
        reporte_modelos.to_csv(params.RUTA_REPORTE_MODELOS, index=False)
        logger.info("Reporte de modelos guardado en %s", params.RUTA_REPORTE_MODELOS)

        # ---------------------------------------------------------------
        # 3. Guardar modelos entrenados (.joblib)
        # ---------------------------------------------------------------
        logger.info("=== Paso 3/6: Guardando modelos entrenados ===")
        for nombre, r in resultados.items():
            guardar_modelo(r["modelo"], nombre, params.SAVED_MODELS_DIR)

    # -------------------------------------------------------------------
    # 4. Ganancia puntual del top 200 (por región, sobre el set de validación)
    # -------------------------------------------------------------------
    logger.info("=== Paso 4/6: Calculando ganancia del top 200 ===")
    reporte_ganancias = []
    for nombre, r in resultados.items():
        ganancia = calcular_ganancia(
            target_valid=r["target_valid"],
            predicciones=r["predicciones"],
            num_pozos=params.NUM_POZOS_A_DESARROLLAR,
            presupuesto=params.PRESUPUESTO_TOTAL_USD,
            ingreso_por_unidad=params.INGRESO_POR_UNIDAD_USD,
        )
        reporte_ganancias.append({"region": nombre, "ganancia_top200_valid": ganancia})
        logger.info("%s: ganancia puntual top 200 = %.2f USD", nombre, ganancia)

    if guardar_en_disco:
        pd.DataFrame(reporte_ganancias).to_csv(params.RUTA_REPORTE_GANANCIAS, index=False)

    # -------------------------------------------------------------------
    # 5. Riesgo y beneficio esperado (bootstrap)
    # -------------------------------------------------------------------
    logger.info("=== Paso 5/6: Bootstrap de riesgo (%d muestras) ===", params.N_MUESTRAS_BOOTSTRAP)
    resumen_riesgo = {}
    for nombre, r in resultados.items():
        ganancias_bootstrap = bootstrap_ganancias(
            target_valid=r["target_valid"],
            predicciones=r["predicciones"],
            n_muestras=params.N_MUESTRAS_BOOTSTRAP,
            n_puntos_estudio=params.NUM_POZOS_EN_ESTUDIO,
            n_pozos_seleccion=params.NUM_POZOS_A_DESARROLLAR,
            presupuesto=params.PRESUPUESTO_TOTAL_USD,
            ingreso_por_unidad=params.INGRESO_POR_UNIDAD_USD,
            random_state=params.RANDOM_STATE,
        )
        resumen_riesgo[nombre] = resumir_riesgo(ganancias_bootstrap)
        logger.info("%s: %s", nombre, resumen_riesgo[nombre])

    reporte_riesgo = pd.DataFrame(
        [{"region": nombre, **datos} for nombre, datos in resumen_riesgo.items()]
    )
    if guardar_en_disco:
        reporte_riesgo.to_csv(params.RUTA_REPORTE_RIESGO, index=False)
        logger.info("Reporte de riesgo guardado en %s", params.RUTA_REPORTE_RIESGO)

    # -------------------------------------------------------------------
    # 6. Decisión final
    # -------------------------------------------------------------------
    logger.info("=== Paso 6/6: Eligiendo la mejor región ===")
    mejor_region = elegir_mejor_region(resumen_riesgo, params.RIESGO_PERDIDA_MAXIMO_PCT)

    recomendacion = {
        "region_recomendada": mejor_region,
        "criterio_riesgo_maximo_pct": params.RIESGO_PERDIDA_MAXIMO_PCT,
        **resumen_riesgo[mejor_region],
    }

    if guardar_en_disco:
        with open(params.RUTA_RECOMENDACION_FINAL, "w", encoding="utf-8") as f:
            json.dump(recomendacion, f, indent=2, ensure_ascii=False)
        logger.info("Guardada en %s", params.RUTA_RECOMENDACION_FINAL)

    logger.info("Recomendación final: %s", recomendacion)

    return {
        "reporte_modelos": reporte_modelos,
        "reporte_riesgo": reporte_riesgo,
        "recomendacion": recomendacion,
        "modelos": modelos_entrenados,
    }


def main():
    """Punto de entrada CLI: ejecuta el pipeline y persiste todo en disco."""
    resultado = ejecutar_pipeline(guardar_en_disco=True)
    return resultado["recomendacion"]


if __name__ == "__main__":
    main()
