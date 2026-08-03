"""
models/train.py

Entrenamiento y evaluación del modelo de regresión lineal por región.

Responsabilidad única: dado un DataFrame con features y target, dividir,
entrenar y devolver predicciones + métricas. No conoce nada de negocio
(presupuesto, ganancia, bootstrap) — eso vive en models/business.py.
"""

import logging

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def entrenar_y_predecir(
    df: pd.DataFrame,
    features: list,
    target: str,
    test_size: float,
    random_state: int,
) -> dict:
    """
    Divide los datos, entrena una regresión lineal y evalúa en validación.

    Parameters
    ----------
    df : pd.DataFrame
        Datos de la región (features + target).
    features : list
        Nombres de las columnas predictoras.
    target : str
        Nombre de la columna objetivo.
    test_size : float
        Proporción del conjunto de validación (ej. 0.25).
    random_state : int
        Semilla para reproducibilidad del split.

    Returns
    -------
    dict con:
        - modelo: LinearRegression entrenado
        - predicciones: pd.Series (índice = validación)
        - target_valid: pd.Series (valores reales de validación)
        - rmse: float
        - volumen_medio_predicho: float
    """
    X = df[features]
    y = df[target]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    modelo = LinearRegression()
    modelo.fit(X_train, y_train)

    predicciones = pd.Series(modelo.predict(X_valid), index=X_valid.index, name="prediccion")

    rmse = mean_squared_error(y_valid, predicciones) ** 0.5
    volumen_medio_predicho = predicciones.mean()

    logger.info(
        "Modelo entrenado — RMSE=%.4f, volumen medio predicho=%.4f",
        rmse,
        volumen_medio_predicho,
    )

    return {
        "modelo": modelo,
        "predicciones": predicciones,
        "target_valid": y_valid,
        "rmse": rmse,
        "volumen_medio_predicho": volumen_medio_predicho,
        "volumen_medio_real": y.mean(),
    }


def entrenar_todas_las_regiones(
    regiones: dict, features: list, target: str, test_size: float, random_state: int
) -> dict:
    """
    Aplica entrenar_y_predecir a cada región del diccionario.

    Parameters
    ----------
    regiones : dict
        {nombre_region: DataFrame}.

    Returns
    -------
    dict
        {nombre_region: resultado_de_entrenar_y_predecir}.
    """
    resultados = {}
    for nombre, df in regiones.items():
        logger.info("Entrenando modelo para %s", nombre)
        resultados[nombre] = entrenar_y_predecir(df, features, target, test_size, random_state)

    return resultados
