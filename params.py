"""
params.py — Receta maestra del proyecto.

Centraliza TODOS los valores de configuración (rutas, constantes de negocio,
hiperparámetros) en un solo lugar. Ningún otro módulo debe tener números
"mágicos" sueltos en el código: todo se importa desde aquí.

Ventaja para el portafolio: si mañana el presupuesto cambia a 150M, o el
precio del barril cambia, se edita UNA sola línea, en UN solo archivo,
sin tocar la lógica de negocio ni el código de modelado.
"""

from pathlib import Path

# =============================================================================
# RUTAS DEL PROYECTO
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"

RUTAS_DATOS = {
    "region_0": INPUT_DIR / "geo_data_0.csv",
    "region_1": INPUT_DIR / "geo_data_1.csv",
    "region_2": INPUT_DIR / "geo_data_2.csv",
}

RUTA_REPORTE_MODELOS = OUTPUT_DIR / "reporte_modelos.csv"
RUTA_REPORTE_GANANCIAS = OUTPUT_DIR / "reporte_ganancias.csv"
RUTA_REPORTE_RIESGO = OUTPUT_DIR / "reporte_riesgo.csv"
RUTA_RECOMENDACION_FINAL = OUTPUT_DIR / "recomendacion_final.json"

# =============================================================================
# PARÁMETROS DE NEGOCIO (dados por el enunciado del proyecto OilyGiant)
# =============================================================================

PRESUPUESTO_TOTAL_USD = 100_000_000     # Presupuesto para desarrollar pozos
NUM_POZOS_A_DESARROLLAR = 200           # Pozos finalmente desarrollados
NUM_POZOS_EN_ESTUDIO = 500              # Puntos explorados por región
INGRESO_POR_UNIDAD_USD = 4_500          # USD por unidad de producto (mil barriles)

# Volumen medio mínimo (miles de barriles) para que un pozo no genere pérdidas
VOLUMEN_MINIMO_RENTABLE = (
    PRESUPUESTO_TOTAL_USD / NUM_POZOS_A_DESARROLLAR / INGRESO_POR_UNIDAD_USD
)

# Umbral máximo de riesgo de pérdida aceptado por la empresa
RIESGO_PERDIDA_MAXIMO_PCT = 2.5

# =============================================================================
# PARÁMETROS TÉCNICOS / REPRODUCIBILIDAD
# =============================================================================

RANDOM_STATE = 12345
TEST_SIZE = 0.25          # Proporción del split entrenamiento/validación
N_MUESTRAS_BOOTSTRAP = 1000
FEATURES = ["f0", "f1", "f2"]
TARGET = "product"
