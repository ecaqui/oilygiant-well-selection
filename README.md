# OilyGiant — Selección de región para nuevos pozos petroleros

Pipeline de Machine Learning modularizado que determina en cuál de tres
regiones geológicas conviene desarrollar 200 pozos nuevos de petróleo,
maximizando el beneficio esperado dentro de un umbral de riesgo aceptable.

## Problema de negocio

OilyGiant cuenta con datos de exploración de tres regiones. El objetivo es:

1. Predecir el volumen de reservas de pozos aún no perforados, a partir de
   sus características geológicas (`f0`, `f1`, `f2`).
2. Seleccionar, dentro de un estudio de 500 puntos, los 200 pozos con mayor
   volumen predicho.
3. Estimar el beneficio esperado y el riesgo de pérdida de cada región
   mediante *bootstrapping* (1000 simulaciones).
4. Recomendar la región con mayor beneficio promedio, **entre aquellas con
   riesgo de pérdida inferior al 2.5%**.

## Resultado

El pipeline completo (`python run.py`) genera automáticamente:

- `output/reporte_modelos.csv` — RMSE y volumen medio predicho por región.
- `output/reporte_ganancias.csv` — ganancia puntual del top 200 por región.
- `output/reporte_riesgo.csv` — beneficio promedio, IC 95% y riesgo de
  pérdida por región (bootstrap).
- `output/recomendacion_final.json` — región recomendada y su justificación
  cuantitativa.
- `saved_models/modelo_region_*.joblib` — modelos entrenados, listos para
  reutilizar sin reentrenar.

## Estructura del proyecto

```
mi_proyecto_ml/
├── params.py            # Configuración centralizada (rutas, constantes de negocio, hiperparámetros)
├── run.py                # Pipeline de análisis: orquesta el flujo end-to-end (offline)
├── app.py                # Capa de presentación interactiva (Streamlit)
├── requirements.txt
├── input/                # Datos crudos (nunca se modifican)
├── preprocessing/
│   └── data_loader.py     # Carga y validación de calidad de datos
├── models/
│   ├── train.py           # Entrenamiento y evaluación (regresión lineal)
│   ├── business.py        # Cálculo de ganancia, bootstrap y regla de decisión
│   └── persistence.py     # Guardado/carga de modelos .joblib
├── output/               # Reportes generados por run.py
├── saved_models/         # Modelos entrenados (.joblib)
└── notebooks/
    └── eda.ipynb           # Análisis exploratorio (solo EDA, no producción)
```

**Principio de diseño:** cada módulo tiene una única responsabilidad.
`preprocessing` no sabe nada de modelos; `models/train.py` no sabe nada de
negocio; `models/business.py` no entrena nada. `run.py` solo coordina. Esto
permite testear, reutilizar y modificar cada pieza de forma aislada.

## Metodología

- **Modelo:** regresión lineal (`sklearn.linear_model.LinearRegression`),
  entrenada por separado para cada región, con split 75/25 (train/validación).
- **Métrica de modelo:** RMSE sobre el conjunto de validación.
- **Métrica de negocio:** ganancia = ingreso de los 200 pozos con mayor
  producto predicho − presupuesto (100M USD). El ranking se hace por
  predicción; la suma se calcula con el valor **real** de esos pozos, para
  evitar el sesgo de selección (*winner's curse*) que se produciría al sumar
  las predicciones directamente.
- **Evaluación de riesgo:** *bootstrapping* con 1000 muestras de 500 pozos
  (con reemplazo) sobre el conjunto de validación, seleccionando los 200
  mejores en cada muestra simulada. De ahí se obtiene la distribución de
  ganancia, su intervalo de confianza del 95% y el riesgo de pérdida
  (proporción de simulaciones con ganancia negativa).
- **Regla de decisión:** se descartan regiones con riesgo de pérdida ≥ 2.5%;
  entre las restantes, se elige la de mayor beneficio promedio.

## Cómo ejecutar

```bash
pip install -r requirements.txt
python run.py          # 1. Corre el pipeline de análisis (genera output/ y saved_models/)
streamlit run app.py   # 2. Levanta la app interactiva localmente
```

Los datos de entrada (`geo_data_0.csv`, `geo_data_1.csv`, `geo_data_2.csv`)
deben estar en `input/` antes de ejecutar `run.py`. La app (`app.py`) **no**
entrena nada: solo lee los `.joblib` y los reportes que `run.py` ya generó.

## Despliegue en Streamlit Community Cloud

`app.py` **no depende de ningún artefacto generado**. Al arrancar, ejecuta
`run.ejecutar_pipeline(guardar_en_disco=False)` — la misma lógica de
`run.py`, pero devolviendo todo en memoria en vez de escribir en disco — y
cachea el resultado con `st.cache_resource`, así que solo se calcula una vez
por instancia desplegada, sin importar cuántos usuarios visiten la app
después.

Esto significa que **lo único que el repositorio necesita versionar es
`input/*.csv`**. No hay `.joblib` ni reportes "misteriosos" en el repo cuyo
origen no se pueda auditar — todo es reproducible desde los datos crudos con
un solo comando.

Pasos:

1. Sube este repositorio a GitHub tal cual (el `.gitignore` ya está
   configurado correctamente: excluye `output/` y `saved_models/`,
   versiona `input/`).
2. Entra a [share.streamlit.io](https://share.streamlit.io) con tu cuenta de GitHub.
3. "New app" → selecciona el repositorio → archivo principal: `app.py`.
4. Deploy. Streamlit Cloud instala `requirements.txt` automáticamente; el
   primer arranque tarda unos segundos mientras entrena los 3 modelos y
   corre el bootstrap (verás el spinner "Entrenando modelos...").

**Botón "🔄 Recalcular pipeline"** en la barra lateral: limpia la caché y
vuelve a ejecutar todo el pipeline en caliente — útil si actualizas los CSV
de `input/` sin reiniciar manualmente la instancia.

**`python run.py` sigue existiendo** para uso local/CLI y auditoría: genera
los mismos artefactos, pero persistidos en disco (`output/`,
`saved_models/`), útil para inspeccionar resultados fuera de la app o
integrarlos en otro proceso (ej. un job programado que archive resultados
históricos).

## Stack técnico

- Python 3.12
- pandas, numpy
- scikit-learn (regresión lineal)
- joblib (persistencia de modelos)

---
*Proyecto desarrollado como parte de especialización en Data Science —
metodología basada en Sprint 12: Modularización y Estructura Profesional.*
