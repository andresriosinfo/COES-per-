# COES Perú – Predicción dinámica de demanda máxima

Modelo para predecir la **demanda máxima mensual** del COES (Perú) en el horario vespertino (18:00–23:00), con actualización día a día.

## Datos

- **`DemandaCOES.csv`**: columnas `FECHA`, `EJECUTADO`, `PROG. DIARIA`, `PROG. SEMANAL` (registros cada 30 min). Sin este archivo el modelo no corre.

## Modelo principal

- **`modelo_maximos_correcto.py`**: cada día arma un dataset (EJECUTADO hasta ese día + PROG. DIARIA del día + PROG. SEMANAL 7 días), entrena XGBoost sobre máximos diarios 18:00–23:00 y predice el máximo de julio 2025 y su fecha.
- **`generar_datasets_csv.py`**: genera los CSVs dinámicos por fecha (salida en `datasets_dinamicos/`).
- **`explorar_dataset.py`**: análisis PROG. DIARIA / PROG. SEMANAL vs EJECUTADO.

## Cómo ejecutar

```bash
pip install pandas numpy xgboost scikit-learn matplotlib
python modelo_maximos_correcto.py
```

Más detalle en `RESUMEN_PROYECTO.md` y `REPO_ESTRUCTURA.md`.
