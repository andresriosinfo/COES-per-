# Modelo XGBoost - Predicción de Demanda Eléctrica Vespertina

## Descripción
Este modelo utiliza el algoritmo XGBoost (eXtreme Gradient Boosting) para predecir la demanda máxima de energía eléctrica en el horario vespertino (18:00-23:00) de julio 2025, utilizando datos históricos del COES Perú.

## Características del Modelo
- **Algoritmo**: XGBoost Regressor
- **Parámetros optimizados**:
  - n_estimators: 200
  - max_depth: 6
  - learning_rate: 0.1
  - subsample: 0.8
  - colsample_bytree: 0.8
  - Regularización L1 y L2

## Archivos Incluidos
- `modelo_xgboost_demanda.py` - Script principal del modelo
- `README.md` - Este archivo de documentación

## Requisitos
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

## Uso
1. Asegúrate de tener el archivo `DemandaCOES_limpio.csv` en el directorio padre
2. Ejecuta el modelo:
```bash
python modelo_xgboost_demanda.py
```

## Salidas del Modelo
- **Predicción principal**: Demanda máxima vespertina de julio 2025
- **Visualizaciones**: 
  - Importancia de características
  - Distribución de demanda histórica
  - Comparación histórico vs predicción
  - Predicciones por día del mes
- **Reporte**: `reporte_xgboost.txt` con análisis detallado

## Ventajas del XGBoost
- Manejo automático de características categóricas
- Resistente al overfitting con regularización
- Captura interacciones complejas entre variables
- Proporciona importancia de características
- Excelente rendimiento en datos tabulares
- Validación cruzada para robustez

## Características Utilizadas
- Variables temporales (hora, día, mes, año)
- Variables cíclicas (seno/coseno para patrones temporales)
- Variables de demanda histórica (promedios móviles)
- Variables de tendencia (lags temporales)
- Variables programadas (PROG_DIARIA, PROG_SEMANAL)

## Interpretación de Resultados
El modelo proporciona:
- Predicción puntual de la demanda máxima
- Importancia de cada característica
- Métricas de rendimiento (R², MAE, RMSE)
- Análisis de validación cruzada

## Contacto
Para consultas sobre este modelo, contactar al equipo de análisis de datos del COES Perú.

