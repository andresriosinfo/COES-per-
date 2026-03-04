# 🚀 MODELO PROPHET - PREDICCIÓN DEMANDA COES PERÚ

## 📋 Descripción

Este modelo utiliza **Prophet** (desarrollado por Facebook) para predecir la demanda máxima de energía en julio 2025, manteniendo el mismo enfoque de **conjunto de entrenamiento móvil** que el modelo XGBoost anterior.

## 🎯 Características del Modelo Prophet

### ✨ Ventajas sobre XGBoost

1. **Estacionalidad Automática**: Prophet detecta automáticamente patrones estacionales:
   - Estacionalidad anual (cambios por estaciones)
   - Estacionalidad semanal (patrones de días laborables vs fines de semana)
   - Estacionalidad diaria (patrones por hora del día)

2. **Manejo de Tendencias**: Identifica automáticamente cambios de tendencia en los datos

3. **Regresores Externos**: Incorpora variables adicionales como:
   - `PROG. DIARIA`: Programación diaria
   - `PROG. SEMANAL`: Programación semanal
   - `hour`: Hora del día (0-23)
   - `day_of_week`: Día de la semana (0-6)
   - `month`: Mes del año (1-12)
   - `is_weekend`: Indicador de fin de semana (0/1)

4. **Intervalos de Confianza**: Proporciona bandas de confianza para las predicciones

5. **Robustez**: Maneja mejor datos faltantes y outliers

## 🔧 Configuración del Modelo

```python
model = Prophet(
    yearly_seasonality=True,      # Estacionalidad anual
    weekly_seasonality=True,      # Estacionalidad semanal
    daily_seasonality=True,       # Estacionalidad diaria
    seasonality_mode='multiplicative',  # Modo multiplicativo
    changepoint_prior_scale=0.05,       # Flexibilidad de cambios de tendencia
    seasonality_prior_scale=10.0,       # Fuerza de la estacionalidad
    holidays_prior_scale=10.0,          # Fuerza de efectos de días festivos
    interval_width=0.95                 # Intervalo de confianza del 95%
)
```

## 📊 Conjunto de Entrenamiento Móvil

El modelo mantiene la misma lógica de entrenamiento móvil:

1. **EJECUTADO**: Datos históricos hasta las 00:00 del día de predicción
2. **PROG. DIARIA**: Programación del día de predicción
3. **PROG. SEMANAL**: Programación de la semana (excluyendo el día de predicción)

## 🚀 Instalación y Uso

### 1. Instalar Dependencias
```bash
python instalar_prophet.py
```

### 2. Ejecutar Modelo
```bash
python modelo_prophet.py
```

## 📁 Archivos Generados

- `predicciones_prophet_julio_2025.csv`: Predicciones diarias con Prophet
- `predicciones_prophet_julio_2025.png`: Gráficos de evolución y análisis

## 📈 Métricas de Evaluación

El modelo reporta las mismas métricas que XGBoost:
- **MSE**: Error cuadrático medio
- **RMSE**: Raíz del error cuadrático medio
- **MAE**: Error absoluto medio
- **R²**: Coeficiente de determinación

## 🔍 Análisis de Resultados

### Predicciones Diarias
- 31 predicciones (una por cada día de julio)
- Cada predicción usa datos hasta las 00:00 del día correspondiente
- Foco en horario pico: 18:00-23:00

### Análisis de Estabilidad
- Evolución de valores máximos predichos
- Consistencia de fechas del máximo
- Distribución de días y horas más frecuentes
- Evolución de la calidad del modelo (R²)

## 🆚 Comparación con XGBoost

| Aspecto | XGBoost | Prophet |
|---------|---------|---------|
| **Estacionalidad** | Manual (features) | Automática |
| **Tendencias** | Limitado | Automático |
| **Regresores** | Variables numéricas | Variables + temporales |
| **Intervalos** | No | Sí (95% confianza) |
| **Robustez** | Media | Alta |
| **Interpretabilidad** | Importancia de features | Componentes temporales |
| **Velocidad** | Rápido | Medio |

## 🎯 Casos de Uso Ideales

Prophet es especialmente útil cuando:
- Existen patrones estacionales claros
- Se requieren intervalos de confianza
- Los datos tienen tendencias cambiantes
- Se necesita interpretabilidad temporal
- Se quieren incorporar regresores externos

## 🔮 Próximos Pasos

1. **Comparación de Modelos**: Ejecutar ambos modelos y comparar resultados
2. **Ensemble**: Combinar predicciones de XGBoost y Prophet
3. **Optimización**: Ajustar hiperparámetros de Prophet
4. **Validación**: Usar datos de julio 2024 para validar predicciones

## 📚 Referencias

- [Prophet Documentation](https://facebook.github.io/prophet/)
- [Prophet Paper](https://peerj.com/preprints/3190/)
- [Time Series Forecasting with Prophet](https://facebook.github.io/prophet/docs/quick_start.html)
