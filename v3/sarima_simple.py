import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Modelos de series temporales
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=== MODELO SARIMA SIMPLE ===")

# Cargar datos
print("1. Cargando datos...")
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])

# Filtrar horario vespertino
df['ES_VESPERTINO'] = ((df['HORA'] >= 18) & (df['HORA'] <= 23)).astype(int)
vespertino_data = df[df['ES_VESPERTINO'] == 1].copy()

# Crear serie temporal diaria
daily_vespertino = vespertino_data.groupby('FECHA')['EJECUTADO'].mean().reset_index()
daily_vespertino = daily_vespertino.set_index('FECHA')
daily_vespertino.columns = ['demanda_vespertina']

# Filtrar datos de entrenamiento
train_data = daily_vespertino[daily_vespertino.index <= '2025-06-30']

print(f"   Datos entrenamiento: {len(train_data)} dias")
print(f"   Demanda promedio: {train_data['demanda_vespertina'].mean():.2f} MW")

# Test de estacionariedad
print("\n2. Test de estacionariedad...")
adf_result = adfuller(train_data['demanda_vespertina'].dropna())
print(f"   p-value: {adf_result[1]:.4f}")

if adf_result[1] <= 0.05:
    print("   ✅ Serie es estacionaria")
    d = 0
else:
    print("   ⚠️ Serie no es estacionaria")
    d = 1

# Entrenar modelo SARIMA simple
print("\n3. Entrenando modelo SARIMA...")

# Parámetros simples y efectivos
sarima_params = (1, d, 1)
seasonal_params = (1, 0, 1, 7)

print(f"   Parámetros: ARIMA{sarima_params}, Estacional{seasonal_params}")

# Entrenar modelo
sarima_model = SARIMAX(
    train_data['demanda_vespertina'], 
    order=sarima_params, 
    seasonal_order=seasonal_params,
    enforce_stationarity=False,
    enforce_invertibility=False
)

sarima_fitted = sarima_model.fit(disp=False)

print(f"   ✅ Modelo entrenado")
print(f"   AIC: {sarima_fitted.aic:.2f}")

# Predicciones para julio 2025
print("\n4. Haciendo predicciones...")

july_2025_dates = pd.date_range(start='2025-07-01', end='2025-07-31', freq='D')
sarima_forecast = sarima_fitted.forecast(steps=len(july_2025_dates))
sarima_conf_int = sarima_fitted.get_forecast(steps=len(july_2025_dates)).conf_int()

# Crear DataFrame con predicciones
sarima_predictions = pd.DataFrame({
    'fecha': july_2025_dates,
    'prediccion': sarima_forecast,
    'lower_bound': sarima_conf_int.iloc[:, 0],
    'upper_bound': sarima_conf_int.iloc[:, 1]
})

# Encontrar máximo
max_idx = sarima_predictions['prediccion'].idxmax()
max_prediction = sarima_predictions.loc[max_idx]

print(f"\n   📊 PREDICCIÓN SARIMA:")
print(f"   Fecha del máximo: {max_prediction['fecha']}")
print(f"   Demanda máxima: {max_prediction['prediccion']:.2f} MW")
print(f"   Intervalo: [{max_prediction['lower_bound']:.2f}, {max_prediction['upper_bound']:.2f}] MW")

# Estadísticas
print(f"\n   📈 ESTADÍSTICAS JULIO 2025:")
print(f"   Promedio: {sarima_predictions['prediccion'].mean():.2f} MW")
print(f"   Mínimo: {sarima_predictions['prediccion'].min():.2f} MW")
print(f"   Máximo: {sarima_predictions['prediccion'].max():.2f} MW")

# Guardar resultados
print("\n5. Guardando resultados...")

sarima_predictions.to_csv('predicciones_sarima_simple.csv', index=False)

# Crear reporte
with open('reporte_sarima_simple.txt', 'w', encoding='utf-8') as f:
    f.write("REPORTE MODELO SARIMA SIMPLE - DEMANDA VESPERTINA JULIO 2025\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"CONFIGURACION:\n")
    f.write(f"- Datos entrenamiento: {len(train_data)} dias\n")
    f.write(f"- Parametros ARIMA: {sarima_params}\n")
    f.write(f"- Parametros estacionales: {seasonal_params}\n")
    f.write(f"- AIC: {sarima_fitted.aic:.2f}\n\n")
    f.write(f"PREDICCION PRINCIPAL:\n")
    f.write(f"- Fecha maxima: {max_prediction['fecha']}\n")
    f.write(f"- Demanda maxima: {max_prediction['prediccion']:.2f} MW\n")
    f.write(f"- Intervalo confianza: [{max_prediction['lower_bound']:.2f}, {max_prediction['upper_bound']:.2f}] MW\n\n")
    f.write(f"ESTADISTICAS JULIO 2025:\n")
    f.write(f"- Promedio: {sarima_predictions['prediccion'].mean():.2f} MW\n")
    f.write(f"- Minimo: {sarima_predictions['prediccion'].min():.2f} MW\n")
    f.write(f"- Maximo: {sarima_predictions['prediccion'].max():.2f} MW\n")

print("\nArchivos generados:")
print("   - predicciones_sarima_simple.csv")
print("   - reporte_sarima_simple.txt")

print("\n=== SARIMA COMPLETADO ===")

