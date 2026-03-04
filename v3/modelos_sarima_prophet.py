import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Modelos de series temporales
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import itertools

# Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Prophet no está disponible. Instalando...")

print("=== ENTRENAMIENTO MODELOS SARIMA Y PROPHET ===")
print()

# Cargar datos
print("1. Cargando datos...")
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])

# Filtrar horario vespertino
df['ES_VESPERTINO'] = ((df['HORA'] >= 18) & (df['HORA'] <= 23)).astype(int)
vespertino_data = df[df['ES_VESPERTINO'] == 1].copy()

print(f"   Datos totales: {len(df)} registros")
print(f"   Datos horario vespertino: {len(vespertino_data)} registros")

# Preparar datos para series temporales
print("\n2. Preparando datos para series temporales...")

# Crear serie temporal agregada por dia (promedio vespertino diario)
daily_vespertino = vespertino_data.groupby('FECHA')['EJECUTADO'].mean().reset_index()
daily_vespertino = daily_vespertino.set_index('FECHA')
daily_vespertino.columns = ['demanda_vespertina']

# Filtrar datos hasta antes de julio 2025 para entrenamiento
train_end_date = '2025-06-30'
train_data = daily_vespertino[daily_vespertino.index <= train_end_date]
test_data = daily_vespertino[daily_vespertino.index > train_end_date]

print(f"   Datos entrenamiento: {len(train_data)} dias")
print(f"   Datos prueba: {len(test_data)} dias")
print(f"   Periodo entrenamiento: {train_data.index.min()} a {train_data.index.max()}")

# Análisis exploratorio de la serie temporal
print("\n3. Análisis exploratorio de la serie temporal...")

# Estadísticas básicas
print(f"   Demanda promedio vespertina: {train_data['demanda_vespertina'].mean():.2f} MW")
print(f"   Demanda máxima vespertina: {train_data['demanda_vespertina'].max():.2f} MW")
print(f"   Demanda mínima vespertina: {train_data['demanda_vespertina'].min():.2f} MW")
print(f"   Desviación estándar: {train_data['demanda_vespertina'].std():.2f} MW")

# Test de estacionariedad
print("\n4. Test de estacionariedad...")
adf_result = adfuller(train_data['demanda_vespertina'].dropna())
print(f"   ADF Statistic: {adf_result[0]:.4f}")
print(f"   p-value: {adf_result[1]:.4f}")
print(f"   Critical Values:")
for key, value in adf_result[4].items():
    print(f"     {key}: {value:.4f}")

if adf_result[1] <= 0.05:
    print("   ✅ Serie es estacionaria")
else:
    print("   ⚠️ Serie no es estacionaria - necesitará diferenciación")

# Entrenar modelo SARIMA
print("\n5. Entrenando modelo SARIMA...")

# Función para encontrar mejores parámetros SARIMA
def find_best_sarima_params(ts, max_p=3, max_d=2, max_q=3, max_P=2, max_D=1, max_Q=2, seasonal_periods=7):
    best_aic = float('inf')
    best_params = None
    best_seasonal_params = None
    
    print("   Buscando mejores parámetros SARIMA...")
    
    # Generar combinaciones de parámetros
    p_values = range(0, max_p + 1)
    d_values = range(0, max_d + 1)
    q_values = range(0, max_q + 1)
    P_values = range(0, max_P + 1)
    D_values = range(0, max_D + 1)
    Q_values = range(0, max_Q + 1)
    
    total_combinations = len(p_values) * len(d_values) * len(q_values) * len(P_values) * len(D_values) * len(Q_values)
    current_combination = 0
    
    for p in p_values:
        for d in d_values:
            for q in q_values:
                for P in P_values:
                    for D in D_values:
                        for Q in Q_values:
                            current_combination += 1
                            if current_combination % 10 == 0:
                                print(f"     Procesando combinación {current_combination}/{total_combinations}")
                            
                            try:
                                model = SARIMAX(ts, order=(p, d, q), seasonal_order=(P, D, Q, seasonal_periods))
                                fitted_model = model.fit(disp=False)
                                
                                if fitted_model.aic < best_aic:
                                    best_aic = fitted_model.aic
                                    best_params = (p, d, q)
                                    best_seasonal_params = (P, D, Q, seasonal_periods)
                                    
                            except:
                                continue
    
    return best_params, best_seasonal_params, best_aic

# Encontrar mejores parámetros (versión simplificada para velocidad)
print("   Buscando parámetros óptimos (versión simplificada)...")
best_params, best_seasonal_params, best_aic = find_best_sarima_params(
    train_data['demanda_vespertina'], 
    max_p=2, max_d=1, max_q=2, 
    max_P=1, max_D=1, max_Q=1, 
    seasonal_periods=7
)

print(f"   Mejores parámetros encontrados:")
print(f"   ARIMA: {best_params}")
print(f"   Estacional: {best_seasonal_params}")
print(f"   AIC: {best_aic:.2f}")

# Entrenar modelo SARIMA final
print("   Entrenando modelo SARIMA final...")
sarima_model = SARIMAX(
    train_data['demanda_vespertina'], 
    order=best_params, 
    seasonal_order=best_seasonal_params
)
sarima_fitted = sarima_model.fit(disp=False)

print(f"   Modelo SARIMA entrenado exitosamente")
print(f"   AIC: {sarima_fitted.aic:.2f}")
print(f"   BIC: {sarima_fitted.bic:.2f}")

# Hacer predicciones SARIMA
print("\n6. Haciendo predicciones SARIMA...")

# Predicciones para julio 2025
july_2025_dates = pd.date_range(start='2025-07-01', end='2025-07-31', freq='D')
sarima_forecast = sarima_fitted.forecast(steps=len(july_2025_dates))
sarima_conf_int = sarima_fitted.get_forecast(steps=len(july_2025_dates)).conf_int()

# Crear DataFrame con predicciones SARIMA
sarima_predictions = pd.DataFrame({
    'fecha': july_2025_dates,
    'prediccion': sarima_forecast,
    'lower_bound': sarima_conf_int.iloc[:, 0],
    'upper_bound': sarima_conf_int.iloc[:, 1]
})

print(f"   Predicciones SARIMA generadas para {len(july_2025_dates)} días")

# Encontrar máximo vespertino predicho por SARIMA
max_sarima_idx = sarima_predictions['prediccion'].idxmax()
max_sarima_prediction = sarima_predictions.loc[max_sarima_idx]

print(f"\n   📊 PREDICCIÓN SARIMA:")
print(f"   Fecha del máximo: {max_sarima_prediction['fecha']}")
print(f"   Demanda máxima predicha: {max_sarima_prediction['prediccion']:.2f} MW")
print(f"   Intervalo de confianza: [{max_sarima_prediction['lower_bound']:.2f}, {max_sarima_prediction['upper_bound']:.2f}] MW")

# Entrenar modelo Prophet
print("\n7. Entrenando modelo Prophet...")

if PROPHET_AVAILABLE:
    # Preparar datos para Prophet
    prophet_data = train_data.reset_index()
    prophet_data.columns = ['ds', 'y']
    
    # Crear y entrenar modelo Prophet
    prophet_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='multiplicative',
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0
    )
    
    # Agregar regresores adicionales si es necesario
    prophet_model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
    
    prophet_model.fit(prophet_data)
    
    # Hacer predicciones Prophet
    print("   Haciendo predicciones Prophet...")
    
    # Crear DataFrame futuro para julio 2025
    future_dates = pd.DataFrame({
        'ds': july_2025_dates
    })
    
    prophet_forecast = prophet_model.predict(future_dates)
    
    # Crear DataFrame con predicciones Prophet
    prophet_predictions = pd.DataFrame({
        'fecha': july_2025_dates,
        'prediccion': prophet_forecast['yhat'],
        'lower_bound': prophet_forecast['yhat_lower'],
        'upper_bound': prophet_forecast['yhat_upper']
    })
    
    print(f"   Predicciones Prophet generadas para {len(july_2025_dates)} días")
    
    # Encontrar máximo vespertino predicho por Prophet
    max_prophet_idx = prophet_predictions['prediccion'].idxmax()
    max_prophet_prediction = prophet_predictions.loc[max_prophet_idx]
    
    print(f"\n   📊 PREDICCIÓN PROPHET:")
    print(f"   Fecha del máximo: {max_prophet_prediction['fecha']}")
    print(f"   Demanda máxima predicha: {max_prophet_prediction['prediccion']:.2f} MW")
    print(f"   Intervalo de confianza: [{max_prophet_prediction['lower_bound']:.2f}, {max_prophet_prediction['upper_bound']:.2f}] MW")
    
else:
    print("   ⚠️ Prophet no disponible - saltando entrenamiento Prophet")
    prophet_predictions = None
    max_prophet_prediction = None

# Evaluar modelos en datos de prueba si están disponibles
print("\n8. Evaluando modelos...")

if len(test_data) > 0:
    # Evaluar SARIMA
    sarima_test_pred = sarima_fitted.forecast(steps=len(test_data))
    sarima_mae = mean_absolute_error(test_data['demanda_vespertina'], sarima_test_pred)
    sarima_rmse = np.sqrt(mean_squared_error(test_data['demanda_vespertina'], sarima_test_pred))
    sarima_r2 = r2_score(test_data['demanda_vespertina'], sarima_test_pred)
    
    print(f"   📊 EVALUACIÓN SARIMA (datos de prueba):")
    print(f"   MAE: {sarima_mae:.2f} MW")
    print(f"   RMSE: {sarima_rmse:.2f} MW")
    print(f"   R²: {sarima_r2:.4f}")
    
    if PROPHET_AVAILABLE and prophet_predictions is not None:
        # Evaluar Prophet
        prophet_test_pred = prophet_forecast['yhat'][:len(test_data)]
        prophet_mae = mean_absolute_error(test_data['demanda_vespertina'], prophet_test_pred)
        prophet_rmse = np.sqrt(mean_squared_error(test_data['demanda_vespertina'], prophet_test_pred))
        prophet_r2 = r2_score(test_data['demanda_vespertina'], prophet_test_pred)
        
        print(f"   📊 EVALUACIÓN PROPHET (datos de prueba):")
        print(f"   MAE: {prophet_mae:.2f} MW")
        print(f"   RMSE: {prophet_rmse:.2f} MW")
        print(f"   R²: {prophet_r2:.4f}")
else:
    print("   ⚠️ No hay datos de prueba disponibles para evaluación")

# Crear visualizaciones
print("\n9. Creando visualizaciones...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Modelos SARIMA y Prophet - Demanda Vespertina', fontsize=16, fontweight='bold')

# 1. Serie temporal original
axes[0, 0].plot(train_data.index, train_data['demanda_vespertina'], label='Datos históricos', color='blue')
axes[0, 0].set_title('Serie Temporal Original', fontweight='bold')
axes[0, 0].set_xlabel('Fecha')
axes[0, 0].set_ylabel('Demanda Vespertina (MW)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Predicciones SARIMA
axes[0, 1].plot(train_data.index, train_data['demanda_vespertina'], label='Datos históricos', color='blue')
axes[0, 1].plot(sarima_predictions['fecha'], sarima_predictions['prediccion'], label='Predicción SARIMA', color='red')
axes[0, 1].fill_between(sarima_predictions['fecha'], 
                       sarima_predictions['lower_bound'], 
                       sarima_predictions['upper_bound'], 
                       alpha=0.3, color='red', label='Intervalo de confianza')
axes[0, 1].set_title('Predicciones SARIMA', fontweight='bold')
axes[0, 1].set_xlabel('Fecha')
axes[0, 1].set_ylabel('Demanda Vespertina (MW)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Predicciones Prophet (si está disponible)
if PROPHET_AVAILABLE and prophet_predictions is not None:
    axes[1, 0].plot(train_data.index, train_data['demanda_vespertina'], label='Datos históricos', color='blue')
    axes[1, 0].plot(prophet_predictions['fecha'], prophet_predictions['prediccion'], label='Predicción Prophet', color='green')
    axes[1, 0].fill_between(prophet_predictions['fecha'], 
                           prophet_predictions['lower_bound'], 
                           prophet_predictions['upper_bound'], 
                           alpha=0.3, color='green', label='Intervalo de confianza')
    axes[1, 0].set_title('Predicciones Prophet', fontweight='bold')
    axes[1, 0].set_xlabel('Fecha')
    axes[1, 0].set_ylabel('Demanda Vespertina (MW)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
else:
    axes[1, 0].text(0.5, 0.5, 'Prophet no disponible', ha='center', va='center', transform=axes[1, 0].transAxes)
    axes[1, 0].set_title('Predicciones Prophet', fontweight='bold')

# 4. Comparación de predicciones
axes[1, 1].plot(sarima_predictions['fecha'], sarima_predictions['prediccion'], label='SARIMA', color='red', linewidth=2)
if PROPHET_AVAILABLE and prophet_predictions is not None:
    axes[1, 1].plot(prophet_predictions['fecha'], prophet_predictions['prediccion'], label='Prophet', color='green', linewidth=2)
axes[1, 1].set_title('Comparación de Predicciones', fontweight='bold')
axes[1, 1].set_xlabel('Fecha')
axes[1, 1].set_ylabel('Demanda Vespertina (MW)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('modelos_sarima_prophet.png', dpi=300, bbox_inches='tight')
plt.show()

print("   Visualización guardada como 'modelos_sarima_prophet.png'")

# Guardar resultados
print("\n10. Guardando resultados...")

# Guardar predicciones SARIMA
sarima_predictions.to_csv('predicciones_sarima.csv', index=False)

# Guardar predicciones Prophet si está disponible
if PROPHET_AVAILABLE and prophet_predictions is not None:
    prophet_predictions.to_csv('predicciones_prophet.csv', index=False)

# Crear reporte final
with open('reporte_sarima_prophet.txt', 'w', encoding='utf-8') as f:
    f.write("REPORTE MODELOS SARIMA Y PROPHET - DEMANDA VESPERTINA JULIO 2025\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("CONFIGURACION:\n")
    f.write(f"- Datos entrenamiento: {len(train_data)} dias\n")
    f.write(f"- Periodo entrenamiento: {train_data.index.min()} a {train_data.index.max()}\n")
    f.write(f"- Datos prueba: {len(test_data)} dias\n")
    f.write(f"- Frecuencia: Diaria (promedio vespertino)\n\n")
    
    f.write("MODELO SARIMA:\n")
    f.write(f"- Parametros ARIMA: {best_params}\n")
    f.write(f"- Parametros estacionales: {best_seasonal_params}\n")
    f.write(f"- AIC: {sarima_fitted.aic:.2f}\n")
    f.write(f"- BIC: {sarima_fitted.bic:.2f}\n")
    f.write(f"- Prediccion maxima: {max_sarima_prediction['prediccion']:.2f} MW\n")
    f.write(f"- Fecha maxima: {max_sarima_prediction['fecha']}\n")
    f.write(f"- Intervalo confianza: [{max_sarima_prediction['lower_bound']:.2f}, {max_sarima_prediction['upper_bound']:.2f}] MW\n\n")
    
    if PROPHET_AVAILABLE and prophet_predictions is not None:
        f.write("MODELO PROPHET:\n")
        f.write(f"- Prediccion maxima: {max_prophet_prediction['prediccion']:.2f} MW\n")
        f.write(f"- Fecha maxima: {max_prophet_prediction['fecha']}\n")
        f.write(f"- Intervalo confianza: [{max_prophet_prediction['lower_bound']:.2f}, {max_prophet_prediction['upper_bound']:.2f}] MW\n\n")
    
    if len(test_data) > 0:
        f.write("EVALUACION EN DATOS DE PRUEBA:\n")
        f.write(f"SARIMA:\n")
        f.write(f"  MAE: {sarima_mae:.2f} MW\n")
        f.write(f"  RMSE: {sarima_rmse:.2f} MW\n")
        f.write(f"  R2: {sarima_r2:.4f}\n")
        
        if PROPHET_AVAILABLE and prophet_predictions is not None:
            f.write(f"PROPHET:\n")
            f.write(f"  MAE: {prophet_mae:.2f} MW\n")
            f.write(f"  RMSE: {prophet_rmse:.2f} MW\n")
            f.write(f"  R2: {prophet_r2:.4f}\n")

print("\nArchivos generados:")
print("   - predicciones_sarima.csv")
if PROPHET_AVAILABLE and prophet_predictions is not None:
    print("   - predicciones_prophet.csv")
print("   - modelos_sarima_prophet.png")
print("   - reporte_sarima_prophet.txt")

print("\n=== ENTRENAMIENTO SARIMA Y PROPHET COMPLETADO ===")

