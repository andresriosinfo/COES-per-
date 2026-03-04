import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=== MODELO DE SERIES TEMPORALES SIMPLE ===")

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
print(f"   Demanda máxima: {train_data['demanda_vespertina'].max():.2f} MW")
print(f"   Demanda mínima: {train_data['demanda_vespertina'].min():.2f} MW")

# Análisis de tendencia y estacionalidad
print("\n2. Análisis de tendencia y estacionalidad...")

# Calcular promedio móvil de 7 días
train_data['ma_7d'] = train_data['demanda_vespertina'].rolling(window=7).mean()

# Calcular tendencia usando regresión lineal simple
x = np.arange(len(train_data))
y = train_data['demanda_vespertina'].values
z = np.polyfit(x, y, 1)
tendencia = np.poly1d(z)

print(f"   Tendencia: {z[0]:.2f} MW por día")
print(f"   Intercepto: {z[1]:.2f} MW")

# Análisis de estacionalidad semanal
print("\n3. Análisis de estacionalidad semanal...")

# Calcular promedio por día de la semana
train_data['dia_semana'] = train_data.index.dayofweek
estacionalidad_semanal = train_data.groupby('dia_semana')['demanda_vespertina'].mean()

print("   Promedio por día de la semana:")
dias = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
for i, dia in enumerate(dias):
    print(f"     {dia}: {estacionalidad_semanal[i]:.2f} MW")

# Crear modelo de predicción simple
print("\n4. Creando modelo de predicción...")

# Función para predecir usando tendencia + estacionalidad
def predecir_demanda(fecha, tendencia_func, estacionalidad_dict):
    # Calcular días desde el inicio
    dias_desde_inicio = (fecha - train_data.index[0]).days
    
    # Predicción base usando tendencia
    pred_base = tendencia_func(dias_desde_inicio)
    
    # Agregar estacionalidad semanal
    dia_semana = fecha.weekday()
    estacionalidad = estacionalidad_dict[dia_semana] - estacionalidad_dict.mean()
    
    # Predicción final
    prediccion = pred_base + estacionalidad
    
    return prediccion

# Hacer predicciones para julio 2025
print("\n5. Haciendo predicciones para julio 2025...")

july_2025_dates = pd.date_range(start='2025-07-01', end='2025-07-31', freq='D')
predicciones = []

for fecha in july_2025_dates:
    pred = predecir_demanda(fecha, tendencia, estacionalidad_semanal)
    predicciones.append(pred)

# Crear DataFrame con predicciones
predicciones_df = pd.DataFrame({
    'fecha': july_2025_dates,
    'prediccion': predicciones
})

# Encontrar máximo
max_idx = predicciones_df['prediccion'].idxmax()
max_prediction = predicciones_df.loc[max_idx]

print(f"\n   📊 PREDICCIÓN MODELO SIMPLE:")
print(f"   Fecha del máximo: {max_prediction['fecha']}")
print(f"   Demanda máxima: {max_prediction['prediccion']:.2f} MW")

# Estadísticas
print(f"\n   📈 ESTADÍSTICAS JULIO 2025:")
print(f"   Promedio: {predicciones_df['prediccion'].mean():.2f} MW")
print(f"   Mínimo: {predicciones_df['prediccion'].min():.2f} MW")
print(f"   Máximo: {predicciones_df['prediccion'].max():.2f} MW")
print(f"   Desviación estándar: {predicciones_df['prediccion'].std():.2f} MW")

# Crear visualizaciones
print("\n6. Creando visualizaciones...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Modelo de Series Temporales Simple - Demanda Vespertina', fontsize=16, fontweight='bold')

# 1. Serie temporal original
axes[0, 0].plot(train_data.index, train_data['demanda_vespertina'], label='Datos históricos', color='blue', linewidth=1)
axes[0, 0].plot(train_data.index, train_data['ma_7d'], label='Promedio móvil 7d', color='red', linewidth=2)
axes[0, 0].set_title('Serie Temporal Original', fontweight='bold')
axes[0, 0].set_xlabel('Fecha')
axes[0, 0].set_ylabel('Demanda Vespertina (MW)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Predicciones
axes[0, 1].plot(train_data.index, train_data['demanda_vespertina'], label='Datos históricos', color='blue', linewidth=1)
axes[0, 1].plot(predicciones_df['fecha'], predicciones_df['prediccion'], label='Predicción', color='red', linewidth=2)
axes[0, 1].set_title('Predicciones - Julio 2025', fontweight='bold')
axes[0, 1].set_xlabel('Fecha')
axes[0, 1].set_ylabel('Demanda Vespertina (MW)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Estacionalidad semanal
axes[1, 0].bar(range(7), estacionalidad_semanal.values, color='green', alpha=0.7)
axes[1, 0].set_title('Estacionalidad Semanal', fontweight='bold')
axes[1, 0].set_xlabel('Día de la Semana')
axes[1, 0].set_ylabel('Demanda Promedio (MW)')
axes[1, 0].set_xticks(range(7))
axes[1, 0].set_xticklabels(dias, rotation=45)
axes[1, 0].grid(True, alpha=0.3)

# 4. Distribución de predicciones
axes[1, 1].hist(predicciones_df['prediccion'], bins=15, alpha=0.7, color='orange', edgecolor='black')
axes[1, 1].set_title('Distribución de Predicciones Julio 2025', fontweight='bold')
axes[1, 1].set_xlabel('Demanda Vespertina (MW)')
axes[1, 1].set_ylabel('Frecuencia')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('modelo_series_temporales.png', dpi=300, bbox_inches='tight')
plt.show()

print("   Visualización guardada como 'modelo_series_temporales.png'")

# Guardar resultados
print("\n7. Guardando resultados...")

predicciones_df.to_csv('predicciones_series_temporales.csv', index=False)

# Crear reporte
with open('reporte_series_temporales.txt', 'w', encoding='utf-8') as f:
    f.write("REPORTE MODELO SERIES TEMPORALES SIMPLE - DEMANDA VESPERTINA JULIO 2025\n")
    f.write("=" * 75 + "\n\n")
    f.write(f"CONFIGURACION:\n")
    f.write(f"- Datos entrenamiento: {len(train_data)} dias\n")
    f.write(f"- Periodo entrenamiento: {train_data.index.min()} a {train_data.index.max()}\n")
    f.write(f"- Metodo: Tendencia + Estacionalidad\n\n")
    f.write(f"ANALISIS DE TENDENCIA:\n")
    f.write(f"- Pendiente: {z[0]:.2f} MW por dia\n")
    f.write(f"- Intercepto: {z[1]:.2f} MW\n\n")
    f.write(f"ESTACIONALIDAD SEMANAL:\n")
    for i, dia in enumerate(dias):
        f.write(f"- {dia}: {estacionalidad_semanal[i]:.2f} MW\n")
    f.write(f"\nPREDICCION PRINCIPAL:\n")
    f.write(f"- Fecha maxima: {max_prediction['fecha']}\n")
    f.write(f"- Demanda maxima: {max_prediction['prediccion']:.2f} MW\n\n")
    f.write(f"ESTADISTICAS JULIO 2025:\n")
    f.write(f"- Promedio: {predicciones_df['prediccion'].mean():.2f} MW\n")
    f.write(f"- Minimo: {predicciones_df['prediccion'].min():.2f} MW\n")
    f.write(f"- Maximo: {predicciones_df['prediccion'].max():.2f} MW\n")
    f.write(f"- Desviacion estandar: {predicciones_df['prediccion'].std():.2f} MW\n")

print("\nArchivos generados:")
print("   - predicciones_series_temporales.csv")
print("   - modelo_series_temporales.png")
print("   - reporte_series_temporales.txt")

print("\n=== MODELO SERIES TEMPORALES COMPLETADO ===")

