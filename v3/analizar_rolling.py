import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime

# Leer los resultados del rolling training
df_rolling = pd.read_csv('rolling_training_results.csv')
df_rolling['fecha_reentrenamiento'] = pd.to_datetime(df_rolling['fecha_reentrenamiento'])

# Crear visualizaciones
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Evolucion del Modelo Rolling Training - XGBoost', fontsize=16, fontweight='bold')

# 1. Evolucion de predicciones
axes[0, 0].plot(df_rolling['fecha_reentrenamiento'], df_rolling['prediccion_max_julio_2025'], 
                'o-', linewidth=2, markersize=6, color='blue')
axes[0, 0].set_title('Evolucion Prediccion Maxima Julio 2025', fontweight='bold')
axes[0, 0].set_xlabel('Fecha de Reentrenamiento')
axes[0, 0].set_ylabel('Demanda Maxima Predicha (MW)')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3)

# Agregar linea de tendencia
z = np.polyfit(range(len(df_rolling)), df_rolling['prediccion_max_julio_2025'], 1)
p = np.poly1d(z)
axes[0, 0].plot(df_rolling['fecha_reentrenamiento'], p(range(len(df_rolling))), 
                '--', color='red', alpha=0.7, label=f'Tendencia: {z[0]:.2f} MW/mes')
axes[0, 0].legend()

# 2. Evolucion de precision (R2)
axes[0, 1].plot(df_rolling['fecha_reentrenamiento'], df_rolling['r2_score'], 
                'o-', linewidth=2, markersize=6, color='green')
axes[0, 1].set_title('Evolucion Precision del Modelo (R2)', fontweight='bold')
axes[0, 1].set_xlabel('Fecha de Reentrenamiento')
axes[0, 1].set_ylabel('R2 Score')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_ylim(0.96, 0.98)

# 3. Evolucion de error (MAE)
axes[1, 0].plot(df_rolling['fecha_reentrenamiento'], df_rolling['mae_score'], 
                'o-', linewidth=2, markersize=6, color='orange')
axes[1, 0].set_title('Evolucion Error del Modelo (MAE)', fontweight='bold')
axes[1, 0].set_xlabel('Fecha de Reentrenamiento')
axes[1, 0].set_ylabel('MAE (MW)')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].grid(True, alpha=0.3)

# 4. Evolucion de datos de entrenamiento
axes[1, 1].plot(df_rolling['fecha_reentrenamiento'], df_rolling['datos_entrenamiento'], 
                'o-', linewidth=2, markersize=6, color='purple')
axes[1, 1].set_title('Evolucion Datos de Entrenamiento', fontweight='bold')
axes[1, 1].set_xlabel('Fecha de Reentrenamiento')
axes[1, 1].set_ylabel('Numero de Registros')
axes[1, 1].tick_params(axis='x', rotation=45)
axes[1, 1].grid(True, alpha=0.3)

# Formatear eje Y para mostrar miles
axes[1, 1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000:.0f}K'))

plt.tight_layout()
plt.savefig('evolucion_rolling_training.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualizacion guardada como 'evolucion_rolling_training.png'")

# Crear resumen estadistico
print("\n=== RESUMEN ESTADISTICO ROLLING TRAINING ===")
print(f"Periodo de analisis: {df_rolling['fecha_reentrenamiento'].min().strftime('%Y-%m-%d')} a {df_rolling['fecha_reentrenamiento'].max().strftime('%Y-%m-%d')}")
print(f"Numero de reentrenamientos: {len(df_rolling)}")
print(f"Frecuencia: Cada 30 dias")

print(f"\nEVOLUCION DE PREDICCIONES:")
print(f"Prediccion inicial: {df_rolling['prediccion_max_julio_2025'].iloc[0]:.2f} MW")
print(f"Prediccion final: {df_rolling['prediccion_max_julio_2025'].iloc[-1]:.2f} MW")
print(f"Cambio total: {df_rolling['prediccion_max_julio_2025'].iloc[-1] - df_rolling['prediccion_max_julio_2025'].iloc[0]:.2f} MW")
print(f"Rango: {df_rolling['prediccion_max_julio_2025'].min():.2f} - {df_rolling['prediccion_max_julio_2025'].max():.2f} MW")
print(f"Desviacion estandar: {df_rolling['prediccion_max_julio_2025'].std():.2f} MW")
print(f"Coeficiente de variacion: {df_rolling['prediccion_max_julio_2025'].std() / df_rolling['prediccion_max_julio_2025'].mean() * 100:.2f}%")

print(f"\nEVOLUCION DE PRECISION:")
print(f"R2 inicial: {df_rolling['r2_score'].iloc[0]:.4f}")
print(f"R2 final: {df_rolling['r2_score'].iloc[-1]:.4f}")
print(f"Mejora R2: {df_rolling['r2_score'].iloc[-1] - df_rolling['r2_score'].iloc[0]:.4f}")
print(f"R2 promedio: {df_rolling['r2_score'].mean():.4f}")
print(f"R2 desviacion: {df_rolling['r2_score'].std():.4f}")

print(f"\nEVOLUCION DE ERROR:")
print(f"MAE inicial: {df_rolling['mae_score'].iloc[0]:.2f} MW")
print(f"MAE final: {df_rolling['mae_score'].iloc[-1]:.2f} MW")
print(f"Cambio MAE: {df_rolling['mae_score'].iloc[-1] - df_rolling['mae_score'].iloc[0]:.2f} MW")
print(f"MAE promedio: {df_rolling['mae_score'].mean():.2f} MW")
print(f"MAE desviacion: {df_rolling['mae_score'].std():.2f} MW")

print(f"\nEVOLUCION DE DATOS:")
print(f"Datos iniciales: {df_rolling['datos_entrenamiento'].iloc[0]:,}")
print(f"Datos finales: {df_rolling['datos_entrenamiento'].iloc[-1]:,}")
print(f"Incremento total: {df_rolling['datos_entrenamiento'].iloc[-1] - df_rolling['datos_entrenamiento'].iloc[0]:,}")
print(f"Incremento promedio por mes: {(df_rolling['datos_entrenamiento'].iloc[-1] - df_rolling['datos_entrenamiento'].iloc[0]) / len(df_rolling):,.0f}")

# Analizar tendencias
print(f"\nANALISIS DE TENDENCIAS:")
predicciones = df_rolling['prediccion_max_julio_2025'].values
tendencia_pred = np.polyfit(range(len(predicciones)), predicciones, 1)[0]
print(f"Tendencia predicciones: {tendencia_pred:.2f} MW por mes")

r2_scores = df_rolling['r2_score'].values
tendencia_r2 = np.polyfit(range(len(r2_scores)), r2_scores, 1)[0]
print(f"Tendencia R2: {tendencia_r2:.6f} por mes")

mae_scores = df_rolling['mae_score'].values
tendencia_mae = np.polyfit(range(len(mae_scores)), mae_scores, 1)[0]
print(f"Tendencia MAE: {tendencia_mae:.2f} MW por mes")

print(f"\nCONCLUSIONES:")
if tendencia_pred > 0:
    print("- Las predicciones muestran una tendencia CRECIENTE")
elif tendencia_pred < 0:
    print("- Las predicciones muestran una tendencia DECRECIENTE")
else:
    print("- Las predicciones muestran una tendencia ESTABLE")

if tendencia_r2 > 0:
    print("- La precision del modelo esta MEJORANDO")
elif tendencia_r2 < 0:
    print("- La precision del modelo esta EMPEORANDO")
else:
    print("- La precision del modelo se mantiene ESTABLE")

if tendencia_mae < 0:
    print("- El error del modelo esta DISMINUYENDO")
elif tendencia_mae > 0:
    print("- El error del modelo esta AUMENTANDO")
else:
    print("- El error del modelo se mantiene ESTABLE")

