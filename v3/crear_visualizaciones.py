import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Configurar estilo
plt.style.use('default')
sns.set_palette("husl")

print("=== CREANDO VISUALIZACIONES DE RESULTADOS ===")

# Cargar datos para visualizaciones
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])
df['MES'] = df['FECHA'].dt.month
df['HORA'] = df['HORA']
df['ES_VESPERTINO'] = ((df['HORA'] >= 18) & (df['HORA'] <= 23)).astype(int)

# Filtrar datos vespertinos
vespertino_data = df[df['ES_VESPERTINO'] == 1]
julio_vespertino = vespertino_data[vespertino_data['MES'] == 7]

# Crear visualizaciones
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Analisis Demanda Electrica Vespertina - COES Peru', fontsize=16, fontweight='bold')

# 1. Distribucion demanda vespertina historica
axes[0, 0].hist(vespertino_data['EJECUTADO'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Distribucion Demanda Vespertina Historica', fontweight='bold')
axes[0, 0].set_xlabel('Demanda (MW)')
axes[0, 0].set_ylabel('Frecuencia')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axvline(vespertino_data['EJECUTADO'].mean(), color='red', linestyle='--', label=f'Promedio: {vespertino_data["EJECUTADO"].mean():.0f} MW')
axes[0, 0].legend()

# 2. Demanda vespertina por mes
monthly_vespertino = vespertino_data.groupby('MES')['EJECUTADO'].mean()
axes[0, 1].bar(monthly_vespertino.index, monthly_vespertino.values, color='lightcoral', alpha=0.8)
axes[0, 1].set_title('Demanda Vespertina Promedio por Mes', fontweight='bold')
axes[0, 1].set_xlabel('Mes')
axes[0, 1].set_ylabel('Demanda Promedio (MW)')
axes[0, 1].set_xticks(range(1, 13))
axes[0, 1].grid(True, alpha=0.3)
# Destacar julio
axes[0, 1].bar(7, monthly_vespertino[7], color='red', alpha=0.8, label='Julio')
axes[0, 1].legend()

# 3. Demanda vespertina por hora en julio
julio_hourly = julio_vespertino.groupby('HORA')['EJECUTADO'].mean()
axes[1, 0].plot(julio_hourly.index, julio_hourly.values, 'o-', linewidth=2, markersize=6, color='green')
axes[1, 0].set_title('Demanda Vespertina Promedio por Hora - Julio Historico', fontweight='bold')
axes[1, 0].set_xlabel('Hora')
axes[1, 0].set_ylabel('Demanda (MW)')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_xticks(range(18, 24))

# 4. Comparacion modelos
modelos = ['Random Forest', 'XGBoost', 'Gradient Boosting', 'Ridge']
r2_scores = [0.9733, 0.9787, 0.9592, 0.9559]
mae_scores = [74.66, 67.98, 93.20, 96.66]

x = np.arange(len(modelos))
width = 0.35

ax2 = axes[1, 1].twinx()
bars1 = axes[1, 1].bar(x - width/2, r2_scores, width, label='R²', alpha=0.8, color='blue')
bars2 = ax2.bar(x + width/2, mae_scores, width, label='MAE (MW)', alpha=0.8, color='orange')

axes[1, 1].set_title('Comparacion de Modelos', fontweight='bold')
axes[1, 1].set_xlabel('Modelos')
axes[1, 1].set_ylabel('R² Score', color='blue')
ax2.set_ylabel('MAE (MW)', color='orange')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(modelos, rotation=45)
axes[1, 1].grid(True, alpha=0.3)

# Destacar XGBoost como mejor modelo
axes[1, 1].bar(1 - width/2, r2_scores[1], width, alpha=0.8, color='red', label='Mejor Modelo')
ax2.bar(1 + width/2, mae_scores[1], width, alpha=0.8, color='red')

# Agregar valores en las barras
for i, (r2, mae) in enumerate(zip(r2_scores, mae_scores)):
    axes[1, 1].text(i - width/2, r2 + 0.001, f'{r2:.3f}', ha='center', va='bottom')
    ax2.text(i + width/2, mae + 1, f'{mae:.1f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('analisis_demanda_vespertina.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualizaciones guardadas como 'analisis_demanda_vespertina.png'")

# Crear resumen ejecutivo
print("\n=== RESUMEN EJECUTIVO ===")
print("PREDICCION DEMANDA MAXIMA VESPERTINA JULIO 2025")
print("=" * 50)
print(f"📅 Fecha del maximo: 7 de julio de 2025")
print(f"⏰ Hora: 19:00")
print(f"⚡ Demanda maxima predicha: 7,435.62 MW")
print(f"📊 Modelo utilizado: XGBoost")
print(f"🎯 Precision del modelo: R² = 0.9787")
print(f"📈 Error promedio: MAE = 67.98 MW")
print()
print("ESTADISTICAS HORARIO VESPERTINO JULIO 2025:")
print(f"📊 Promedio: 7,184.48 MW")
print(f"📉 Minimo: 6,569.20 MW")
print(f"📈 Maximo: 7,435.62 MW")
print(f"📏 Desviacion estandar: 189.91 MW")
print()
print("COMPARACION DE MODELOS:")
print("🥇 XGBoost: R² = 0.9787, MAE = 67.98 MW")
print("🥈 Random Forest: R² = 0.9733, MAE = 74.66 MW")
print("🥉 Gradient Boosting: R² = 0.9592, MAE = 93.20 MW")
print("4️⃣ Ridge: R² = 0.9559, MAE = 96.66 MW")
print()
print("DATOS UTILIZADOS:")
print(f"📊 Registros de entrenamiento: 42,237")
print(f"📅 Periodo: Febrero 2023 - Junio 2025")
print(f"🔧 Caracteristicas: 16 variables")
print()
print("RECOMENDACIONES:")
print("• Monitorear especialmente el 7 de julio de 2025")
print("• La hora critica sera las 19:00")
print("• Preparar capacidad para ~7,436 MW")
print("• Considerar factores adicionales como temperatura")
print()
print("=== ANALISIS COMPLETADO EXITOSAMENTE ===")

