import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Leer los datos de predicciones
df_pred = pd.read_csv('predicciones_todos_modelos.csv')
df_pred['FECHA'] = pd.to_datetime(df_pred['FECHA'])

# Crear visualizaciones
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Comparacion de Predicciones - Todos los Modelos', fontsize=16, fontweight='bold')

# 1. Comparacion de maximos por modelo
modelos = ['Random Forest', 'XGBoost', 'Gradient Boosting', 'Ridge']
maximos = [7352.96, 7435.62, 7302.24, 7345.90]
fechas_max = ['07/07 20:00', '07/07 19:00', '07/07 19:00', '28/07 19:00']

bars = axes[0, 0].bar(modelos, maximos, color=['skyblue', 'red', 'lightgreen', 'orange'], alpha=0.8)
axes[0, 0].set_title('Demanda Maxima Predicha por Modelo', fontweight='bold')
axes[0, 0].set_ylabel('Demanda (MW)')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3)

# Agregar valores en las barras
for bar, max_val, fecha in zip(bars, maximos, fechas_max):
    axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
                   f'{max_val:.0f} MW\n{fecha}', ha='center', va='bottom', fontsize=9)

# 2. Comparacion de rendimiento (R2 y MAE)
r2_scores = [0.9733, 0.9787, 0.9592, 0.9559]
mae_scores = [74.66, 67.98, 93.20, 96.66]

x = range(len(modelos))
width = 0.35

ax2 = axes[0, 1].twinx()
bars1 = axes[0, 1].bar([i - width/2 for i in x], r2_scores, width, label='R²', alpha=0.8, color='blue')
bars2 = ax2.bar([i + width/2 for i in x], mae_scores, width, label='MAE (MW)', alpha=0.8, color='red')

axes[0, 1].set_title('Rendimiento de Modelos', fontweight='bold')
axes[0, 1].set_xlabel('Modelos')
axes[0, 1].set_ylabel('R² Score', color='blue')
ax2.set_ylabel('MAE (MW)', color='red')
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(modelos, rotation=45)
axes[0, 1].grid(True, alpha=0.3)

# Destacar XGBoost como mejor modelo
axes[0, 1].bar(1 - width/2, r2_scores[1], width, alpha=0.8, color='darkblue', label='Mejor R²')
ax2.bar(1 + width/2, mae_scores[1], width, alpha=0.8, color='darkred', label='Mejor MAE')

# 3. Predicciones por hora promedio
hourly_avg = df_pred.groupby('HORA')[modelos].mean()
for i, modelo in enumerate(modelos):
    axes[1, 0].plot(hourly_avg.index, hourly_avg[modelo], 'o-', label=modelo, linewidth=2, markersize=4)

axes[1, 0].set_title('Demanda Promedio por Hora - Todos los Modelos', fontweight='bold')
axes[1, 0].set_xlabel('Hora')
axes[1, 0].set_ylabel('Demanda (MW)')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_xticks(range(18, 24))

# 4. Distribucion de predicciones
for i, modelo in enumerate(modelos):
    axes[1, 1].hist(df_pred[modelo], bins=30, alpha=0.6, label=modelo, density=True)

axes[1, 1].set_title('Distribucion de Predicciones', fontweight='bold')
axes[1, 1].set_xlabel('Demanda (MW)')
axes[1, 1].set_ylabel('Densidad')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparacion_todos_modelos.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualizacion guardada como 'comparacion_todos_modelos.png'")

