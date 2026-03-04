import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuración de matplotlib para mejor visualización
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10

print("=== ANÁLISIS VISUAL DE PATRONES DE DEMANDA ===\n")

# Cargar los datos
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])

# Crear variables adicionales
df['AÑO'] = df['FECHA'].dt.year
df['MES'] = df['FECHA'].dt.month
df['DIA'] = df['FECHA'].dt.day
df['HORA_DECIMAL'] = df['FECHA'].dt.hour + df['FECHA'].dt.minute/60
df['FECHA_SIN_HORA'] = df['FECHA'].dt.date

# 1. Análisis de patrones horarios
print("1. Creando gráficos de patrones horarios...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Patrón promedio por hora
demanda_por_hora = df.groupby('HORA')['EJECUTADO'].agg(['mean', 'std', 'min', 'max'])
axes[0,0].plot(demanda_por_hora.index, demanda_por_hora['mean'], 'b-', linewidth=2, label='Promedio')
axes[0,0].fill_between(demanda_por_hora.index, 
                       demanda_por_hora['mean'] - demanda_por_hora['std'],
                       demanda_por_hora['mean'] + demanda_por_hora['std'],
                       alpha=0.3, color='blue', label='±1 Desv. Est.')
axes[0,0].set_title('Patrón Promedio de Demanda por Hora del Día')
axes[0,0].set_xlabel('Hora del Día')
axes[0,0].set_ylabel('Demanda (MW)')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Patrón por día de la semana
demanda_por_dia = df.groupby('DIA_SEMANA')['EJECUTADO'].mean()
dias_orden = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
demanda_por_dia_ordenada = demanda_por_dia.reindex(dias_orden)
axes[0,1].bar(range(len(demanda_por_dia_ordenada)), demanda_por_dia_ordenada.values, 
              color='skyblue', alpha=0.7)
axes[0,1].set_title('Demanda Promedio por Día de la Semana')
axes[0,1].set_xlabel('Día de la Semana')
axes[0,1].set_ylabel('Demanda Promedio (MW)')
axes[0,1].set_xticks(range(len(dias_orden)))
axes[0,1].set_xticklabels([d[:3] for d in dias_orden], rotation=45)
axes[0,1].grid(True, alpha=0.3)

# Patrón estacional (por mes)
demanda_por_mes = df.groupby('MES')['EJECUTADO'].mean()
axes[1,0].plot(demanda_por_mes.index, demanda_por_mes.values, 'g-', linewidth=2, marker='o')
axes[1,0].set_title('Patrón Estacional de Demanda por Mes')
axes[1,0].set_xlabel('Mes')
axes[1,0].set_ylabel('Demanda Promedio (MW)')
axes[1,0].set_xticks(range(1, 13))
axes[1,0].set_xticklabels(['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
                          'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic'])
axes[1,0].grid(True, alpha=0.3)

# Heatmap de demanda por hora y día de la semana
pivot_demanda = df.pivot_table(values='EJECUTADO', index='DIA_SEMANA', columns='HORA', aggfunc='mean')
pivot_demanda_ordenada = pivot_demanda.reindex(dias_orden)
sns.heatmap(pivot_demanda_ordenada, cmap='YlOrRd', ax=axes[1,1], cbar_kws={'label': 'Demanda (MW)'})
axes[1,1].set_title('Heatmap: Demanda por Hora y Día de la Semana')
axes[1,1].set_xlabel('Hora del Día')
axes[1,1].set_ylabel('Día de la Semana')

plt.tight_layout()
plt.savefig('patrones_demanda.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. Análisis de picos máximos
print("2. Analizando patrones de picos máximos...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Identificar picos máximos diarios
idx_max_por_dia = df.groupby('FECHA_SIN_HORA')['EJECUTADO'].idxmax()
picos_diarios = df.loc[idx_max_por_dia, ['FECHA_SIN_HORA', 'EJECUTADO', 'HORA', 'DIA_SEMANA', 'AÑO', 'MES']].reset_index(drop=True)

# Distribución de horas de pico
axes[0,0].hist(picos_diarios['HORA'], bins=24, alpha=0.7, color='red', edgecolor='black')
axes[0,0].set_title('Distribución de Horas de Pico Máximo Diario')
axes[0,0].set_xlabel('Hora del Día')
axes[0,0].set_ylabel('Frecuencia')
axes[0,0].grid(True, alpha=0.3)

# Picos por día de la semana
picos_por_dia = picos_diarios.groupby('DIA_SEMANA')['EJECUTADO'].mean()
picos_por_dia_ordenada = picos_por_dia.reindex(dias_orden)
axes[0,1].bar(range(len(picos_por_dia_ordenada)), picos_por_dia_ordenada.values, 
              color='orange', alpha=0.7)
axes[0,1].set_title('Picos Máximos Promedio por Día de la Semana')
axes[0,1].set_xlabel('Día de la Semana')
axes[0,1].set_ylabel('Pico Máximo Promedio (MW)')
axes[0,1].set_xticks(range(len(dias_orden)))
axes[0,1].set_xticklabels([d[:3] for d in dias_orden], rotation=45)
axes[0,1].grid(True, alpha=0.3)

# Evolución temporal de picos máximos
picos_diarios['FECHA_DATETIME'] = pd.to_datetime(picos_diarios['FECHA_SIN_HORA'])
axes[1,0].scatter(picos_diarios['FECHA_DATETIME'], picos_diarios['EJECUTADO'], 
                  alpha=0.6, s=20, c=picos_diarios['HORA'], cmap='viridis')
axes[1,0].set_title('Evolución Temporal de Picos Máximos Diarios')
axes[1,0].set_xlabel('Fecha')
axes[1,0].set_ylabel('Pico Máximo (MW)')
axes[1,0].tick_params(axis='x', rotation=45)
axes[1,0].grid(True, alpha=0.3)

# Picos por mes
picos_por_mes = picos_diarios.groupby('MES')['EJECUTADO'].agg(['mean', 'max'])
axes[1,1].plot(picos_por_mes.index, picos_por_mes['mean'], 'b-', linewidth=2, marker='o', label='Promedio')
axes[1,1].plot(picos_por_mes.index, picos_por_mes['max'], 'r-', linewidth=2, marker='s', label='Máximo')
axes[1,1].set_title('Picos Máximos por Mes')
axes[1,1].set_xlabel('Mes')
axes[1,1].set_ylabel('Pico Máximo (MW)')
axes[1,1].set_xticks(range(1, 13))
axes[1,1].set_xticklabels(['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
                          'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic'])
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analisis_picos.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. Análisis de correlaciones y tendencias
print("3. Analizando correlaciones y tendencias...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Correlación entre variables
correlaciones = df[['EJECUTADO', 'PROG_DIARIA', 'PROG_SEMANAL', 'HORA', 'DIA_NUM']].corr()
sns.heatmap(correlaciones, annot=True, cmap='coolwarm', center=0, ax=axes[0,0])
axes[0,0].set_title('Matriz de Correlaciones')

# Tendencia anual
demanda_anual = df.groupby('AÑO')['EJECUTADO'].agg(['mean', 'std', 'min', 'max'])
axes[0,1].plot(demanda_anual.index, demanda_anual['mean'], 'b-', linewidth=2, marker='o', label='Promedio')
axes[0,1].fill_between(demanda_anual.index, 
                       demanda_anual['mean'] - demanda_anual['std'],
                       demanda_anual['mean'] + demanda_anual['std'],
                       alpha=0.3, color='blue', label='±1 Desv. Est.')
axes[0,1].set_title('Tendencia Anual de Demanda')
axes[0,1].set_xlabel('Año')
axes[0,1].set_ylabel('Demanda (MW)')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Análisis de variabilidad por hora
cv_por_hora = df.groupby('HORA')['EJECUTADO'].agg(['mean', 'std']).apply(
    lambda x: (x['std'] / x['mean']) * 100, axis=1
)
axes[1,0].bar(cv_por_hora.index, cv_por_hora.values, alpha=0.7, color='green')
axes[1,0].set_title('Coeficiente de Variación por Hora')
axes[1,0].set_xlabel('Hora del Día')
axes[1,0].set_ylabel('Coeficiente de Variación (%)')
axes[1,0].grid(True, alpha=0.3)

# Distribución de demanda
axes[1,1].hist(df['EJECUTADO'], bins=50, alpha=0.7, color='purple', edgecolor='black')
axes[1,1].axvline(df['EJECUTADO'].mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {df["EJECUTADO"].mean():.0f} MW')
axes[1,1].axvline(df['EJECUTADO'].median(), color='orange', linestyle='--', linewidth=2, label=f'Mediana: {df["EJECUTADO"].median():.0f} MW')
axes[1,1].set_title('Distribución de Valores de Demanda')
axes[1,1].set_xlabel('Demanda (MW)')
axes[1,1].set_ylabel('Frecuencia')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('correlaciones_tendencias.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. Análisis específico para predicción de picos
print("4. Análisis específico para predicción de picos...")

# Identificar los picos más altos
top_picos = picos_diarios.nlargest(20, 'EJECUTADO')
print("\nTop 20 picos máximos históricos:")
for idx, row in top_picos.iterrows():
    print(f"{row['FECHA_SIN_HORA']}: {row['EJECUTADO']:.2f} MW a las {row['HORA']}:00 ({row['DIA_SEMANA']})")

# Análisis de patrones en picos altos
picos_altos = picos_diarios[picos_diarios['EJECUTADO'] > picos_diarios['EJECUTADO'].quantile(0.95)]
print(f"\nAnálisis de picos altos (percentil 95+):")
print(f"Total de picos altos: {len(picos_altos)}")
print(f"Horas más comunes en picos altos:")
print(picos_altos['HORA'].value_counts().head(10))
print(f"Días de la semana más comunes en picos altos:")
print(picos_altos['DIA_SEMANA'].value_counts())
print(f"Meses más comunes en picos altos:")
print(picos_altos['MES'].value_counts().sort_index())

# Análisis de estacionalidad en picos
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Picos por hora (todos vs altos)
axes[0].hist(picos_diarios['HORA'], bins=24, alpha=0.5, label='Todos los picos', color='blue')
axes[0].hist(picos_altos['HORA'], bins=24, alpha=0.7, label='Picos altos (P95+)', color='red')
axes[0].set_title('Distribución de Horas de Pico')
axes[0].set_xlabel('Hora del Día')
axes[0].set_ylabel('Frecuencia')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Picos por mes (todos vs altos)
meses_todos = picos_diarios['MES'].value_counts().sort_index()
meses_altos = picos_altos['MES'].value_counts().sort_index()
axes[1].bar(meses_todos.index, meses_todos.values, alpha=0.5, label='Todos los picos', color='blue')
axes[1].bar(meses_altos.index, meses_altos.values, alpha=0.7, label='Picos altos (P95+)', color='red')
axes[1].set_title('Distribución de Picos por Mes')
axes[1].set_xlabel('Mes')
axes[1].set_ylabel('Frecuencia')
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
                        'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic'])
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Picos por día de la semana (todos vs altos)
dias_todos = picos_diarios['DIA_SEMANA'].value_counts().reindex(dias_orden, fill_value=0)
dias_altos = picos_altos['DIA_SEMANA'].value_counts().reindex(dias_orden, fill_value=0)
x = np.arange(len(dias_orden))
width = 0.35
axes[2].bar(x - width/2, dias_todos.values, width, alpha=0.5, label='Todos los picos', color='blue')
axes[2].bar(x + width/2, dias_altos.values, width, alpha=0.7, label='Picos altos (P95+)', color='red')
axes[2].set_title('Distribución de Picos por Día de la Semana')
axes[2].set_xlabel('Día de la Semana')
axes[2].set_ylabel('Frecuencia')
axes[2].set_xticks(x)
axes[2].set_xticklabels([d[:3] for d in dias_orden])
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analisis_picos_altos.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n=== FIN DEL ANÁLISIS VISUAL ===")
print("Gráficos guardados como:")
print("- patrones_demanda.png")
print("- analisis_picos.png") 
print("- correlaciones_tendencias.png")
print("- analisis_picos_altos.png")
