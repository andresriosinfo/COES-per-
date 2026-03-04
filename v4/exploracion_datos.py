import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuración para mostrar todas las columnas
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print("=== EXPLORACIÓN DE DATOS DE DEMANDA COES PERÚ ===\n")

# Cargar los datos
print("1. Cargando datos...")
df = pd.read_csv('DemandaCOES_limpio.csv')

print(f"Dimensiones del dataset: {df.shape}")
print(f"Período de datos: {df['FECHA'].min()} a {df['FECHA'].max()}")
print(f"Total de registros: {len(df):,}")

# Información básica del dataset
print("\n2. Información básica del dataset:")
print(df.info())

print("\n3. Primeras 5 filas:")
print(df.head())

print("\n4. Últimas 5 filas:")
print(df.tail())

# Convertir FECHA a datetime
df['FECHA'] = pd.to_datetime(df['FECHA'])

# Análisis de valores faltantes
print("\n5. Valores faltantes:")
print(df.isnull().sum())

# Estadísticas descriptivas
print("\n6. Estadísticas descriptivas:")
print(df.describe())

# Análisis de la variable objetivo (EJECUTADO)
print("\n7. Análisis de la demanda ejecutada (EJECUTADO):")
print(f"Valor mínimo: {df['EJECUTADO'].min():.2f} MW")
print(f"Valor máximo: {df['EJECUTADO'].max():.2f} MW")
print(f"Valor promedio: {df['EJECUTADO'].mean():.2f} MW")
print(f"Desviación estándar: {df['EJECUTADO'].std():.2f} MW")

# Análisis temporal
print("\n8. Análisis temporal:")
df['AÑO'] = df['FECHA'].dt.year
df['MES'] = df['FECHA'].dt.month
df['DIA'] = df['FECHA'].dt.day
df['HORA_DECIMAL'] = df['FECHA'].dt.hour + df['FECHA'].dt.minute/60

print("Años disponibles:", sorted(df['AÑO'].unique()))
print("Meses disponibles:", sorted(df['MES'].unique()))

# Análisis de patrones por hora
print("\n9. Análisis de patrones por hora del día:")
demanda_por_hora = df.groupby('HORA')['EJECUTADO'].agg(['mean', 'std', 'min', 'max']).round(2)
print(demanda_por_hora)

# Análisis de patrones por día de la semana
print("\n10. Análisis de patrones por día de la semana:")
demanda_por_dia = df.groupby('DIA_SEMANA')['EJECUTADO'].agg(['mean', 'std', 'min', 'max']).round(2)
print(demanda_por_dia)

# Análisis de patrones por mes
print("\n11. Análisis de patrones por mes:")
demanda_por_mes = df.groupby('MES')['EJECUTADO'].agg(['mean', 'std', 'min', 'max']).round(2)
print(demanda_por_mes)

# Identificar picos máximos por día
print("\n12. Identificando picos máximos diarios:")
df['FECHA_SIN_HORA'] = df['FECHA'].dt.date

# Encontrar el índice del máximo por día
idx_max_por_dia = df.groupby('FECHA_SIN_HORA')['EJECUTADO'].idxmax()
picos_diarios = df.loc[idx_max_por_dia, ['FECHA_SIN_HORA', 'EJECUTADO', 'HORA', 'DIA_SEMANA']].reset_index(drop=True)

print("Top 10 picos máximos diarios:")
top_picos = picos_diarios.nlargest(10, 'EJECUTADO')
for idx, row in top_picos.iterrows():
    print(f"{row['FECHA_SIN_HORA']}: {row['EJECUTADO']:.2f} MW a las {row['HORA']}:00 ({row['DIA_SEMANA']})")

# Análisis de correlaciones
print("\n13. Análisis de correlaciones:")
correlaciones = df[['EJECUTADO', 'PROG_DIARIA', 'PROG_SEMANAL', 'HORA', 'DIA_NUM']].corr()
print(correlaciones)

# Análisis de estacionalidad
print("\n14. Análisis de estacionalidad:")
# Promedio por mes y año
estacionalidad = df.groupby(['AÑO', 'MES'])['EJECUTADO'].mean().unstack()
print("Promedio de demanda por mes y año (MW):")
print(estacionalidad.round(2))

# Análisis de variabilidad
print("\n15. Análisis de variabilidad:")
# Coeficiente de variación por hora
cv_por_hora = df.groupby('HORA')['EJECUTADO'].agg(['mean', 'std']).apply(
    lambda x: (x['std'] / x['mean']) * 100, axis=1
).round(2)
print("Coeficiente de variación por hora (%):")
print(cv_por_hora)

# Identificar patrones de picos
print("\n16. Análisis de patrones de picos:")
# Picos por hora (percentil 95)
picos_por_hora = df.groupby('HORA')['EJECUTADO'].quantile(0.95).round(2)
print("Percentil 95 de demanda por hora (MW):")
print(picos_por_hora)

# Análisis de tendencias
print("\n17. Análisis de tendencias:")
# Tendencia mensual
tendencia_mensual = df.groupby(['AÑO', 'MES'])['EJECUTADO'].mean().reset_index()
print("Tendencia mensual (primeros 10 registros):")
print(tendencia_mensual.head(10)[['AÑO', 'MES', 'EJECUTADO']].round(2))

# Análisis de outliers
print("\n18. Análisis de outliers:")
Q1 = df['EJECUTADO'].quantile(0.25)
Q3 = df['EJECUTADO'].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

outliers = df[(df['EJECUTADO'] < limite_inferior) | (df['EJECUTADO'] > limite_superior)]
print(f"Número de outliers: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")
print(f"Límites de outliers: {limite_inferior:.2f} - {limite_superior:.2f} MW")

if len(outliers) > 0:
    print("Top 5 outliers más altos:")
    print(outliers.nlargest(5, 'EJECUTADO')[['FECHA', 'EJECUTADO', 'HORA', 'DIA_SEMANA']].round(2))

print("\n=== FIN DE LA EXPLORACIÓN BÁSICA ===")
