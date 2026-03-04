import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("=== ANÁLISIS DE PATRONES PARA PREDICCIÓN DE PICOS ===\n")

# Cargar los datos
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])

# Crear variables adicionales
df['AÑO'] = df['FECHA'].dt.year
df['MES'] = df['FECHA'].dt.month
df['DIA'] = df['FECHA'].dt.day
df['FECHA_SIN_HORA'] = df['FECHA'].dt.date

print("1. ANÁLISIS DE PICOS MÁXIMOS DIARIOS")
print("=" * 50)

# Identificar picos máximos diarios
idx_max_por_dia = df.groupby('FECHA_SIN_HORA')['EJECUTADO'].idxmax()
picos_diarios = df.loc[idx_max_por_dia, ['FECHA_SIN_HORA', 'EJECUTADO', 'HORA', 'DIA_SEMANA', 'AÑO', 'MES']].reset_index(drop=True)

print(f"Total de días analizados: {len(picos_diarios)}")
print(f"Rango de fechas: {picos_diarios['FECHA_SIN_HORA'].min()} a {picos_diarios['FECHA_SIN_HORA'].max()}")

# Top 20 picos máximos
print("\nTop 20 picos máximos históricos:")
top_picos = picos_diarios.nlargest(20, 'EJECUTADO')
for idx, row in top_picos.iterrows():
    print(f"{row['FECHA_SIN_HORA']}: {row['EJECUTADO']:.2f} MW a las {row['HORA']:02d}:00 ({row['DIA_SEMANA']})")

print("\n2. ANÁLISIS DE HORAS DE PICO")
print("=" * 50)

# Distribución de horas de pico
distribucion_horas = picos_diarios['HORA'].value_counts().sort_index()
print("Distribución de horas de pico máximo:")
for hora, count in distribucion_horas.items():
    porcentaje = (count / len(picos_diarios)) * 100
    print(f"Hora {hora:02d}:00: {count:3d} veces ({porcentaje:5.1f}%)")

# Horas más comunes
horas_mas_comunes = distribucion_horas.head(5)
print(f"\nLas 5 horas más comunes para picos máximos:")
for hora, count in horas_mas_comunes.items():
    porcentaje = (count / len(picos_diarios)) * 100
    print(f"Hora {hora:02d}:00: {count} veces ({porcentaje:.1f}%)")

print("\n3. ANÁLISIS POR DÍA DE LA SEMANA")
print("=" * 50)

# Distribución por día de la semana
distribucion_dias = picos_diarios['DIA_SEMANA'].value_counts()
dias_orden = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
distribucion_dias_ordenada = distribucion_dias.reindex(dias_orden, fill_value=0)

print("Distribución de picos por día de la semana:")
for dia, count in distribucion_dias_ordenada.items():
    porcentaje = (count / len(picos_diarios)) * 100
    print(f"{dia:9s}: {count:3d} picos ({porcentaje:5.1f}%)")

# Promedio de picos por día
promedio_picos_dia = picos_diarios.groupby('DIA_SEMANA')['EJECUTADO'].mean().reindex(dias_orden)
print(f"\nPromedio de picos máximos por día de la semana:")
for dia, promedio in promedio_picos_dia.items():
    print(f"{dia:9s}: {promedio:7.2f} MW")

print("\n4. ANÁLISIS ESTACIONAL (POR MES)")
print("=" * 50)

# Distribución por mes
distribucion_meses = picos_diarios['MES'].value_counts().sort_index()
meses_nombres = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']

print("Distribución de picos por mes:")
for mes, count in distribucion_meses.items():
    porcentaje = (count / len(picos_diarios)) * 100
    print(f"{meses_nombres[mes-1]:3s}: {count:3d} picos ({porcentaje:5.1f}%)")

# Promedio de picos por mes
promedio_picos_mes = picos_diarios.groupby('MES')['EJECUTADO'].agg(['mean', 'max', 'min'])
print(f"\nEstadísticas de picos por mes:")
print("Mes   Promedio    Máximo    Mínimo")
print("-" * 35)
for mes in range(1, 13):
    if mes in promedio_picos_mes.index:
        stats = promedio_picos_mes.loc[mes]
        print(f"{meses_nombres[mes-1]:3s}: {stats['mean']:8.2f}  {stats['max']:8.2f}  {stats['min']:8.2f}")

print("\n5. ANÁLISIS DE PICOS ALTOS (PERCENTIL 95+)")
print("=" * 50)

# Identificar picos altos
percentil_95 = picos_diarios['EJECUTADO'].quantile(0.95)
picos_altos = picos_diarios[picos_diarios['EJECUTADO'] > percentil_95]

print(f"Umbral de picos altos: {percentil_95:.2f} MW")
print(f"Total de picos altos: {len(picos_altos)} ({len(picos_altos)/len(picos_diarios)*100:.1f}%)")

# Patrones en picos altos
print(f"\nHoras más comunes en picos altos:")
horas_picos_altos = picos_altos['HORA'].value_counts().head(10)
for hora, count in horas_picos_altos.items():
    porcentaje = (count / len(picos_altos)) * 100
    print(f"Hora {hora:02d}:00: {count} veces ({porcentaje:.1f}%)")

print(f"\nDías de la semana más comunes en picos altos:")
dias_picos_altos = picos_altos['DIA_SEMANA'].value_counts().reindex(dias_orden, fill_value=0)
for dia, count in dias_picos_altos.items():
    if count > 0:
        porcentaje = (count / len(picos_altos)) * 100
        print(f"{dia:9s}: {count} veces ({porcentaje:.1f}%)")

print(f"\nMeses más comunes en picos altos:")
meses_picos_altos = picos_altos['MES'].value_counts().sort_index()
for mes, count in meses_picos_altos.items():
    porcentaje = (count / len(picos_altos)) * 100
    print(f"{meses_nombres[mes-1]:3s}: {count} veces ({porcentaje:.1f}%)")

print("\n6. ANÁLISIS DE TENDENCIAS TEMPORALES")
print("=" * 50)

# Tendencia anual
tendencia_anual = picos_diarios.groupby('AÑO')['EJECUTADO'].agg(['mean', 'max', 'count'])
print("Evolución anual de picos máximos:")
print("Año   Promedio    Máximo    Cantidad")
print("-" * 35)
for año, stats in tendencia_anual.iterrows():
    print(f"{año}: {stats['mean']:8.2f}  {stats['max']:8.2f}  {stats['count']:8d}")

# Análisis de crecimiento
if len(tendencia_anual) > 1:
    crecimiento_promedio = ((tendencia_anual['mean'].iloc[-1] - tendencia_anual['mean'].iloc[0]) / 
                           tendencia_anual['mean'].iloc[0]) * 100
    print(f"\nCrecimiento promedio anual: {crecimiento_promedio:.2f}%")

print("\n7. PATRONES ESPECÍFICOS PARA PREDICCIÓN")
print("=" * 50)

# Análisis de ventanas de tiempo para picos
print("Análisis de ventanas de tiempo para picos máximos:")

# Picos en horario laboral (8-18h)
picos_laboral = picos_diarios[(picos_diarios['HORA'] >= 8) & (picos_diarios['HORA'] <= 18)]
print(f"Picos en horario laboral (8-18h): {len(picos_laboral)} ({len(picos_laboral)/len(picos_diarios)*100:.1f}%)")

# Picos en días laborales
dias_laborales = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
picos_dias_laborales = picos_diarios[picos_diarios['DIA_SEMANA'].isin(dias_laborales)]
print(f"Picos en días laborales: {len(picos_dias_laborales)} ({len(picos_dias_laborales)/len(picos_diarios)*100:.1f}%)")

# Picos en meses de mayor demanda
meses_alta_demanda = [2, 3, 11, 12]  # Feb, Mar, Nov, Dic
picos_meses_altos = picos_diarios[picos_diarios['MES'].isin(meses_alta_demanda)]
print(f"Picos en meses de alta demanda (Feb, Mar, Nov, Dic): {len(picos_meses_altos)} ({len(picos_meses_altos)/len(picos_diarios)*100:.1f}%)")

# Combinación de factores
picos_optimos = picos_diarios[
    (picos_diarios['HORA'].isin([11, 12, 13, 14, 15])) &  # Horas de mayor probabilidad
    (picos_diarios['DIA_SEMANA'].isin(dias_laborales)) &   # Días laborales
    (picos_diarios['MES'].isin(meses_alta_demanda))        # Meses de alta demanda
]
print(f"Picos en condiciones óptimas (horas 11-15, días laborales, meses altos): {len(picos_optimos)} ({len(picos_optimos)/len(picos_diarios)*100:.1f}%)")

if len(picos_optimos) > 0:
    print(f"Promedio en condiciones óptimas: {picos_optimos['EJECUTADO'].mean():.2f} MW")
    print(f"Máximo en condiciones óptimas: {picos_optimos['EJECUTADO'].max():.2f} MW")

print("\n8. RECOMENDACIONES PARA EL MODELO DE PREDICCIÓN")
print("=" * 50)

print("Basado en el análisis, las siguientes características son importantes para predecir picos:")
print("\n1. HORAS DE MAYOR PROBABILIDAD:")
horas_top = distribucion_horas.head(3)
for hora, count in horas_top.items():
    porcentaje = (count / len(picos_diarios)) * 100
    print(f"   - Hora {hora:02d}:00 ({porcentaje:.1f}% de probabilidad)")

print("\n2. DÍAS DE LA SEMANA:")
dias_top = distribucion_dias.head(3)
for dia, count in dias_top.items():
    porcentaje = (count / len(picos_diarios)) * 100
    print(f"   - {dia} ({porcentaje:.1f}% de probabilidad)")

print("\n3. MESES DE MAYOR RIESGO:")
meses_top = distribucion_meses.head(3)
for mes, count in meses_top.items():
    porcentaje = (count / len(picos_diarios)) * 100
    print(f"   - {meses_nombres[mes-1]} ({porcentaje:.1f}% de probabilidad)")

print("\n4. VARIABLES CLAVE PARA EL MODELO:")
print("   - Hora del día (correlación alta con demanda)")
print("   - Día de la semana (patrón claro)")
print("   - Mes del año (estacionalidad)")
print("   - Programación diaria y semanal (correlación > 0.97)")
print("   - Tendencia temporal (crecimiento anual)")

print("\n5. ENRIQUECIMIENTO DE DATOS SUGERIDO:")
print("   - Variables meteorológicas (temperatura, humedad)")
print("   - Indicadores económicos")
print("   - Eventos especiales (feriados, eventos deportivos)")
print("   - Datos históricos de años anteriores")
print("   - Patrones de consumo por sector")

print("\n=== FIN DEL ANÁLISIS ===")
