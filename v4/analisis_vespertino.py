import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("=== ANÁLISIS DE PICOS VESPERTINOS (18:00-23:00) ===\n")

# Cargar los datos
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])

# Crear variables adicionales
df['AÑO'] = df['FECHA'].dt.year
df['MES'] = df['FECHA'].dt.month
df['DIA'] = df['FECHA'].dt.day
df['FECHA_SIN_HORA'] = df['FECHA'].dt.date

print("1. FILTRADO DE DATOS VESPERTINOS")
print("=" * 50)

# Filtrar solo horario vespertino (18:00-23:00)
df_vespertino = df[df['HORA'].isin([18, 19, 20, 21, 22, 23])].copy()
print(f"Total de registros vespertinos: {len(df_vespertino):,}")
print(f"Porcentaje del total: {len(df_vespertino)/len(df)*100:.1f}%")
print(f"Rango de fechas: {df_vespertino['FECHA'].min()} a {df_vespertino['FECHA'].max()}")

# Estadísticas básicas del horario vespertino
print(f"\nEstadísticas de demanda vespertina:")
print(f"Promedio: {df_vespertino['EJECUTADO'].mean():.2f} MW")
print(f"Mínimo: {df_vespertino['EJECUTADO'].min():.2f} MW")
print(f"Máximo: {df_vespertino['EJECUTADO'].max():.2f} MW")
print(f"Desviación estándar: {df_vespertino['EJECUTADO'].std():.2f} MW")

print("\n2. ANÁLISIS DE PICOS MÁXIMOS VESPERTINOS DIARIOS")
print("=" * 50)

# Identificar picos máximos vespertinos por día
idx_max_vespertino = df_vespertino.groupby('FECHA_SIN_HORA')['EJECUTADO'].idxmax()
picos_vespertinos = df_vespertino.loc[idx_max_vespertino, ['FECHA_SIN_HORA', 'EJECUTADO', 'HORA', 'DIA_SEMANA', 'AÑO', 'MES']].reset_index(drop=True)

print(f"Total de días con picos vespertinos: {len(picos_vespertinos)}")

# Top 20 picos vespertinos máximos
print("\nTop 20 picos vespertinos máximos históricos:")
top_picos_vespertinos = picos_vespertinos.nlargest(20, 'EJECUTADO')
for idx, row in top_picos_vespertinos.iterrows():
    print(f"{row['FECHA_SIN_HORA']}: {row['EJECUTADO']:.2f} MW a las {row['HORA']:02d}:00 ({row['DIA_SEMANA']})")

# Comparación con picos generales
idx_max_general = df.groupby('FECHA_SIN_HORA')['EJECUTADO'].idxmax()
picos_generales = df.loc[idx_max_general, ['FECHA_SIN_HORA', 'EJECUTADO', 'HORA']].reset_index(drop=True)

# Días donde el pico general fue vespertino
picos_generales_vespertinos = picos_generales[picos_generales['HORA'].isin([18, 19, 20, 21, 22, 23])]
print(f"\nDías donde el pico máximo del día fue vespertino: {len(picos_generales_vespertinos)} ({len(picos_generales_vespertinos)/len(picos_generales)*100:.1f}%)")

print("\n3. ANÁLISIS DE HORAS VESPERTINAS")
print("=" * 50)

# Distribución de horas de pico vespertino
distribucion_horas_vesp = picos_vespertinos['HORA'].value_counts().sort_index()
print("Distribución de horas de pico vespertino máximo:")
for hora, count in distribucion_horas_vesp.items():
    porcentaje = (count / len(picos_vespertinos)) * 100
    print(f"Hora {hora:02d}:00: {count:3d} veces ({porcentaje:5.1f}%)")

# Análisis por hora vespertina
print(f"\nAnálisis detallado por hora vespertina:")
for hora in [18, 19, 20, 21, 22, 23]:
    datos_hora = df_vespertino[df_vespertino['HORA'] == hora]
    picos_hora = picos_vespertinos[picos_vespertinos['HORA'] == hora]
    
    print(f"\nHora {hora:02d}:00:")
    print(f"  - Promedio de demanda: {datos_hora['EJECUTADO'].mean():.2f} MW")
    print(f"  - Máximo histórico: {datos_hora['EJECUTADO'].max():.2f} MW")
    print(f"  - Veces que fue pico vespertino: {len(picos_hora)} ({len(picos_hora)/len(picos_vespertinos)*100:.1f}%)")
    if len(picos_hora) > 0:
        print(f"  - Promedio cuando es pico: {picos_hora['EJECUTADO'].mean():.2f} MW")

print("\n4. ANÁLISIS POR DÍA DE LA SEMANA")
print("=" * 50)

# Distribución por día de la semana
distribucion_dias_vesp = picos_vespertinos['DIA_SEMANA'].value_counts()
dias_orden = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
distribucion_dias_vesp_ordenada = distribucion_dias_vesp.reindex(dias_orden, fill_value=0)

print("Distribución de picos vespertinos por día de la semana:")
for dia, count in distribucion_dias_vesp_ordenada.items():
    porcentaje = (count / len(picos_vespertinos)) * 100
    print(f"{dia:9s}: {count:3d} picos ({porcentaje:5.1f}%)")

# Promedio de picos vespertinos por día
promedio_picos_dia_vesp = picos_vespertinos.groupby('DIA_SEMANA')['EJECUTADO'].mean().reindex(dias_orden)
print(f"\nPromedio de picos vespertinos por día de la semana:")
for dia, promedio in promedio_picos_dia_vesp.items():
    if not pd.isna(promedio):
        print(f"{dia:9s}: {promedio:7.2f} MW")

# Análisis de demanda vespertina por día de la semana
print(f"\nDemanda vespertina promedio por día de la semana:")
demanda_vesp_por_dia = df_vespertino.groupby('DIA_SEMANA')['EJECUTADO'].mean().reindex(dias_orden)
for dia, promedio in demanda_vesp_por_dia.items():
    if not pd.isna(promedio):
        print(f"{dia:9s}: {promedio:7.2f} MW")

print("\n5. ANÁLISIS ESTACIONAL VESPERTINO")
print("=" * 50)

# Distribución por mes
distribucion_meses_vesp = picos_vespertinos['MES'].value_counts().sort_index()
meses_nombres = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']

print("Distribución de picos vespertinos por mes:")
for mes, count in distribucion_meses_vesp.items():
    porcentaje = (count / len(picos_vespertinos)) * 100
    print(f"{meses_nombres[mes-1]:3s}: {count:3d} picos ({porcentaje:5.1f}%)")

# Promedio de picos vespertinos por mes
promedio_picos_mes_vesp = picos_vespertinos.groupby('MES')['EJECUTADO'].agg(['mean', 'max', 'min'])
print(f"\nEstadísticas de picos vespertinos por mes:")
print("Mes   Promedio    Máximo    Mínimo")
print("-" * 35)
for mes in range(1, 13):
    if mes in promedio_picos_mes_vesp.index:
        stats = promedio_picos_mes_vesp.loc[mes]
        print(f"{meses_nombres[mes-1]:3s}: {stats['mean']:8.2f}  {stats['max']:8.2f}  {stats['min']:8.2f}")

# Demanda vespertina promedio por mes
print(f"\nDemanda vespertina promedio por mes:")
demanda_vesp_por_mes = df_vespertino.groupby('MES')['EJECUTADO'].mean()
for mes in range(1, 13):
    if mes in demanda_vesp_por_mes.index:
        promedio = demanda_vesp_por_mes.loc[mes]
        print(f"{meses_nombres[mes-1]:3s}: {promedio:8.2f} MW")

print("\n6. ANÁLISIS DE PICOS VESPERTINOS ALTOS")
print("=" * 50)

# Identificar picos vespertinos altos
percentil_95_vesp = picos_vespertinos['EJECUTADO'].quantile(0.95)
picos_vespertinos_altos = picos_vespertinos[picos_vespertinos['EJECUTADO'] > percentil_95_vesp]

print(f"Umbral de picos vespertinos altos: {percentil_95_vesp:.2f} MW")
print(f"Total de picos vespertinos altos: {len(picos_vespertinos_altos)} ({len(picos_vespertinos_altos)/len(picos_vespertinos)*100:.1f}%)")

# Patrones en picos vespertinos altos
print(f"\nHoras más comunes en picos vespertinos altos:")
horas_picos_altos_vesp = picos_vespertinos_altos['HORA'].value_counts().head(10)
for hora, count in horas_picos_altos_vesp.items():
    porcentaje = (count / len(picos_vespertinos_altos)) * 100
    print(f"Hora {hora:02d}:00: {count} veces ({porcentaje:.1f}%)")

print(f"\nDías de la semana más comunes en picos vespertinos altos:")
dias_picos_altos_vesp = picos_vespertinos_altos['DIA_SEMANA'].value_counts().reindex(dias_orden, fill_value=0)
for dia, count in dias_picos_altos_vesp.items():
    if count > 0:
        porcentaje = (count / len(picos_vespertinos_altos)) * 100
        print(f"{dia:9s}: {count} veces ({porcentaje:.1f}%)")

print(f"\nMeses más comunes en picos vespertinos altos:")
meses_picos_altos_vesp = picos_vespertinos_altos['MES'].value_counts().sort_index()
for mes, count in meses_picos_altos_vesp.items():
    porcentaje = (count / len(picos_vespertinos_altos)) * 100
    print(f"{meses_nombres[mes-1]:3s}: {count} veces ({porcentaje:.1f}%)")

print("\n7. ANÁLISIS DE CORRELACIONES VESPERTINAS")
print("=" * 50)

# Correlaciones en horario vespertino
correlaciones_vesp = df_vespertino[['EJECUTADO', 'PROG_DIARIA', 'PROG_SEMANAL', 'HORA', 'DIA_NUM']].corr()
print("Matriz de correlaciones en horario vespertino:")
print(correlaciones_vesp.round(3))

# Análisis de variabilidad por hora vespertina
cv_por_hora_vesp = df_vespertino.groupby('HORA')['EJECUTADO'].agg(['mean', 'std']).apply(
    lambda x: (x['std'] / x['mean']) * 100, axis=1
)
print(f"\nCoeficiente de variación por hora vespertina:")
for hora, cv in cv_por_hora_vesp.items():
    print(f"Hora {hora:02d}:00: {cv:.2f}%")

print("\n8. ANÁLISIS DE TENDENCIAS VESPERTINAS")
print("=" * 50)

# Tendencia anual de picos vespertinos
tendencia_anual_vesp = picos_vespertinos.groupby('AÑO')['EJECUTADO'].agg(['mean', 'max', 'count'])
print("Evolución anual de picos vespertinos máximos:")
print("Año   Promedio    Máximo    Cantidad")
print("-" * 35)
for año, stats in tendencia_anual_vesp.iterrows():
    print(f"{año}: {stats['mean']:8.2f}  {stats['max']:8.2f}  {stats['count']:8d}")

# Análisis de crecimiento vespertino
if len(tendencia_anual_vesp) > 1:
    crecimiento_promedio_vesp = ((tendencia_anual_vesp['mean'].iloc[-1] - tendencia_anual_vesp['mean'].iloc[0]) / 
                                tendencia_anual_vesp['mean'].iloc[0]) * 100
    print(f"\nCrecimiento promedio anual en picos vespertinos: {crecimiento_promedio_vesp:.2f}%")

print("\n9. PATRONES ESPECÍFICOS PARA PREDICCIÓN VESPERTINA")
print("=" * 50)

# Análisis de ventanas de tiempo para picos vespertinos
print("Análisis de ventanas de tiempo para picos vespertinos máximos:")

# Picos en días laborales
dias_laborales = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
picos_vesp_dias_laborales = picos_vespertinos[picos_vespertinos['DIA_SEMANA'].isin(dias_laborales)]
print(f"Picos vespertinos en días laborales: {len(picos_vesp_dias_laborales)} ({len(picos_vesp_dias_laborales)/len(picos_vespertinos)*100:.1f}%)")

# Picos en fines de semana
dias_fin_semana = ['Saturday', 'Sunday']
picos_vesp_fin_semana = picos_vespertinos[picos_vespertinos['DIA_SEMANA'].isin(dias_fin_semana)]
print(f"Picos vespertinos en fines de semana: {len(picos_vesp_fin_semana)} ({len(picos_vesp_fin_semana)/len(picos_vespertinos)*100:.1f}%)")

# Picos en meses de mayor demanda vespertina
meses_alta_demanda_vesp = [2, 3, 11, 12]  # Feb, Mar, Nov, Dic
picos_vesp_meses_altos = picos_vespertinos[picos_vespertinos['MES'].isin(meses_alta_demanda_vesp)]
print(f"Picos vespertinos en meses de alta demanda (Feb, Mar, Nov, Dic): {len(picos_vesp_meses_altos)} ({len(picos_vesp_meses_altos)/len(picos_vespertinos)*100:.1f}%)")

# Combinación de factores para picos vespertinos
picos_vesp_optimos = picos_vespertinos[
    (picos_vespertinos['HORA'].isin([19, 20, 21])) &  # Horas de mayor probabilidad vespertina
    (picos_vespertinos['DIA_SEMANA'].isin(dias_laborales)) &   # Días laborales
    (picos_vespertinos['MES'].isin(meses_alta_demanda_vesp))        # Meses de alta demanda
]
print(f"Picos vespertinos en condiciones óptimas (horas 19-21, días laborales, meses altos): {len(picos_vesp_optimos)} ({len(picos_vesp_optimos)/len(picos_vespertinos)*100:.1f}%)")

if len(picos_vesp_optimos) > 0:
    print(f"Promedio en condiciones óptimas: {picos_vesp_optimos['EJECUTADO'].mean():.2f} MW")
    print(f"Máximo en condiciones óptimas: {picos_vesp_optimos['EJECUTADO'].max():.2f} MW")

print("\n10. ANÁLISIS DE PREDICTIBILIDAD VESPERTINA")
print("=" * 50)

# Análisis de la relación entre programación y demanda vespertina
print("Análisis de precisión de programaciones vespertinas:")
print(f"Correlación PROG_DIARIA vs EJECUTADO: {df_vespertino['PROG_DIARIA'].corr(df_vespertino['EJECUTADO']):.3f}")
print(f"Correlación PROG_SEMANAL vs EJECUTADO: {df_vespertino['PROG_SEMANAL'].corr(df_vespertino['EJECUTADO']):.3f}")

# Error de programación
df_vespertino['ERROR_PROG_DIARIA'] = abs(df_vespertino['EJECUTADO'] - df_vespertino['PROG_DIARIA'])
df_vespertino['ERROR_PROG_SEMANAL'] = abs(df_vespertino['EJECUTADO'] - df_vespertino['PROG_SEMANAL'])

print(f"\nError promedio de programación diaria: {df_vespertino['ERROR_PROG_DIARIA'].mean():.2f} MW")
print(f"Error promedio de programación semanal: {df_vespertino['ERROR_PROG_SEMANAL'].mean():.2f} MW")

# Análisis de error por hora vespertina
error_por_hora_vesp = df_vespertino.groupby('HORA')[['ERROR_PROG_DIARIA', 'ERROR_PROG_SEMANAL']].mean()
print(f"\nError de programación por hora vespertina:")
print("Hora   Error Diario   Error Semanal")
print("-" * 35)
for hora in [18, 19, 20, 21, 22, 23]:
    if hora in error_por_hora_vesp.index:
        error_diario = error_por_hora_vesp.loc[hora, 'ERROR_PROG_DIARIA']
        error_semanal = error_por_hora_vesp.loc[hora, 'ERROR_PROG_SEMANAL']
        print(f"{hora:02d}:00   {error_diario:8.2f}     {error_semanal:8.2f}")

print("\n11. RECOMENDACIONES PARA EL MODELO DE PREDICCIÓN VESPERTINA")
print("=" * 50)

print("Basado en el análisis vespertino, las siguientes características son importantes:")
print("\n1. HORAS DE MAYOR PROBABILIDAD VESPERTINA:")
horas_top_vesp = distribucion_horas_vesp.head(3)
for hora, count in horas_top_vesp.items():
    porcentaje = (count / len(picos_vespertinos)) * 100
    print(f"   - Hora {hora:02d}:00 ({porcentaje:.1f}% de probabilidad)")

print("\n2. DÍAS DE LA SEMANA MÁS PROBABLES:")
dias_top_vesp = distribucion_dias_vesp.head(3)
for dia, count in dias_top_vesp.items():
    porcentaje = (count / len(picos_vespertinos)) * 100
    print(f"   - {dia} ({porcentaje:.1f}% de probabilidad)")

print("\n3. MESES DE MAYOR RIESGO VESPERTINO:")
meses_top_vesp = distribucion_meses_vesp.head(3)
for mes, count in meses_top_vesp.items():
    porcentaje = (count / len(picos_vespertinos)) * 100
    print(f"   - {meses_nombres[mes-1]} ({porcentaje:.1f}% de probabilidad)")

print("\n4. VARIABLES CLAVE PARA EL MODELO VESPERTINO:")
print("   - Hora vespertina (18-23)")
print("   - Día de la semana (patrón laboral vs fin de semana)")
print("   - Mes del año (estacionalidad)")
print("   - Programación diaria y semanal (alta correlación)")
print("   - Tendencia temporal (crecimiento anual)")

print("\n5. ENRIQUECIMIENTO DE DATOS SUGERIDO PARA VESPERTINO:")
print("   - Variables meteorológicas (temperatura, humedad)")
print("   - Indicadores de actividad comercial/industrial")
print("   - Eventos especiales (feriados, eventos deportivos)")
print("   - Datos históricos de años anteriores")
print("   - Patrones de consumo residencial vespertino")
print("   - Horarios de cierre comercial")
print("   - Actividad de entretenimiento")

print("\n6. ESTRATEGIA DE MODELADO VESPERTINO:")
print("   - Modelo de clasificación: ¿Habrá pico vespertino alto?")
print("   - Modelo de regresión: ¿Cuál será la magnitud del pico?")
print("   - Modelo de ventana temporal: ¿En qué hora exacta (18-23)?")
print("   - Ventana de predicción: 1-7 días de antelación")
print("   - Precisión objetivo: Identificar ventana de 1-2 horas")

print("\n=== FIN DEL ANÁLISIS VESPERTINO ===")
