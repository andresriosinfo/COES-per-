import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Cargar datos
df = pd.read_csv('DemandaCOES.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
df.set_index('FECHA', inplace=True)

print('🔍 DIAGNÓSTICO DEL CONJUNTO DE DATOS')
print('=' * 50)

# Simular fecha_prediccion = 26 de julio
fecha_prediccion = datetime(2025, 7, 26, 0, 0)
print(f'📅 Fecha de predicción: {fecha_prediccion}')

# 1. Verificar datos históricos
df_historico = df[df.index < fecha_prediccion]
print(f'\n📊 DATOS HISTÓRICOS:')
print(f'   Registros: {len(df_historico)}')
print(f'   Rango: {df_historico.index.min()} a {df_historico.index.max()}')
print(f'   EJECUTADO - Min: {df_historico["EJECUTADO"].min():.2f}, Max: {df_historico["EJECUTADO"].max():.2f}, Promedio: {df_historico["EJECUTADO"].mean():.2f}')

# 2. Verificar PROG. DIARIA del día 26
print(f'\n📋 PROG. DIARIA DEL DÍA 26:')
dia_semana = fecha_prediccion.weekday()
programacion_dia = df_historico[df_historico.index.dayofweek == dia_semana]
prog_diaria_promedio = programacion_dia.groupby(programacion_dia.index.hour)['PROG. DIARIA'].mean()

print(f'   Día de la semana: {dia_semana} (0=Lunes, 6=Domingo)')
print(f'   Registros del mismo día de semana: {len(programacion_dia)}')
print(f'   PROG. DIARIA promedio por hora:')
for hora, valor in prog_diaria_promedio.items():
    print(f'      {hora:2d}:00: {valor:8.2f} MW')

# 3. Verificar PROG. SEMANAL de la semana
print(f'\n📊 PROG. SEMANAL DE LA SEMANA:')
programacion_semanal = df_historico[df_historico.index.dayofweek.isin([1,2,3,4,5,6])]
prog_semanal_promedio = programacion_semanal.groupby(programacion_semanal.index.hour)['PROG. SEMANAL'].mean()

print(f'   Registros de días de semana: {len(programacion_semanal)}')
print(f'   PROG. SEMANAL promedio por hora:')
for hora, valor in prog_semanal_promedio.items():
    print(f'      {hora:2d}:00: {valor:8.2f} MW')

# 4. Crear el conjunto de entrenamiento como en el modelo
print(f'\n🔧 CONSTRUYENDO CONJUNTO DE ENTRENAMIENTO:')

# Datos históricos
ejecutado_historico = df_historico.copy()

# PROG. DIARIA del día 26
fechas_dia = pd.date_range(
    start=fecha_prediccion,
    end=fecha_prediccion + timedelta(days=1) - timedelta(minutes=30),
    freq='30min'
)

prog_diaria_dia = pd.DataFrame(index=fechas_dia)
for fecha in fechas_dia:
    prog_diaria_dia.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)

# PROG. SEMANAL de la semana
fechas_semana = pd.date_range(
    start=fecha_prediccion + timedelta(days=1),
    end=fecha_prediccion + timedelta(days=7),
    freq='30min'
)

prog_semanal_semana = pd.DataFrame(index=fechas_semana)
for fecha in fechas_semana:
    prog_semanal_semana.loc[fecha, 'EJECUTADO'] = prog_semanal_promedio.get(fecha.hour, 6800)

# Combinar
conjunto_entrenamiento = pd.concat([
    ejecutado_historico[['EJECUTADO']],
    prog_diaria_dia[['EJECUTADO']],
    prog_semanal_semana[['EJECUTADO']]
])

conjunto_entrenamiento = conjunto_entrenamiento.sort_index()

print(f'   ✅ Conjunto creado: {len(conjunto_entrenamiento)} registros')
print(f'   Rango: {conjunto_entrenamiento.index.min()} a {conjunto_entrenamiento.index.max()}')

# 5. Verificar estadísticas del conjunto
print(f'\n📈 ESTADÍSTICAS DEL CONJUNTO:')
print(f'   EJECUTADO - Min: {conjunto_entrenamiento["EJECUTADO"].min():.2f}')
print(f'   EJECUTADO - Max: {conjunto_entrenamiento["EJECUTADO"].max():.2f}')
print(f'   EJECUTADO - Promedio: {conjunto_entrenamiento["EJECUTADO"].mean():.2f}')
print(f'   EJECUTADO - Desv. Est.: {conjunto_entrenamiento["EJECUTADO"].std():.2f}')

# 6. Verificar si hay datos faltantes o valores extraños
print(f'\n🔍 VERIFICACIÓN DE CALIDAD:')
print(f'   Valores nulos: {conjunto_entrenamiento["EJECUTADO"].isnull().sum()}')
print(f'   Valores infinitos: {np.isinf(conjunto_entrenamiento["EJECUTADO"]).sum()}')
print(f'   Valores negativos: {(conjunto_entrenamiento["EJECUTADO"] < 0).sum()}')

# 7. Verificar la distribución temporal
print(f'\n📅 DISTRIBUCIÓN TEMPORAL:')
print(f'   Años en el conjunto: {conjunto_entrenamiento.index.year.unique()}')
print(f'   Meses en el conjunto: {sorted(conjunto_entrenamiento.index.month.unique())}')

# 8. Verificar si hay saltos o discontinuidades
print(f'\n🔗 VERIFICACIÓN DE CONTINUIDAD:')
diferencias = conjunto_entrenamiento.index.to_series().diff()
print(f'   Intervalo más común: {diferencias.mode().iloc[0]}')
print(f'   Intervalos diferentes: {diferencias.value_counts().head()}')

# 9. Mostrar una muestra del conjunto
print(f'\n📋 MUESTRA DEL CONJUNTO (primeros 10 registros):')
print(conjunto_entrenamiento.head(10))

print(f'\n📋 MUESTRA DEL CONJUNTO (últimos 10 registros):')
print(conjunto_entrenamiento.tail(10))

# 10. Verificar si el problema está en la serie temporal
print(f'\n⏰ VERIFICACIÓN SERIE TEMPORAL:')
conjunto_entrenamiento['timestamp'] = conjunto_entrenamiento.index.astype(np.int64) // 10**9

X = conjunto_entrenamiento[['timestamp']]
y = conjunto_entrenamiento['EJECUTADO']

print(f'   X (timestamp) - Min: {X["timestamp"].min()}, Max: {X["timestamp"].max()}')
print(f'   y (EJECUTADO) - Min: {y.min():.2f}, Max: {y.max():.2f}')

# Calcular correlación
correlacion = X['timestamp'].corr(y)
print(f'   Correlación timestamp vs EJECUTADO: {correlacion:.4f}')

if correlacion < 0.1:
    print(f'   ⚠️  CORRELACIÓN MUY BAJA - El tiempo no explica la demanda')
else:
    print(f'   ✅ Correlación aceptable') 