import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Cargar datos
df = pd.read_csv('DemandaCOES.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
df.set_index('FECHA', inplace=True)

print('🔍 DIAGNÓSTICO DEL PROBLEMA CON EL ÍNDICE')
print('=' * 50)

# Simular fecha_prediccion = 26 de julio
fecha_prediccion = datetime(2025, 7, 26, 0, 0)
print(f'📅 Fecha de predicción: {fecha_prediccion}')

# Datos históricos hasta la fecha de predicción
df_historico = df[df.index < fecha_prediccion]
print(f'📊 Datos históricos: {len(df_historico)} registros')

# Verificar si el día 25 está en el índice
dia_25_fechas = pd.date_range('2025-07-25 00:00:00', '2025-07-25 23:30:00', freq='30min')
print(f'\n🔍 VERIFICACIÓN DEL DÍA 25:')
print(f'   Fechas del día 25 que deberían estar: {len(dia_25_fechas)}')

# Verificar cuántas fechas del día 25 están en el índice
fechas_25_en_indice = [fecha for fecha in dia_25_fechas if fecha in df_historico.index]
print(f'   Fechas del día 25 en el índice: {len(fechas_25_en_indice)}')

# Verificar específicamente las fechas de 18:00-23:00
horario_pico_fechas = pd.date_range('2025-07-25 18:00:00', '2025-07-25 23:30:00', freq='30min')
print(f'\n🔍 VERIFICACIÓN HORARIO PICO (18:00-23:00):')
print(f'   Fechas del horario pico que deberían estar: {len(horario_pico_fechas)}')

fechas_pico_en_indice = [fecha for fecha in horario_pico_fechas if fecha in df_historico.index]
print(f'   Fechas del horario pico en el índice: {len(fechas_pico_en_indice)}')

# Mostrar las fechas que faltan
fechas_faltantes = [fecha for fecha in horario_pico_fechas if fecha not in df_historico.index]
print(f'   Fechas faltantes: {len(fechas_faltantes)}')

if len(fechas_faltantes) > 0:
    print(f'   📅 Fechas faltantes:')
    for fecha in fechas_faltantes:
        print(f'      {fecha}')

# Verificar el máximo del día 25 en los datos históricos
if len(fechas_pico_en_indice) > 0:
    datos_25_pico = df_historico.loc[fechas_pico_en_indice]
    max_25_historico = datos_25_pico['EJECUTADO'].max()
    fecha_max_25 = datos_25_pico.loc[datos_25_pico['EJECUTADO'].idxmax()].name
    
    print(f'\n🎯 MÁXIMO DEL DÍA 25 EN HISTÓRICOS:')
    print(f'   Valor: {max_25_historico:.2f} MW')
    print(f'   Fecha: {fecha_max_25}')
    
    # Mostrar todos los registros del día 25 en horario pico
    print(f'\n📊 Registros del día 25 (18:00-23:00) en históricos:')
    for fecha in fechas_pico_en_indice:
        ejecutado = df_historico.loc[fecha, 'EJECUTADO']
        es_maximo = "🔥" if ejecutado == max_25_historico else "  "
        print(f'   {es_maximo} {fecha.strftime("%H:%M")}: {ejecutado:8.2f} MW')

# Verificar el problema en la función crear_datos_julio_2025_movil
print(f'\n🔧 SIMULACIÓN DE LA FUNCIÓN crear_datos_julio_2025_movil:')

# Crear fechas de julio 2025
julio_2025 = pd.date_range(
    start='2025-07-01 00:00:00',
    end='2025-07-31 23:30:00',
    freq='30min'
)

# Verificar una fecha específica del día 25
fecha_test = datetime(2025, 7, 25, 19, 30)  # 19:30 del día 25
print(f'   📅 Probando fecha: {fecha_test}')
print(f'   ¿Está en julio_2025?: {fecha_test in julio_2025}')
print(f'   ¿Está en df_historico.index?: {fecha_test in df_historico.index}')

if fecha_test in df_historico.index:
    ejecutado_real = df_historico.loc[fecha_test, 'EJECUTADO']
    print(f'   ✅ EJECUTADO real: {ejecutado_real:.2f} MW')
else:
    print(f'   ❌ No está en df_historico.index')

# Verificar el rango de fechas en df_historico
print(f'\n📊 RANGO DE FECHAS EN df_historico:')
print(f'   Inicio: {df_historico.index.min()}')
print(f'   Fin: {df_historico.index.max()}')
print(f'   ¿Incluye julio 2025?: {"SÍ" if df_historico.index.max() >= datetime(2025, 7, 31) else "NO"}')

# Verificar si hay datos de julio 2025
julio_2025_historico = df_historico[df_historico.index.month == 7]
julio_2025_historico = julio_2025_historico[julio_2025_historico.index.year == 2025]
print(f'   Datos de julio 2025 en históricos: {len(julio_2025_historico)} registros')

if len(julio_2025_historico) > 0:
    print(f'   Rango julio 2025: {julio_2025_historico.index.min()} a {julio_2025_historico.index.max()}') 