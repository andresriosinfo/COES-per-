import pandas as pd
import numpy as np

# Cargar datos
df = pd.read_csv('DemandaCOES.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)

print('🔍 ANÁLISIS DEL MÁXIMO ENTRE 18:00-23:00 - JULIO 2025')
print('=' * 60)

# Filtrar datos de julio 2025
julio_2025 = df[df['FECHA'].dt.year == 2025]
julio_2025 = julio_2025[julio_2025['FECHA'].dt.month == 7]

print(f'📊 Total registros julio 2025: {len(julio_2025)}')

# Filtrar solo horario 18:00-23:00
horario_pico = (julio_2025['FECHA'].dt.hour >= 18) & (julio_2025['FECHA'].dt.hour <= 23)
julio_18_23 = julio_2025[horario_pico]

print(f'📅 Registros entre 18:00-23:00: {len(julio_18_23)}')

# Encontrar el máximo real entre 18:00-23:00
max_real = julio_18_23['EJECUTADO'].max()
fecha_max_real = julio_18_23.loc[julio_18_23['EJECUTADO'].idxmax(), 'FECHA']

print(f'\n🎯 MÁXIMO REAL ENTRE 18:00-23:00:')
print(f'   Valor: {max_real:.2f} MW')
print(f'   Fecha: {fecha_max_real.strftime("%Y-%m-%d %H:%M")}')
print(f'   Día: {fecha_max_real.day} de julio')

# Análisis por día - máximo entre 18:00-23:00
print(f'\n📈 MÁXIMO POR DÍA (18:00-23:00):')
maximos_diarios = julio_18_23.groupby(julio_18_23['FECHA'].dt.day)['EJECUTADO'].max().sort_values(ascending=False)

print(f'🏆 TOP 10 DÍAS CON MAYOR DEMANDA (18:00-23:00):')
for i, (dia, demanda) in enumerate(maximos_diarios.head(10).items()):
    es_maximo = "🔥 MÁXIMO" if demanda == max_real else ""
    print(f'   {i+1:2d}. Día {int(dia):2d}: {demanda:8.2f} MW {es_maximo}')

# Verificar específicamente el día 25
print(f'\n🔍 ANÁLISIS ESPECÍFICO DEL DÍA 25:')
if 25 in maximos_diarios.index:
    max_25 = maximos_diarios[25]
    print(f'   Máximo del día 25: {max_25:.2f} MW')
    print(f'   Posición en ranking: #{list(maximos_diarios.index).index(25) + 1}')
    print(f'   ¿Es el máximo?: {"✅ SÍ" if max_25 == max_real else "❌ NO"}')
    
    # Mostrar todos los registros del día 25 entre 18:00-23:00
    dia_25_18_23 = julio_18_23[julio_18_23['FECHA'].dt.day == 25]
    print(f'\n   📊 Registros del día 25 (18:00-23:00):')
    for _, row in dia_25_18_23.iterrows():
        hora = row['FECHA'].strftime("%H:%M")
        ejecutado = row['EJECUTADO']
        es_maximo_dia = "🔥" if ejecutado == max_25 else "  "
        print(f'      {es_maximo_dia} {hora}: {ejecutado:8.2f} MW')
else:
    print('   ❌ No hay datos del día 25 en horario 18:00-23:00')

# Mostrar distribución de máximos por hora
print(f'\n⏰ DISTRIBUCIÓN DE MÁXIMOS POR HORA (18:00-23:00):')
maximos_por_hora = julio_18_23.groupby(julio_18_23['FECHA'].dt.hour)['EJECUTADO'].max()
for hora, max_hora in maximos_por_hora.items():
    print(f'   {hora:2d}:00: {max_hora:8.2f} MW')

# Verificar si el máximo del día 25 está en el horario correcto
print(f'\n✅ VERIFICACIÓN FINAL:')
print(f'   El máximo real de julio 2025 (18:00-23:00) es: {max_real:.2f} MW')
print(f'   Ocurre el día: {fecha_max_real.day} de julio')
print(f'   A las: {fecha_max_real.strftime("%H:%M")}')
print(f'   El día 25 tiene un máximo de: {maximos_diarios.get(25, "N/A")} MW')
print(f'   Diferencia con el máximo real: {max_real - maximos_diarios.get(25, 0):.2f} MW') 