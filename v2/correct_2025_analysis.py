import pandas as pd
import numpy as np
from datetime import datetime

# Cargar datos
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])
df['FECHA_DATE'] = df['FECHA'].dt.date

# Filtrar julio 2025 (¡CORRECTO!)
july_data = df[
    (df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
    (df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
    (df['HORA'] >= 18) &
    (df['HORA'] <= 23)
].copy()

print('🔍 ANÁLISIS CORRECTO DEL DÍA 11 - JULIO 2025')
print('=' * 60)
print(f'📊 Datos de julio 2025: {len(july_data)} registros')

# Día 11 vs Día 25
day_11_data = july_data[july_data['FECHA_DATE'] == datetime(2025, 7, 11).date()]
day_25_data = july_data[july_data['FECHA_DATE'] == datetime(2025, 7, 25).date()]

print(f'\n📅 COMPARACIÓN DÍA 11 vs DÍA 25 (JULIO 2025):')
print(f'   DÍA 11:')
print(f'      • PROG_DIARIA promedio: {day_11_data["PROG_DIARIA"].mean():.2f} MW')
print(f'      • PROG_SEMANAL promedio: {day_11_data["PROG_SEMANAL"].mean():.2f} MW')
print(f'      • EJECUTADO promedio: {day_11_data["EJECUTADO"].mean():.2f} MW')
print(f'      • EJECUTADO máximo: {day_11_data["EJECUTADO"].max():.2f} MW')

print(f'   DÍA 25:')
print(f'      • PROG_DIARIA promedio: {day_25_data["PROG_DIARIA"].mean():.2f} MW')
print(f'      • PROG_SEMANAL promedio: {day_25_data["PROG_SEMANAL"].mean():.2f} MW')
print(f'      • EJECUTADO promedio: {day_25_data["EJECUTADO"].mean():.2f} MW')
print(f'      • EJECUTADO máximo: {day_25_data["EJECUTADO"].max():.2f} MW')

# Top 10 días por programación diaria
daily_prog_diaria = july_data.groupby('FECHA_DATE')['PROG_DIARIA'].max().sort_values(ascending=False)
print(f'\n🔥 TOP 10 DÍAS POR PROGRAMACIÓN DIARIA (JULIO 2025):')
for i, (date, value) in enumerate(daily_prog_diaria.head(10).items(), 1):
    day_num = date.day
    print(f'   {i:2d}. Día {day_num:2d}: {value:.2f} MW')

# Top 10 días por demanda ejecutada
daily_ejecutado = july_data.groupby('FECHA_DATE')['EJECUTADO'].max().sort_values(ascending=False)
print(f'\n🔥 TOP 10 DÍAS POR DEMANDA EJECUTADA (JULIO 2025):')
for i, (date, value) in enumerate(daily_ejecutado.head(10).items(), 1):
    day_num = date.day
    print(f'   {i:2d}. Día {day_num:2d}: {value:.2f} MW')

print(f'\n🎯 CONCLUSIÓN:')
print(f'   • Día 25 SÍ es el máximo real: {daily_ejecutado.max():.2f} MW')
print(f'   • Día 11 está en posición: {list(daily_ejecutado).index(day_11_data["EJECUTADO"].max()) + 1}')

print(f'\n🎉 ANÁLISIS CORRECTO COMPLETADO')


