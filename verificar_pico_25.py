import pandas as pd
import numpy as np

# Cargar datos
df = pd.read_csv('DemandaCOES.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)

print('🔍 VERIFICACIÓN DEL PICO DEL 25 DE JULIO 2025')
print('=' * 50)

# Filtrar datos de julio 2025
julio_2025 = df[df['FECHA'].dt.year == 2025]
julio_2025 = julio_2025[julio_2025['FECHA'].dt.month == 7]

print(f'📊 Datos de julio 2025: {len(julio_2025)} registros')

# Filtrar datos del 25 de julio 2025
pico_25_julio = julio_2025[julio_2025['FECHA'].dt.day == 25]

print(f'📅 Datos del 25 de julio 2025: {len(pico_25_julio)} registros')

if len(pico_25_julio) > 0:
    print(f'\n📈 ANÁLISIS DEL 25 DE JULIO 2025:')
    print(f'   Rango de horas: {pico_25_julio["FECHA"].min().strftime("%H:%M")} a {pico_25_julio["FECHA"].max().strftime("%H:%M")}')
    
    # Encontrar máximo en horario pico (18:00-23:00)
    horario_pico = (pico_25_julio['FECHA'].dt.hour >= 18) & (pico_25_julio['FECHA'].dt.hour <= 23)
    pico_25_horario_pico = pico_25_julio[horario_pico]
    
    print(f'   Registros en horario pico (18:00-23:00): {len(pico_25_horario_pico)}')
    
    if len(pico_25_horario_pico) > 0:
        max_ejecutado = pico_25_horario_pico['EJECUTADO'].max()
        max_prog_diaria = pico_25_horario_pico['PROG. DIARIA'].max()
        max_prog_semanal = pico_25_horario_pico['PROG. SEMANAL'].max()
        
        fecha_max_ejecutado = pico_25_horario_pico.loc[pico_25_horario_pico['EJECUTADO'].idxmax(), 'FECHA']
        fecha_max_prog_diaria = pico_25_horario_pico.loc[pico_25_horario_pico['PROG. DIARIA'].idxmax(), 'FECHA']
        
        print(f'\n🎯 MÁXIMOS DEL 25 DE JULIO 2025 (18:00-23:00):')
        print(f'   EJECUTADO máximo: {max_ejecutado:.2f} MW a las {fecha_max_ejecutado.strftime("%H:%M")}')
        print(f'   PROG. DIARIA máximo: {max_prog_diaria:.2f} MW a las {fecha_max_prog_diaria.strftime("%H:%M")}')
        print(f'   PROG. SEMANAL máximo: {max_prog_semanal:.2f} MW')
        
        # Verificar si es el máximo de todo julio
        max_julio_ejecutado = julio_2025['EJECUTADO'].max()
        max_julio_prog_diaria = julio_2025['PROG. DIARIA'].max()
        
        print(f'\n📊 COMPARACIÓN CON TODO JULIO 2025:')
        print(f'   Máximo EJECUTADO de julio: {max_julio_ejecutado:.2f} MW')
        print(f'   Máximo PROG. DIARIA de julio: {max_julio_prog_diaria:.2f} MW')
        print(f'   ¿25 julio es máximo EJECUTADO?: {"✅ SÍ" if max_ejecutado == max_julio_ejecutado else "❌ NO"}')
        print(f'   ¿25 julio es máximo PROG. DIARIA?: {"✅ SÍ" if max_prog_diaria == max_julio_prog_diaria else "❌ NO"}')
        
        # Mostrar top 5 días con mayor demanda
        demanda_diaria = julio_2025.groupby(julio_2025['FECHA'].dt.day)['EJECUTADO'].max().sort_values(ascending=False)
        print(f'\n🏆 TOP 5 DÍAS CON MAYOR DEMANDA EN JULIO 2025:')
        for i, (dia, demanda) in enumerate(demanda_diaria.head(5).items()):
            print(f'   {i+1}. Día {int(dia)}: {demanda:.2f} MW')
    else:
        print('   ❌ No hay datos en horario pico (18:00-23:00)')
else:
    print('❌ No hay datos del 25 de julio 2025')

# Verificar el máximo real de julio 2025
print(f'\n🔍 MÁXIMO REAL DE JULIO 2025 (18:00-23:00):')
horario_pico_julio = (julio_2025['FECHA'].dt.hour >= 18) & (julio_2025['FECHA'].dt.hour <= 23)
julio_horario_pico = julio_2025[horario_pico_julio]

if len(julio_horario_pico) > 0:
    max_real = julio_horario_pico['EJECUTADO'].max()
    fecha_max_real = julio_horario_pico.loc[julio_horario_pico['EJECUTADO'].idxmax(), 'FECHA']
    print(f'   Máximo real: {max_real:.2f} MW')
    print(f'   Fecha del máximo: {fecha_max_real.strftime("%Y-%m-%d %H:%M")}')
    print(f'   Día del máximo: {fecha_max_real.day} de julio')
else:
    print('   ❌ No hay datos en horario pico') 