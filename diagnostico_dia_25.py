import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Cargar datos
df = pd.read_csv('DemandaCOES.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)

print('🔍 DIAGNÓSTICO ESPECÍFICO DEL DÍA 25 DE JULIO')
print('=' * 60)

# Verificar el máximo real del día 25
julio_2025 = df[df['FECHA'].dt.year == 2025]
julio_2025 = julio_2025[julio_2025['FECHA'].dt.month == 7]

# Filtrar solo horario 18:00-23:00
horario_pico = (julio_2025['FECHA'].dt.hour >= 18) & (julio_2025['FECHA'].dt.hour <= 23)
julio_18_23 = julio_2025[horario_pico]

# Máximo real del día 25
dia_25_18_23 = julio_18_23[julio_18_23['FECHA'].dt.day == 25]
max_real_25 = dia_25_18_23['EJECUTADO'].max()
fecha_max_real_25 = dia_25_18_23.loc[dia_25_18_23['EJECUTADO'].idxmax(), 'FECHA']

print(f'🎯 MÁXIMO REAL DEL DÍA 25 (18:00-23:00):')
print(f'   Valor: {max_real_25:.2f} MW')
print(f'   Fecha: {fecha_max_real_25.strftime("%Y-%m-%d %H:%M")}')

# Verificar si este máximo está en los datos históricos
print(f'\n📊 VERIFICACIÓN EN DATOS HISTÓRICOS:')
print(f'   ¿Está el día 25 en df?: {"✅ SÍ" if len(dia_25_18_23) > 0 else "❌ NO"}')
print(f'   Registros del día 25 (18:00-23:00): {len(dia_25_18_23)}')

# Simular el conjunto de entrenamiento móvil para el día 26
print(f'\n🔧 SIMULACIÓN CONJUNTO DE ENTRENAMIENTO MÓVIL (DÍA 26):')

# Datos históricos hasta el día 26 (00:00)
fecha_prediccion = datetime(2025, 7, 26, 0, 0)
datos_historicos = df[df['FECHA'] < fecha_prediccion]

print(f'   📊 Datos históricos hasta {fecha_prediccion}: {len(datos_historicos)} registros')

# Verificar si el día 25 está en los datos históricos
dia_25_historico = datos_historicos[datos_historicos['FECHA'].dt.day == 25]
dia_25_historico = dia_25_historico[dia_25_historico['FECHA'].dt.month == 7]
dia_25_historico = dia_25_historico[dia_25_historico['FECHA'].dt.year == 2025]

print(f'   📅 Día 25 en datos históricos: {len(dia_25_historico)} registros')

if len(dia_25_historico) > 0:
    # Filtrar solo 18:00-23:00
    horario_pico_historico = (dia_25_historico['FECHA'].dt.hour >= 18) & (dia_25_historico['FECHA'].dt.hour <= 23)
    dia_25_18_23_historico = dia_25_historico[horario_pico_historico]
    
    print(f'   📊 Día 25 (18:00-23:00) en histórico: {len(dia_25_18_23_historico)} registros')
    
    if len(dia_25_18_23_historico) > 0:
        max_25_historico = dia_25_18_23_historico['EJECUTADO'].max()
        fecha_max_25_historico = dia_25_18_23_historico.loc[dia_25_18_23_historico['EJECUTADO'].idxmax(), 'FECHA']
        
        print(f'   🎯 Máximo del día 25 en histórico: {max_25_historico:.2f} MW')
        print(f'   📅 Fecha del máximo en histórico: {fecha_max_25_historico.strftime("%Y-%m-%d %H:%M")}')
        print(f'   ✅ ¿Coincide con el máximo real?: {"SÍ" if abs(max_25_historico - max_real_25) < 0.01 else "NO"}')
        
        # Mostrar todos los registros del día 25 en histórico
        print(f'\n   📊 Registros del día 25 en histórico (18:00-23:00):')
        for _, row in dia_25_18_23_historico.iterrows():
            hora = row['FECHA'].strftime("%H:%M")
            ejecutado = row['EJECUTADO']
            es_maximo = "🔥" if ejecutado == max_25_historico else "  "
            print(f'      {es_maximo} {hora}: {ejecutado:8.2f} MW')
    else:
        print('   ❌ No hay datos del día 25 (18:00-23:00) en histórico')
else:
    print('   ❌ No hay datos del día 25 en histórico')

# Verificar el máximo de todo julio en los datos históricos
print(f'\n🔍 MÁXIMO DE JULIO EN DATOS HISTÓRICOS:')
julio_historico = datos_historicos[datos_historicos['FECHA'].dt.month == 7]
julio_historico = julio_historico[julio_historico['FECHA'].dt.year == 2025]

if len(julio_historico) > 0:
    # Filtrar solo 18:00-23:00
    horario_pico_julio_historico = (julio_historico['FECHA'].dt.hour >= 18) & (julio_historico['FECHA'].dt.hour <= 23)
    julio_18_23_historico = julio_historico[horario_pico_julio_historico]
    
    if len(julio_18_23_historico) > 0:
        max_julio_historico = julio_18_23_historico['EJECUTADO'].max()
        fecha_max_julio_historico = julio_18_23_historico.loc[julio_18_23_historico['EJECUTADO'].idxmax(), 'FECHA']
        
        print(f'   🎯 Máximo de julio en histórico (18:00-23:00): {max_julio_historico:.2f} MW')
        print(f'   📅 Fecha del máximo: {fecha_max_julio_historico.strftime("%Y-%m-%d %H:%M")}')
        print(f'   📊 Día del máximo: {fecha_max_julio_historico.day}')
        print(f'   ✅ ¿Es el día 25?: {"SÍ" if fecha_max_julio_historico.day == 25 else "NO"}')
        
        # Top 5 días con mayor demanda en histórico
        maximos_diarios_historico = julio_18_23_historico.groupby(julio_18_23_historico['FECHA'].dt.day)['EJECUTADO'].max().sort_values(ascending=False)
        print(f'\n   🏆 TOP 5 DÍAS EN HISTÓRICO (18:00-23:00):')
        for i, (dia, demanda) in enumerate(maximos_diarios_historico.head(5).items()):
            es_maximo = "🔥 MÁXIMO" if demanda == max_julio_historico else ""
            print(f'      {i+1}. Día {int(dia):2d}: {demanda:8.2f} MW {es_maximo}')
    else:
        print('   ❌ No hay datos de julio (18:00-23:00) en histórico')
else:
    print('   ❌ No hay datos de julio en histórico')

print(f'\n✅ CONCLUSIÓN:')
print(f'   El modelo debería poder detectar el pico del día 25 si está en los datos históricos.')
print(f'   Si no lo detecta, puede ser un problema en la lógica del modelo o en los datos.') 