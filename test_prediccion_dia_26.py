import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import datetime, timedelta

# Cargar datos
df = pd.read_csv('DemandaCOES.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
df.set_index('FECHA', inplace=True)

print('🧪 TEST ESPECÍFICO - PREDICCIÓN DÍA 26')
print('=' * 50)

# Fecha de predicción: día 26
fecha_prediccion = datetime(2025, 7, 26, 0, 0)
print(f'📅 Fecha de predicción: {fecha_prediccion}')

# 1. Crear conjunto de entrenamiento móvil
print(f'\n🔧 PASO 1: Crear conjunto de entrenamiento móvil')

# Datos históricos hasta la fecha de predicción
df_historico = df[df.index < fecha_prediccion]
print(f'   📊 Datos históricos: {len(df_historico)} registros')

# Verificar que el día 25 esté en los datos históricos
dia_25_historico = df_historico[df_historico.index.day == 25]
dia_25_historico = dia_25_historico[dia_25_historico.index.month == 7]
dia_25_historico = dia_25_historico[dia_25_historico.index.year == 2025]

print(f'   📅 Día 25 en históricos: {len(dia_25_historico)} registros')

# Filtrar solo 18:00-23:00 del día 25
horario_pico = (dia_25_historico.index.hour >= 18) & (dia_25_historico.index.hour <= 23)
dia_25_pico = dia_25_historico[horario_pico]

print(f'   📊 Día 25 (18:00-23:00): {len(dia_25_pico)} registros')

if len(dia_25_pico) > 0:
    max_25_historico = dia_25_pico['EJECUTADO'].max()
    fecha_max_25 = dia_25_pico.loc[dia_25_pico['EJECUTADO'].idxmax()].name
    print(f'   🎯 Máximo del día 25 en históricos: {max_25_historico:.2f} MW a las {fecha_max_25.strftime("%H:%M")}')

# 2. Crear datos de julio 2025 para predicción
print(f'\n🔧 PASO 2: Crear datos de julio 2025')

# Crear fechas de julio 2025
julio_2025 = pd.date_range(
    start='2025-07-01 00:00:00',
    end='2025-07-31 23:30:00',
    freq='30min'
)

df_julio = pd.DataFrame(index=julio_2025)

# Obtener programación promedio histórica
julio_historico = df_historico[df_historico.index.month == 7].copy()
if len(julio_historico) == 0:
    julio_historico = df_historico.copy()

prog_diaria_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. DIARIA'].mean()
prog_semanal_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. SEMANAL'].mean()

# Llenar datos de julio 2025
for fecha in julio_2025:
    if fecha < fecha_prediccion:
        # Si la fecha ya pasó, usar datos reales
        if fecha in df_historico.index:
            df_julio.loc[fecha, 'EJECUTADO'] = df_historico.loc[fecha, 'EJECUTADO']
            df_julio.loc[fecha, 'PROG. DIARIA'] = df_historico.loc[fecha, 'PROG. DIARIA']
            df_julio.loc[fecha, 'PROG. SEMANAL'] = df_historico.loc[fecha, 'PROG. SEMANAL']
        else:
            # Usar programación promedio
            df_julio.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)
            df_julio.loc[fecha, 'PROG. DIARIA'] = prog_diaria_promedio.get(fecha.hour, 7000)
            df_julio.loc[fecha, 'PROG. SEMANAL'] = prog_semanal_promedio.get(fecha.hour, 6800)
    else:
        # Si la fecha no ha pasado, usar programación
        df_julio.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)
        df_julio.loc[fecha, 'PROG. DIARIA'] = prog_diaria_promedio.get(fecha.hour, 7000)
        df_julio.loc[fecha, 'PROG. SEMANAL'] = prog_semanal_promedio.get(fecha.hour, 6800)

print(f'   📊 Datos de julio 2025 creados: {len(df_julio)} registros')

# Verificar que el día 25 esté correctamente en df_julio
dia_25_julio = df_julio[df_julio.index.day == 25]
dia_25_julio = dia_25_julio[dia_25_julio.index.month == 7]
dia_25_julio = dia_25_julio[dia_25_julio.index.year == 2025]

print(f'   📅 Día 25 en df_julio: {len(dia_25_julio)} registros')

# Filtrar solo 18:00-23:00 del día 25 en df_julio
horario_pico_julio = (dia_25_julio.index.hour >= 18) & (dia_25_julio.index.hour <= 23)
dia_25_pico_julio = dia_25_julio[horario_pico_julio]

print(f'   📊 Día 25 (18:00-23:00) en df_julio: {len(dia_25_pico_julio)} registros')

if len(dia_25_pico_julio) > 0:
    max_25_julio = dia_25_pico_julio['EJECUTADO'].max()
    fecha_max_25_julio = dia_25_pico_julio.loc[dia_25_pico_julio['EJECUTADO'].idxmax()].name
    print(f'   🎯 Máximo del día 25 en df_julio: {max_25_julio:.2f} MW a las {fecha_max_25_julio.strftime("%H:%M")}')
    print(f'   ✅ ¿Coincide con histórico?: {"SÍ" if abs(max_25_julio - max_25_historico) < 0.01 else "NO"}')

# 3. Entrenar modelo
print(f'\n🔧 PASO 3: Entrenar modelo')

# Usar solo los datos históricos para entrenar
X_train = df_historico[['PROG. DIARIA', 'PROG. SEMANAL']]
y_train = df_historico['EJECUTADO']

print(f'   📊 Datos de entrenamiento: {len(X_train)} registros')

# Configurar XGBoost
model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42
)

# Entrenar modelo
model.fit(X_train, y_train)

print(f'   ✅ Modelo entrenado')

# 4. Hacer predicciones en julio 2025
print(f'\n🔧 PASO 4: Hacer predicciones en julio 2025')

# Preparar datos para predicción
X_pred = df_julio[['PROG. DIARIA', 'PROG. SEMANAL']]

# Hacer predicciones
predicciones = model.predict(X_pred)
df_julio['PREDICCION'] = predicciones

print(f'   📊 Predicciones realizadas: {len(predicciones)}')

# 5. Encontrar el máximo entre 18:00-23:00
print(f'\n🔧 PASO 5: Encontrar máximo entre 18:00-23:00')

# Filtrar solo horario 18:00-23:00 en julio
horario_pico_julio_completo = (df_julio.index.hour >= 18) & (df_julio.index.hour <= 23)
julio_18_23 = df_julio[horario_pico_julio_completo]

print(f'   📊 Registros julio (18:00-23:00): {len(julio_18_23)}')

# Encontrar máximo predicho
max_predicho = julio_18_23['PREDICCION'].max()
fecha_max_predicho = julio_18_23.loc[julio_18_23['PREDICCION'].idxmax()].name

print(f'   🎯 Máximo predicho: {max_predicho:.2f} MW')
print(f'   📅 Fecha del máximo predicho: {fecha_max_predicho.strftime("%Y-%m-%d %H:%M")}')
print(f'   📊 Día del máximo predicho: {fecha_max_predicho.day}')

# 6. Comparar con el máximo real
print(f'\n🔧 PASO 6: Comparar con máximo real')

# Máximo real del día 25
max_real_25 = max_25_historico
print(f'   🎯 Máximo real del día 25: {max_real_25:.2f} MW')
print(f'   🎯 Máximo predicho: {max_predicho:.2f} MW')
print(f'   📅 Día máximo real: 25')
print(f'   📅 Día máximo predicho: {fecha_max_predicho.day}')
print(f'   ✅ ¿Predice el día 25?: {"SÍ" if fecha_max_predicho.day == 25 else "NO"}')

# Mostrar top 5 días con mayor predicción
print(f'\n🏆 TOP 5 DÍAS CON MAYOR PREDICCIÓN:')
maximos_diarios_pred = julio_18_23.groupby(julio_18_23.index.day)['PREDICCION'].max().sort_values(ascending=False)
for i, (dia, prediccion) in enumerate(maximos_diarios_pred.head(5).items()):
    es_maximo = "🔥 MÁXIMO" if prediccion == max_predicho else ""
    print(f'   {i+1}. Día {int(dia):2d}: {prediccion:8.2f} MW {es_maximo}')

# Mostrar predicciones del día 25
print(f'\n📊 PREDICCIONES DEL DÍA 25 (18:00-23:00):')
dia_25_predicciones = julio_18_23[julio_18_23.index.day == 25]
for _, row in dia_25_predicciones.iterrows():
    hora = row.name.strftime("%H:%M")
    prediccion = row['PREDICCION']
    ejecutado = row['EJECUTADO']
    es_maximo = "🔥" if prediccion == max_predicho else "  "
    print(f'   {es_maximo} {hora}: Pred={prediccion:8.2f} MW, Real={ejecutado:8.2f} MW') 