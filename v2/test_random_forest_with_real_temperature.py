import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import time
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def get_real_weather_data_lima_peru():
    """Obtener datos de temperatura reales de Lima, Perú usando Open-Meteo API"""
    print("🌡️ OBTENIENDO DATOS DE TEMPERATURA REALES DE LIMA, PERÚ")
    print("=" * 70)
    
    # Coordenadas de Lima, Perú
    LAT = -12.0464
    LON = -77.0428
    
    # Fechas de julio 2025
    start_date = "2025-07-01"
    end_date = "2025-07-31"
    
    print(f"📅 Obteniendo datos desde {start_date} hasta {end_date}")
    print(f"📍 Coordenadas: {LAT}, {LON}")
    
    # URL de la API de Open-Meteo
    url = f"https://archive-api.open-meteo.com/v1/era5?latitude={LAT}&longitude={LON}&start_date={start_date}&end_date={end_date}&hourly=temperature_2m,relative_humidity_2m,surface_pressure"
    
    try:
        print("🔄 Haciendo petición a la API...")
        response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            
            # Extraer datos
            times = data['hourly']['time']
            temperatures = data['hourly']['temperature_2m']
            humidity = data['hourly'].get('relative_humidity_2m', [80] * len(times))
            pressure = data['hourly'].get('surface_pressure', [1013] * len(times))
            
            print(f"✅ Datos obtenidos: {len(times)} registros")
            
            # Crear DataFrame
            weather_data = []
            for i, time_str in enumerate(times):
                dt = datetime.fromisoformat(time_str.replace('Z', '+00:00'))
                weather_data.append({
                    'FECHA_DATE': dt.date(),
                    'HORA': dt.hour,
                    'TEMPERATURA': temperatures[i],
                    'HUMEDAD': humidity[i],
                    'PRESION': pressure[i]
                })
            
            weather_df = pd.DataFrame(weather_data)
            
            print(f"📊 Rango de temperaturas: {weather_df['TEMPERATURA'].min():.1f}°C - {weather_df['TEMPERATURA'].max():.1f}°C")
            print(f"📊 Temperatura promedio: {weather_df['TEMPERATURA'].mean():.1f}°C")
            print(f"📊 Humedad promedio: {weather_df['HUMEDAD'].mean():.1f}%")
            print(f"📊 Presión promedio: {weather_df['PRESION'].mean():.1f} hPa")
            
            # Guardar datos
            weather_df.to_csv('temperatura_real_lima_julio_2025.csv', index=False)
            print(f"💾 Datos guardados en: temperatura_real_lima_julio_2025.csv")
            
            return weather_df
            
        else:
            print(f"❌ Error en la API: {response.status_code}")
            print(f"📄 Respuesta: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Error obteniendo datos: {str(e)}")
        return None

def test_random_forest_with_real_temperature():
    """Probar Random Forest con temperatura real de Lima, Perú"""
    print("🌲 RANDOM FOREST CON TEMPERATURA REAL DE LIMA, PERÚ")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Obtener datos de temperatura reales
    weather_df = get_real_weather_data_lima_peru()
    
    if weather_df is None:
        print("🔄 Usando datos simulados...")
        
        # Crear datos simulados de temperatura
        weather_data = []
        for day in range(1, 32):
            current_date = datetime(2025, 7, day).date()
            for hour in range(24):
                # Temperatura simulada con variación realista
                base_temp = 16.2  # Temperatura base de Lima en julio
                daily_variation = np.sin(2 * np.pi * hour / 24) * 3  # Variación diaria
                random_variation = np.random.normal(0, 1.5)  # Variación aleatoria
                temp = base_temp + daily_variation + random_variation
                
                weather_data.append({
                    'FECHA_DATE': current_date,
                    'HORA': hour,
                    'TEMPERATURA': temp,
                    'HUMEDAD': 80 + np.random.normal(0, 10),
                    'PRESION': 1013 + np.random.normal(0, 5)
                })
        
        weather_df = pd.DataFrame(weather_data)
        print(f"✅ Datos simulados creados: {len(weather_df)} registros")
    
    # Combinar datos de demanda con temperatura
    df_combined = pipeline.df.merge(
        weather_df[['FECHA_DATE', 'HORA', 'TEMPERATURA', 'HUMEDAD', 'PRESION']],
        on=['FECHA_DATE', 'HORA'],
        how='left'
    )
    
    print(f"✅ Datos combinados: {len(df_combined)} registros")
    
    # Características incluyendo temperatura
    features = [
        'PROG_DIARIA', 'PROG_SEMANAL',
        'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO',
        'TEMPERATURA', 'HUMEDAD', 'PRESION'
    ]
    
    print(f"🔧 Características: {len(features)}")
    print(f"   {features}")
    
    # Datos históricos para entrenamiento (hasta el día 30)
    train_data = df_combined[
        (df_combined['FECHA_DATE'] < datetime(2025, 7, 31).date()) &
        (df_combined['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (df_combined['HORA'] >= 18) &
        (df_combined['HORA'] <= 23)
    ].copy()
    
    # Datos de prueba (todo julio)
    test_data = df_combined[
        (df_combined['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (df_combined['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
        (df_combined['HORA'] >= 18) &
        (df_combined['HORA'] <= 23)
    ].copy()
    
    print(f"📊 Datos de entrenamiento: {len(train_data)} registros")
    print(f"📊 Datos de prueba: {len(test_data)} registros")
    
    # Verificar que no hay NaN en las características
    for feature in features:
        if feature in train_data.columns:
            nan_count = train_data[feature].isna().sum()
            if nan_count > 0:
                print(f"⚠️ {feature}: {nan_count} valores NaN")
                # Rellenar NaN con la media
                train_data[feature] = train_data[feature].fillna(train_data[feature].mean())
                test_data[feature] = test_data[feature].fillna(test_data[feature].mean())
    
    # Preparar datos
    X_train = train_data[features].values
    y_train = train_data['EJECUTADO'].values
    X_test = test_data[features].values
    y_test = test_data['EJECUTADO'].values
    
    # Entrenar Random Forest
    print(f"\n🌲 Entrenando Random Forest...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Predecir
    y_pred = model.predict(X_test)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📈 MÉTRICAS:")
    print(f"   • MAE: {mae:.2f} MW")
    print(f"   • RMSE: {rmse:.2f} MW")
    print(f"   • R²: {r2:.4f}")
    
    # Análisis por día
    test_data['PREDICTED'] = y_pred
    daily_maxes_real = test_data.groupby('FECHA_DATE')['EJECUTADO'].max()
    daily_maxes_pred = test_data.groupby('FECHA_DATE')['PREDICTED'].max()
    
    max_day_real = daily_maxes_real.idxmax()
    max_day_pred = daily_maxes_pred.idxmax()
    
    print(f"\n🎯 MÁXIMOS:")
    print(f"   • Día máximo REAL: {max_day_real.day}")
    print(f"   • Día máximo PREDICHO: {max_day_pred.day}")
    print(f"   • Valor máximo REAL: {daily_maxes_real.max():.2f} MW")
    print(f"   • Valor máximo PREDICHO: {daily_maxes_pred.max():.2f} MW")
    
    # Verificar si predice el día 25
    day_25_pred_value = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
    is_day_25_max = (max_day_pred.day == 25)
    
    print(f"\n📅 ANÁLISIS DEL DÍA 25:")
    print(f"   • Valor predicho del día 25: {day_25_pred_value:.2f} MW")
    print(f"   • Valor real del día 25: {daily_maxes_real[datetime(2025, 7, 25).date()]:.2f} MW")
    print(f"   • Diferencia: {day_25_pred_value - daily_maxes_real[datetime(2025, 7, 25).date()]:.2f} MW")
    
    if is_day_25_max:
        print(f"   ✅ CORRECTO: Predice el día 25 como máximo")
    else:
        print(f"   ❌ INCORRECTO: Predice el día {max_day_pred.day} en lugar del 25")
    
    # Top 10 días predichos
    print(f"\n🔥 TOP 10 DÍAS PREDICHOS:")
    top_days = daily_maxes_pred.sort_values(ascending=False).head(10)
    for i, (date, value) in enumerate(top_days.items(), 1):
        day_num = date.day
        real_value = daily_maxes_real[date]
        diff = value - real_value
        print(f"   {i:2d}. Día {day_num:2d}: {value:.2f} MW (real: {real_value:.2f} MW, diff: {diff:+.2f} MW)")
    
    # Importancia de características
    print(f"\n🔍 IMPORTANCIA DE CARACTERÍSTICAS:")
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for _, row in feature_importance.iterrows():
        print(f"   • {row['feature']}: {row['importance']:.4f} ({row['importance']*100:.2f}%)")
    
    # Análisis de temperatura
    print(f"\n🌡️ ANÁLISIS DE TEMPERATURA:")
    temp_stats = test_data.groupby('FECHA_DATE')['TEMPERATURA'].agg(['min', 'max', 'mean'])
    print(f"   • Temperatura promedio del día 25: {temp_stats.loc[datetime(2025, 7, 25).date(), 'mean']:.1f}°C")
    print(f"   • Temperatura mínima del día 25: {temp_stats.loc[datetime(2025, 7, 25).date(), 'min']:.1f}°C")
    print(f"   • Temperatura máxima del día 25: {temp_stats.loc[datetime(2025, 7, 25).date(), 'max']:.1f}°C")
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • Modelo sin temperatura: R² = 0.8498, MAE = 84.58 MW")
    print(f"   • Modelo con temperatura: R² = {r2:.4f}, MAE = {mae:.2f} MW")
    
    if r2 > 0.8498:
        print(f"   ✅ MEJOR R² que el modelo sin temperatura")
    else:
        print(f"   ❌ PEOR R² que el modelo sin temperatura")
    
    if mae < 84.58:
        print(f"   ✅ MEJOR MAE que el modelo sin temperatura")
    else:
        print(f"   ❌ PEOR MAE que el modelo sin temperatura")
    
    if is_day_25_max:
        print(f"   ✅ MEJOR predicción del día correcto que el modelo sin temperatura")
    else:
        print(f"   ❌ MISMA predicción incorrecta que el modelo sin temperatura")
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    test_random_forest_with_real_temperature()


