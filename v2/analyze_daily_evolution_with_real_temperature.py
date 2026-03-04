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
    # Coordenadas de Lima, Perú
    LAT = -12.0464
    LON = -77.0428
    
    # Fechas de julio 2025
    start_date = "2025-07-01"
    end_date = "2025-07-31"
    
    # URL de la API de Open-Meteo
    url = f"https://archive-api.open-meteo.com/v1/era5?latitude={LAT}&longitude={LON}&start_date={start_date}&end_date={end_date}&hourly=temperature_2m,relative_humidity_2m,surface_pressure"
    
    try:
        response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            
            # Extraer datos
            times = data['hourly']['time']
            temperatures = data['hourly']['temperature_2m']
            humidity = data['hourly'].get('relative_humidity_2m', [80] * len(times))
            pressure = data['hourly'].get('surface_pressure', [1013] * len(times))
            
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
            return weather_df
            
        else:
            return None
            
    except Exception as e:
        return None

def analyze_daily_evolution_with_real_temperature():
    """Analizar evolución día a día con temperatura real de Lima, Perú"""
    print("🌲 EVOLUCIÓN DÍA A DÍA - RANDOM FOREST CON TEMPERATURA REAL")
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
    else:
        print(f"✅ Datos de temperatura reales obtenidos: {len(weather_df)} registros")
    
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
    
    # Análisis día a día
    results = []
    
    for day in range(1, 32):  # 1 al 31 de julio
        current_date = datetime(2025, 7, day).date()
        
        print(f"\n📅 DÍA {day} DE JULIO:")
        print(f"   Fecha actual: {current_date}")
        
        # Datos históricos para entrenamiento (hasta el día anterior)
        train_data = df_combined[
            (df_combined['FECHA_DATE'] < current_date) &
            (df_combined['HORA'] >= 18) &
            (df_combined['HORA'] <= 23)
        ].copy()
        
        # Datos de julio para prueba
        test_data = df_combined[
            (df_combined['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
            (df_combined['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
            (df_combined['HORA'] >= 18) &
            (df_combined['HORA'] <= 23)
        ].copy()
        
        if len(train_data) == 0:
            print(f"   ❌ No hay datos de entrenamiento")
            continue
        
        # Verificar que no hay NaN en las características
        for feature in features:
            if feature in train_data.columns:
                nan_count = train_data[feature].isna().sum()
                if nan_count > 0:
                    train_data[feature] = train_data[feature].fillna(train_data[feature].mean())
                    test_data[feature] = test_data[feature].fillna(test_data[feature].mean())
        
        # Preparar datos
        X_train = train_data[features].values
        y_train = train_data['EJECUTADO'].values
        X_test = test_data[features].values
        y_test = test_data['EJECUTADO'].values
        
        # Entrenar Random Forest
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
        
        # Análisis por día
        test_data['PREDICTED'] = y_pred
        daily_maxes_real = test_data.groupby('FECHA_DATE')['EJECUTADO'].max()
        daily_maxes_pred = test_data.groupby('FECHA_DATE')['PREDICTED'].max()
        
        max_day_real = daily_maxes_real.idxmax()
        max_day_pred = daily_maxes_pred.idxmax()
        
        # Verificar si predice el día 25
        day_25_pred_value = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
        is_day_25_max = (max_day_pred.day == 25)
        
        # Calcular días de anticipación
        days_ahead = 25 - day if day < 25 else 0
        
        # Guardar resultados
        results.append({
            'day': day,
            'current_date': current_date,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'max_day_real': max_day_real.day,
            'max_day_pred': max_day_pred.day,
            'max_value_real': daily_maxes_real.max(),
            'max_value_pred': daily_maxes_pred.max(),
            'day_25_value': day_25_pred_value,
            'is_day_25_max': is_day_25_max,
            'correct_prediction': max_day_real.day == max_day_pred.day,
            'days_ahead': days_ahead,
            'train_samples': len(train_data),
            'test_samples': len(test_data)
        })
        
        print(f"   📊 Entrenamiento: {len(train_data)} registros")
        print(f"   📈 R²: {r2:.4f}")
        print(f"   📈 MAE: {mae:.2f} MW")
        print(f"   🎯 Día máximo REAL: {max_day_real.day}")
        print(f"   🎯 Día máximo PREDICHO: {max_day_pred.day}")
        print(f"   📅 Valor día 25: {day_25_pred_value:.2f} MW")
        print(f"   ⏰ Días de anticipación: {days_ahead}")
        
        if is_day_25_max:
            print(f"   ✅ PREDICE EL DÍA 25 COMO MÁXIMO")
            if days_ahead >= 7:
                print(f"   🎉 ¡PREDICCIÓN CON MÁS DE UNA SEMANA DE ANTICIPACIÓN!")
        else:
            print(f"   ❌ NO predice el día 25 como máximo")
    
    # Análisis de evolución
    print(f"\n📊 ANÁLISIS DE EVOLUCIÓN:")
    print("=" * 70)
    
    df_results = pd.DataFrame(results)
    
    # Días con predicción correcta del día 25
    days_predicting_25 = df_results[df_results['is_day_25_max']]['day'].tolist()
    print(f"✅ Días que predicen el 25 como máximo: {len(days_predicting_25)}/31")
    print(f"   Días: {days_predicting_25}")
    
    # Días que NO predicen el 25
    days_not_predicting_25 = df_results[~df_results['is_day_25_max']]['day'].tolist()
    print(f"❌ Días que NO predicen el 25: {len(days_not_predicting_25)}/31")
    print(f"   Días: {days_not_predicting_25}")
    
    # Días con predicción correcta del día real
    correct_days = df_results[df_results['correct_prediction']]['day'].tolist()
    print(f"\n🎯 Días con predicción correcta del día real: {len(correct_days)}/31")
    print(f"   Días: {correct_days}")
    
    # Análisis de anticipación
    print(f"\n⏰ ANÁLISIS DE ANTICIPACIÓN:")
    early_predictions = df_results[df_results['is_day_25_max'] & (df_results['days_ahead'] >= 7)]
    if len(early_predictions) > 0:
        print(f"   🎉 Días con predicción correcta Y más de una semana de anticipación:")
        for _, row in early_predictions.iterrows():
            print(f"   • Día {row['day']}: {row['days_ahead']} días de anticipación")
    else:
        print(f"   ❌ No hay predicciones correctas con más de una semana de anticipación")
    
    # Evolución de métricas
    print(f"\n📈 EVOLUCIÓN DE MÉTRICAS:")
    print(f"   • R² promedio: {df_results['r2'].mean():.4f}")
    print(f"   • R² mínimo: {df_results['r2'].min():.4f}")
    print(f"   • R² máximo: {df_results['r2'].max():.4f}")
    print(f"   • MAE promedio: {df_results['mae'].mean():.2f} MW")
    print(f"   • MAE mínimo: {df_results['mae'].min():.2f} MW")
    print(f"   • MAE máximo: {df_results['mae'].max():.2f} MW")
    
    # Análisis de días predichos
    print(f"\n🎯 ANÁLISIS DE DÍAS PREDICHOS:")
    predicted_days = df_results['max_day_pred'].value_counts()
    print(f"   Días más predichos:")
    for day, count in predicted_days.head(5).items():
        print(f"   • Día {day}: {count} veces")
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • Modelo sin temperatura: 0/31 días correctos")
    print(f"   • Modelo con temperatura: {len(correct_days)}/31 días correctos")
    
    if len(correct_days) > 0:
        print(f"   ✅ MEJOR que el modelo sin temperatura")
    else:
        print(f"   ❌ IGUAL que el modelo sin temperatura")
    
    # Análisis de evolución del día 25
    print(f"\n📅 EVOLUCIÓN DEL DÍA 25:")
    day_25_values = df_results['day_25_value'].tolist()
    print(f"   • Valor promedio predicho para día 25: {np.mean(day_25_values):.2f} MW")
    print(f"   • Valor mínimo predicho para día 25: {np.min(day_25_values):.2f} MW")
    print(f"   • Valor máximo predicho para día 25: {np.max(day_25_values):.2f} MW")
    print(f"   • Valor real del día 25: 7659.37 MW")
    
    # Guardar resultados
    df_results.to_csv('evolucion_random_forest_temperatura_real.csv', index=False)
    print(f"\n💾 Resultados guardados en: evolucion_random_forest_temperatura_real.csv")
    
    print(f"\n🎉 ANÁLISIS DE EVOLUCIÓN COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    analyze_daily_evolution_with_real_temperature()


