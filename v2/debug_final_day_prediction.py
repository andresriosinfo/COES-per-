import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def debug_final_day_prediction():
    """Debuggear por qué el día 31 no predice el día 25"""
    print("🔍 DEBUG: ¿Por qué el día 31 no predice el día 25?")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Obtener datos de temperatura
    try:
        LAT = -12.0464
        LON = -77.0428
        url = f"https://archive-api.open-meteo.com/v1/era5?latitude={LAT}&longitude={LON}&start_date=2025-07-01&end_date=2025-07-31&hourly=temperature_2m,relative_humidity_2m,surface_pressure"
        response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            times = data['hourly']['time']
            temperatures = data['hourly']['temperature_2m']
            humidity = data['hourly'].get('relative_humidity_2m', [80] * len(times))
            pressure = data['hourly'].get('surface_pressure', [1013] * len(times))
            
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
        else:
            weather_df = None
    except:
        weather_df = None
    
    # Combinar datos
    if weather_df is not None:
        df_combined = pipeline.df.merge(
            weather_df[['FECHA_DATE', 'HORA', 'TEMPERATURA', 'HUMEDAD', 'PRESION']],
            on=['FECHA_DATE', 'HORA'],
            how='left'
        )
    else:
        df_combined = pipeline.df.copy()
        df_combined['TEMPERATURA'] = 16.2
        df_combined['HUMEDAD'] = 80
        df_combined['PRESION'] = 1013
    
    # Características
    features = [
        'PROG_DIARIA', 'PROG_SEMANAL',
        'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO',
        'TEMPERATURA', 'HUMEDAD', 'PRESION'
    ]
    
    # Simular día 31 (final del mes)
    current_date = datetime(2025, 7, 31).date()
    
    print(f"\n📅 SIMULANDO DÍA 31 DE JULIO:")
    print(f"   Fecha actual: {current_date}")
    
    # Datos de entrenamiento (hasta el día 30)
    train_data = df_combined[
        (df_combined['FECHA_DATE'] < current_date) &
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
    
    # Verificar datos del día 25 en entrenamiento
    day_25_train = train_data[train_data['FECHA_DATE'] == datetime(2025, 7, 25).date()]
    print(f"\n📅 DATOS DEL DÍA 25 EN ENTRENAMIENTO:")
    print(f"   Registros: {len(day_25_train)}")
    if len(day_25_train) > 0:
        print(f"   PROG_DIARIA: {day_25_train['PROG_DIARIA'].iloc[0]:.2f} MW")
        print(f"   EJECUTADO máximo: {day_25_train['EJECUTADO'].max():.2f} MW")
        print(f"   EJECUTADO promedio: {day_25_train['EJECUTADO'].mean():.2f} MW")
        print(f"   TEMPERATURA promedio: {day_25_train['TEMPERATURA'].mean():.1f}°C")
    
    # Verificar datos del día 11 en entrenamiento
    day_11_train = train_data[train_data['FECHA_DATE'] == datetime(2025, 7, 11).date()]
    print(f"\n📅 DATOS DEL DÍA 11 EN ENTRENAMIENTO:")
    print(f"   Registros: {len(day_11_train)}")
    if len(day_11_train) > 0:
        print(f"   PROG_DIARIA: {day_11_train['PROG_DIARIA'].iloc[0]:.2f} MW")
        print(f"   EJECUTADO máximo: {day_11_train['EJECUTADO'].max():.2f} MW")
        print(f"   EJECUTADO promedio: {day_11_train['EJECUTADO'].mean():.2f} MW")
        print(f"   TEMPERATURA promedio: {day_11_train['TEMPERATURA'].mean():.1f}°C")
    
    # Verificar que no hay NaN
    for feature in features:
        if feature in train_data.columns:
            nan_count = train_data[feature].isna().sum()
            if nan_count > 0:
                print(f"⚠️ {feature}: {nan_count} valores NaN")
                train_data[feature] = train_data[feature].fillna(train_data[feature].mean())
                test_data[feature] = test_data[feature].fillna(test_data[feature].mean())
    
    # Preparar datos
    X_train = train_data[features].values
    y_train = train_data['EJECUTADO'].values
    X_test = test_data[features].values
    y_test = test_data['EJECUTADO'].values
    
    # Entrenar modelo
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
    
    # Análisis por día
    test_data['PREDICTED'] = y_pred
    daily_maxes_real = test_data.groupby('FECHA_DATE')['EJECUTADO'].max()
    daily_maxes_pred = test_data.groupby('FECHA_DATE')['PREDICTED'].max()
    
    max_day_real = daily_maxes_real.idxmax()
    max_day_pred = daily_maxes_pred.idxmax()
    
    print(f"\n🎯 RESULTADOS:")
    print(f"   • Día máximo REAL: {max_day_real.day}")
    print(f"   • Día máximo PREDICHO: {max_day_pred.day}")
    print(f"   • Valor máximo REAL: {daily_maxes_real.max():.2f} MW")
    print(f"   • Valor máximo PREDICHO: {daily_maxes_pred.max():.2f} MW")
    
    # Verificar valores específicos
    day_25_pred = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
    day_11_pred = daily_maxes_pred.get(datetime(2025, 7, 11).date(), 0)
    
    print(f"\n📊 VALORES ESPECÍFICOS:")
    print(f"   • Día 25 predicho: {day_25_pred:.2f} MW")
    print(f"   • Día 11 predicho: {day_11_pred:.2f} MW")
    print(f"   • Diferencia: {day_11_pred - day_25_pred:.2f} MW")
    
    # Verificar valores de programación
    prog_values = test_data.groupby('FECHA_DATE')['PROG_DIARIA'].first()
    print(f"\n📈 VALORES DE PROGRAMACIÓN:")
    print(f"   • PROG_DIARIA día 25: {prog_values[datetime(2025, 7, 25).date()]:.2f} MW")
    print(f"   • PROG_DIARIA día 11: {prog_values[datetime(2025, 7, 11).date()]:.2f} MW")
    print(f"   • Diferencia: {prog_values[datetime(2025, 7, 11).date()] - prog_values[datetime(2025, 7, 25).date()]:.2f} MW")
    
    # Verificar valores de temperatura
    temp_values = test_data.groupby('FECHA_DATE')['TEMPERATURA'].mean()
    print(f"\n🌡️ VALORES DE TEMPERATURA:")
    print(f"   • TEMPERATURA día 25: {temp_values[datetime(2025, 7, 25).date()]:.1f}°C")
    print(f"   • TEMPERATURA día 11: {temp_values[datetime(2025, 7, 11).date()]:.1f}°C")
    print(f"   • Diferencia: {temp_values[datetime(2025, 7, 11).date()] - temp_values[datetime(2025, 7, 25).date()]:.1f}°C")
    
    # Importancia de características
    print(f"\n🔍 IMPORTANCIA DE CARACTERÍSTICAS:")
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for _, row in feature_importance.iterrows():
        print(f"   • {row['feature']}: {row['importance']:.4f} ({row['importance']*100:.2f}%)")
    
    # Top 10 días predichos
    print(f"\n🔥 TOP 10 DÍAS PREDICHOS:")
    top_days = daily_maxes_pred.sort_values(ascending=False).head(10)
    for i, (date, value) in enumerate(top_days.items(), 1):
        day_num = date.day
        real_value = daily_maxes_real[date]
        diff = value - real_value
        print(f"   {i:2d}. Día {day_num:2d}: {value:.2f} MW (real: {real_value:.2f} MW, diff: {diff:+.2f} MW)")
    
    print(f"\n🎉 DEBUG COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    debug_final_day_prediction()


