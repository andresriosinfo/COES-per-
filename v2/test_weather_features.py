import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def get_weather_data():
    """Obtener datos meteorológicos para Perú"""
    print("🌡️ OBTENIENDO DATOS METEOROLÓGICOS")
    print("=" * 50)
    
    # Usar OpenWeatherMap API (gratuita con límites)
    # Lima, Perú como referencia principal
    API_KEY = "demo_key"  # En producción usar una clave real
    CITY = "Lima"
    COUNTRY_CODE = "PE"
    
    # URL para datos históricos (requiere suscripción paga)
    # Por ahora usaremos datos simulados basados en patrones típicos de Lima
    
    print("📊 Generando datos meteorológicos simulados para Perú...")
    
    # Patrones típicos de temperatura en Lima, Perú
    # Enero: 22-28°C, Febrero: 22-28°C, Marzo: 21-27°C, Abril: 19-25°C
    # Mayo: 17-23°C, Junio: 15-21°C, Julio: 15-21°C, Agosto: 15-21°C
    # Septiembre: 16-22°C, Octubre: 17-23°C, Noviembre: 18-24°C, Diciembre: 20-26°C
    
    weather_data = {}
    
    # Generar datos para cada mes
    for month in range(1, 13):
        if month in [6, 7, 8]:  # Invierno en Perú (junio-agosto)
            base_temp = 18  # Temperatura base en invierno
            temp_range = 6  # Rango de temperatura
            is_winter = 1
        else:  # Otras estaciones
            base_temp = 24  # Temperatura base en otras estaciones
            temp_range = 8  # Rango de temperatura
            is_winter = 0
        
        # Generar temperaturas para cada hora del día
        for hour in range(24):
            # Patrón típico: más frío en la madrugada, más cálido en la tarde
            if hour in range(0, 6):  # Madrugada
                temp_factor = 0.7
            elif hour in range(6, 12):  # Mañana
                temp_factor = 0.9
            elif hour in range(12, 18):  # Tarde
                temp_factor = 1.1
            else:  # Noche
                temp_factor = 0.8
            
            temperature = base_temp + (temp_factor - 1) * temp_range
            
            # Agregar variabilidad aleatoria
            temperature += np.random.normal(0, 1)
            
            weather_data[(month, hour)] = {
                'temperature': round(temperature, 1),
                'is_winter': is_winter
            }
    
    print("✅ Datos meteorológicos generados")
    return weather_data

def test_weather_features():
    """Probar Random Forest con características meteorológicas"""
    print("🌡️ PRUEBA CON CARACTERÍSTICAS METEOROLÓGICAS")
    print("=" * 60)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Obtener datos meteorológicos
    weather_data = get_weather_data()
    
    # Preparar datos
    current_date = datetime(2025, 7, 1).date()
    
    # Datos históricos para entrenamiento
    train_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] < current_date) &
        (pipeline.df['FECHA_DATE'] >= current_date - timedelta(days=30)) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    # Datos de julio para prueba
    test_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"📊 Entrenamiento: {len(train_data)} registros")
    print(f"📊 Prueba: {len(test_data)} registros")
    
    if len(train_data) == 0 or len(test_data) == 0:
        print("❌ No hay datos suficientes")
        return
    
    def add_weather_features(df):
        """Agregar características meteorológicas"""
        df = df.copy()
        
        # Agregar temperatura y variable de invierno
        temperatures = []
        winter_flags = []
        
        for _, row in df.iterrows():
            month = row['MES']
            hour = row['HORA']
            
            if (month, hour) in weather_data:
                temp = weather_data[(month, hour)]['temperature']
                winter = weather_data[(month, hour)]['is_winter']
            else:
                # Valores por defecto si no hay datos
                temp = 22.0
                winter = 0
            
            temperatures.append(temp)
            winter_flags.append(winter)
        
        df['TEMPERATURA'] = temperatures
        df['ES_INVIERNO'] = winter_flags
        
        # Características derivadas de temperatura
        df['TEMP_ALTA'] = (df['TEMPERATURA'] > 25).astype(int)  # Temperatura alta
        df['TEMP_BAJA'] = (df['TEMPERATURA'] < 18).astype(int)  # Temperatura baja
        
        return df
    
    # Aplicar características meteorológicas
    print("🌡️ Agregando características meteorológicas...")
    train_data_weather = add_weather_features(train_data)
    test_data_weather = add_weather_features(test_data)
    
    # Variables base + características meteorológicas
    base_features = [
        'HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    weather_features = [
        'TEMPERATURA', 'ES_INVIERNO', 'TEMP_ALTA', 'TEMP_BAJA'
    ]
    
    all_features = base_features + weather_features
    
    print(f"🔧 Variables base: {len(base_features)}")
    print(f"🌡️ Características meteorológicas: {len(weather_features)}")
    print(f"🔧 Total variables: {len(all_features)}")
    
    # Preparar datos
    X_train = train_data_weather[all_features].values
    y_train = train_data_weather['EJECUTADO'].values
    X_test = test_data_weather[all_features].values
    y_test = test_data_weather['EJECUTADO'].values
    
    print(f"📊 Características: {X_train.shape}")
    
    # Entrenar Random Forest
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features=0.8,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    
    print("🌲 Entrenando Random Forest con características meteorológicas...")
    model.fit(X_train, y_train)
    print("✅ Entrenamiento completado")
    
    # Predecir
    y_pred = model.predict(X_test)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📈 MÉTRICAS CON CARACTERÍSTICAS METEOROLÓGICAS:")
    print(f"   • MAE: {mae:.2f} MW")
    print(f"   • RMSE: {rmse:.2f} MW")
    print(f"   • R²: {r2:.4f}")
    
    # Análisis por día
    test_data_weather['PREDICTED'] = y_pred
    daily_maxes_real = test_data_weather.groupby('FECHA_DATE')['EJECUTADO'].max()
    daily_maxes_pred = test_data_weather.groupby('FECHA_DATE')['PREDICTED'].max()
    
    max_day_real = daily_maxes_real.idxmax()
    max_day_pred = daily_maxes_pred.idxmax()
    
    print(f"\n🎯 MÁXIMOS:")
    print(f"   • Día máximo REAL: {max_day_real.day}")
    print(f"   • Día máximo PREDICHO: {max_day_pred.day}")
    print(f"   • Valor máximo REAL: {daily_maxes_real.max():.2f} MW")
    print(f"   • Valor máximo PREDICHO: {daily_maxes_pred.max():.2f} MW")
    
    if max_day_real.day == max_day_pred.day:
        print(f"   ✅ CORRECTO: Predice día {max_day_pred.day}")
    else:
        print(f"   ❌ INCORRECTO: Predice día {max_day_pred.day} en lugar de {max_day_real.day}")
    
    # Top 5 días predichos
    daily_maxes_pred_sorted = daily_maxes_pred.sort_values(ascending=False)
    print(f"\n🔥 TOP 5 DÍAS PREDICHOS:")
    for i, (date, value) in enumerate(daily_maxes_pred_sorted.head().items(), 1):
        print(f"   {i}. Día {date.day}: {value:.2f} MW")
    
    # Análisis de importancia de características
    feature_importance = model.feature_importances_
    feature_names = all_features
    
    print(f"\n📊 IMPORTANCIA DE CARACTERÍSTICAS (CON METEOROLÓGICAS):")
    importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
    
    for i, (name, importance) in enumerate(importance_sorted, 1):
        percentage = importance * 100
        print(f"   {i:2d}. {name:15s}: {importance:.4f} ({percentage:5.1f}%)")
    
    # Análisis de características meteorológicas
    print(f"\n🌡️ ANÁLISIS DE CARACTERÍSTICAS METEOROLÓGICAS:")
    
    # Importancia de características meteorológicas
    weather_importance = {name: importance for name, importance in importance_sorted if name in weather_features}
    
    for name, importance in weather_importance.items():
        percentage = importance * 100
        print(f"   • {name}: {importance:.4f} ({percentage:.1f}%)")
    
    # Estadísticas de temperatura
    temp_stats = test_data_weather.groupby('FECHA_DATE')['TEMPERATURA'].agg(['mean', 'min', 'max'])
    print(f"\n🌡️ ESTADÍSTICAS DE TEMPERATURA EN JULIO:")
    print(f"   • Temperatura promedio: {temp_stats['mean'].mean():.1f}°C")
    print(f"   • Temperatura mínima: {temp_stats['min'].min():.1f}°C")
    print(f"   • Temperatura máxima: {temp_stats['max'].max():.1f}°C")
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • R² anterior: 0.7759")
    print(f"   • R² con meteorología: {r2:.4f}")
    print(f"   • MAE anterior: 98.48 MW")
    print(f"   • MAE con meteorología: {mae:.2f} MW")
    
    if r2 > 0.7759:
        print(f"   ✅ MEJOR que el modelo anterior en R²")
    else:
        print(f"   ❌ PEOR que el modelo anterior en R²")
    
    if mae < 98.48:
        print(f"   ✅ MEJOR que el modelo anterior en MAE")
    else:
        print(f"   ❌ PEOR que el modelo anterior en MAE")
    
    print(f"\n🎉 PRUEBA CON CARACTERÍSTICAS METEOROLÓGICAS COMPLETADA")
    print("=" * 60)

if __name__ == "__main__":
    test_weather_features()


