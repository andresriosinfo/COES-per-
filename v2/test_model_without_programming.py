import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def create_temporal_features(df):
    """Crear características temporales sin programación"""
    df = df.copy()
    
    # Características cíclicas básicas
    df['HORA_SIN'] = np.sin(2 * np.pi * df['HORA'] / 24)
    df['HORA_COS'] = np.cos(2 * np.pi * df['HORA'] / 24)
    df['DIA_SEMANA_SIN'] = np.sin(2 * np.pi * df['DIA_SEMANA'] / 7)
    df['DIA_SEMANA_COS'] = np.cos(2 * np.pi * df['DIA_SEMANA'] / 7)
    df['DIA_NUM_SIN'] = np.sin(2 * np.pi * df['DIA_NUM'] / 31)
    df['DIA_NUM_COS'] = np.cos(2 * np.pi * df['DIA_NUM'] / 31)
    df['MES_SIN'] = np.sin(2 * np.pi * df['MES'] / 12)
    df['MES_COS'] = np.cos(2 * np.pi * df['MES'] / 12)
    
    # Segundo armónico para hora
    df['HORA_SIN_2'] = np.sin(4 * np.pi * df['HORA'] / 24)
    df['HORA_COS_2'] = np.cos(4 * np.pi * df['HORA'] / 24)
    
    # Características binarias
    df['ES_FIN_SEMANA'] = ((df['DIA_SEMANA'] == 5) | (df['DIA_SEMANA'] == 6)).astype(int)
    df['ES_LUNES'] = (df['DIA_SEMANA'] == 0).astype(int)
    df['ES_VIERNES'] = (df['DIA_SEMANA'] == 4).astype(int)
    df['ES_HORARIO_PICO'] = ((df['HORA'] >= 18) & (df['HORA'] <= 23)).astype(int)
    
    # Características de día del año
    df['DIA_AÑO_SIN'] = np.sin(2 * np.pi * df['DIA_AÑO'] / 365)
    df['DIA_AÑO_COS'] = np.cos(2 * np.pi * df['DIA_AÑO'] / 365)
    
    return df

def test_model_without_programming():
    """Probar modelo sin programación"""
    print("🚫 PRUEBA SIN PROGRAMACIÓN - SOLO CARACTERÍSTICAS TEMPORALES")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Variables temporales (SIN programación)
    temporal_features = [
        'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO',
        'HORA_SIN', 'HORA_COS', 'HORA_SIN_2', 'HORA_COS_2',
        'DIA_SEMANA_SIN', 'DIA_SEMANA_COS',
        'DIA_NUM_SIN', 'DIA_NUM_COS',
        'MES_SIN', 'MES_COS',
        'ES_FIN_SEMANA', 'ES_LUNES', 'ES_VIERNES', 'ES_HORARIO_PICO',
        'DIA_AÑO_SIN', 'DIA_AÑO_COS'
    ]
    
    print(f"🔧 Características temporales: {len(temporal_features)}")
    print(f"🚫 SIN programación diaria ni semanal")
    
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
    
    # Crear características temporales
    print("🕒 Creando características temporales...")
    train_data_temporal = create_temporal_features(train_data)
    test_data_temporal = create_temporal_features(test_data)
    
    # Preparar datos
    X_train = train_data_temporal[temporal_features].values
    y_train = train_data_temporal['EJECUTADO'].values
    X_test = test_data_temporal[temporal_features].values
    y_test = test_data_temporal['EJECUTADO'].values
    
    print(f"📊 Características: {X_train.shape}")
    
    # Normalizar características
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Entrenar Ridge Regression
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Predecir
    y_pred = model.predict(X_test_scaled)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📈 MÉTRICAS SIN PROGRAMACIÓN:")
    print(f"   • MAE: {mae:.2f} MW")
    print(f"   • RMSE: {rmse:.2f} MW")
    print(f"   • R²: {r2:.4f}")
    
    # Análisis por día
    test_data_temporal['PREDICTED'] = y_pred
    daily_maxes_real = test_data_temporal.groupby('FECHA_DATE')['EJECUTADO'].max()
    daily_maxes_pred = test_data_temporal.groupby('FECHA_DATE')['PREDICTED'].max()
    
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
    
    # Top 10 días predichos
    daily_maxes_pred_sorted = daily_maxes_pred.sort_values(ascending=False)
    print(f"\n🔥 TOP 10 DÍAS PREDICHOS:")
    for i, (date, value) in enumerate(daily_maxes_pred_sorted.head(10).items(), 1):
        print(f"   {i:2d}. Día {date.day}: {value:.2f} MW")
    
    # Análisis de coeficientes del modelo
    print(f"\n🔍 ANÁLISIS DE COEFICIENTES DEL MODELO:")
    feature_names = temporal_features
    coefficients = model.coef_
    
    print(f"   Coeficientes más importantes:")
    coef_sorted = sorted(zip(feature_names, coefficients), key=lambda x: abs(x[1]), reverse=True)
    
    for i, (name, coef) in enumerate(coef_sorted[:15], 1):
        print(f"   {i:2d}. {name:20s}: {coef:+.4f}")
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • Modelo anterior (con programación): R² = 0.8031, MAE = 93.13 MW")
    print(f"   • Modelo sin programación: R² = {r2:.4f}, MAE = {mae:.2f} MW")
    
    if r2 > 0.8031:
        print(f"   ✅ MEJOR que el modelo anterior en R²")
    else:
        print(f"   ❌ PEOR que el modelo anterior en R²")
    
    if mae < 93.13:
        print(f"   ✅ MEJOR que el modelo anterior en MAE")
    else:
        print(f"   ❌ PEOR que el modelo anterior en MAE")
    
    # Análisis específico del día 25
    day_25_pred_value = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
    print(f"\n📅 ANÁLISIS DEL DÍA 25:")
    print(f"   • Valor predicho del día 25: {day_25_pred_value:.2f} MW")
    print(f"   • Valor real del día 25: {daily_maxes_real.get(datetime(2025, 7, 25).date(), 0):.2f} MW")
    print(f"   • Diferencia: {day_25_pred_value - daily_maxes_real.get(datetime(2025, 7, 25).date(), 0):+.2f} MW")
    
    print(f"\n🎉 PRUEBA SIN PROGRAMACIÓN COMPLETADA")
    print("=" * 70)

if __name__ == "__main__":
    test_model_without_programming()


