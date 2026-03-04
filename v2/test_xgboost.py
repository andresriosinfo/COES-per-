import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_xgboost():
    """Probar XGBoost de manera simple"""
    print("🚀 PRUEBA CON XGBOOST")
    print("=" * 40)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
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
    
    # Entrenar XGBoost
    model = xgb.XGBRegressor(
        n_estimators=50,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    # Características
    feature_columns = ['HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO']
    X_train = train_data[feature_columns].values
    y_train = train_data['EJECUTADO'].values
    
    print("🔧 Entrenando XGBoost...")
    model.fit(X_train, y_train)
    print("✅ Entrenamiento completado")
    
    # Predecir
    X_test = test_data[feature_columns].values
    y_test = test_data['EJECUTADO'].values
    y_pred = model.predict(X_test)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📈 MÉTRICAS XGBOOST:")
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
    
    if max_day_real.day == max_day_pred.day:
        print(f"   ✅ CORRECTO: Predice día {max_day_pred.day}")
    else:
        print(f"   ❌ INCORRECTO: Predice día {max_day_pred.day} en lugar de {max_day_real.day}")
    
    # Top 5 días predichos
    daily_maxes_pred_sorted = daily_maxes_pred.sort_values(ascending=False)
    print(f"\n🔥 TOP 5 DÍAS PREDICHOS:")
    for i, (date, value) in enumerate(daily_maxes_pred_sorted.head().items(), 1):
        print(f"   {i}. Día {date.day}: {value:.2f} MW")
    
    print(f"\n🎉 PRUEBA XGBOOST COMPLETADA")

if __name__ == "__main__":
    test_xgboost()


