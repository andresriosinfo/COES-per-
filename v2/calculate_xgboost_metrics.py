import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def calculate_xgboost_metrics():
    """Calcular métricas de regresión con XGBoost"""
    print("📊 CÁLCULO DE MÉTRICAS CON XGBOOST")
    print("=" * 50)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Preparar datos de entrenamiento y prueba
    current_date = datetime(2025, 7, 1).date()
    
    # Datos históricos para entrenamiento (últimos 60 días antes del 1 de julio)
    train_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] < current_date) &
        (pipeline.df['FECHA_DATE'] >= current_date - timedelta(days=60)) &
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
    
    print(f"📊 Datos de entrenamiento: {len(train_data)} registros")
    print(f"📊 Datos de prueba: {len(test_data)} registros")
    
    if len(train_data) == 0 or len(test_data) == 0:
        print("❌ No hay suficientes datos para entrenar/probar")
        return
    
    # Entrenar modelo XGBoost
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    # Características para entrenamiento (mismas que Random Forest)
    feature_columns = ['HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO']
    X_train = train_data[feature_columns].values
    y_train = train_data['EJECUTADO'].values
    
    print(f"🔧 Entrenando XGBoost con {len(X_train)} muestras...")
    model.fit(X_train, y_train)
    print("✅ Entrenamiento completado")
    
    # Preparar datos de prueba
    X_test = test_data[feature_columns].values
    y_test = test_data['EJECUTADO'].values
    
    # Hacer predicciones
    y_pred = model.predict(X_test)
    
    # Calcular métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Métricas adicionales
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    max_error = np.max(np.abs(y_test - y_pred))
    
    print(f"\n📈 MÉTRICAS DE REGRESIÓN (XGBOOST):")
    print(f"   • MAE (Mean Absolute Error): {mae:.2f} MW")
    print(f"   • RMSE (Root Mean Square Error): {rmse:.2f} MW")
    print(f"   • R² (R-squared): {r2:.4f}")
    print(f"   • MAPE (Mean Absolute Percentage Error): {mape:.2f}%")
    print(f"   • Max Error: {max_error:.2f} MW")
    
    # Análisis por día
    print(f"\n📅 ANÁLISIS POR DÍA (XGBOOST):")
    test_data['PREDICTED'] = y_pred
    test_data['ERROR'] = np.abs(test_data['EJECUTADO'] - test_data['PREDICTED'])
    
    daily_stats = test_data.groupby('FECHA_DATE').agg({
        'EJECUTADO': ['max', 'mean'],
        'PREDICTED': ['max', 'mean'],
        'ERROR': ['mean', 'max']
    }).round(2)
    
    print("   Día | EJECUTADO_MAX | PREDICTED_MAX | ERROR_MEAN | ERROR_MAX")
    print("   ----|---------------|---------------|------------|----------")
    
    for day in range(1, 32):
        date = datetime(2025, 7, day).date()
        if date in daily_stats.index:
            row = daily_stats.loc[date]
            ejecutado_max = row[('EJECUTADO', 'max')]
            predicted_max = row[('PREDICTED', 'max')]
            error_mean = row[('ERROR', 'mean')]
            error_max = row[('ERROR', 'max')]
            
            print(f"   {day:2d}  | {ejecutado_max:8.2f} MW  | {predicted_max:8.2f} MW  | {error_mean:6.2f} MW | {error_max:6.2f} MW")
    
    # Encontrar el día con máximo real vs predicho
    daily_maxes_real = test_data.groupby('FECHA_DATE')['EJECUTADO'].max()
    daily_maxes_pred = test_data.groupby('FECHA_DATE')['PREDICTED'].max()
    
    max_day_real = daily_maxes_real.idxmax()
    max_day_pred = daily_maxes_pred.idxmax()
    
    print(f"\n🎯 COMPARACIÓN DE MÁXIMOS (XGBOOST):")
    print(f"   • Día máximo REAL: {max_day_real.day}")
    print(f"   • Día máximo PREDICHO: {max_day_pred.day}")
    print(f"   • Valor máximo REAL: {daily_maxes_real.max():.2f} MW")
    print(f"   • Valor máximo PREDICHO: {daily_maxes_pred.max():.2f} MW")
    
    if max_day_real.day == max_day_pred.day:
        print(f"   ✅ CORRECTO: Predice el día correcto")
    else:
        print(f"   ❌ INCORRECTO: Predice día {max_day_pred.day} en lugar de {max_day_real.day}")
    
    # Análisis de residuos
    residuals = y_test - y_pred
    print(f"\n📊 ANÁLISIS DE RESIDUOS (XGBOOST):")
    print(f"   • Media de residuos: {np.mean(residuals):.2f} MW")
    print(f"   • Desviación estándar: {np.std(residuals):.2f} MW")
    print(f"   • Residuos positivos: {(residuals > 0).sum()}")
    print(f"   • Residuos negativos: {(residuals < 0).sum()}")
    
    # Comparación con Random Forest
    print(f"\n🔄 COMPARACIÓN CON RANDOM FOREST:")
    print(f"   • XGBoost R²: {r2:.4f}")
    print(f"   • XGBoost MAE: {mae:.2f} MW")
    print(f"   • XGBoost RMSE: {rmse:.2f} MW")
    
    if r2 > 0.5619:  # R² del Random Forest
        print(f"   ✅ XGBoost MEJOR que Random Forest en R²")
    else:
        print(f"   ❌ XGBoost PEOR que Random Forest en R²")
    
    if mae < 127.07:  # MAE del Random Forest
        print(f"   ✅ XGBoost MEJOR que Random Forest en MAE")
    else:
        print(f"   ❌ XGBoost PEOR que Random Forest en MAE")
    
    print(f"\n🎉 ANÁLISIS XGBOOST COMPLETADO")
    print("=" * 30)

if __name__ == "__main__":
    calculate_xgboost_metrics()


