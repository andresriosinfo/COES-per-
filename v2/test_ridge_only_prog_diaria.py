import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_ridge_only_prog_diaria():
    """Probar Ridge Regression con SOLO programación diaria"""
    print("🎯 PRUEBA RIDGE REGRESSION - SOLO PROGRAMACIÓN DIARIA")
    print("=" * 60)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # SOLO programación diaria
    feature = ['PROG_DIARIA']
    
    print(f"🔧 Variable única: {feature[0]}")
    print(f"🎯 Solo programación diaria")
    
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
    
    # Preparar datos
    X_train = train_data[feature].values
    y_train = train_data['EJECUTADO'].values
    X_test = test_data[feature].values
    y_test = test_data['EJECUTADO'].values
    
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
    
    print(f"\n📈 MÉTRICAS CON SOLO PROGRAMACIÓN DIARIA:")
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
    
    # Top 10 días predichos
    daily_maxes_pred_sorted = daily_maxes_pred.sort_values(ascending=False)
    print(f"\n🔥 TOP 10 DÍAS PREDICHOS:")
    for i, (date, value) in enumerate(daily_maxes_pred_sorted.head(10).items(), 1):
        print(f"   {i:2d}. Día {date.day}: {value:.2f} MW")
    
    # Análisis del coeficiente
    print(f"\n🔍 ANÁLISIS DEL COEFICIENTE:")
    coefficient = model.coef_[0]
    intercept = model.intercept_
    
    print(f"   • Coeficiente PROG_DIARIA: {coefficient:.4f}")
    print(f"   • Intercepto: {intercept:.4f}")
    print(f"   • Ecuación: EJECUTADO = {intercept:.2f} + {coefficient:.4f} * PROG_DIARIA")
    
    # Análisis específico del día 25
    day_25_pred_value = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
    day_25_real_value = daily_maxes_real.get(datetime(2025, 7, 25).date(), 0)
    
    print(f"\n📅 ANÁLISIS DEL DÍA 25:")
    print(f"   • Valor predicho del día 25: {day_25_pred_value:.2f} MW")
    print(f"   • Valor real del día 25: {day_25_real_value:.2f} MW")
    print(f"   • Diferencia: {day_25_pred_value - day_25_real_value:+.2f} MW")
    
    # Análisis del día más predicho
    most_predicted_day = daily_maxes_pred_sorted.index[0]
    most_predicted_value = daily_maxes_pred_sorted.iloc[0]
    
    print(f"\n🔍 ANÁLISIS DEL DÍA MÁS PREDICHO ({most_predicted_day.day}):")
    day_data = test_data[test_data['FECHA_DATE'] == most_predicted_day]
    print(f"   • PROG_DIARIA promedio: {day_data['PROG_DIARIA'].mean():.2f} MW")
    print(f"   • EJECUTADO máximo: {day_data['EJECUTADO'].max():.2f} MW")
    print(f"   • Valor predicho: {most_predicted_value:.2f} MW")
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • Modelo anterior (con programación): R² = 0.8031, MAE = 93.13 MW")
    print(f"   • Modelo solo PROG_DIARIA: R² = {r2:.4f}, MAE = {mae:.2f} MW")
    
    if r2 > 0.8031:
        print(f"   ✅ MEJOR que el modelo anterior en R²")
    else:
        print(f"   ❌ PEOR que el modelo anterior en R²")
    
    if mae < 93.13:
        print(f"   ✅ MEJOR que el modelo anterior en MAE")
    else:
        print(f"   ❌ PEOR que el modelo anterior en MAE")
    
    # Análisis de correlación
    correlation = test_data['PROG_DIARIA'].corr(test_data['EJECUTADO'])
    print(f"\n📈 CORRELACIÓN:")
    print(f"   • PROG_DIARIA vs EJECUTADO: {correlation:.4f}")
    
    print(f"\n🎉 PRUEBA CON SOLO PROGRAMACIÓN DIARIA COMPLETADA")
    print("=" * 60)

if __name__ == "__main__":
    test_ridge_only_prog_diaria()


