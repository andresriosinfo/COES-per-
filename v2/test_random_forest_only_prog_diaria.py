import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_random_forest_only_prog_diaria():
    """Probar Random Forest con solo programación diaria"""
    print("🌲 RANDOM FOREST - SOLO PROGRAMACIÓN DIARIA")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # SOLO programación diaria
    feature = ['PROG_DIARIA']
    
    print(f"🔧 Variable única: {feature[0]}")
    print(f"🎯 Solo programación diaria")
    
    # Datos históricos para entrenamiento (hasta el día 30)
    train_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] < datetime(2025, 7, 31).date()) &
        (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    # Datos de prueba (todo julio)
    test_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"📊 Datos de entrenamiento: {len(train_data)} registros")
    print(f"📊 Datos de prueba: {len(test_data)} registros")
    
    # Preparar datos
    X_train = train_data[feature].values
    y_train = train_data['EJECUTADO'].values
    X_test = test_data[feature].values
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
        'feature': feature,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for _, row in feature_importance.iterrows():
        print(f"   • {row['feature']}: {row['importance']:.4f} ({row['importance']*100:.2f}%)")
    
    # Comparación con modelo lineal
    print(f"\n🔄 COMPARACIÓN CON MODELO LINEAL:")
    print(f"   • Modelo lineal (Ridge): R² = 0.8245, MAE = 90.06 MW")
    print(f"   • Modelo no lineal (RF): R² = {r2:.4f}, MAE = {mae:.2f} MW")
    
    if r2 > 0.8245:
        print(f"   ✅ MEJOR R² que el modelo lineal")
    else:
        print(f"   ❌ PEOR R² que el modelo lineal")
    
    if mae < 90.06:
        print(f"   ✅ MEJOR MAE que el modelo lineal")
    else:
        print(f"   ❌ PEOR MAE que el modelo lineal")
    
    if is_day_25_max:
        print(f"   ✅ MEJOR predicción del día correcto que el modelo lineal")
    else:
        print(f"   ❌ MISMA predicción incorrecta que el modelo lineal")
    
    # Análisis de valores específicos
    print(f"\n📊 VALORES ESPECÍFICOS:")
    day_25_pred = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
    day_17_pred = daily_maxes_pred.get(datetime(2025, 7, 17).date(), 0)
    
    print(f"   • Día 25 predicho: {day_25_pred:.2f} MW")
    print(f"   • Día 17 predicho: {day_17_pred:.2f} MW")
    print(f"   • Diferencia: {day_17_pred - day_25_pred:.2f} MW")
    
    # Verificar valores de programación
    print(f"\n📈 VALORES DE PROGRAMACIÓN:")
    prog_values = test_data.groupby('FECHA_DATE')['PROG_DIARIA'].first()
    print(f"   • PROG_DIARIA día 25: {prog_values[datetime(2025, 7, 25).date()]:.2f} MW")
    print(f"   • PROG_DIARIA día 17: {prog_values[datetime(2025, 7, 17).date()]:.2f} MW")
    print(f"   • Diferencia: {prog_values[datetime(2025, 7, 17).date()] - prog_values[datetime(2025, 7, 25).date()]:.2f} MW")
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    test_random_forest_only_prog_diaria()


