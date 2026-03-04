import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_optimized_variables():
    """Probar modelo con variables optimizadas (sin las sin importancia)"""
    print("🚀 PRUEBA CON VARIABLES OPTIMIZADAS")
    print("=" * 50)
    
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
    
    # Variables optimizadas (sin las sin importancia)
    optimized_features = [
        'HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    print(f"🔧 Variables optimizadas: {optimized_features}")
    
    # Entrenar XGBoost
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    X_train = train_data[optimized_features].values
    y_train = train_data['EJECUTADO'].values
    
    print("🔧 Entrenando XGBoost optimizado...")
    model.fit(X_train, y_train)
    print("✅ Entrenamiento completado")
    
    # Predecir
    X_test = test_data[optimized_features].values
    y_test = test_data['EJECUTADO'].values
    y_pred = model.predict(X_test)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📈 MÉTRICAS XGBOOST OPTIMIZADO:")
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
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • R² anterior (todas las variables): 0.7451")
    print(f"   • R² actual (optimizado): {r2:.4f}")
    print(f"   • MAE anterior: 103.6 MW")
    print(f"   • MAE actual: {mae:.2f} MW")
    
    if r2 > 0.7451:
        print(f"   ✅ MEJOR que el modelo anterior en R²")
    else:
        print(f"   ❌ PEOR que el modelo anterior en R²")
    
    if mae < 103.6:
        print(f"   ✅ MEJOR que el modelo anterior en MAE")
    else:
        print(f"   ❌ PEOR que el modelo anterior en MAE")
    
    # Análisis de importancia de características
    feature_importance = model.feature_importances_
    feature_names = optimized_features
    
    print(f"\n📊 IMPORTANCIA DE CARACTERÍSTICAS OPTIMIZADAS:")
    importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
    
    for i, (name, importance) in enumerate(importance_sorted, 1):
        percentage = importance * 100
        print(f"   {i}. {name:15s}: {importance:.4f} ({percentage:5.1f}%)")
    
    # Análisis de evolución día a día con variables optimizadas
    print(f"\n📈 ANÁLISIS DE EVOLUCIÓN DÍA A DÍA (OPTIMIZADO)")
    print("=" * 60)
    
    daily_results = []
    
    # Analizar cada día de julio
    for day in range(1, 32):
        current_date = datetime(2025, 7, day).date()
        
        # Datos históricos para entrenamiento (hasta el día anterior)
        train_data_day = pipeline.df[
            (pipeline.df['FECHA_DATE'] < current_date) &
            (pipeline.df['FECHA_DATE'] >= current_date - timedelta(days=30)) &
            (pipeline.df['HORA'] >= 18) &
            (pipeline.df['HORA'] <= 23)
        ].copy()
        
        # Datos de julio para prueba (desde el día actual)
        test_data_day = pipeline.df[
            (pipeline.df['FECHA_DATE'] >= current_date) &
            (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
            (pipeline.df['HORA'] >= 18) &
            (pipeline.df['HORA'] <= 23)
        ].copy()
        
        if len(train_data_day) == 0 or len(test_data_day) == 0:
            continue
        
        # Entrenar modelo para este día
        model_day = xgb.XGBRegressor(
            n_estimators=30,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        
        X_train_day = train_data_day[optimized_features].values
        y_train_day = train_data_day['EJECUTADO'].values
        
        try:
            model_day.fit(X_train_day, y_train_day)
            
            # Predecir
            X_test_day = test_data_day[optimized_features].values
            y_test_day = test_data_day['EJECUTADO'].values
            y_pred_day = model_day.predict(X_test_day)
            
            # Métricas
            mae_day = mean_absolute_error(y_test_day, y_pred_day)
            r2_day = r2_score(y_test_day, y_pred_day)
            
            # Análisis por día
            test_data_day['PREDICTED'] = y_pred_day
            daily_maxes_real_day = test_data_day.groupby('FECHA_DATE')['EJECUTADO'].max()
            daily_maxes_pred_day = test_data_day.groupby('FECHA_DATE')['PREDICTED'].max()
            
            max_day_real_day = daily_maxes_real_day.idxmax()
            max_day_pred_day = daily_maxes_pred_day.idxmax()
            
            daily_results.append({
                'day': day,
                'mae': mae_day,
                'r2': r2_day,
                'max_day_real': max_day_real_day.day,
                'max_day_pred': max_day_pred_day.day,
                'correct_prediction': max_day_real_day.day == max_day_pred_day.day
            })
            
        except Exception as e:
            continue
    
    if daily_results:
        df_results = pd.DataFrame(daily_results)
        
        # Métricas promedio
        avg_mae = df_results['mae'].mean()
        avg_r2 = df_results['r2'].mean()
        correct_predictions = df_results['correct_prediction'].sum()
        
        print(f"📈 MÉTRICAS PROMEDIO (OPTIMIZADO):")
        print(f"   • MAE promedio: {avg_mae:.2f} MW")
        print(f"   • R² promedio: {avg_r2:.4f}")
        print(f"   • Predicciones correctas: {correct_predictions}/{len(daily_results)} días")
        
        # Días que predijeron correctamente
        correct_days = df_results[df_results['correct_prediction']]
        if len(correct_days) > 0:
            print(f"   • Días con predicción correcta: {list(correct_days['day'])}")
        else:
            print(f"   • Ningún día predijo correctamente el máximo")
    
    print(f"\n🎉 PRUEBA CON VARIABLES OPTIMIZADAS COMPLETADA")
    print("=" * 50)

if __name__ == "__main__":
    test_optimized_variables()
