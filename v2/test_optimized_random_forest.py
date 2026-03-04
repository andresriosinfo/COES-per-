import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_optimized_random_forest():
    """Probar Random Forest optimizado"""
    print("🌲 PRUEBA CON RANDOM FOREST OPTIMIZADO")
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
    
    # Todas las variables disponibles
    all_features = [
        'HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    print(f"🔧 Variables: {all_features}")
    
    # Preparar datos
    X_train = train_data[all_features].values
    y_train = train_data['EJECUTADO'].values
    X_test = test_data[all_features].values
    y_test = test_data['EJECUTADO'].values
    
    print(f"📊 Características: {X_train.shape}")
    
    # Entrenar Random Forest optimizado
    model = RandomForestRegressor(
        n_estimators=200,  # Más árboles
        max_depth=15,  # Más profundidad
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',  # Usar sqrt de características
        bootstrap=True,
        random_state=42,
        n_jobs=-1  # Usar todos los cores
    )
    
    print("🌲 Entrenando Random Forest optimizado...")
    model.fit(X_train, y_train)
    print("✅ Entrenamiento completado")
    
    # Predecir
    y_pred = model.predict(X_test)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📈 MÉTRICAS RANDOM FOREST OPTIMIZADO:")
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
    
    # Análisis de importancia de características
    feature_importance = model.feature_importances_
    feature_names = all_features
    
    print(f"\n📊 IMPORTANCIA DE CARACTERÍSTICAS (RANDOM FOREST):")
    importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
    
    for i, (name, importance) in enumerate(importance_sorted, 1):
        percentage = importance * 100
        print(f"   {i}. {name:15s}: {importance:.4f} ({percentage:5.1f}%)")
    
    # Comparación con XGBoost
    print(f"\n🔄 COMPARACIÓN CON XGBOOST:")
    print(f"   • XGBoost R²: 0.7451")
    print(f"   • Random Forest R²: {r2:.4f}")
    print(f"   • XGBoost MAE: 103.57 MW")
    print(f"   • Random Forest MAE: {mae:.2f} MW")
    
    if r2 > 0.7451:
        print(f"   ✅ MEJOR que XGBoost en R²")
    else:
        print(f"   ❌ PEOR que XGBoost en R²")
    
    if mae < 103.57:
        print(f"   ✅ MEJOR que XGBoost en MAE")
    else:
        print(f"   ❌ PEOR que XGBoost en MAE")
    
    # Análisis de evolución día a día con Random Forest
    print(f"\n📈 ANÁLISIS DE EVOLUCIÓN DÍA A DÍA (RANDOM FOREST)")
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
        model_day = RandomForestRegressor(
            n_estimators=100,  # Menos árboles para ser más rápido
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )
        
        X_train_day = train_data_day[all_features].values
        y_train_day = train_data_day['EJECUTADO'].values
        
        try:
            model_day.fit(X_train_day, y_train_day)
            
            # Predecir
            X_test_day = test_data_day[all_features].values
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
        
        print(f"📈 MÉTRICAS PROMEDIO (RANDOM FOREST):")
        print(f"   • MAE promedio: {avg_mae:.2f} MW")
        print(f"   • R² promedio: {avg_r2:.4f}")
        print(f"   • Predicciones correctas: {correct_predictions}/{len(daily_results)} días")
        
        # Días que predijeron correctamente
        correct_days = df_results[df_results['correct_prediction']]
        if len(correct_days) > 0:
            print(f"   • Días con predicción correcta: {list(correct_days['day'])}")
        else:
            print(f"   • Ningún día predijo correctamente el máximo")
        
        # Comparación con XGBoost
        print(f"\n🔄 COMPARACIÓN CON XGBOOST (DÍA A DÍA):")
        print(f"   • Predicciones correctas (XGBoost): 3/31 días")
        print(f"   • Predicciones correctas (Random Forest): {correct_predictions}/{len(daily_results)} días")
        
        if correct_predictions > 3:
            print(f"   ✅ MEJOR que XGBoost")
        elif correct_predictions == 3:
            print(f"   ➖ IGUAL que XGBoost")
        else:
            print(f"   ❌ PEOR que XGBoost")
        
        # Mostrar evolución de métricas
        print(f"\n📈 EVOLUCIÓN DE MÉTRICAS:")
        print("   Día | MAE   | R²    | Predice | Correcto")
        print("   ----|-------|-------|---------|---------")
        
        for _, row in df_results.iterrows():
            correcto = "✅" if row['correct_prediction'] else "❌"
            print(f"   {row['day']:2d}  | {row['mae']:5.1f} | {row['r2']:5.3f} | Día {row['max_day_pred']:2d}  | {correcto}")
    
    print(f"\n🎉 PRUEBA CON RANDOM FOREST OPTIMIZADO COMPLETADA")
    print("=" * 50)

if __name__ == "__main__":
    test_optimized_random_forest()


