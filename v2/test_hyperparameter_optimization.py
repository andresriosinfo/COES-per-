import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_hyperparameter_optimization():
    """Optimizar hiperparámetros de Random Forest"""
    print("🔧 OPTIMIZACIÓN DE HIPERPARÁMETROS RANDOM FOREST")
    print("=" * 60)
    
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
    
    # Variables
    all_features = [
        'HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    X_train = train_data[all_features].values
    y_train = train_data['EJECUTADO'].values
    X_test = test_data[all_features].values
    y_test = test_data['EJECUTADO'].values
    
    # Diferentes configuraciones para probar
    configurations = [
        {
            'name': 'Configuración 1: Más árboles',
            'params': {
                'n_estimators': 300,
                'max_depth': 15,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'max_features': 'sqrt',
                'bootstrap': True,
                'random_state': 42,
                'n_jobs': -1
            }
        },
        {
            'name': 'Configuración 2: Más profundidad',
            'params': {
                'n_estimators': 200,
                'max_depth': 20,
                'min_samples_split': 3,
                'min_samples_leaf': 1,
                'max_features': 'sqrt',
                'bootstrap': True,
                'random_state': 42,
                'n_jobs': -1
            }
        },
        {
            'name': 'Configuración 3: Menos sobreajuste',
            'params': {
                'n_estimators': 200,
                'max_depth': 10,
                'min_samples_split': 10,
                'min_samples_leaf': 5,
                'max_features': 'log2',
                'bootstrap': True,
                'random_state': 42,
                'n_jobs': -1
            }
        },
        {
            'name': 'Configuración 4: Más características',
            'params': {
                'n_estimators': 200,
                'max_depth': 15,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'max_features': 0.8,  # Usar 80% de características
                'bootstrap': True,
                'random_state': 42,
                'n_jobs': -1
            }
        },
        {
            'name': 'Configuración 5: Ultra optimizada',
            'params': {
                'n_estimators': 500,
                'max_depth': 25,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'sqrt',
                'bootstrap': True,
                'random_state': 42,
                'n_jobs': -1
            }
        }
    ]
    
    best_config = None
    best_score = -np.inf
    results = []
    
    print(f"\n🔍 PROBANDO {len(configurations)} CONFIGURACIONES:")
    print("=" * 60)
    
    for i, config in enumerate(configurations, 1):
        print(f"\n📊 {config['name']}")
        print("-" * 40)
        
        # Entrenar modelo
        model = RandomForestRegressor(**config['params'])
        
        print(f"🔧 Entrenando...")
        model.fit(X_train, y_train)
        
        # Predecir
        y_pred = model.predict(X_test)
        
        # Métricas
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Análisis por día
        test_data_temp = test_data.copy()
        test_data_temp['PREDICTED'] = y_pred
        daily_maxes_real = test_data_temp.groupby('FECHA_DATE')['EJECUTADO'].max()
        daily_maxes_pred = test_data_temp.groupby('FECHA_DATE')['PREDICTED'].max()
        
        max_day_real = daily_maxes_real.idxmax()
        max_day_pred = daily_maxes_pred.idxmax()
        
        correct_prediction = max_day_real.day == max_day_pred.day
        
        # Guardar resultados
        result = {
            'config_name': config['name'],
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'max_day_real': max_day_real.day,
            'max_day_pred': max_day_pred.day,
            'correct_prediction': correct_prediction,
            'max_value_real': daily_maxes_real.max(),
            'max_value_pred': daily_maxes_pred.max()
        }
        results.append(result)
        
        print(f"   📈 MAE: {mae:.2f} MW")
        print(f"   📈 RMSE: {rmse:.2f} MW")
        print(f"   📈 R²: {r2:.4f}")
        print(f"   🎯 Predice máximo: Día {max_day_pred.day}")
        print(f"   📈 Real máximo: Día {max_day_real.day}")
        
        if correct_prediction:
            print(f"   ✅ CORRECTO")
        else:
            print(f"   ❌ INCORRECTO")
        
        # Usar R² como métrica principal
        if r2 > best_score:
            best_score = r2
            best_config = config
    
    # Resumen de resultados
    print(f"\n📊 RESUMEN DE CONFIGURACIONES:")
    print("=" * 60)
    
    print("   Configuración                    | MAE   | RMSE  | R²    | Predice | Correcto")
    print("   --------------------------------|-------|-------|-------|---------|---------")
    
    for result in results:
        correcto = "✅" if result['correct_prediction'] else "❌"
        print(f"   {result['config_name']:30s} | {result['mae']:5.1f} | {result['rmse']:5.1f} | {result['r2']:5.3f} | Día {result['max_day_pred']:2d}  | {correcto}")
    
    # Mejor configuración
    print(f"\n🏆 MEJOR CONFIGURACIÓN:")
    print(f"   • {best_config['name']}")
    print(f"   • R²: {best_score:.4f}")
    
    # Entrenar el mejor modelo y hacer análisis detallado
    print(f"\n🔍 ANÁLISIS DETALLADO DEL MEJOR MODELO:")
    print("=" * 50)
    
    best_model = RandomForestRegressor(**best_config['params'])
    best_model.fit(X_train, y_train)
    y_pred_best = best_model.predict(X_test)
    
    # Métricas del mejor modelo
    mae_best = mean_absolute_error(y_test, y_pred_best)
    rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))
    r2_best = r2_score(y_test, y_pred_best)
    
    print(f"📈 MÉTRICAS FINALES:")
    print(f"   • MAE: {mae_best:.2f} MW")
    print(f"   • RMSE: {rmse_best:.2f} MW")
    print(f"   • R²: {r2_best:.4f}")
    
    # Análisis por día del mejor modelo
    test_data['PREDICTED'] = y_pred_best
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
    
    # Importancia de características del mejor modelo
    feature_importance = best_model.feature_importances_
    feature_names = all_features
    
    print(f"\n📊 IMPORTANCIA DE CARACTERÍSTICAS (MEJOR MODELO):")
    importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
    
    for i, (name, importance) in enumerate(importance_sorted, 1):
        percentage = importance * 100
        print(f"   {i}. {name:15s}: {importance:.4f} ({percentage:5.1f}%)")
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • R² anterior: 0.7656")
    print(f"   • R² optimizado: {r2_best:.4f}")
    print(f"   • MAE anterior: 97.86 MW")
    print(f"   • MAE optimizado: {mae_best:.2f} MW")
    
    if r2_best > 0.7656:
        print(f"   ✅ MEJOR que el modelo anterior en R²")
    else:
        print(f"   ❌ PEOR que el modelo anterior en R²")
    
    if mae_best < 97.86:
        print(f"   ✅ MEJOR que el modelo anterior en MAE")
    else:
        print(f"   ❌ PEOR que el modelo anterior en MAE")
    
    print(f"\n🎉 OPTIMIZACIÓN COMPLETADA")
    print("=" * 30)

if __name__ == "__main__":
    test_hyperparameter_optimization()


