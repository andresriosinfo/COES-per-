import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def analyze_variable_importance():
    """Analizar todas las variables disponibles y su importancia"""
    print("📊 ANÁLISIS DE VARIABLES E IMPORTANCIA")
    print("=" * 60)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Listar todas las columnas disponibles
    print(f"\n📋 VARIABLES DISPONIBLES:")
    print("=" * 40)
    
    all_columns = list(pipeline.df.columns)
    for i, col in enumerate(all_columns, 1):
        print(f"   {i:2d}. {col}")
    
    # Preparar datos para análisis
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
    
    print(f"\n📊 Datos de entrenamiento: {len(train_data)} registros")
    print(f"📊 Datos de prueba: {len(test_data)} registros")
    
    if len(train_data) == 0 or len(test_data) == 0:
        print("❌ No hay datos suficientes")
        return
    
    # Definir diferentes conjuntos de variables
    variable_sets = {
        'Básicas': ['HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO'],
        'Programación': ['PROG_DIARIA', 'PROG_SEMANAL'],
        'Temporales': ['HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO'],
        'Todas': ['HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO', 'PROG_DIARIA', 'PROG_SEMANAL']
    }
    
    results = {}
    
    for set_name, features in variable_sets.items():
        print(f"\n🔍 ANÁLISIS CON VARIABLES: {set_name}")
        print("-" * 50)
        
        # Verificar que todas las variables existen
        missing_vars = [var for var in features if var not in train_data.columns]
        if missing_vars:
            print(f"❌ Variables faltantes: {missing_vars}")
            continue
        
        # Entrenar modelo
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        
        X_train = train_data[features].values
        y_train = train_data['EJECUTADO'].values
        
        try:
            model.fit(X_train, y_train)
            
            # Predecir
            X_test = test_data[features].values
            y_test = test_data['EJECUTADO'].values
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
            
            # Guardar resultados
            results[set_name] = {
                'features': features,
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'max_day_real': max_day_real.day,
                'max_day_pred': max_day_pred.day,
                'correct_prediction': max_day_real.day == max_day_pred.day,
                'feature_importance': dict(zip(features, model.feature_importances_))
            }
            
            print(f"   📈 Métricas: MAE={mae:.1f}, RMSE={rmse:.1f}, R²={r2:.3f}")
            print(f"   🎯 Predice máximo: Día {max_day_pred.day}")
            print(f"   📈 Real máximo: Día {max_day_real.day}")
            
            if max_day_real.day == max_day_pred.day:
                print(f"   ✅ CORRECTO")
            else:
                print(f"   ❌ INCORRECTO")
            
            # Importancia de variables
            print(f"   📊 Importancia de variables:")
            importance_sorted = sorted(model.feature_importances_, reverse=True)
            feature_names_sorted = [features[i] for i in np.argsort(model.feature_importances_)[::-1]]
            
            for i, (feature, importance) in enumerate(zip(feature_names_sorted, importance_sorted)):
                print(f"      {i+1}. {feature}: {importance:.4f}")
                
        except Exception as e:
            print(f"❌ Error en {set_name}: {str(e)}")
            continue
    
    # Resumen comparativo
    print(f"\n📊 RESUMEN COMPARATIVO")
    print("=" * 60)
    
    print("   Conjunto     | MAE   | RMSE  | R²    | Predice | Correcto")
    print("   -------------|-------|-------|-------|---------|---------")
    
    for set_name, result in results.items():
        correcto = "✅" if result['correct_prediction'] else "❌"
        print(f"   {set_name:12s} | {result['mae']:5.1f} | {result['rmse']:5.1f} | {result['r2']:5.3f} | Día {result['max_day_pred']:2d}  | {correcto}")
    
    # Análisis de importancia global
    print(f"\n📊 IMPORTANCIA GLOBAL DE VARIABLES")
    print("=" * 60)
    
    # Usar el mejor modelo (mayor R²)
    best_model = max(results.items(), key=lambda x: x[1]['r2'])
    best_name = best_model[0]
    best_result = best_model[1]
    
    print(f"   Mejor modelo: {best_name} (R² = {best_result['r2']:.4f})")
    print(f"   Importancia de variables:")
    
    importance_sorted = sorted(best_result['feature_importance'].items(), key=lambda x: x[1], reverse=True)
    
    for i, (feature, importance) in enumerate(importance_sorted, 1):
        percentage = importance * 100
        print(f"   {i:2d}. {feature:15s}: {importance:.4f} ({percentage:5.1f}%)")
    
    # Recomendaciones
    print(f"\n💡 RECOMENDACIONES")
    print("=" * 30)
    
    # Variables más importantes
    top_features = [item[0] for item in importance_sorted[:3]]
    print(f"   • Variables más importantes: {', '.join(top_features)}")
    
    # Mejor conjunto
    print(f"   • Mejor conjunto de variables: {best_name}")
    
    # Variables a considerar agregar
    all_used_features = set()
    for result in results.values():
        all_used_features.update(result['features'])
    
    unused_features = set(all_columns) - all_used_features - {'FECHA', 'EJECUTADO', 'FECHA_DATE'}
    if unused_features:
        print(f"   • Variables no utilizadas: {', '.join(unused_features)}")
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 30)

if __name__ == "__main__":
    analyze_variable_importance()


