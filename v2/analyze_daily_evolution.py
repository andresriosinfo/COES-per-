import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def analyze_daily_evolution():
    """Analizar evolución día a día de métricas y predicciones"""
    print("📈 ANÁLISIS DE EVOLUCIÓN DÍA A DÍA")
    print("=" * 60)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Resultados día a día
    daily_results = []
    
    # Analizar cada día de julio
    for day in range(1, 32):
        current_date = datetime(2025, 7, day).date()
        
        print(f"\n🔍 DÍA {day} DE JULIO")
        print("-" * 30)
        
        # Datos históricos para entrenamiento (hasta el día anterior)
        train_data = pipeline.df[
            (pipeline.df['FECHA_DATE'] < current_date) &
            (pipeline.df['FECHA_DATE'] >= current_date - timedelta(days=30)) &
            (pipeline.df['HORA'] >= 18) &
            (pipeline.df['HORA'] <= 23)
        ].copy()
        
        # Datos de julio para prueba (desde el día actual)
        test_data = pipeline.df[
            (pipeline.df['FECHA_DATE'] >= current_date) &
            (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
            (pipeline.df['HORA'] >= 18) &
            (pipeline.df['HORA'] <= 23)
        ].copy()
        
        if len(train_data) == 0 or len(test_data) == 0:
            print(f"❌ Día {day}: No hay datos suficientes")
            continue
        
        # Entrenar XGBoost
        model = xgb.XGBRegressor(
            n_estimators=30,  # Menos árboles para ser más rápido
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        
        # Características
        feature_columns = [
            'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO',
            'PROG_DIARIA', 'PROG_SEMANAL'
        ]
        
        X_train = train_data[feature_columns].values
        y_train = train_data['EJECUTADO'].values
        
        try:
            model.fit(X_train, y_train)
            
            # Predecir
            X_test = test_data[feature_columns].values
            y_test = test_data['EJECUTADO'].values
            y_pred = model.predict(X_test)
            
            # Métricas
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            # Análisis por día
            test_data['PREDICTED'] = y_pred
            daily_maxes_real = test_data.groupby('FECHA_DATE')['EJECUTADO'].max()
            daily_maxes_pred = test_data.groupby('FECHA_DATE')['PREDICTED'].max()
            
            max_day_real = daily_maxes_real.idxmax()
            max_day_pred = daily_maxes_pred.idxmax()
            
            # Guardar resultados
            daily_results.append({
                'day': day,
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'max_day_real': max_day_real.day,
                'max_day_pred': max_day_pred.day,
                'max_value_real': daily_maxes_real.max(),
                'max_value_pred': daily_maxes_pred.max(),
                'correct_prediction': max_day_real.day == max_day_pred.day,
                'train_samples': len(train_data),
                'test_samples': len(test_data)
            })
            
            print(f"   📊 Métricas: MAE={mae:.1f}, RMSE={rmse:.1f}, R²={r2:.3f}")
            print(f"   🎯 Predice máximo: Día {max_day_pred.day} ({daily_maxes_pred.max():.1f} MW)")
            print(f"   📈 Real máximo: Día {max_day_real.day} ({daily_maxes_real.max():.1f} MW)")
            
            if max_day_real.day == max_day_pred.day:
                print(f"   ✅ CORRECTO")
            else:
                print(f"   ❌ INCORRECTO")
                
        except Exception as e:
            print(f"❌ Día {day}: Error en entrenamiento - {str(e)}")
            continue
    
    # Resumen de resultados
    if daily_results:
        print(f"\n📊 RESUMEN DE EVOLUCIÓN DÍA A DÍA")
        print("=" * 60)
        
        df_results = pd.DataFrame(daily_results)
        
        # Métricas promedio
        avg_mae = df_results['mae'].mean()
        avg_rmse = df_results['rmse'].mean()
        avg_r2 = df_results['r2'].mean()
        correct_predictions = df_results['correct_prediction'].sum()
        
        print(f"📈 MÉTRICAS PROMEDIO:")
        print(f"   • MAE promedio: {avg_mae:.2f} MW")
        print(f"   • RMSE promedio: {avg_rmse:.2f} MW")
        print(f"   • R² promedio: {avg_r2:.4f}")
        print(f"   • Predicciones correctas: {correct_predictions}/{len(daily_results)} días")
        
        # Evolución de métricas
        print(f"\n📈 EVOLUCIÓN DE MÉTRICAS:")
        print("   Día | MAE   | RMSE  | R²    | Predice | Correcto")
        print("   ----|-------|-------|-------|---------|---------")
        
        for _, row in df_results.iterrows():
            correcto = "✅" if row['correct_prediction'] else "❌"
            print(f"   {row['day']:2d}  | {row['mae']:5.1f} | {row['rmse']:5.1f} | {row['r2']:5.3f} | Día {row['max_day_pred']:2d}  | {correcto}")
        
        # Análisis de tendencias
        print(f"\n📈 ANÁLISIS DE TENDENCIAS:")
        
        # Primera mitad vs segunda mitad
        primera_mitad = df_results[df_results['day'] <= 15]
        segunda_mitad = df_results[df_results['day'] > 15]
        
        if len(primera_mitad) > 0 and len(segunda_mitad) > 0:
            print(f"   • Primera mitad (días 1-15):")
            print(f"     - MAE promedio: {primera_mitad['mae'].mean():.2f} MW")
            print(f"     - R² promedio: {primera_mitad['r2'].mean():.4f}")
            print(f"     - Predicciones correctas: {primera_mitad['correct_prediction'].sum()}/{len(primera_mitad)}")
            
            print(f"   • Segunda mitad (días 16-31):")
            print(f"     - MAE promedio: {segunda_mitad['mae'].mean():.2f} MW")
            print(f"     - R² promedio: {segunda_mitad['r2'].mean():.4f}")
            print(f"     - Predicciones correctas: {segunda_mitad['correct_prediction'].sum()}/{len(segunda_mitad)}")
        
        # Días con mejor rendimiento
        best_r2_day = df_results.loc[df_results['r2'].idxmax()]
        best_mae_day = df_results.loc[df_results['mae'].idxmin()]
        
        print(f"\n🏆 MEJORES RENDIMIENTOS:")
        print(f"   • Mejor R²: Día {best_r2_day['day']} (R² = {best_r2_day['r2']:.4f})")
        print(f"   • Mejor MAE: Día {best_mae_day['day']} (MAE = {best_mae_day['mae']:.2f} MW)")
        
        # Días que predijeron correctamente
        correct_days = df_results[df_results['correct_prediction']]
        if len(correct_days) > 0:
            print(f"   • Días con predicción correcta: {list(correct_days['day'])}")
        else:
            print(f"   • Ningún día predijo correctamente el máximo")
    
    print(f"\n🎉 ANÁLISIS DE EVOLUCIÓN COMPLETADO")
    print("=" * 60)

if __name__ == "__main__":
    analyze_daily_evolution()


