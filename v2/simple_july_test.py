import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from efficient_hybrid_predictor import EfficientHybridPredictor

def simple_july_test():
    """
    Prueba simple del modelo para julio
    """
    print("🌞 PRUEBA SIMPLE DE PREDICCIÓN EN JULIO")
    print("=" * 45)
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
    # Probar con algunos días específicos de julio
    july_dates = [
        datetime(2023, 7, 1).date(),   # Sábado
        datetime(2023, 7, 10).date(),  # Lunes
        datetime(2023, 7, 15).date(), # Sábado
        datetime(2023, 7, 20).date(), # Jueves
        datetime(2023, 7, 25).date(), # Martes
        datetime(2023, 7, 31).date()  # Lunes
    ]
    
    results = []
    
    for test_date in july_dates:
        print(f"\n🔍 Probando: {test_date} ({test_date.strftime('%A')})")
        
        try:
            # Predecir demanda
            predictions = model.predict_daily_demand_simple(test_date)
            
            if predictions is not None:
                # Calcular máximo del día
                daily_values = [pred['prediccion_final'] for pred in predictions.values()]
                daily_max = max(daily_values)
                
                # Calcular máximo vespertino (18:00-23:00)
                evening_values = [pred['prediccion_final'] for hora, pred in predictions.items() if 18 <= hora <= 23]
                evening_max = max(evening_values) if evening_values else None
                
                # Obtener valores reales
                real_data = pipeline.df[pipeline.df['FECHA_DATE'] == test_date]
                real_daily_max = real_data['EJECUTADO'].max() if len(real_data) > 0 else None
                
                result = {
                    'date': test_date,
                    'day_name': test_date.strftime('%A'),
                    'predicted_daily_max': daily_max,
                    'predicted_evening_max': evening_max,
                    'real_daily_max': real_daily_max,
                    'daily_max_error': abs(daily_max - real_daily_max) if real_daily_max else None
                }
                
                results.append(result)
                
                print(f"   📊 Máximo diario predicho: {daily_max:.2f} MW")
                print(f"   🌅 Máximo vespertino predicho: {evening_max:.2f} MW" if evening_max else "   🌅 Sin datos vespertinos")
                if real_daily_max:
                    print(f"   📈 Máximo real: {real_daily_max:.2f} MW")
                    print(f"   ❌ Error máximo diario: {result['daily_max_error']:.2f} MW")
            else:
                print(f"   ❌ No se pudieron generar predicciones")
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    return results

def analyze_results(results):
    """
    Analiza los resultados
    """
    print(f"\n📈 ANÁLISIS DE RESULTADOS")
    print("=" * 30)
    
    if not results:
        print("❌ No hay resultados para analizar")
        return
    
    df_results = pd.DataFrame(results)
    
    # Estadísticas generales
    print(f"📊 ESTADÍSTICAS GENERALES:")
    print(f"   • Días procesados: {len(df_results)}")
    print(f"   • Máximo predicho: {df_results['predicted_daily_max'].max():.2f} MW")
    print(f"   • Mínimo predicho: {df_results['predicted_daily_max'].min():.2f} MW")
    print(f"   • Promedio: {df_results['predicted_daily_max'].mean():.2f} MW")
    
    # Encontrar el día con máximo predicho
    max_day_idx = df_results['predicted_daily_max'].idxmax()
    max_day = df_results.loc[max_day_idx]
    
    print(f"\n🏆 DÍA CON MÁXIMO PREDICHO:")
    print(f"   • Fecha: {max_day['date']} ({max_day['day_name']})")
    print(f"   • Máximo predicho: {max_day['predicted_daily_max']:.2f} MW")
    print(f"   • Máximo vespertino: {max_day['predicted_evening_max']:.2f} MW")
    
    if max_day['real_daily_max']:
        print(f"   • Máximo real: {max_day['real_daily_max']:.2f} MW")
        print(f"   • Error: {max_day['daily_max_error']:.2f} MW")
    
    # Análisis de errores
    valid_errors = df_results[df_results['daily_max_error'].notna()]
    if len(valid_errors) > 0:
        print(f"\n📊 ANÁLISIS DE ERRORES:")
        print(f"   • Error promedio: {valid_errors['daily_max_error'].mean():.2f} MW")
        print(f"   • Error máximo: {valid_errors['daily_max_error'].max():.2f} MW")
        print(f"   • Error mínimo: {valid_errors['daily_max_error'].min():.2f} MW")
    
    # Top 3 días con mayor demanda predicha
    print(f"\n🔥 TOP 3 DÍAS CON MAYOR DEMANDA PREDICHA:")
    top_3 = df_results.nlargest(3, 'predicted_daily_max')
    for i, (_, row) in enumerate(top_3.iterrows(), 1):
        print(f"   {i}. {row['date']} ({row['day_name']}): {row['predicted_daily_max']:.2f} MW")
    
    return df_results

if __name__ == "__main__":
    # Ejecutar prueba simple
    print("🚀 INICIANDO PRUEBA SIMPLE DE JULIO")
    print("=" * 40)
    
    # Prueba simple con algunos días
    results = simple_july_test()
    if results:
        analyze_results(results)
    
    print(f"\n🎉 PRUEBA SIMPLE COMPLETADA")
    print("=" * 30)
    print("✅ Predicciones diarias generadas")
    print("✅ Análisis de resultados completado")
