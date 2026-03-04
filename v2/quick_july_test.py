import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from efficient_hybrid_predictor import EfficientHybridPredictor

def quick_july_test():
    """
    Prueba rápida del modelo para julio
    """
    print("🌞 PRUEBA RÁPIDA DE PREDICCIÓN EN JULIO")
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
            
            real_evening_data = real_data[(real_data['HORA'] >= 18) & (real_data['HORA'] <= 23)]
            real_evening_max = real_evening_data['EJECUTADO'].max() if len(real_evening_data) > 0 else None
            
            # Evaluar predicción
            metrics = model.evaluate_prediction(test_date, predictions)
            
            result = {
                'date': test_date,
                'day_name': test_date.strftime('%A'),
                'predicted_daily_max': daily_max,
                'predicted_evening_max': evening_max,
                'real_daily_max': real_daily_max,
                'real_evening_max': real_evening_max,
                'daily_max_error': abs(daily_max - real_daily_max) if real_daily_max else None,
                'evening_max_error': abs(evening_max - real_evening_max) if evening_max and real_evening_max else None,
                'mae': metrics['mae_pred'] if metrics else None,
                'r2': metrics['r2_pred'] if metrics else None
            }
            
            results.append(result)
            
            print(f"   📊 Máximo diario predicho: {daily_max:.2f} MW")
            print(f"   🌅 Máximo vespertino predicho: {evening_max:.2f} MW" if evening_max else "   🌅 Sin datos vespertinos")
            if real_daily_max:
                print(f"   📈 Máximo real: {real_daily_max:.2f} MW")
                print(f"   ❌ Error máximo diario: {result['daily_max_error']:.2f} MW")
            if metrics:
                print(f"   📊 MAE: {metrics['mae_pred']:.2f} MW, R²: {metrics['r2_pred']:.4f}")
    
    return results

def analyze_july_results(results):
    """
    Analiza los resultados de julio
    """
    print(f"\n📈 ANÁLISIS DE RESULTADOS DE JULIO")
    print("=" * 40)
    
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
    
    # Análisis por día de la semana
    print(f"\n📅 ANÁLISIS POR DÍA DE LA SEMANA:")
    weekday_stats = df_results.groupby('day_name')['predicted_daily_max'].agg([
        'mean', 'max', 'count'
    ]).round(2)
    
    for day, stats in weekday_stats.iterrows():
        print(f"   • {day}: Promedio {stats['mean']:.2f} MW, Máximo {stats['max']:.2f} MW")
    
    return df_results

def predict_july_maximum():
    """
    Predice cuál será el día con máximo de demanda en julio
    """
    print(f"\n🔮 PREDICCIÓN DEL MÁXIMO DE JULIO")
    print("=" * 35)
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
    # Obtener todos los días de julio 2023
    july_start = datetime(2023, 7, 1).date()
    july_end = datetime(2023, 7, 31).date()
    
    july_predictions = []
    
    print(f"📅 Procesando todos los días de julio 2023...")
    
    current_date = july_start
    while current_date <= july_end:
        # Predecir demanda para el día
        predictions = model.predict_daily_demand_simple(current_date)
        
        if predictions is not None:
            # Calcular máximo del día
            daily_values = [pred['prediccion_final'] for pred in predictions.values()]
            daily_max = max(daily_values)
            
            # Calcular máximo vespertino (18:00-23:00)
            evening_values = [pred['prediccion_final'] for hora, pred in predictions.items() if 18 <= hora <= 23]
            evening_max = max(evening_values) if evening_values else None
            
            july_predictions.append({
                'date': current_date,
                'day_name': current_date.strftime('%A'),
                'day_of_week': current_date.weekday(),
                'predicted_daily_max': daily_max,
                'predicted_evening_max': evening_max
            })
        
        current_date += timedelta(days=1)
    
    if july_predictions:
        df_july = pd.DataFrame(july_predictions)
        
        # Encontrar el día con máximo predicho
        max_day_idx = df_july['predicted_daily_max'].idxmax()
        max_day = df_july.loc[max_day_idx]
        
        print(f"\n🏆 PREDICCIÓN DEL MÁXIMO DE JULIO:")
        print(f"   • Fecha: {max_day['date']} ({max_day['day_name']})")
        print(f"   • Máximo diario predicho: {max_day['predicted_daily_max']:.2f} MW")
        print(f"   • Máximo vespertino predicho: {max_day['predicted_evening_max']:.2f} MW")
        
        # Top 5 días con mayor demanda
        print(f"\n🔥 TOP 5 DÍAS CON MAYOR DEMANDA PREDICHA:")
        top_5 = df_july.nlargest(5, 'predicted_daily_max')
        for i, (_, row) in enumerate(top_5.iterrows(), 1):
            print(f"   {i}. {row['date']} ({row['day_name']}): {row['predicted_daily_max']:.2f} MW")
        
        # Estadísticas del mes
        print(f"\n📊 ESTADÍSTICAS DE JULIO:")
        print(f"   • Promedio mensual: {df_july['predicted_daily_max'].mean():.2f} MW")
        print(f"   • Máximo del mes: {df_july['predicted_daily_max'].max():.2f} MW")
        print(f"   • Mínimo del mes: {df_july['predicted_daily_max'].min():.2f} MW")
        print(f"   • Desviación estándar: {df_july['predicted_daily_max'].std():.2f} MW")
        
        # Análisis por día de la semana
        print(f"\n📅 ANÁLISIS POR DÍA DE LA SEMANA:")
        weekday_stats = df_july.groupby('day_name')['predicted_daily_max'].agg([
            'mean', 'max', 'count'
        ]).round(2)
        
        weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        for day in weekday_order:
            if day in weekday_stats.index:
                stats = weekday_stats.loc[day]
                print(f"   • {day}: Promedio {stats['mean']:.2f} MW, Máximo {stats['max']:.2f} MW")
        
        return df_july
    else:
        print("❌ No se pudieron generar predicciones para julio")
        return None

if __name__ == "__main__":
    # Ejecutar prueba rápida
    print("🚀 INICIANDO PRUEBA DE JULIO")
    print("=" * 30)
    
    # Prueba rápida con algunos días
    quick_results = quick_july_test()
    if quick_results:
        analyze_july_results(quick_results)
    
    # Predicción completa del máximo de julio
    july_results = predict_july_maximum()
    
    print(f"\n🎉 PRUEBA DE JULIO COMPLETADA")
    print("=" * 30)
    print("✅ Predicciones diarias generadas")
    print("✅ Análisis de resultados completado")
    print("✅ Máximo de julio identificado")
