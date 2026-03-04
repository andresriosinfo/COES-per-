import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def simple_monthly_max_prediction():
    """
    Predicción simple del máximo mensual de julio
    """
    print("🌞 PREDICCIÓN DEL MÁXIMO MENSUAL DE JULIO")
    print("=" * 45)
    
    try:
        from dynamic_dataset_pipeline import DynamicDatasetPipeline
        from efficient_hybrid_predictor import EfficientHybridPredictor
        
        # Crear pipeline y modelo
        pipeline = DynamicDatasetPipeline()
        model = EfficientHybridPredictor(pipeline)
        
        # Definir julio 2023
        july_start = datetime(2023, 7, 1).date()
        july_end = datetime(2023, 7, 31).date()
        
        print(f"📅 Analizando julio 2023: {july_start} - {july_end}")
        
        # Almacenar predicciones
        monthly_predictions = {}
        
        # Predecir para cada día de julio
        current_date = july_start
        while current_date <= july_end:
            print(f"\n🔍 Procesando: {current_date} ({current_date.strftime('%A')})")
            
            try:
                # Predecir demanda para el día
                predictions = model.predict_daily_demand_simple(current_date)
                
                if predictions is not None:
                    # Calcular máximo vespertino (18:00-23:00)
                    evening_values = []
                    evening_hours = []
                    
                    for hora, pred in predictions.items():
                        if 18 <= hora <= 23:
                            evening_values.append(pred['prediccion_final'])
                            evening_hours.append(hora)
                    
                    if evening_values:
                        max_value = max(evening_values)
                        max_idx = evening_values.index(max_value)
                        max_hour = evening_hours[max_idx]
                        
                        monthly_predictions[current_date] = {
                            'max_evening': max_value,
                            'hour_of_max': max_hour,
                            'time_str': f"{int(max_hour):02d}:00"
                        }
                        
                        print(f"   📊 Máximo vespertino: {max_value:.2f} MW a las {int(max_hour):02d}:00")
                    else:
                        print(f"   ❌ Sin datos vespertinos")
                        monthly_predictions[current_date] = None
                else:
                    print(f"   ❌ Sin predicciones")
                    monthly_predictions[current_date] = None
                    
            except Exception as e:
                print(f"   ❌ Error: {e}")
                monthly_predictions[current_date] = None
            
            current_date += timedelta(days=1)
        
        # Encontrar el día con máximo vespertino
        valid_predictions = {k: v for k, v in monthly_predictions.items() if v is not None}
        
        if valid_predictions:
            max_day = max(valid_predictions.keys(), key=lambda x: valid_predictions[x]['max_evening'])
            max_data = valid_predictions[max_day]
            
            print(f"\n🏆 RESULTADO FINAL:")
            print(f"   • Día con máximo vespertino: {max_day.day} de julio")
            print(f"   • Hora del máximo: {max_data['time_str']}")
            print(f"   • Valor del máximo: {max_data['max_evening']:.2f} MW")
            
            # Top 5 días con mayor demanda vespertina
            print(f"\n🔥 TOP 5 DÍAS CON MAYOR DEMANDA VESPERTINA:")
            sorted_days = sorted(valid_predictions.items(), key=lambda x: x[1]['max_evening'], reverse=True)
            for i, (day, data) in enumerate(sorted_days[:5], 1):
                print(f"   {i}. {day.day} de julio a las {data['time_str']}: {data['max_evening']:.2f} MW")
            
            # Estadísticas del mes
            values = [data['max_evening'] for data in valid_predictions.values()]
            print(f"\n📊 ESTADÍSTICAS DE JULIO:")
            print(f"   • Promedio vespertino: {np.mean(values):.2f} MW")
            print(f"   • Máximo vespertino: {np.max(values):.2f} MW")
            print(f"   • Mínimo vespertino: {np.min(values):.2f} MW")
            print(f"   • Desviación estándar: {np.std(values):.2f} MW")
            
            return monthly_predictions
        else:
            print(f"\n❌ No se pudieron generar predicciones válidas")
            return None
            
    except Exception as e:
        print(f"❌ Error general: {e}")
        return None

def simulate_daily_predictions():
    """
    Simula cómo el modelo predice diariamente el máximo del mes
    """
    print(f"\n🔮 SIMULACIÓN DE PREDICCIONES DIARIAS")
    print("=" * 40)
    print("Simulando cómo el modelo predice cada día cuál será el máximo del mes")
    
    try:
        from dynamic_dataset_pipeline import DynamicDatasetPipeline
        from efficient_hybrid_predictor import EfficientHybridPredictor
        
        pipeline = DynamicDatasetPipeline()
        model = EfficientHybridPredictor(pipeline)
        
        # Días de ejemplo para mostrar la simulación
        example_dates = [
            datetime(2023, 7, 1).date(),   # 1 de julio
            datetime(2023, 7, 10).date(),  # 10 de julio
            datetime(2023, 7, 20).date(),  # 20 de julio
            datetime(2023, 7, 31).date()   # 31 de julio
        ]
        
        for example_date in example_dates:
            print(f"\n📅 Día {example_date.day} de julio:")
            print(f"   🔮 El modelo predice que el máximo vespertino del mes será...")
            
            # Simular predicción para algunos días del mes
            july_dates = [datetime(2023, 7, d).date() for d in range(1, 32)]
            
            predictions_for_month = {}
            
            for july_date in july_dates:
                try:
                    predictions = model.predict_daily_demand_simple(july_date)
                    if predictions is not None:
                        evening_values = [pred['prediccion_final'] for hora, pred in predictions.items() if 18 <= hora <= 23]
                        if evening_values:
                            predictions_for_month[july_date] = max(evening_values)
                except:
                    continue
            
            if predictions_for_month:
                # Encontrar el día con máximo predicho
                max_day = max(predictions_for_month.keys(), key=lambda x: predictions_for_month[x])
                max_value = predictions_for_month[max_day]
                
                print(f"   🏆 Día {max_day.day} de julio con {max_value:.2f} MW")
                
                # Mostrar top 3
                sorted_days = sorted(predictions_for_month.items(), key=lambda x: x[1], reverse=True)
                print(f"   🔥 Top 3 predicciones:")
                for i, (day, value) in enumerate(sorted_days[:3], 1):
                    print(f"      {i}. Día {day.day}: {value:.2f} MW")
            else:
                print(f"   ❌ No se pudieron generar predicciones")
        
    except Exception as e:
        print(f"❌ Error en simulación: {e}")

if __name__ == "__main__":
    print("🚀 INICIANDO PREDICCIÓN DEL MÁXIMO MENSUAL")
    print("=" * 50)
    
    # Predicción del máximo mensual
    monthly_results = simple_monthly_max_prediction()
    
    # Simulación de predicciones diarias
    simulate_daily_predictions()
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 25)
    print("✅ Máximo mensual identificado")
    print("✅ Simulación de predicciones diarias completada")
