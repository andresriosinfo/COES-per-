import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from efficient_hybrid_predictor import EfficientHybridPredictor

def predict_monthly_maximum_daily():
    """
    Cada día de julio, predice cuál será el día con máximo de demanda 
    en el horario 18:00-23:00 para todo el mes
    """
    print("🌞 PREDICCIÓN DIARIA DEL MÁXIMO MENSUAL DE JULIO")
    print("=" * 55)
    print("Cada día de julio, el modelo predice cuál será el día con máximo vespertino")
    print()
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
    # Definir julio 2023
    july_start = datetime(2023, 7, 1).date()
    july_end = datetime(2023, 7, 31).date()
    
    # Almacenar predicciones diarias del máximo mensual
    daily_predictions = []
    
    # Para cada día de julio
    current_date = july_start
    while current_date <= july_end:
        print(f"📅 Día {current_date.day} de julio ({current_date.strftime('%A')})")
        print(f"   🔮 Prediciendo cuál será el día con máximo vespertino del mes...")
        
        # Crear predicciones para todo el mes desde la perspectiva de este día
        monthly_predictions = {}
        
        # Predecir para todos los días del mes (incluyendo futuros)
        temp_date = july_start
        while temp_date <= july_end:
            try:
                # Solo predecir si tenemos datos históricos suficientes
                if temp_date <= current_date:
                    # Para días pasados o actuales, usar datos reales si están disponibles
                    real_data = pipeline.df[pipeline.df['FECHA_DATE'] == temp_date]
                    if len(real_data) > 0:
                        evening_data = real_data[(real_data['HORA'] >= 18) & (real_data['HORA'] <= 23)]
                        if len(evening_data) > 0:
                            monthly_predictions[temp_date] = {
                                'max_evening': evening_data['EJECUTADO'].max(),
                                'hour_of_max': evening_data.loc[evening_data['EJECUTADO'].idxmax(), 'HORA'],
                                'minute_of_max': evening_data.loc[evening_data['EJECUTADO'].idxmax(), 'MINUTO'],
                                'type': 'real'
                            }
                        else:
                            monthly_predictions[temp_date] = None
                    else:
                        monthly_predictions[temp_date] = None
                else:
                    # Para días futuros, usar predicciones del modelo
                    predictions = model.predict_daily_demand_simple(temp_date)
                    if predictions is not None:
                        evening_values = []
                        evening_hours = []
                        for hora, pred in predictions.items():
                            if 18 <= hora <= 23:
                                evening_values.append(pred['prediccion_final'])
                                evening_hours.append(hora)
                        
                        if evening_values:
                            max_idx = np.argmax(evening_values)
                            monthly_predictions[temp_date] = {
                                'max_evening': max(evening_values),
                                'hour_of_max': evening_hours[max_idx],
                                'minute_of_max': 0,  # Asumir hora exacta
                                'type': 'predicted'
                            }
                        else:
                            monthly_predictions[temp_date] = None
                    else:
                        monthly_predictions[temp_date] = None
                        
            except Exception as e:
                print(f"     ⚠️ Error prediciendo {temp_date}: {e}")
                monthly_predictions[temp_date] = None
            
            temp_date += timedelta(days=1)
        
        # Encontrar el día con máximo vespertino predicho
        valid_predictions = {k: v for k, v in monthly_predictions.items() if v is not None}
        
        if valid_predictions:
            # Encontrar el máximo
            max_day = max(valid_predictions.keys(), key=lambda x: valid_predictions[x]['max_evening'])
            max_value = valid_predictions[max_day]['max_evening']
            max_hour = valid_predictions[max_day]['hour_of_max']
            max_minute = valid_predictions[max_day]['minute_of_max']
            max_type = valid_predictions[max_day]['type']
            
            # Crear hora completa
            max_time = f"{int(max_hour):02d}:{int(max_minute):02d}"
            
            print(f"   🏆 Predicción: El máximo vespertino del mes será el {max_day.day} de julio a las {max_time}")
            print(f"   📊 Valor predicho: {max_value:.2f} MW")
            print(f"   📝 Tipo: {'Datos reales' if max_type == 'real' else 'Predicción del modelo'}")
            
            # Almacenar predicción del día
            daily_predictions.append({
                'prediction_date': current_date,
                'predicted_max_day': max_day,
                'predicted_max_value': max_value,
                'predicted_max_time': max_time,
                'predicted_max_hour': max_hour,
                'prediction_type': max_type,
                'days_ahead': (max_day - current_date).days
            })
            
            # Mostrar top 3 días con mayor demanda vespertina
            sorted_days = sorted(valid_predictions.items(), key=lambda x: x[1]['max_evening'], reverse=True)
            print(f"   🔥 Top 3 días con mayor demanda vespertina:")
            for i, (day, data) in enumerate(sorted_days[:3], 1):
                time_str = f"{int(data['hour_of_max']):02d}:{int(data['minute_of_max']):02d}"
                print(f"      {i}. {day.day} de julio a las {time_str}: {data['max_evening']:.2f} MW")
        else:
            print(f"   ❌ No se pudieron generar predicciones válidas")
            daily_predictions.append({
                'prediction_date': current_date,
                'predicted_max_day': None,
                'predicted_max_value': None,
                'predicted_max_time': None,
                'predicted_max_hour': None,
                'prediction_type': None,
                'days_ahead': None
            })
        
        print()
        current_date += timedelta(days=1)
    
    return daily_predictions

def analyze_daily_predictions(daily_predictions):
    """
    Analiza cómo cambian las predicciones diarias del máximo mensual
    """
    print("📈 ANÁLISIS DE PREDICCIONES DIARIAS DEL MÁXIMO MENSUAL")
    print("=" * 55)
    
    if not daily_predictions:
        print("❌ No hay predicciones para analizar")
        return
    
    df_predictions = pd.DataFrame(daily_predictions)
    
    # Filtrar predicciones válidas
    valid_predictions = df_predictions[df_predictions['predicted_max_day'].notna()]
    
    if len(valid_predictions) == 0:
        print("❌ No hay predicciones válidas para analizar")
        return
    
    print(f"📊 ESTADÍSTICAS GENERALES:")
    print(f"   • Días con predicciones válidas: {len(valid_predictions)}")
    print(f"   • Días sin predicciones: {len(df_predictions) - len(valid_predictions)}")
    
    # Análisis de días predichos como máximo
    print(f"\n🏆 DÍAS PREDICHOS COMO MÁXIMO DEL MES:")
    max_day_counts = valid_predictions['predicted_max_day'].value_counts()
    for day, count in max_day_counts.items():
        print(f"   • {day.day} de julio: {count} veces predicho como máximo")
    
    # Día más frecuentemente predicho como máximo
    most_predicted_day = max_day_counts.idxmax()
    most_predicted_count = max_day_counts.max()
    print(f"\n🎯 DÍA MÁS FRECUENTEMENTE PREDICHO COMO MÁXIMO:")
    print(f"   • {most_predicted_day.day} de julio: {most_predicted_count} veces")
    
    # Análisis de valores predichos
    print(f"\n📊 VALORES PREDICHOS:")
    print(f"   • Máximo valor predicho: {valid_predictions['predicted_max_value'].max():.2f} MW")
    print(f"   • Mínimo valor predicho: {valid_predictions['predicted_max_value'].min():.2f} MW")
    print(f"   • Promedio de valores predichos: {valid_predictions['predicted_max_value'].mean():.2f} MW")
    
    # Análisis de horas predichas
    print(f"\n🕐 HORAS PREDICHAS PARA EL MÁXIMO:")
    hour_counts = valid_predictions['predicted_max_hour'].value_counts().sort_index()
    for hour, count in hour_counts.items():
        print(f"   • {int(hour):02d}:00: {count} veces")
    
    # Análisis de días de anticipación
    print(f"\n📅 DÍAS DE ANTICIPACIÓN:")
    print(f"   • Promedio de días de anticipación: {valid_predictions['days_ahead'].mean():.1f} días")
    print(f"   • Máximo días de anticipación: {valid_predictions['days_ahead'].max()} días")
    print(f"   • Mínimo días de anticipación: {valid_predictions['days_ahead'].min()} días")
    
    # Evolución de las predicciones
    print(f"\n📈 EVOLUCIÓN DE LAS PREDICCIONES:")
    print("   Día | Predicción | Valor | Tipo")
    print("   ----|------------|-------|------")
    for _, row in valid_predictions.iterrows():
        day_num = row['prediction_date'].day
        pred_day = row['predicted_max_day'].day
        value = row['predicted_max_value']
        pred_type = "Real" if row['prediction_type'] == 'real' else "Pred"
        print(f"   {day_num:2d}  | {pred_day:2d} de julio | {value:6.2f} | {pred_type}")
    
    return df_predictions

def main():
    """
    Función principal
    """
    print("🚀 INICIANDO PREDICCIÓN DIARIA DEL MÁXIMO MENSUAL")
    print("=" * 60)
    print("Objetivo: Cada día de julio, predecir cuál será el día con máximo vespertino")
    print()
    
    # Ejecutar predicciones diarias
    daily_predictions = predict_monthly_maximum_daily()
    
    if daily_predictions:
        # Analizar resultados
        df_results = analyze_daily_predictions(daily_predictions)
        
        print(f"\n🎉 ANÁLISIS COMPLETADO")
        print("=" * 30)
        print("✅ Predicciones diarias del máximo mensual generadas")
        print("✅ Análisis de evolución de predicciones completado")
        print("✅ Patrones de predicción identificados")
        
        return df_results
    else:
        print("❌ No se pudieron generar predicciones")
        return None

if __name__ == "__main__":
    results = main()
