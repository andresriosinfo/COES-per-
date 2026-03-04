import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from efficient_hybrid_predictor import EfficientHybridPredictor

def analyze_prediction_consistency():
    """
    Analiza la consistencia de las predicciones diarias y las compara con la realidad
    """
    print("🔍 ANÁLISIS DE CONSISTENCIA DE PREDICCIONES")
    print("=" * 50)
    print("Verificando si el modelo predice siempre el mismo día como máximo")
    print()
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
    # Obtener el máximo real de julio
    july_data = pipeline.df[pipeline.df['FECHA_DATE'].dt.month == 7]
    july_data = july_data[july_data['FECHA_DATE'].dt.year == 2023]
    
    if len(july_data) > 0:
        # Encontrar el máximo real en horario vespertino
        evening_data = july_data[(july_data['HORA'] >= 18) & (july_data['HORA'] <= 23)]
        if len(evening_data) > 0:
            max_real_idx = evening_data['EJECUTADO'].idxmax()
            max_real_row = evening_data.loc[max_real_idx]
            
            print(f"📊 MÁXIMO REAL DE JULIO:")
            print(f"   • Fecha: {max_real_row['FECHA_DATE']}")
            print(f"   • Hora: {int(max_real_row['HORA']):02d}:{int(max_real_row['MINUTO']):02d}")
            print(f"   • Valor: {max_real_row['EJECUTADO']:.2f} MW")
            print()
    
    # Simular predicciones diarias para diferentes días de julio
    test_dates = [
        datetime(2023, 7, 1).date(),   # 1 de julio
        datetime(2023, 7, 5).date(),   # 5 de julio
        datetime(2023, 7, 10).date(),  # 10 de julio
        datetime(2023, 7, 15).date(),  # 15 de julio
        datetime(2023, 7, 20).date(),  # 20 de julio
        datetime(2023, 7, 25).date(),  # 25 de julio
        datetime(2023, 7, 30).date()   # 30 de julio
    ]
    
    daily_predictions = []
    
    for test_date in test_dates:
        print(f"📅 Día {test_date.day} de julio:")
        print(f"   🔮 Prediciendo cuál será el máximo del mes...")
        
        # Predecir para todo el mes desde la perspectiva de este día
        monthly_predictions = {}
        
        # Solo predecir para días futuros desde la perspectiva del test_date
        july_dates = [datetime(2023, 7, d).date() for d in range(1, 32)]
        
        for july_date in july_dates:
            try:
                if july_date <= test_date:
                    # Para días pasados o actuales, usar datos reales
                    real_data = pipeline.df[pipeline.df['FECHA_DATE'] == july_date]
                    if len(real_data) > 0:
                        evening_data = real_data[(real_data['HORA'] >= 18) & (real_data['HORA'] <= 23)]
                        if len(evening_data) > 0:
                            monthly_predictions[july_date] = {
                                'max_evening': evening_data['EJECUTADO'].max(),
                                'hour_of_max': evening_data.loc[evening_data['EJECUTADO'].idxmax(), 'HORA'],
                                'type': 'real'
                            }
                        else:
                            monthly_predictions[july_date] = None
                    else:
                        monthly_predictions[july_date] = None
                else:
                    # Para días futuros, usar predicciones del modelo
                    predictions = model.predict_daily_demand_simple(july_date)
                    if predictions is not None:
                        evening_values = []
                        evening_hours = []
                        for hora, pred in predictions.items():
                            if 18 <= hora <= 23:
                                evening_values.append(pred['prediccion_final'])
                                evening_hours.append(hora)
                        
                        if evening_values:
                            max_idx = np.argmax(evening_values)
                            monthly_predictions[july_date] = {
                                'max_evening': max(evening_values),
                                'hour_of_max': evening_hours[max_idx],
                                'type': 'predicted'
                            }
                        else:
                            monthly_predictions[july_date] = None
                    else:
                        monthly_predictions[july_date] = None
                        
            except Exception as e:
                monthly_predictions[july_date] = None
        
        # Encontrar el día con máximo predicho
        valid_predictions = {k: v for k, v in monthly_predictions.items() if v is not None}
        
        if valid_predictions:
            max_day = max(valid_predictions.keys(), key=lambda x: valid_predictions[x]['max_evening'])
            max_value = valid_predictions[max_day]['max_evening']
            max_hour = valid_predictions[max_day]['hour_of_max']
            max_type = valid_predictions[max_day]['type']
            
            print(f"   🏆 Predicción: Día {max_day.day} de julio a las {int(max_hour):02d}:00")
            print(f"   📊 Valor: {max_value:.2f} MW")
            print(f"   📝 Tipo: {'Datos reales' if max_type == 'real' else 'Predicción'}")
            
            daily_predictions.append({
                'prediction_date': test_date,
                'predicted_max_day': max_day,
                'predicted_max_value': max_value,
                'predicted_max_hour': max_hour,
                'prediction_type': max_type
            })
            
            # Mostrar top 3
            sorted_days = sorted(valid_predictions.items(), key=lambda x: x[1]['max_evening'], reverse=True)
            print(f"   🔥 Top 3:")
            for i, (day, data) in enumerate(sorted_days[:3], 1):
                print(f"      {i}. Día {day.day}: {data['max_evening']:.2f} MW")
        else:
            print(f"   ❌ No se pudieron generar predicciones")
        
        print()
    
    return daily_predictions

def analyze_prediction_evolution(daily_predictions):
    """
    Analiza cómo evolucionan las predicciones a lo largo del mes
    """
    print("📈 ANÁLISIS DE EVOLUCIÓN DE PREDICCIONES")
    print("=" * 45)
    
    if not daily_predictions:
        print("❌ No hay predicciones para analizar")
        return
    
    df_predictions = pd.DataFrame(daily_predictions)
    
    print("📊 EVOLUCIÓN DE PREDICCIONES:")
    print("   Día | Predicción | Valor | Tipo")
    print("   ----|------------|-------|------")
    
    for _, row in df_predictions.iterrows():
        day_num = row['prediction_date'].day
        pred_day = row['predicted_max_day'].day
        value = row['predicted_max_value']
        pred_type = "Real" if row['prediction_type'] == 'real' else "Pred"
        print(f"   {day_num:2d}  | {pred_day:2d} de julio | {value:6.2f} | {pred_type}")
    
    # Análisis de consistencia
    print(f"\n🔍 ANÁLISIS DE CONSISTENCIA:")
    
    # Contar cuántas veces se predijo cada día como máximo
    max_day_counts = df_predictions['predicted_max_day'].value_counts()
    
    print(f"   • Días predichos como máximo:")
    for day, count in max_day_counts.items():
        print(f"     - Día {day.day}: {count} veces")
    
    # Verificar si siempre predijo el mismo día
    unique_predictions = df_predictions['predicted_max_day'].nunique()
    print(f"   • Días únicos predichos como máximo: {unique_predictions}")
    
    if unique_predictions == 1:
        print(f"   ⚠️  ADVERTENCIA: El modelo siempre predijo el mismo día como máximo")
        print(f"   ⚠️  Esto podría indicar sobreajuste o falta de sensibilidad")
    else:
        print(f"   ✅ El modelo mostró variabilidad en sus predicciones")
    
    # Análisis de valores predichos
    print(f"\n📊 ANÁLISIS DE VALORES:")
    print(f"   • Rango de valores predichos: {df_predictions['predicted_max_value'].min():.2f} - {df_predictions['predicted_max_value'].max():.2f} MW")
    print(f"   • Desviación estándar: {df_predictions['predicted_max_value'].std():.2f} MW")
    
    # Comparar con el máximo real (25 de julio)
    real_max_day = datetime(2023, 7, 25).date()
    predictions_for_25 = df_predictions[df_predictions['predicted_max_day'] == real_max_day]
    
    print(f"\n🎯 COMPARACIÓN CON EL MÁXIMO REAL (25 de julio):")
    if len(predictions_for_25) > 0:
        print(f"   • Veces que predijo el día 25: {len(predictions_for_25)}")
        print(f"   • Porcentaje de aciertos: {len(predictions_for_25)/len(df_predictions)*100:.1f}%")
    else:
        print(f"   • El modelo nunca predijo el día 25 como máximo")
        print(f"   • Porcentaje de aciertos: 0%")
    
    return df_predictions

def check_real_maximum():
    """
    Verifica cuál es realmente el máximo de julio
    """
    print("🔍 VERIFICACIÓN DEL MÁXIMO REAL DE JULIO")
    print("=" * 40)
    
    pipeline = DynamicDatasetPipeline()
    
    # Obtener datos de julio 2023
    july_data = pipeline.df[pipeline.df['FECHA_DATE'].dt.month == 7]
    july_data = july_data[july_data['FECHA_DATE'].dt.year == 2023]
    
    if len(july_data) > 0:
        # Encontrar el máximo real en horario vespertino
        evening_data = july_data[(july_data['HORA'] >= 18) & (july_data['HORA'] <= 23)]
        
        if len(evening_data) > 0:
            max_real_idx = evening_data['EJECUTADO'].idxmax()
            max_real_row = evening_data.loc[max_real_idx]
            
            print(f"📊 MÁXIMO REAL DE JULIO:")
            print(f"   • Fecha: {max_real_row['FECHA_DATE']}")
            print(f"   • Hora: {int(max_real_row['HORA']):02d}:{int(max_real_row['MINUTO']):02d}")
            print(f"   • Valor: {max_real_row['EJECUTADO']:.2f} MW")
            
            # Top 5 máximos reales
            top_5_real = evening_data.nlargest(5, 'EJECUTADO')
            print(f"\n🔥 TOP 5 MÁXIMOS REALES:")
            for i, (_, row) in enumerate(top_5_real.iterrows(), 1):
                print(f"   {i}. {row['FECHA_DATE']} a las {int(row['HORA']):02d}:{int(row['MINUTO']):02d}: {row['EJECUTADO']:.2f} MW")
            
            return max_real_row
        else:
            print("❌ No hay datos vespertinos para julio")
            return None
    else:
        print("❌ No hay datos para julio 2023")
        return None

if __name__ == "__main__":
    print("🚀 ANÁLISIS DE CONSISTENCIA DE PREDICCIONES")
    print("=" * 55)
    print("Verificando si el modelo predice siempre el mismo día como máximo")
    print()
    
    # Verificar el máximo real
    real_max = check_real_maximum()
    
    # Analizar consistencia de predicciones
    daily_predictions = analyze_prediction_consistency()
    
    if daily_predictions:
        # Analizar evolución
        df_results = analyze_prediction_evolution(daily_predictions)
        
        print(f"\n🎉 ANÁLISIS COMPLETADO")
        print("=" * 30)
        print("✅ Consistencia de predicciones analizada")
        print("✅ Evolución de predicciones evaluada")
        print("✅ Comparación con máximo real realizada")
