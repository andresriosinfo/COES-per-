import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from efficient_hybrid_predictor import EfficientHybridPredictor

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

def simple_consistency_check():
    """
    Verificación simple de consistencia
    """
    print("🔍 VERIFICACIÓN SIMPLE DE CONSISTENCIA")
    print("=" * 40)
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
    # Verificar el máximo real primero
    print("📊 VERIFICANDO MÁXIMO REAL...")
    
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
    
    print(f"\n🔮 VERIFICANDO PREDICCIONES DEL MODELO...")
    
    # Probar predicciones para algunos días específicos
    test_dates = [
        datetime(2023, 7, 1).date(),   # 1 de julio
        datetime(2023, 7, 10).date(),  # 10 de julio
        datetime(2023, 7, 20).date(),  # 20 de julio
        datetime(2023, 7, 25).date(),  # 25 de julio
        datetime(2023, 7, 30).date()   # 30 de julio
    ]
    
    predictions_summary = []
    
    for test_date in test_dates:
        print(f"\n📅 Día {test_date.day} de julio:")
        
        # Predecir para algunos días del mes
        sample_dates = [
            datetime(2023, 7, 4).date(),
            datetime(2023, 7, 14).date(),
            datetime(2023, 7, 21).date(),
            datetime(2023, 7, 25).date(),
            datetime(2023, 7, 28).date()
        ]
        
        day_predictions = []
        
        for sample_date in sample_dates:
            try:
                predictions = model.predict_daily_demand_simple(sample_date)
                if predictions is not None:
                    evening_values = []
                    for hora, pred in predictions.items():
                        if 18 <= hora <= 23:
                            evening_values.append(pred['prediccion_final'])
                    
                    if evening_values:
                        max_evening = max(evening_values)
                        day_predictions.append({
                            'date': sample_date,
                            'max_evening': max_evening
                        })
            except:
                continue
        
        if day_predictions:
            # Encontrar el día con máximo predicho
            max_pred = max(day_predictions, key=lambda x: x['max_evening'])
            
            print(f"   🏆 Predicción: Día {max_pred['date'].day} de julio")
            print(f"   📊 Valor: {max_pred['max_evening']:.2f} MW")
            
            predictions_summary.append({
                'prediction_date': test_date,
                'predicted_max_day': max_pred['date'].day,
                'predicted_max_value': max_pred['max_evening']
            })
    
    # Analizar consistencia
    if predictions_summary:
        print(f"\n📈 ANÁLISIS DE CONSISTENCIA:")
        
        df_summary = pd.DataFrame(predictions_summary)
        
        print("📊 EVOLUCIÓN DE PREDICCIONES:")
        print("   Día | Predicción | Valor")
        print("   ----|------------|-------")
        
        for _, row in df_summary.iterrows():
            day_num = row['prediction_date'].day
            pred_day = row['predicted_max_day']
            value = row['predicted_max_value']
            print(f"   {day_num:2d}  | {pred_day:2d} de julio | {value:6.2f}")
        
        # Verificar si siempre predijo el mismo día
        unique_predictions = df_summary['predicted_max_day'].nunique()
        print(f"\n🔍 ANÁLISIS DE CONSISTENCIA:")
        print(f"   • Días únicos predichos como máximo: {unique_predictions}")
        
        if unique_predictions == 1:
            print(f"   ⚠️  ADVERTENCIA: El modelo siempre predijo el mismo día como máximo")
            print(f"   ⚠️  Esto podría indicar sobreajuste o falta de sensibilidad")
        else:
            print(f"   ✅ El modelo mostró variabilidad en sus predicciones")
        
        # Contar predicciones por día
        max_day_counts = df_summary['predicted_max_day'].value_counts()
        print(f"\n📊 DÍAS PREDICHOS COMO MÁXIMO:")
        for day, count in max_day_counts.items():
            print(f"   • Día {day}: {count} veces")
        
        # Verificar si predijo el día 25 (máximo real)
        predictions_for_25 = df_summary[df_summary['predicted_max_day'] == 25]
        print(f"\n🎯 COMPARACIÓN CON EL MÁXIMO REAL (25 de julio):")
        if len(predictions_for_25) > 0:
            print(f"   • Veces que predijo el día 25: {len(predictions_for_25)}")
            print(f"   • Porcentaje de aciertos: {len(predictions_for_25)/len(df_summary)*100:.1f}%")
        else:
            print(f"   • El modelo nunca predijo el día 25 como máximo")
            print(f"   • Porcentaje de aciertos: 0%")
    
    return predictions_summary

if __name__ == "__main__":
    print("🚀 ANÁLISIS DE CONSISTENCIA DE PREDICCIONES")
    print("=" * 55)
    print("Verificando si el modelo predice siempre el mismo día como máximo")
    print()
    
    # Verificación simple
    results = simple_consistency_check()
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 30)
    print("✅ Consistencia de predicciones analizada")
    print("✅ Comparación con máximo real realizada")
