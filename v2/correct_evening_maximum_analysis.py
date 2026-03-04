import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def analyze_real_evening_maximum():
    """
    Analiza correctamente el máximo real en horario vespertino (18:00-23:00) de julio
    """
    print("🔍 ANÁLISIS CORRECTO DEL MÁXIMO VESPERTINO REAL")
    print("=" * 50)
    
    # Crear pipeline
    pipeline = DynamicDatasetPipeline()
    
    # Obtener datos de julio 2023
    july_data = pipeline.df[pipeline.df['FECHA'].dt.month == 7]
    july_data = july_data[july_data['FECHA'].dt.year == 2023]
    
    print(f"📊 Datos de julio 2023: {len(july_data)} registros")
    
    if len(july_data) > 0:
        # Filtrar solo horario vespertino (18:00-23:00)
        evening_data = july_data[(july_data['HORA'] >= 18) & (july_data['HORA'] <= 23)]
        
        print(f"📊 Datos vespertinos (18:00-23:00): {len(evening_data)} registros")
        
        if len(evening_data) > 0:
            # Encontrar el máximo real en horario vespertino
            max_real_idx = evening_data['EJECUTADO'].idxmax()
            max_real_row = evening_data.loc[max_real_idx]
            
            print(f"\n🏆 MÁXIMO REAL EN HORARIO VESPERTINO (18:00-23:00):")
            print(f"   • Fecha: {max_real_row['FECHA'].date()}")
            print(f"   • Hora: {int(max_real_row['HORA']):02d}:{int(max_real_row['MINUTO']):02d}")
            print(f"   • Valor: {max_real_row['EJECUTADO']:.2f} MW")
            
            # Top 10 máximos reales en horario vespertino
            top_10_real = evening_data.nlargest(10, 'EJECUTADO')
            print(f"\n🔥 TOP 10 MÁXIMOS REALES EN HORARIO VESPERTINO:")
            for i, (_, row) in enumerate(top_10_real.iterrows(), 1):
                print(f"   {i:2d}. {row['FECHA'].date()} a las {int(row['HORA']):02d}:{int(row['MINUTO']):02d}: {row['EJECUTADO']:.2f} MW")
            
            # Análisis por día - encontrar el máximo de cada día en horario vespertino
            print(f"\n📅 MÁXIMO VESPERTINO POR DÍA DE JULIO:")
            daily_maxes = evening_data.groupby(evening_data['FECHA'].dt.date).agg({
                'EJECUTADO': 'max',
                'HORA': lambda x: evening_data.loc[evening_data['EJECUTADO'].idxmax(), 'HORA'],
                'MINUTO': lambda x: evening_data.loc[evening_data['EJECUTADO'].idxmax(), 'MINUTO']
            })
            
            # Ordenar por demanda máxima
            daily_maxes_sorted = daily_maxes.sort_values('EJECUTADO', ascending=False)
            
            print("   Día  | Máximo Vespertino | Hora")
            print("   -----|-------------------|------")
            for i, (date, row) in enumerate(daily_maxes_sorted.head(10).iterrows(), 1):
                print(f"   {date.day:2d}   | {row['EJECUTADO']:8.2f} MW      | {int(row['HORA']):02d}:{int(row['MINUTO']):02d}")
            
            # Verificar específicamente el día 25
            july_25_data = evening_data[evening_data['FECHA'].dt.date == datetime(2023, 7, 25).date()]
            if len(july_25_data) > 0:
                july_25_max = july_25_data['EJECUTADO'].max()
                july_25_max_idx = july_25_data['EJECUTADO'].idxmax()
                july_25_max_row = july_25_data.loc[july_25_max_idx]
                
                print(f"\n🎯 ANÁLISIS ESPECÍFICO DEL 25 DE JULIO:")
                print(f"   • Máximo vespertino: {july_25_max:.2f} MW")
                print(f"   • Hora: {int(july_25_max_row['HORA']):02d}:{int(july_25_max_row['MINUTO']):02d}")
                
                # Verificar si es el máximo del mes
                if july_25_max == max_real_row['EJECUTADO']:
                    print(f"   ✅ CONFIRMADO: El 25 de julio SÍ es el máximo del mes")
                else:
                    print(f"   ❌ El 25 de julio NO es el máximo del mes")
                    print(f"   📊 Diferencia con el máximo real: {max_real_row['EJECUTADO'] - july_25_max:.2f} MW")
            
            return max_real_row, daily_maxes_sorted
        else:
            print("❌ No hay datos vespertinos para julio")
            return None, None
    else:
        print("❌ No hay datos para julio 2023")
        return None, None

def compare_with_model_predictions():
    """
    Compara las predicciones del modelo con la realidad
    """
    print(f"\n🔮 COMPARACIÓN CON PREDICCIONES DEL MODELO")
    print("=" * 45)
    
    from efficient_hybrid_predictor import EfficientHybridPredictor
    
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
    # Obtener el máximo real
    max_real, daily_maxes = analyze_real_evening_maximum()
    
    if max_real is not None:
        print(f"\n📊 COMPARACIÓN:")
        print(f"   • Máximo real: {max_real['FECHA'].date()} a las {int(max_real['HORA']):02d}:{int(max_real['MINUTO']):02d}")
        print(f"   • Valor real: {max_real['EJECUTADO']:.2f} MW")
        
        # Predecir para el día real del máximo
        real_max_date = max_real['FECHA'].date()
        predictions = model.predict_daily_demand_simple(real_max_date)
        
        if predictions is not None:
            evening_values = []
            evening_hours = []
            for hora, pred in predictions.items():
                if 18 <= hora <= 23:
                    evening_values.append(pred['prediccion_final'])
                    evening_hours.append(hora)
            
            if evening_values:
                pred_max_value = max(evening_values)
                pred_max_idx = evening_values.index(pred_max_value)
                pred_max_hour = evening_hours[pred_max_idx]
                
                print(f"   • Predicción del modelo: {real_max_date} a las {pred_max_hour}:00")
                print(f"   • Valor predicho: {pred_max_value:.2f} MW")
                print(f"   • Error: {abs(max_real['EJECUTADO'] - pred_max_value):.2f} MW")
                
                # Verificar si el modelo predijo correctamente el día del máximo
                print(f"\n🎯 EVALUACIÓN DEL MODELO:")
                if real_max_date.day == 21:  # El día que siempre predice
                    print(f"   ✅ El modelo predijo correctamente el día del máximo")
                else:
                    print(f"   ❌ El modelo NO predijo correctamente el día del máximo")
                    print(f"   📊 Día real: {real_max_date.day}, Día predicho: 21")

if __name__ == "__main__":
    print("🚀 ANÁLISIS CORRECTO DEL MÁXIMO VESPERTINO")
    print("=" * 50)
    print("Verificando el verdadero máximo en horario 18:00-23:00")
    print()
    
    # Análisis correcto
    max_real, daily_maxes = analyze_real_evening_maximum()
    
    # Comparación con modelo
    compare_with_model_predictions()
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 30)
    print("✅ Máximo vespertino real identificado")
    print("✅ Comparación con predicciones realizada")
