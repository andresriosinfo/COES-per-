import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def predict_maximum_day():
    """Predecir SOLO el día del máximo mensual"""
    print("🚀 PREDICCIÓN DEL DÍA MÁXIMO")
    print("=" * 40)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Entrenar modelo para predecir el máximo vespertino de cada día
    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        random_state=42
    )
    
    # Preparar datos de entrenamiento
    current_date = datetime(2025, 7, 1).date()
    historical_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] < current_date) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"📊 Datos vespertinos históricos: {len(historical_data)} registros")
    
    if len(historical_data) == 0:
        print("❌ No hay datos para entrenar")
        return
    
    # Agrupar por día y encontrar el máximo vespertino de cada día
    daily_maxes = historical_data.groupby('FECHA_DATE').agg({
        'EJECUTADO': 'max',
        'HORA': 'first',
        'DIA_SEMANA': 'first',
        'DIA_NUM': 'first',
        'MES': 'first'
    }).reset_index()
    
    print(f"📊 Días con datos: {len(daily_maxes)}")
    
    # Características para el modelo
    X = daily_maxes[['DIA_SEMANA', 'DIA_NUM', 'MES']].values
    y = daily_maxes['EJECUTADO'].values
    
    print(f"📊 Características: {X.shape}")
    
    # Entrenar modelo
    print("🔧 Entrenando modelo...")
    model.fit(X, y)
    print("✅ Entrenamiento completado")
    
    # Predecir para cada día de julio
    predictions = []
    
    for day in range(1, 32):
        target_date = datetime(2025, 7, day)
        
        # Características del día
        features = [[target_date.weekday(), day, 7]]
        
        # Predecir máximo vespertino para este día
        predicted_max = model.predict(features)[0]
        
        predictions.append({
            'day': day,
            'predicted_max': predicted_max
        })
    
    # Encontrar el día con máximo predicho
    max_day_pred = max(predictions, key=lambda x: x['predicted_max'])
    
    print(f"\n🏆 DÍA MÁXIMO PREDICHO:")
    print(f"   • Día: {max_day_pred['day']}")
    print(f"   • Valor predicho: {max_day_pred['predicted_max']:.2f} MW")
    
    # Verificar si es correcto
    if max_day_pred['day'] == 25:
        print(f"   ✅ CORRECTO: Predice día 25")
    else:
        print(f"   ❌ INCORRECTO: Predice día {max_day_pred['day']}")
    
    # Mostrar top 5 días predichos
    sorted_preds = sorted(predictions, key=lambda x: x['predicted_max'], reverse=True)
    print(f"\n🔥 TOP 5 DÍAS PREDICHOS:")
    for i, pred in enumerate(sorted_preds[:5], 1):
        print(f"   {i}. Día {pred['day']}: {pred['predicted_max']:.2f} MW")
    
    print(f"\n🎉 PREDICCIÓN COMPLETADA")
    print("=" * 30)

if __name__ == "__main__":
    predict_maximum_day()


