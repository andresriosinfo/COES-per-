import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_random_forest_quick():
    """Probar Random Forest de manera rápida"""
    print("🚀 PRUEBA RÁPIDA CON RANDOM FOREST")
    print("=" * 50)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Entrenar modelo con menos árboles para ser más rápido
    model = RandomForestRegressor(
        n_estimators=20,  # Menos árboles
        max_depth=8,     # Menos profundidad
        random_state=42
    )
    
    # Preparar datos de entrenamiento (solo últimos 30 días antes del 1 de julio)
    current_date = datetime(2025, 7, 1).date()
    historical_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] < current_date) &
        (pipeline.df['FECHA_DATE'] >= current_date - timedelta(days=30))
    ].copy()
    
    print(f"📊 Datos de entrenamiento: {len(historical_data)} registros")
    
    if len(historical_data) == 0:
        print("❌ No hay datos para entrenar")
        return
    
    # Características simples
    feature_columns = ['HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES']
    X = historical_data[feature_columns].values
    y = historical_data['EJECUTADO'].values
    
    print(f"📊 Características: {X.shape}")
    
    # Entrenar
    print("🔧 Entrenando Random Forest...")
    model.fit(X, y)
    print("✅ Entrenamiento completado")
    
    # Predecir para cada día de julio
    predictions = []
    
    for day in range(1, 32):
        target_date = datetime(2025, 7, day)
        
        # Probar diferentes horas vespertinas
        max_pred = 0
        max_hour = 19
        
        for hour in range(18, 24):
            features = [[hour, target_date.weekday(), day, 7]]
            pred = model.predict(features)[0]
            
            if pred > max_pred:
                max_pred = pred
                max_hour = hour
        
        predictions.append({
            'day': day,
            'value': max_pred,
            'hour': max_hour
        })
    
    # Encontrar el máximo
    max_pred = max(predictions, key=lambda x: x['value'])
    
    print(f"\n🏆 MÁXIMO PREDICHO CON RANDOM FOREST:")
    print(f"   • Día: {max_pred['day']}")
    print(f"   • Valor: {max_pred['value']:.2f} MW")
    print(f"   • Hora: {max_pred['hour']}:00")
    
    # Verificar si es correcto
    if max_pred['day'] == 25:
        print(f"   ✅ CORRECTO: Predice día 25")
    else:
        print(f"   ❌ INCORRECTO: Predice día {max_pred['day']}")
    
    # Mostrar top 5
    sorted_preds = sorted(predictions, key=lambda x: x['value'], reverse=True)
    print(f"\n🔥 TOP 5 PREDICCIONES:")
    for i, pred in enumerate(sorted_preds[:5], 1):
        print(f"   {i}. Día {pred['day']}: {pred['value']:.2f} MW a las {pred['hour']}:00")
    
    print(f"\n🎉 PRUEBA COMPLETADA")

if __name__ == "__main__":
    test_random_forest_quick()


