import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def debug_final_month_prediction():
    """Debuggear por qué el modelo no predice el día 25 al final del mes"""
    print("🔍 DEBUG: ¿Por qué no predice el día 25 al final del mes?")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Verificar datos del día 25
    day_25_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] == datetime(2025, 7, 25).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"\n📅 DATOS DEL DÍA 25:")
    print(f"   Registros encontrados: {len(day_25_data)}")
    if len(day_25_data) > 0:
        print(f"   PROG_DIARIA: {day_25_data['PROG_DIARIA'].iloc[0]:.2f} MW")
        print(f"   EJECUTADO máximo: {day_25_data['EJECUTADO'].max():.2f} MW")
        print(f"   EJECUTADO promedio: {day_25_data['EJECUTADO'].mean():.2f} MW")
    
    # Verificar datos del día 17
    day_17_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] == datetime(2025, 7, 17).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"\n📅 DATOS DEL DÍA 17:")
    print(f"   Registros encontrados: {len(day_17_data)}")
    if len(day_17_data) > 0:
        print(f"   PROG_DIARIA: {day_17_data['PROG_DIARIA'].iloc[0]:.2f} MW")
        print(f"   EJECUTADO máximo: {day_17_data['EJECUTADO'].max():.2f} MW")
        print(f"   EJECUTADO promedio: {day_17_data['EJECUTADO'].mean():.2f} MW")
    
    # Verificar datos del día 31 (final del mes)
    day_31_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] == datetime(2025, 7, 31).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"\n📅 DATOS DEL DÍA 31:")
    print(f"   Registros encontrados: {len(day_31_data)}")
    if len(day_31_data) > 0:
        print(f"   PROG_DIARIA: {day_31_data['PROG_DIARIA'].iloc[0]:.2f} MW")
        print(f"   EJECUTADO máximo: {day_31_data['EJECUTADO'].max():.2f} MW")
        print(f"   EJECUTADO promedio: {day_31_data['EJECUTADO'].mean():.2f} MW")
    
    # Verificar datos históricos hasta el día 30
    historical_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] < datetime(2025, 7, 31).date()) &
        (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"\n📅 DATOS HISTÓRICOS (1-30 de julio):")
    print(f"   Registros encontrados: {len(historical_data)}")
    
    # Calcular máximos por día
    daily_maxes = historical_data.groupby('FECHA_DATE')['EJECUTADO'].max()
    print(f"   Máximo real del mes: {daily_maxes.max():.2f} MW")
    print(f"   Día del máximo real: {daily_maxes.idxmax().day}")
    
    # Verificar si el día 25 está en los datos históricos
    day_25_in_historical = datetime(2025, 7, 25).date() in daily_maxes.index
    print(f"   ¿Día 25 está en datos históricos?: {day_25_in_historical}")
    
    if day_25_in_historical:
        print(f"   Valor del día 25 en históricos: {daily_maxes[datetime(2025, 7, 25).date()]:.2f} MW")
    
    # Ahora vamos a simular el entrenamiento del día 31
    print(f"\n🔧 SIMULANDO ENTRENAMIENTO DEL DÍA 31:")
    
    # Datos de entrenamiento (hasta el día 30)
    train_data = historical_data.copy()
    
    # Datos de prueba (todo julio)
    test_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"   Datos de entrenamiento: {len(train_data)} registros")
    print(f"   Datos de prueba: {len(test_data)} registros")
    
    # Preparar datos
    X_train = train_data[['PROG_DIARIA']].values
    y_train = train_data['EJECUTADO'].values
    X_test = test_data[['PROG_DIARIA']].values
    y_test = test_data['EJECUTADO'].values
    
    # Normalizar características
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Entrenar modelo
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Predecir
    y_pred = model.predict(X_test_scaled)
    
    # Análisis por día
    test_data['PREDICTED'] = y_pred
    daily_maxes_pred = test_data.groupby('FECHA_DATE')['PREDICTED'].max()
    
    print(f"\n🎯 PREDICCIONES DEL MODELO:")
    print(f"   Día máximo predicho: {daily_maxes_pred.idxmax().day}")
    print(f"   Valor máximo predicho: {daily_maxes_pred.max():.2f} MW")
    
    # Verificar valores específicos
    day_25_pred = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
    day_17_pred = daily_maxes_pred.get(datetime(2025, 7, 17).date(), 0)
    
    print(f"\n📊 VALORES ESPECÍFICOS:")
    print(f"   Día 25 predicho: {day_25_pred:.2f} MW")
    print(f"   Día 17 predicho: {day_17_pred:.2f} MW")
    print(f"   Diferencia: {day_17_pred - day_25_pred:.2f} MW")
    
    # Verificar coeficientes del modelo
    print(f"\n🔧 COEFICIENTES DEL MODELO:")
    print(f"   Coeficiente PROG_DIARIA: {model.coef_[0]:.4f}")
    print(f"   Intercepto: {model.intercept_:.4f}")
    
    # Verificar valores de programación
    print(f"\n📈 VALORES DE PROGRAMACIÓN:")
    prog_values = test_data.groupby('FECHA_DATE')['PROG_DIARIA'].first()
    print(f"   PROG_DIARIA día 25: {prog_values[datetime(2025, 7, 25).date()]:.2f} MW")
    print(f"   PROG_DIARIA día 17: {prog_values[datetime(2025, 7, 17).date()]:.2f} MW")
    print(f"   Diferencia: {prog_values[datetime(2025, 7, 17).date()] - prog_values[datetime(2025, 7, 25).date()]:.2f} MW")
    
    # Verificar si el modelo está usando datos históricos correctamente
    print(f"\n🔍 VERIFICACIÓN DE DATOS HISTÓRICOS:")
    print(f"   ¿El modelo tiene datos del día 25?: {datetime(2025, 7, 25).date() in train_data['FECHA_DATE'].values}")
    print(f"   ¿El modelo tiene datos del día 17?: {datetime(2025, 7, 17).date() in train_data['FECHA_DATE'].values}")
    
    # Verificar si hay algún problema con el filtrado
    print(f"\n🔍 VERIFICACIÓN DE FILTRADO:")
    print(f"   Fecha mínima en train_data: {train_data['FECHA_DATE'].min()}")
    print(f"   Fecha máxima en train_data: {train_data['FECHA_DATE'].max()}")
    print(f"   Fecha mínima en test_data: {test_data['FECHA_DATE'].min()}")
    print(f"   Fecha máxima en test_data: {test_data['FECHA_DATE'].max()}")
    
    # Verificar si hay algún problema con el modelo
    print(f"\n🔍 VERIFICACIÓN DEL MODELO:")
    print(f"   ¿Modelo entrenado?: {hasattr(model, 'coef_')}")
    print(f"   ¿Modelo tiene intercepto?: {hasattr(model, 'intercept_')}")
    print(f"   ¿Modelo tiene coeficientes?: {len(model.coef_) > 0}")
    
    print(f"\n🎉 DEBUG COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    debug_final_month_prediction()


