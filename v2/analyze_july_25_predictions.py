import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def analyze_july_25_predictions():
    """Analizar cuántos días predice que el máximo será el 25 de julio"""
    print("🎯 ANÁLISIS: ¿CUÁNTOS DÍAS PREDICEN EL 25 DE JULIO COMO MÁXIMO?")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    
    # Variables
    features = [
        'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL', 'TEMPERATURA'
    ]
    
    # Análisis día a día
    predictions_25 = []
    
    for day in range(1, 32):  # 1 al 31 de julio
        current_date = datetime(2025, 7, day).date()
        
        print(f"\n📅 DÍA {day} DE JULIO:")
        
        # Datos históricos para entrenamiento (hasta el día anterior)
        train_data = pipeline.df[
            (pipeline.df['FECHA_DATE'] < current_date) &
            (pipeline.df['FECHA_DATE'] >= current_date - timedelta(days=30)) &
            (pipeline.df['HORA'] >= 18) &
            (pipeline.df['HORA'] <= 23)
        ].copy()
        
        # Datos de julio para prueba
        test_data = pipeline.df[
            (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
            (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
            (pipeline.df['HORA'] >= 18) &
            (pipeline.df['HORA'] <= 23)
        ].copy()
        
        if len(train_data) == 0:
            print(f"   ❌ No hay datos de entrenamiento")
            continue
        
        # Agregar temperatura
        def add_temperature(df):
            df = df.copy()
            temperatures = []
            
            for _, row in df.iterrows():
                month = row['MES']
                hour = row['HORA']
                
                # Temperatura promedio de Lima en julio
                if month == 7:  # Julio
                    base_temp = 16.5
                    if hour in range(0, 6):  # Madrugada
                        temp_factor = 0.85
                    elif hour in range(6, 12):  # Mañana
                        temp_factor = 0.95
                    elif hour in range(12, 18):  # Tarde
                        temp_factor = 1.05
                    else:  # Noche
                        temp_factor = 0.90
                    
                    temperature = base_temp + (temp_factor - 1) * 3
                else:
                    temperature = 16.5
                
                temperatures.append(temperature)
            
            df['TEMPERATURA'] = temperatures
            return df
        
        train_data_temp = add_temperature(train_data)
        test_data_temp = add_temperature(test_data)
        
        # Preparar datos
        X_train = train_data_temp[features].values
        y_train = train_data_temp['EJECUTADO'].values
        X_test = test_data_temp[features].values
        y_test = test_data_temp['EJECUTADO'].values
        
        # Entrenar modelo
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Predecir
        y_pred = model.predict(X_test)
        
        # Análisis por día
        test_data_temp['PREDICTED'] = y_pred
        daily_maxes_pred = test_data_temp.groupby('FECHA_DATE')['PREDICTED'].max()
        
        max_day_pred = daily_maxes_pred.idxmax()
        max_value_pred = daily_maxes_pred.max()
        
        # Verificar si predice el día 25
        day_25_pred_value = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
        is_day_25_max = (max_day_pred.day == 25)
        
        predictions_25.append({
            'day': day,
            'current_date': current_date,
            'max_day_pred': max_day_pred.day,
            'max_value_pred': max_value_pred,
            'day_25_value': day_25_pred_value,
            'is_day_25_max': is_day_25_max,
            'train_samples': len(train_data)
        })
        
        print(f"   📊 Entrenamiento: {len(train_data)} registros")
        print(f"   🎯 Día máximo PREDICHO: {max_day_pred.day}")
        print(f"   🎯 Valor máximo PREDICHO: {max_value_pred:.2f} MW")
        print(f"   📅 Valor día 25: {day_25_pred_value:.2f} MW")
        
        if is_day_25_max:
            print(f"   ✅ PREDICE EL DÍA 25 COMO MÁXIMO")
        else:
            print(f"   ❌ NO predice el día 25 como máximo")
    
    # Análisis de resultados
    print(f"\n📊 RESUMEN DE PREDICCIONES DEL DÍA 25:")
    print("=" * 70)
    
    df_results = pd.DataFrame(predictions_25)
    
    # Días que predicen el 25 como máximo
    days_predicting_25 = df_results[df_results['is_day_25_max']]['day'].tolist()
    
    print(f"✅ Días que predicen el 25 como máximo: {len(days_predicting_25)}/31")
    print(f"   Días: {days_predicting_25}")
    
    # Días que NO predicen el 25
    days_not_predicting_25 = df_results[~df_results['is_day_25_max']]['day'].tolist()
    print(f"❌ Días que NO predicen el 25: {len(days_not_predicting_25)}/31")
    print(f"   Días: {days_not_predicting_25}")
    
    # Análisis de valores del día 25
    print(f"\n📈 ANÁLISIS DE VALORES DEL DÍA 25:")
    day_25_values = df_results['day_25_value'].tolist()
    print(f"   • Valor promedio del día 25: {np.mean(day_25_values):.2f} MW")
    print(f"   • Valor mínimo del día 25: {np.min(day_25_values):.2f} MW")
    print(f"   • Valor máximo del día 25: {np.max(day_25_values):.2f} MW")
    
    # Días donde el día 25 tiene el valor más alto
    days_25_highest = df_results[df_results['day_25_value'] == df_results['max_value_pred']]['day'].tolist()
    print(f"\n🏆 Días donde el día 25 tiene el valor más alto: {len(days_25_highest)}")
    print(f"   Días: {days_25_highest}")
    
    # Evolución de la predicción del día 25
    print(f"\n📊 EVOLUCIÓN DE LA PREDICCIÓN DEL DÍA 25:")
    for i, row in df_results.iterrows():
        day = row['day']
        day_25_val = row['day_25_value']
        max_val = row['max_value_pred']
        is_max = row['is_day_25_max']
        
        status = "✅ MÁXIMO" if is_max else "❌ NO MÁXIMO"
        print(f"   Día {day:2d}: {day_25_val:7.2f} MW (vs {max_val:7.2f} MW) {status}")
    
    # Guardar resultados
    df_results.to_csv('predicciones_dia_25_julio.csv', index=False)
    print(f"\n💾 Resultados guardados en: predicciones_dia_25_julio.csv")
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    analyze_july_25_predictions()


