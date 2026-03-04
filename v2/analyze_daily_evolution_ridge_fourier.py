import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def create_simple_fourier_features(df):
    """Crear características de Fourier simples y efectivas"""
    df = df.copy()
    
    # Características cíclicas básicas (solo las más importantes)
    df['HORA_SIN'] = np.sin(2 * np.pi * df['HORA'] / 24)
    df['HORA_COS'] = np.cos(2 * np.pi * df['HORA'] / 24)
    df['DIA_SEMANA_SIN'] = np.sin(2 * np.pi * df['DIA_SEMANA'] / 7)
    df['DIA_SEMANA_COS'] = np.cos(2 * np.pi * df['DIA_SEMANA'] / 7)
    df['DIA_NUM_SIN'] = np.sin(2 * np.pi * df['DIA_NUM'] / 31)
    df['DIA_NUM_COS'] = np.cos(2 * np.pi * df['DIA_NUM'] / 31)
    
    # Segundo armónico solo para hora (el más importante)
    df['HORA_SIN_2'] = np.sin(4 * np.pi * df['HORA'] / 24)
    df['HORA_COS_2'] = np.cos(4 * np.pi * df['HORA'] / 24)
    
    return df

def analyze_daily_evolution_ridge_fourier():
    """Analizar evolución día a día con Ridge Regression y Fourier"""
    print("🌊 EVOLUCIÓN DÍA A DÍA CON RIDGE REGRESSION + FOURIER")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Variables base + características de Fourier simples
    base_features = [
        'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    fourier_features = [
        'HORA_SIN', 'HORA_COS', 'HORA_SIN_2', 'HORA_COS_2',
        'DIA_SEMANA_SIN', 'DIA_SEMANA_COS',
        'DIA_NUM_SIN', 'DIA_NUM_COS'
    ]
    
    all_features = base_features + fourier_features
    
    print(f"🔧 Variables base: {len(base_features)}")
    print(f"🌊 Características de Fourier: {len(fourier_features)}")
    print(f"🔧 Total variables: {len(all_features)}")
    
    # Análisis día a día
    results = []
    
    for day in range(1, 32):  # 1 al 31 de julio
        current_date = datetime(2025, 7, day).date()
        
        print(f"\n📅 DÍA {day} DE JULIO:")
        print(f"   Fecha actual: {current_date}")
        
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
        
        # Crear características de Fourier
        train_data_fourier = create_simple_fourier_features(train_data)
        test_data_fourier = create_simple_fourier_features(test_data)
        
        # Preparar datos
        X_train = train_data_fourier[all_features].values
        y_train = train_data_fourier['EJECUTADO'].values
        X_test = test_data_fourier[all_features].values
        y_test = test_data_fourier['EJECUTADO'].values
        
        # Normalizar características
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Entrenar Ridge Regression
        model = Ridge(alpha=1.0, random_state=42)
        model.fit(X_train_scaled, y_train)
        
        # Predecir
        y_pred = model.predict(X_test_scaled)
        
        # Métricas
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Análisis por día
        test_data_fourier['PREDICTED'] = y_pred
        daily_maxes_real = test_data_fourier.groupby('FECHA_DATE')['EJECUTADO'].max()
        daily_maxes_pred = test_data_fourier.groupby('FECHA_DATE')['PREDICTED'].max()
        
        max_day_real = daily_maxes_real.idxmax()
        max_day_pred = daily_maxes_pred.idxmax()
        
        # Verificar si predice el día 25
        day_25_pred_value = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
        is_day_25_max = (max_day_pred.day == 25)
        
        # Calcular días de anticipación
        days_ahead = 25 - day if day < 25 else 0
        
        # Guardar resultados
        results.append({
            'day': day,
            'current_date': current_date,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'max_day_real': max_day_real.day,
            'max_day_pred': max_day_pred.day,
            'max_value_real': daily_maxes_real.max(),
            'max_value_pred': daily_maxes_pred.max(),
            'day_25_value': day_25_pred_value,
            'is_day_25_max': is_day_25_max,
            'correct_prediction': max_day_real.day == max_day_pred.day,
            'days_ahead': days_ahead,
            'train_samples': len(train_data),
            'test_samples': len(test_data)
        })
        
        print(f"   📊 Entrenamiento: {len(train_data)} registros")
        print(f"   📈 R²: {r2:.4f}")
        print(f"   📈 MAE: {mae:.2f} MW")
        print(f"   🎯 Día máximo REAL: {max_day_real.day}")
        print(f"   🎯 Día máximo PREDICHO: {max_day_pred.day}")
        print(f"   📅 Valor día 25: {day_25_pred_value:.2f} MW")
        print(f"   ⏰ Días de anticipación: {days_ahead}")
        
        if is_day_25_max:
            print(f"   ✅ PREDICE EL DÍA 25 COMO MÁXIMO")
            if days_ahead >= 7:
                print(f"   🎉 ¡PREDICCIÓN CON MÁS DE UNA SEMANA DE ANTICIPACIÓN!")
        else:
            print(f"   ❌ NO predice el día 25 como máximo")
    
    # Análisis de evolución
    print(f"\n📊 ANÁLISIS DE EVOLUCIÓN:")
    print("=" * 70)
    
    df_results = pd.DataFrame(results)
    
    # Días con predicción correcta del día 25
    days_predicting_25 = df_results[df_results['is_day_25_max']]['day'].tolist()
    print(f"✅ Días que predicen el 25 como máximo: {len(days_predicting_25)}/31")
    print(f"   Días: {days_predicting_25}")
    
    # Días con predicción correcta del día real
    correct_days = df_results[df_results['correct_prediction']]['day'].tolist()
    print(f"\n🎯 Días con predicción correcta del día real: {len(correct_days)}/31")
    print(f"   Días: {correct_days}")
    
    # Análisis de anticipación
    print(f"\n⏰ ANÁLISIS DE ANTICIPACIÓN:")
    early_predictions = df_results[df_results['is_day_25_max'] & (df_results['days_ahead'] >= 7)]
    if len(early_predictions) > 0:
        print(f"   🎉 Días con predicción correcta Y más de una semana de anticipación:")
        for _, row in early_predictions.iterrows():
            print(f"   • Día {row['day']}: {row['days_ahead']} días de anticipación")
    else:
        print(f"   ❌ No hay predicciones correctas con más de una semana de anticipación")
    
    # Evolución de métricas
    print(f"\n📈 EVOLUCIÓN DE MÉTRICAS:")
    print(f"   • R² promedio: {df_results['r2'].mean():.4f}")
    print(f"   • R² mínimo: {df_results['r2'].min():.4f}")
    print(f"   • R² máximo: {df_results['r2'].max():.4f}")
    print(f"   • MAE promedio: {df_results['mae'].mean():.2f} MW")
    print(f"   • MAE mínimo: {df_results['mae'].min():.2f} MW")
    print(f"   • MAE máximo: {df_results['mae'].max():.2f} MW")
    
    # Análisis de días predichos
    print(f"\n🎯 ANÁLISIS DE DÍAS PREDICHOS:")
    predicted_days = df_results['max_day_pred'].value_counts()
    print(f"   Días más predichos:")
    for day, count in predicted_days.head(5).items():
        print(f"   • Día {day}: {count} veces")
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • Modelo anterior (Random Forest): 6/31 días correctos")
    print(f"   • Modelo Ridge + Fourier: {len(correct_days)}/31 días correctos")
    
    if len(correct_days) > 6:
        print(f"   ✅ MEJOR que el modelo anterior")
    elif len(correct_days) < 6:
        print(f"   ❌ PEOR que el modelo anterior")
    else:
        print(f"   ➖ IGUAL que el modelo anterior")
    
    # Guardar resultados
    df_results.to_csv('evolucion_ridge_fourier.csv', index=False)
    print(f"\n💾 Resultados guardados en: evolucion_ridge_fourier.csv")
    
    print(f"\n🎉 ANÁLISIS DE EVOLUCIÓN COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    analyze_daily_evolution_ridge_fourier()


