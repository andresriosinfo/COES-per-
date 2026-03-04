import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_proper_neural_network():
    """Probar red neuronal bien configurada"""
    print("🧠 PRUEBA CON RED NEURONAL BIEN CONFIGURADA")
    print("=" * 60)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
    # Preparar datos
    current_date = datetime(2025, 7, 1).date()
    
    # Datos históricos para entrenamiento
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
    
    print(f"📊 Entrenamiento: {len(train_data)} registros")
    print(f"📊 Prueba: {len(test_data)} registros")
    
    if len(train_data) == 0 or len(test_data) == 0:
        print("❌ No hay datos suficientes")
        return
    
    # Todas las variables disponibles
    all_features = [
        'HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    print(f"🔧 Variables: {all_features}")
    
    # Preparar datos
    X_train = train_data[all_features].values
    y_train = train_data['EJECUTADO'].values
    X_test = test_data[all_features].values
    y_test = test_data['EJECUTADO'].values
    
    # Escalar características
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"📊 Características escaladas: {X_train_scaled.shape}")
    
    # Entrenar red neuronal bien configurada
    model = MLPRegressor(
        hidden_layer_sizes=(100, 50),  # Dos capas: 100 y 50 neuronas
        activation='relu',
        solver='adam',
        alpha=0.0001,  # Regularización L2 suave
        learning_rate='adaptive',
        learning_rate_init=0.001,  # Tasa de aprendizaje inicial
        max_iter=2000,  # Más iteraciones
        early_stopping=True,
        validation_fraction=0.15,  # 15% para validación
        n_iter_no_change=50,  # Paciencia para early stopping
        random_state=42,
        warm_start=False
    )
    
    print("🧠 Entrenando red neuronal bien configurada...")
    print("   ⏳ Esto puede tomar unos minutos...")
    
    model.fit(X_train_scaled, y_train)
    print("✅ Entrenamiento completado")
    
    # Mostrar información del entrenamiento
    print(f"📊 Iteraciones realizadas: {model.n_iter_}")
    print(f"📊 Pérdida final: {model.loss_:.4f}")
    
    # Predecir
    y_pred = model.predict(X_test_scaled)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📈 MÉTRICAS RED NEURONAL BIEN CONFIGURADA:")
    print(f"   • MAE: {mae:.2f} MW")
    print(f"   • RMSE: {rmse:.2f} MW")
    print(f"   • R²: {r2:.4f}")
    
    # Análisis por día
    test_data['PREDICTED'] = y_pred
    daily_maxes_real = test_data.groupby('FECHA_DATE')['EJECUTADO'].max()
    daily_maxes_pred = test_data.groupby('FECHA_DATE')['PREDICTED'].max()
    
    max_day_real = daily_maxes_real.idxmax()
    max_day_pred = daily_maxes_pred.idxmax()
    
    print(f"\n🎯 MÁXIMOS:")
    print(f"   • Día máximo REAL: {max_day_real.day}")
    print(f"   • Día máximo PREDICHO: {max_day_pred.day}")
    print(f"   • Valor máximo REAL: {daily_maxes_real.max():.2f} MW")
    print(f"   • Valor máximo PREDICHO: {daily_maxes_pred.max():.2f} MW")
    
    if max_day_real.day == max_day_pred.day:
        print(f"   ✅ CORRECTO: Predice día {max_day_pred.day}")
    else:
        print(f"   ❌ INCORRECTO: Predice día {max_day_pred.day} en lugar de {max_day_real.day}")
    
    # Top 5 días predichos
    daily_maxes_pred_sorted = daily_maxes_pred.sort_values(ascending=False)
    print(f"\n🔥 TOP 5 DÍAS PREDICHOS:")
    for i, (date, value) in enumerate(daily_maxes_pred_sorted.head().items(), 1):
        print(f"   {i}. Día {date.day}: {value:.2f} MW")
    
    # Comparación con XGBoost
    print(f"\n🔄 COMPARACIÓN CON XGBOOST:")
    print(f"   • XGBoost R²: 0.7451")
    print(f"   • Red Neuronal R²: {r2:.4f}")
    print(f"   • XGBoost MAE: 103.57 MW")
    print(f"   • Red Neuronal MAE: {mae:.2f} MW")
    
    if r2 > 0.7451:
        print(f"   ✅ MEJOR que XGBoost en R²")
    else:
        print(f"   ❌ PEOR que XGBoost en R²")
    
    if mae < 103.57:
        print(f"   ✅ MEJOR que XGBoost en MAE")
    else:
        print(f"   ❌ PEOR que XGBoost en MAE")
    
    # Análisis de evolución día a día con red neuronal bien configurada
    print(f"\n📈 ANÁLISIS DE EVOLUCIÓN DÍA A DÍA (RED NEURONAL)")
    print("=" * 60)
    
    daily_results = []
    
    # Analizar algunos días clave
    test_days = [1, 5, 10, 15, 20, 25, 30]
    
    for day in test_days:
        current_date = datetime(2025, 7, day).date()
        
        # Datos históricos para entrenamiento
        train_data_day = pipeline.df[
            (pipeline.df['FECHA_DATE'] < current_date) &
            (pipeline.df['FECHA_DATE'] >= current_date - timedelta(days=30)) &
            (pipeline.df['HORA'] >= 18) &
            (pipeline.df['HORA'] <= 23)
        ].copy()
        
        # Datos de julio para prueba
        test_data_day = pipeline.df[
            (pipeline.df['FECHA_DATE'] >= current_date) &
            (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
            (pipeline.df['HORA'] >= 18) &
            (pipeline.df['HORA'] <= 23)
        ].copy()
        
        if len(train_data_day) == 0 or len(test_data_day) == 0:
            continue
        
        # Entrenar modelo para este día
        model_day = MLPRegressor(
            hidden_layer_sizes=(80, 40),  # Dos capas más pequeñas
            activation='relu',
            solver='adam',
            alpha=0.0001,
            learning_rate='adaptive',
            learning_rate_init=0.001,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=42
        )
        
        X_train_day = train_data_day[all_features].values
        y_train_day = train_data_day['EJECUTADO'].values
        X_test_day = test_data_day[all_features].values
        y_test_day = test_data_day['EJECUTADO'].values
        
        # Escalar datos
        scaler_day = StandardScaler()
        X_train_day_scaled = scaler_day.fit_transform(X_train_day)
        X_test_day_scaled = scaler_day.transform(X_test_day)
        
        try:
            model_day.fit(X_train_day_scaled, y_train_day)
            
            # Predecir
            y_pred_day = model_day.predict(X_test_day_scaled)
            
            # Métricas
            mae_day = mean_absolute_error(y_test_day, y_pred_day)
            r2_day = r2_score(y_test_day, y_pred_day)
            
            # Análisis por día
            test_data_day['PREDICTED'] = y_pred_day
            daily_maxes_real_day = test_data_day.groupby('FECHA_DATE')['EJECUTADO'].max()
            daily_maxes_pred_day = test_data_day.groupby('FECHA_DATE')['PREDICTED'].max()
            
            max_day_real_day = daily_maxes_real_day.idxmax()
            max_day_pred_day = daily_maxes_pred_day.idxmax()
            
            daily_results.append({
                'day': day,
                'mae': mae_day,
                'r2': r2_day,
                'max_day_real': max_day_real_day.day,
                'max_day_pred': max_day_pred_day.day,
                'correct_prediction': max_day_real_day.day == max_day_pred_day.day
            })
            
            print(f"   Día {day}: Predice día {max_day_pred_day.day}, R²={r2_day:.3f}, MAE={mae_day:.1f}")
            
        except Exception as e:
            print(f"   Día {day}: Error - {str(e)}")
            continue
    
    if daily_results:
        df_results = pd.DataFrame(daily_results)
        
        # Métricas promedio
        avg_mae = df_results['mae'].mean()
        avg_r2 = df_results['r2'].mean()
        correct_predictions = df_results['correct_prediction'].sum()
        
        print(f"\n📈 MÉTRICAS PROMEDIO (RED NEURONAL BIEN CONFIGURADA):")
        print(f"   • MAE promedio: {avg_mae:.2f} MW")
        print(f"   • R² promedio: {avg_r2:.4f}")
        print(f"   • Predicciones correctas: {correct_predictions}/{len(daily_results)} días")
        
        # Días que predijeron correctamente
        correct_days = df_results[df_results['correct_prediction']]
        if len(correct_days) > 0:
            print(f"   • Días con predicción correcta: {list(correct_days['day'])}")
        else:
            print(f"   • Ningún día predijo correctamente el máximo")
        
        # Comparación con XGBoost
        print(f"\n🔄 COMPARACIÓN CON XGBOOST (DÍA A DÍA):")
        print(f"   • Predicciones correctas (XGBoost): 3/31 días")
        print(f"   • Predicciones correctas (Red Neuronal): {correct_predictions}/{len(daily_results)} días")
        
        if correct_predictions > 3:
            print(f"   ✅ MEJOR que XGBoost")
        elif correct_predictions == 3:
            print(f"   ➖ IGUAL que XGBoost")
        else:
            print(f"   ❌ PEOR que XGBoost")
    
    print(f"\n🎉 PRUEBA CON RED NEURONAL BIEN CONFIGURADA COMPLETADA")
    print("=" * 60)

if __name__ == "__main__":
    test_proper_neural_network()


