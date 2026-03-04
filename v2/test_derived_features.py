import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_derived_features():
    """Probar Random Forest con características derivadas estratégicas"""
    print("🔧 PRUEBA CON CARACTERÍSTICAS DERIVADAS ESTRATÉGICAS")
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
    
    def create_derived_features(df):
        """Crear características derivadas estratégicas"""
        df = df.copy()
        
        # 1. Diferencia entre programación diaria y semanal
        df['DIF_PROG_DIARIA_SEMANAL'] = df['PROG_DIARIA'] - df['PROG_SEMANAL']
        
        # 2. Ratio de programación diaria vs semanal
        df['RATIO_PROG_DIARIA_SEMANAL'] = df['PROG_DIARIA'] / (df['PROG_SEMANAL'] + 1e-8)
        
        # 3. Características cíclicas de Fourier para hora
        df['HORA_SIN'] = np.sin(2 * np.pi * df['HORA'] / 24)
        df['HORA_COS'] = np.cos(2 * np.pi * df['HORA'] / 24)
        
        # 4. Características cíclicas de Fourier para día de la semana
        df['DIA_SEMANA_SIN'] = np.sin(2 * np.pi * df['DIA_SEMANA'] / 7)
        df['DIA_SEMANA_COS'] = np.cos(2 * np.pi * df['DIA_SEMANA'] / 7)
        
        # 5. Características cíclicas de Fourier para día del mes
        df['DIA_NUM_SIN'] = np.sin(2 * np.pi * df['DIA_NUM'] / 31)
        df['DIA_NUM_COS'] = np.cos(2 * np.pi * df['DIA_NUM'] / 31)
        
        return df
    
    # Crear características derivadas
    print("🔧 Creando características derivadas...")
    train_data_enhanced = create_derived_features(train_data)
    test_data_enhanced = create_derived_features(test_data)
    
    # Variables base + características derivadas
    base_features = [
        'HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    derived_features = [
        'DIF_PROG_DIARIA_SEMANAL', 'RATIO_PROG_DIARIA_SEMANAL',
        'HORA_SIN', 'HORA_COS', 'DIA_SEMANA_SIN', 'DIA_SEMANA_COS',
        'DIA_NUM_SIN', 'DIA_NUM_COS'
    ]
    
    all_features = base_features + derived_features
    
    print(f"🔧 Variables base: {len(base_features)}")
    print(f"🔧 Características derivadas: {len(derived_features)}")
    print(f"🔧 Total variables: {len(all_features)}")
    
    # Preparar datos
    X_train = train_data_enhanced[all_features].values
    y_train = train_data_enhanced['EJECUTADO'].values
    X_test = test_data_enhanced[all_features].values
    y_test = test_data_enhanced['EJECUTADO'].values
    
    print(f"📊 Características: {X_train.shape}")
    
    # Entrenar Random Forest optimizado con características derivadas
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features=0.8,  # Mejor configuración anterior
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    
    print("🌲 Entrenando Random Forest con características derivadas...")
    model.fit(X_train, y_train)
    print("✅ Entrenamiento completado")
    
    # Predecir
    y_pred = model.predict(X_test)
    
    # Métricas
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📈 MÉTRICAS CON CARACTERÍSTICAS DERIVADAS:")
    print(f"   • MAE: {mae:.2f} MW")
    print(f"   • RMSE: {rmse:.2f} MW")
    print(f"   • R²: {r2:.4f}")
    
    # Análisis por día
    test_data_enhanced['PREDICTED'] = y_pred
    daily_maxes_real = test_data_enhanced.groupby('FECHA_DATE')['EJECUTADO'].max()
    daily_maxes_pred = test_data_enhanced.groupby('FECHA_DATE')['PREDICTED'].max()
    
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
    
    # Análisis de importancia de características
    feature_importance = model.feature_importances_
    feature_names = all_features
    
    print(f"\n📊 IMPORTANCIA DE CARACTERÍSTICAS (CON DERIVADAS):")
    importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
    
    for i, (name, importance) in enumerate(importance_sorted, 1):
        percentage = importance * 100
        print(f"   {i:2d}. {name:25s}: {importance:.4f} ({percentage:5.1f}%)")
    
    # Comparación con modelo anterior
    print(f"\n🔄 COMPARACIÓN CON MODELO ANTERIOR:")
    print(f"   • R² anterior: 0.7759")
    print(f"   • R² con derivadas: {r2:.4f}")
    print(f"   • MAE anterior: 98.48 MW")
    print(f"   • MAE con derivadas: {mae:.2f} MW")
    
    if r2 > 0.7759:
        print(f"   ✅ MEJOR que el modelo anterior en R²")
    else:
        print(f"   ❌ PEOR que el modelo anterior en R²")
    
    if mae < 98.48:
        print(f"   ✅ MEJOR que el modelo anterior en MAE")
    else:
        print(f"   ❌ PEOR que el modelo anterior en MAE")
    
    # Análisis de evolución día a día con características derivadas
    print(f"\n📈 ANÁLISIS DE EVOLUCIÓN DÍA A DÍA (CON DERIVADAS)")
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
        
        # Crear características derivadas para este día
        train_data_day_enhanced = create_derived_features(train_data_day)
        test_data_day_enhanced = create_derived_features(test_data_day)
        
        # Entrenar modelo para este día
        model_day = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )
        
        X_train_day = train_data_day_enhanced[all_features].values
        y_train_day = train_data_day_enhanced['EJECUTADO'].values
        
        try:
            model_day.fit(X_train_day, y_train_day)
            
            # Predecir
            X_test_day = test_data_day_enhanced[all_features].values
            y_test_day = test_data_day_enhanced['EJECUTADO'].values
            y_pred_day = model_day.predict(X_test_day)
            
            # Métricas
            mae_day = mean_absolute_error(y_test_day, y_pred_day)
            r2_day = r2_score(y_test_day, y_pred_day)
            
            # Análisis por día
            test_data_day_enhanced['PREDICTED'] = y_pred_day
            daily_maxes_real_day = test_data_day_enhanced.groupby('FECHA_DATE')['EJECUTADO'].max()
            daily_maxes_pred_day = test_data_day_enhanced.groupby('FECHA_DATE')['PREDICTED'].max()
            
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
        
        print(f"\n📈 MÉTRICAS PROMEDIO (CON DERIVADAS):")
        print(f"   • MAE promedio: {avg_mae:.2f} MW")
        print(f"   • R² promedio: {avg_r2:.4f}")
        print(f"   • Predicciones correctas: {correct_predictions}/{len(daily_results)} días")
        
        # Días que predijeron correctamente
        correct_days = df_results[df_results['correct_prediction']]
        if len(correct_days) > 0:
            print(f"   • Días con predicción correcta: {list(correct_days['day'])}")
        else:
            print(f"   • Ningún día predijo correctamente el máximo")
    
    print(f"\n🎉 PRUEBA CON CARACTERÍSTICAS DERIVADAS COMPLETADA")
    print("=" * 60)

if __name__ == "__main__":
    test_derived_features()


