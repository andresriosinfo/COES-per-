import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def test_simple_derived_features():
    """Probar Random Forest con características derivadas simples"""
    print("🔧 PRUEBA CON CARACTERÍSTICAS DERIVADAS SIMPLES")
    print("=" * 50)
    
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
    
    # Crear características derivadas simples
    def add_simple_features(df):
        df = df.copy()
        
        # 1. Diferencia entre programación diaria y semanal
        df['DIF_PROG'] = df['PROG_DIARIA'] - df['PROG_SEMANAL']
        
        # 2. Características cíclicas de Fourier para hora
        df['HORA_SIN'] = np.sin(2 * np.pi * df['HORA'] / 24)
        df['HORA_COS'] = np.cos(2 * np.pi * df['HORA'] / 24)
        
        # 3. Características cíclicas de Fourier para día del mes
        df['DIA_SIN'] = np.sin(2 * np.pi * df['DIA_NUM'] / 31)
        df['DIA_COS'] = np.cos(2 * np.pi * df['DIA_NUM'] / 31)
        
        return df
    
    # Aplicar características derivadas
    train_data_enhanced = add_simple_features(train_data)
    test_data_enhanced = add_simple_features(test_data)
    
    # Variables base + características derivadas
    base_features = [
        'HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    derived_features = [
        'DIF_PROG', 'HORA_SIN', 'HORA_COS', 'DIA_SIN', 'DIA_COS'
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
    
    # Entrenar Random Forest
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features=0.8,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    
    print("🌲 Entrenando Random Forest...")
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
    
    print(f"\n📊 IMPORTANCIA DE CARACTERÍSTICAS:")
    importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
    
    for i, (name, importance) in enumerate(importance_sorted, 1):
        percentage = importance * 100
        print(f"   {i:2d}. {name:15s}: {importance:.4f} ({percentage:5.1f}%)")
    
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
    
    print(f"\n🎉 PRUEBA COMPLETADA")
    print("=" * 30)

if __name__ == "__main__":
    test_simple_derived_features()


