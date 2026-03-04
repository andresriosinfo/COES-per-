import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def create_fourier_features(df):
    """Crear características de Fourier para patrones cíclicos"""
    df = df.copy()
    
    # Características cíclicas básicas
    df['HORA_SIN'] = np.sin(2 * np.pi * df['HORA'] / 24)
    df['HORA_COS'] = np.cos(2 * np.pi * df['HORA'] / 24)
    df['DIA_SEMANA_SIN'] = np.sin(2 * np.pi * df['DIA_SEMANA'] / 7)
    df['DIA_SEMANA_COS'] = np.cos(2 * np.pi * df['DIA_SEMANA'] / 7)
    df['DIA_NUM_SIN'] = np.sin(2 * np.pi * df['DIA_NUM'] / 31)
    df['DIA_NUM_COS'] = np.cos(2 * np.pi * df['DIA_NUM'] / 31)
    df['MES_SIN'] = np.sin(2 * np.pi * df['MES'] / 12)
    df['MES_COS'] = np.cos(2 * np.pi * df['MES'] / 12)
    
    # Características de Fourier de orden superior para hora
    df['HORA_SIN_2'] = np.sin(4 * np.pi * df['HORA'] / 24)  # Segundo armónico
    df['HORA_COS_2'] = np.cos(4 * np.pi * df['HORA'] / 24)
    df['HORA_SIN_3'] = np.sin(6 * np.pi * df['HORA'] / 24)  # Tercer armónico
    df['HORA_COS_3'] = np.cos(6 * np.pi * df['HORA'] / 24)
    
    # Características de Fourier para día de la semana
    df['DIA_SEMANA_SIN_2'] = np.sin(4 * np.pi * df['DIA_SEMANA'] / 7)
    df['DIA_SEMANA_COS_2'] = np.cos(4 * np.pi * df['DIA_SEMANA'] / 7)
    
    # Características de Fourier para día del mes
    df['DIA_NUM_SIN_2'] = np.sin(4 * np.pi * df['DIA_NUM'] / 31)
    df['DIA_NUM_COS_2'] = np.cos(4 * np.pi * df['DIA_NUM'] / 31)
    
    # Características de Fourier para mes
    df['MES_SIN_2'] = np.sin(4 * np.pi * df['MES'] / 12)
    df['MES_COS_2'] = np.cos(4 * np.pi * df['MES'] / 12)
    
    # Características de Fourier para día del año
    df['DIA_AÑO_SIN'] = np.sin(2 * np.pi * df['DIA_AÑO'] / 365)
    df['DIA_AÑO_COS'] = np.cos(2 * np.pi * df['DIA_AÑO'] / 365)
    df['DIA_AÑO_SIN_2'] = np.sin(4 * np.pi * df['DIA_AÑO'] / 365)
    df['DIA_AÑO_COS_2'] = np.cos(4 * np.pi * df['DIA_AÑO'] / 365)
    
    # Características de Fourier para temperatura (si existe)
    if 'TEMPERATURA' in df.columns:
        temp_mean = df['TEMPERATURA'].mean()
        temp_std = df['TEMPERATURA'].std()
        if temp_std > 0:
            temp_normalized = (df['TEMPERATURA'] - temp_mean) / temp_std
            df['TEMP_SIN'] = np.sin(2 * np.pi * temp_normalized)
            df['TEMP_COS'] = np.cos(2 * np.pi * temp_normalized)
        else:
            df['TEMP_SIN'] = 0
            df['TEMP_COS'] = 1
    
    return df

def test_fourier_model():
    """Probar modelo con características de Fourier"""
    print("🌊 PRUEBA CON MODELO DE FOURIER")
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
    
    # Crear características de Fourier
    print("🌊 Creando características de Fourier...")
    train_data_fourier = create_fourier_features(train_data)
    test_data_fourier = create_fourier_features(test_data)
    
    # Variables base + características de Fourier
    base_features = [
        'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'DIA_AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    fourier_features = [
        'HORA_SIN', 'HORA_COS', 'HORA_SIN_2', 'HORA_COS_2', 'HORA_SIN_3', 'HORA_COS_3',
        'DIA_SEMANA_SIN', 'DIA_SEMANA_COS', 'DIA_SEMANA_SIN_2', 'DIA_SEMANA_COS_2',
        'DIA_NUM_SIN', 'DIA_NUM_COS', 'DIA_NUM_SIN_2', 'DIA_NUM_COS_2',
        'MES_SIN', 'MES_COS', 'MES_SIN_2', 'MES_COS_2',
        'DIA_AÑO_SIN', 'DIA_AÑO_COS', 'DIA_AÑO_SIN_2', 'DIA_AÑO_COS_2'
    ]
    
    # Agregar características de temperatura si existen
    if 'TEMP_SIN' in train_data_fourier.columns:
        fourier_features.extend(['TEMP_SIN', 'TEMP_COS'])
    
    all_features = base_features + fourier_features
    
    print(f"🔧 Variables base: {len(base_features)}")
    print(f"🌊 Características de Fourier: {len(fourier_features)}")
    print(f"🔧 Total variables: {len(all_features)}")
    
    # Preparar datos
    X_train = train_data_fourier[all_features].values
    y_train = train_data_fourier['EJECUTADO'].values
    X_test = test_data_fourier[all_features].values
    y_test = test_data_fourier['EJECUTADO'].values
    
    print(f"📊 Características: {X_train.shape}")
    
    # Normalizar características
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Probar diferentes modelos
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n🌊 Entrenando {model_name} con características de Fourier...")
        
        if model_name == 'Random Forest':
            # Random Forest no necesita escalado
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            # Modelos lineales usan datos escalados
            model.fit(X_train_scaled, y_train)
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
        
        results[model_name] = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'max_day_real': max_day_real.day,
            'max_day_pred': max_day_pred.day,
            'max_value_real': daily_maxes_real.max(),
            'max_value_pred': daily_maxes_pred.max(),
            'correct_prediction': max_day_real.day == max_day_pred.day
        }
        
        print(f"   📈 MAE: {mae:.2f} MW")
        print(f"   📈 RMSE: {rmse:.2f} MW")
        print(f"   📈 R²: {r2:.4f}")
        print(f"   🎯 Día máximo REAL: {max_day_real.day}")
        print(f"   🎯 Día máximo PREDICHO: {max_day_pred.day}")
        
        if max_day_real.day == max_day_pred.day:
            print(f"   ✅ CORRECTO: Predice día {max_day_pred.day}")
        else:
            print(f"   ❌ INCORRECTO: Predice día {max_day_pred.day} en lugar de {max_day_real.day}")
    
    # Comparar modelos
    print(f"\n📊 COMPARACIÓN DE MODELOS:")
    print("=" * 60)
    
    for model_name, result in results.items():
        print(f"\n{model_name}:")
        print(f"   • R²: {result['r2']:.4f}")
        print(f"   • MAE: {result['mae']:.2f} MW")
        print(f"   • Día máximo PREDICHO: {result['max_day_pred']}")
        print(f"   • Predicción correcta: {'✅' if result['correct_prediction'] else '❌'}")
    
    # Mejor modelo
    best_model = max(results.items(), key=lambda x: x[1]['r2'])
    print(f"\n🏆 MEJOR MODELO: {best_model[0]}")
    print(f"   • R²: {best_model[1]['r2']:.4f}")
    print(f"   • MAE: {best_model[1]['mae']:.2f} MW")
    print(f"   • Predicción correcta: {'✅' if best_model[1]['correct_prediction'] else '❌'}")
    
    # Análisis de características de Fourier
    print(f"\n🌊 ANÁLISIS DE CARACTERÍSTICAS DE FOURIER:")
    print("=" * 60)
    
    # Usar el mejor modelo para análisis de importancia
    if best_model[0] == 'Random Forest':
        best_model_obj = models[best_model[0]]
        feature_importance = best_model_obj.feature_importances_
        feature_names = all_features
        
        print(f"📊 IMPORTANCIA DE CARACTERÍSTICAS:")
        importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
        
        for i, (name, importance) in enumerate(importance_sorted[:15], 1):  # Top 15
            percentage = importance * 100
            print(f"   {i:2d}. {name:20s}: {importance:.4f} ({percentage:5.1f}%)")
        
        # Análisis de características de Fourier
        fourier_importance = {name: importance for name, importance in importance_sorted if name in fourier_features}
        
        print(f"\n🌊 IMPORTANCIA DE CARACTERÍSTICAS DE FOURIER:")
        for name, importance in fourier_importance.items():
            percentage = importance * 100
            print(f"   • {name}: {importance:.4f} ({percentage:.1f}%)")
    
    print(f"\n🎉 PRUEBA CON MODELO DE FOURIER COMPLETADA")
    print("=" * 60)

if __name__ == "__main__":
    test_fourier_model()
