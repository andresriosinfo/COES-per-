import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def validacion_rapida():
    """
    Validación temporal rápida para confirmar sobreajuste
    """
    print('🔍 VALIDACIÓN TEMPORAL RÁPIDA - CONFIRMACIÓN DE SOBREAJUSTE')
    print('=' * 60)
    
    # Cargar datos
    print('🔄 Cargando datos...')
    df = pd.read_csv('DemandaCOES.csv')
    df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
    df.set_index('FECHA', inplace=True)
    df = df.dropna()
    
    print(f'📊 Datos cargados: {len(df)} registros')
    
    # Dividir datos: entrenamiento hasta 2024-12-31, validación 2025-01-01 a 2025-06-30
    fecha_corte = pd.to_datetime('2024-12-31 23:59:59')
    
    train_data = df[df.index <= fecha_corte].copy()
    val_data = df[(df.index > fecha_corte) & (df.index <= '2025-06-30')].copy()
    
    print(f'\n📊 División de datos:')
    print(f'   Entrenamiento: {len(train_data)} registros (hasta 2024-12-31)')
    print(f'   Validación: {len(val_data)} registros (2025-01-01 a 2025-06-30)')
    
    # Crear características básicas
    def crear_features(df):
        df_features = df.copy()
        df_features['hora'] = df_features.index.hour
        df_features['dia_semana'] = df_features.index.dayofweek
        df_features['mes'] = df_features.index.month
        df_features['timestamp'] = df_features.index.astype(np.int64) // 10**9
        
        # Características cíclicas
        df_features['hora_sin'] = np.sin(2 * np.pi * df_features['hora'] / 24)
        df_features['hora_cos'] = np.cos(2 * np.pi * df_features['hora'] / 24)
        df_features['dia_semana_sin'] = np.sin(2 * np.pi * df_features['dia_semana'] / 7)
        df_features['dia_semana_cos'] = np.cos(2 * np.pi * df_features['dia_semana'] / 7)
        
        # Características de tendencia (las problemáticas)
        df_features['ejecutado_rolling_mean_7d'] = df_features['EJECUTADO'].rolling(window=336, min_periods=1).mean()
        df_features['tendencia_7d'] = df_features['EJECUTADO'] - df_features['ejecutado_rolling_mean_7d']
        
        # Características de programación
        df_features['prog_diaria_hora'] = df_features.groupby('hora')['PROG. DIARIA'].transform('mean')
        df_features['prog_semanal_hora'] = df_features.groupby('hora')['PROG. SEMANAL'].transform('mean')
        df_features['diff_ejecutado_prog_semanal'] = df_features['EJECUTADO'] - df_features['prog_semanal_hora']
        
        return df_features
    
    print('\n🔧 Creando características...')
    train_features = crear_features(train_data)
    val_features = crear_features(val_data)
    
    # Variables de entrada
    features = [
        'timestamp', 'hora', 'dia_semana', 'mes',
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
        'ejecutado_rolling_mean_7d', 'tendencia_7d',
        'prog_diaria_hora', 'prog_semanal_hora', 'diff_ejecutado_prog_semanal'
    ]
    
    X_train = train_features[features]
    y_train = train_features['EJECUTADO']
    
    X_val = val_features[features]
    y_val = val_features['EJECUTADO']
    
    print(f'🔧 Características utilizadas: {len(features)}')
    
    # Entrenar modelo
    print('\n🚀 Entrenando modelo...')
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Predicciones
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    
    # Métricas
    mse_train = np.mean((y_train - y_pred_train) ** 2)
    rmse_train = np.sqrt(mse_train)
    r2_train = 1 - (np.sum((y_train - y_pred_train) ** 2) / np.sum((y_train - y_train.mean()) ** 2))
    
    mse_val = np.mean((y_val - y_pred_val) ** 2)
    rmse_val = np.sqrt(mse_val)
    r2_val = 1 - (np.sum((y_val - y_pred_val) ** 2) / np.sum((y_val - y_val.mean()) ** 2))
    
    print(f'\n📊 RESULTADOS DE LA VALIDACIÓN TEMPORAL:')
    print('=' * 60)
    print(f'📈 ENTRENAMIENTO (hasta 2024-12-31):')
    print(f'   MSE: {mse_train:.2f}')
    print(f'   RMSE: {rmse_train:.2f}')
    print(f'   R²: {r2_train:.4f}')
    
    print(f'\n📈 VALIDACIÓN (2025-01-01 a 2025-06-30):')
    print(f'   MSE: {mse_val:.2f}')
    print(f'   RMSE: {rmse_val:.2f}')
    print(f'   R²: {r2_val:.4f}')
    
    # Análisis de sobreajuste
    mse_ratio = mse_val / mse_train
    r2_drop = r2_train - r2_val
    
    print(f'\n🚨 ANÁLISIS DE SOBREAJUSTE:')
    print(f'   Ratio MSE (Val/Train): {mse_ratio:.2f}')
    print(f'   Caída en R²: {r2_drop:.4f}')
    print(f'   Diferencia RMSE: {rmse_val - rmse_train:.2f}')
    
    # Determinar nivel de sobreajuste
    if mse_ratio > 10 or r2_drop > 0.1:
        print(f'   🚨 SOBREAJUSTE EXTREMO detectado!')
        sobreajuste = 'EXTREMO'
    elif mse_ratio > 5 or r2_drop > 0.05:
        print(f'   ⚠️  SOBREAJUSTE MODERADO detectado')
        sobreajuste = 'MODERADO'
    else:
        print(f'   ✅ Sobreajuste mínimo o aceptable')
        sobreajuste = 'MÍNIMO'
    
    # Importancia de características
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f'\n🏆 TOP 5 CARACTERÍSTICAS MÁS IMPORTANTES:')
    for i, row in feature_importance.head(5).iterrows():
        print(f'   {row["feature"]}: {row["importance"]:.4f}')
    
    # CONCLUSIÓN
    print(f'\n🎯 CONCLUSIÓN DE LA VALIDACIÓN TEMPORAL:')
    print('=' * 60)
    
    if sobreajuste == 'EXTREMO':
        print('🚨 SOBREAJUSTE EXTREMO CONFIRMADO')
        print('   - El modelo está memorizando los datos de entrenamiento')
        print('   - Las métricas de validación son mucho peores que las de entrenamiento')
        print('   - Ratio MSE: {:.2f}x peor en validación'.format(mse_ratio))
        print('   - Caída R²: {:.4f} puntos'.format(r2_drop))
        print('   - RECOMENDACIÓN: Reducir características drásticamente')
        print('   - PROBLEMA: Las características de tendencia están causando memorización')
    elif sobreajuste == 'MODERADO':
        print('⚠️  SOBREAJUSTE MODERADO CONFIRMADO')
        print('   - El modelo muestra signos de sobreajuste')
        print('   - Las métricas de validación son peores que las de entrenamiento')
        print('   - RECOMENDACIÓN: Ajustar hiperparámetros')
    else:
        print('✅ SOBREAJUSTE MÍNIMO O ACEPTABLE')
        print('   - El modelo generaliza razonablemente bien')
        print('   - RECOMENDACIÓN: El modelo puede ser útil')
    
    print(f'\n💡 PRÓXIMOS PASOS RECOMENDADOS:')
    print('   1. Eliminar características de tendencia (tendencia_7d, ejecutado_rolling_mean_7d)')
    print('   2. Reducir el número de características a máximo 5-7')
    print('   3. Aumentar la regularización (reg_alpha, reg_lambda)')
    print('   4. Reducir la complejidad del modelo (max_depth, n_estimators)')

if __name__ == "__main__":
    validacion_rapida() 