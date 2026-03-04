import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def crear_caracteristicas_simples(df):
    """
    Crea características básicas para validación
    """
    df_features = df.copy()
    
    # Características temporales básicas
    df_features['hora'] = df_features.index.hour
    df_features['dia_semana'] = df_features.index.dayofweek
    df_features['mes'] = df_features.index.month
    df_features['timestamp'] = df_features.index.astype(np.int64) // 10**9
    
    # Características cíclicas
    df_features['hora_sin'] = np.sin(2 * np.pi * df_features['hora'] / 24)
    df_features['hora_cos'] = np.cos(2 * np.pi * df_features['hora'] / 24)
    df_features['dia_semana_sin'] = np.sin(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['dia_semana_cos'] = np.cos(2 * np.pi * df_features['dia_semana'] / 7)
    
    # Características de tendencia (las que causan sobreajuste)
    df_features['ejecutado_rolling_mean_7d'] = df_features['EJECUTADO'].rolling(window=336, min_periods=1).mean()
    df_features['tendencia_7d'] = df_features['EJECUTADO'] - df_features['ejecutado_rolling_mean_7d']
    
    # Características de programación
    df_features['prog_diaria_hora'] = df_features.groupby('hora')['PROG. DIARIA'].transform('mean')
    df_features['prog_semanal_hora'] = df_features.groupby('hora')['PROG. SEMANAL'].transform('mean')
    df_features['diff_ejecutado_prog_semanal'] = df_features['EJECUTADO'] - df_features['prog_semanal_hora']
    
    return df_features

def validacion_temporal_simple():
    """
    Validación temporal simple para confirmar sobreajuste
    """
    print('🔍 VALIDACIÓN TEMPORAL SIMPLE - CONFIRMACIÓN DE SOBREAJUSTE')
    print('=' * 60)
    
    # Cargar datos
    print('🔄 Cargando datos...')
    df = pd.read_csv('DemandaCOES.csv')
    df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
    df.set_index('FECHA', inplace=True)
    df = df.dropna()
    
    print(f'📊 Datos cargados: {len(df)} registros')
    print(f'📅 Rango: {df.index.min()} a {df.index.max()}')
    
    # Dividir datos: entrenamiento hasta 2024-12-31, validación 2025-01-01 a 2025-06-30
    fecha_corte = pd.to_datetime('2024-12-31 23:59:59')
    
    train_data = df[df.index <= fecha_corte].copy()
    val_data = df[(df.index > fecha_corte) & (df.index <= '2025-06-30')].copy()
    
    print(f'\n📊 División de datos:')
    print(f'   Entrenamiento: {len(train_data)} registros (hasta 2024-12-31)')
    print(f'   Validación: {len(val_data)} registros (2025-01-01 a 2025-06-30)')
    
    if len(train_data) < 1000 or len(val_data) < 100:
        print('❌ Datos insuficientes')
        return
    
    # Crear características
    print('\n🔧 Creando características...')
    train_features = crear_caracteristicas_simples(train_data)
    val_features = crear_caracteristicas_simples(val_data)
    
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
    print(f'   - Temporales: timestamp, hora, dia_semana, mes, cíclicas')
    print(f'   - Tendencia: ejecutado_rolling_mean_7d, tendencia_7d')
    print(f'   - Programación: prog_diaria_hora, prog_semanal_hora, diff_ejecutado_prog_semanal')
    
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
    
    # Generar gráfico
    print(f'\n📈 Generando gráfico de validación...')
    
    plt.figure(figsize=(12, 8))
    
    # Gráfico 1: Comparación métricas
    plt.subplot(2, 2, 1)
    metricas = ['MSE', 'RMSE', 'R²']
    valores_train = [mse_train, rmse_train, r2_train]
    valores_val = [mse_val, rmse_val, r2_val]
    
    x = np.arange(len(metricas))
    width = 0.35
    
    plt.bar(x - width/2, valores_train, width, label='Train', alpha=0.7, color='blue')
    plt.bar(x + width/2, valores_val, width, label='Validation', alpha=0.7, color='red')
    plt.title('Métricas: Train vs Validation', fontweight='bold')
    plt.xlabel('Métrica')
    plt.ylabel('Valor')
    plt.xticks(x, metricas)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfico 2: Ratio MSE
    plt.subplot(2, 2, 2)
    plt.bar(['MSE Ratio'], [mse_ratio], color='purple', alpha=0.7)
    plt.axhline(y=5, color='orange', linestyle='--', label='Sobreajuste moderado')
    plt.axhline(y=10, color='red', linestyle='--', label='Sobreajuste extremo')
    plt.title(f'Ratio MSE (Val/Train): {mse_ratio:.2f}', fontweight='bold')
    plt.ylabel('Ratio')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfico 3: Caída en R²
    plt.subplot(2, 2, 3)
    plt.bar(['R² Drop'], [r2_drop], color='brown', alpha=0.7)
    plt.axhline(y=0.05, color='orange', linestyle='--', label='Sobreajuste moderado')
    plt.axhline(y=0.1, color='red', linestyle='--', label='Sobreajuste extremo')
    plt.title(f'Caída en R²: {r2_drop:.4f}', fontweight='bold')
    plt.ylabel('Caída en R²')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfico 4: Importancia de características
    plt.subplot(2, 2, 4)
    top_features = feature_importance.head(8)
    plt.barh(range(len(top_features)), top_features['importance'], color='skyblue', alpha=0.7)
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.title('Top 8 Características Más Importantes', fontweight='bold')
    plt.xlabel('Importancia')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('validacion_simple_resultados.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f'📊 Gráfico guardado en: validacion_simple_resultados.png')
    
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
    elif sobreajuste == 'MODERADO':
        print('⚠️  SOBREAJUSTE MODERADO CONFIRMADO')
        print('   - El modelo muestra signos de sobreajuste')
        print('   - Las métricas de validación son peores que las de entrenamiento')
        print('   - RECOMENDACIÓN: Ajustar hiperparámetros')
    else:
        print('✅ SOBREAJUSTE MÍNIMO O ACEPTABLE')
        print('   - El modelo generaliza razonablemente bien')
        print('   - RECOMENDACIÓN: El modelo puede ser útil')

if __name__ == "__main__":
    validacion_temporal_simple() 