import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def crear_caracteristicas_avanzadas(df, fecha_prediccion):
    """
    Crea características avanzadas (misma función que en el modelo original)
    """
    df_features = df.copy()
    
    # 1. CARACTERÍSTICAS TEMPORALES BÁSICAS
    df_features['hora'] = df_features.index.hour
    df_features['dia_semana'] = df_features.index.dayofweek
    df_features['dia_mes'] = df_features.index.day
    df_features['mes'] = df_features.index.month
    df_features['año'] = df_features.index.year
    
    # Características cíclicas
    df_features['hora_sin'] = np.sin(2 * np.pi * df_features['hora'] / 24)
    df_features['hora_cos'] = np.cos(2 * np.pi * df_features['hora'] / 24)
    df_features['dia_semana_sin'] = np.sin(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['dia_semana_cos'] = np.cos(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['mes_sin'] = np.sin(2 * np.pi * df_features['mes'] / 12)
    df_features['mes_cos'] = np.cos(2 * np.pi * df_features['mes'] / 12)
    
    # Timestamp
    df_features['timestamp'] = df_features.index.astype(np.int64) // 10**9
    
    # 2. CARACTERÍSTICAS DE PROGRAMACIÓN
    dia_semana = fecha_prediccion.weekday()
    programacion_dia = df_features[df_features.index.dayofweek == dia_semana]
    prog_diaria_promedio = programacion_dia.groupby(programacion_dia.index.hour)['PROG. DIARIA'].mean()
    
    programacion_semanal = df_features[df_features.index.dayofweek.isin([1,2,3,4,5,6])]
    prog_semanal_promedio = programacion_semanal.groupby(programacion_semanal.index.hour)['PROG. SEMANAL'].mean()
    
    df_features['prog_diaria_hora'] = df_features['hora'].map(prog_diaria_promedio)
    df_features['prog_semanal_hora'] = df_features['hora'].map(prog_semanal_promedio)
    
    df_features['diff_ejecutado_prog_diaria'] = df_features['EJECUTADO'] - df_features['prog_diaria_hora']
    df_features['diff_ejecutado_prog_semanal'] = df_features['EJECUTADO'] - df_features['prog_semanal_hora']
    
    # 3. CARACTERÍSTICAS DE TENDENCIA Y VOLATILIDAD
    df_features['ejecutado_rolling_mean_24h'] = df_features['EJECUTADO'].rolling(window=48, min_periods=1).mean()
    df_features['ejecutado_rolling_max_24h'] = df_features['EJECUTADO'].rolling(window=48, min_periods=1).max()
    df_features['ejecutado_rolling_std_24h'] = df_features['EJECUTADO'].rolling(window=48, min_periods=1).std()
    
    df_features['ejecutado_rolling_mean_7d'] = df_features['EJECUTADO'].rolling(window=336, min_periods=1).mean()
    df_features['ejecutado_rolling_max_7d'] = df_features['EJECUTADO'].rolling(window=336, min_periods=1).max()
    
    df_features['tendencia_24h'] = df_features['EJECUTADO'] - df_features['ejecutado_rolling_mean_24h']
    df_features['tendencia_7d'] = df_features['EJECUTADO'] - df_features['ejecutado_rolling_mean_7d']
    
    df_features['volatilidad_24h'] = df_features['ejecutado_rolling_std_24h'] / df_features['ejecutado_rolling_mean_24h']
    
    # 4. CARACTERÍSTICAS DE CONTEXTO TEMPORAL
    df_features['es_hora_pico'] = ((df_features['hora'] >= 18) & (df_features['hora'] <= 23)).astype(int)
    df_features['es_hora_valle'] = ((df_features['hora'] >= 0) & (df_features['hora'] <= 6)).astype(int)
    df_features['es_fin_semana'] = (df_features['dia_semana'] >= 5).astype(int)
    
    df_features['dia_del_mes'] = df_features['dia_mes']
    
    df_features['es_lunes'] = (df_features['dia_semana'] == 0).astype(int)
    df_features['es_viernes'] = (df_features['dia_semana'] == 4).astype(int)
    
    # 5. CARACTERÍSTICAS DE PATRONES ESPECÍFICOS
    df_features['distancia_max_mes'] = df_features['ejecutado_rolling_max_7d'] - df_features['EJECUTADO']
    df_features['cerca_del_maximo'] = (df_features['distancia_max_mes'] < 200).astype(int)
    
    df_features['demanda_hora_promedio'] = df_features.groupby('hora')['EJECUTADO'].transform('mean')
    df_features['demanda_hora_std'] = df_features.groupby('hora')['EJECUTADO'].transform('std')
    
    return df_features

def validacion_temporal_modelo(df_historico, fecha_inicio_validacion, fecha_fin_validacion):
    """
    Realiza validación temporal del modelo
    """
    print(f'🔍 VALIDACIÓN TEMPORAL: {fecha_inicio_validacion.strftime("%Y-%m-%d")} a {fecha_fin_validacion.strftime("%Y-%m-%d")}')
    print('=' * 80)
    
    # Dividir datos en entrenamiento y validación
    datos_entrenamiento = df_historico[df_historico.index < fecha_inicio_validacion].copy()
    datos_validacion = df_historico[(df_historico.index >= fecha_inicio_validacion) & 
                                   (df_historico.index <= fecha_fin_validacion)].copy()
    
    print(f'📊 Datos de entrenamiento: {len(datos_entrenamiento)} registros')
    print(f'📊 Datos de validación: {len(datos_validacion)} registros')
    
    if len(datos_entrenamiento) < 1000 or len(datos_validacion) < 100:
        print('❌ Datos insuficientes para validación')
        return None
    
    # Crear características para entrenamiento
    datos_entrenamiento_features = crear_caracteristicas_avanzadas(datos_entrenamiento, fecha_inicio_validacion)
    
    # Variables de entrada
    features = [
        'timestamp', 'hora', 'dia_semana', 'dia_mes', 'mes', 'año',
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos', 'mes_sin', 'mes_cos',
        'prog_diaria_hora', 'prog_semanal_hora', 'diff_ejecutado_prog_diaria', 'diff_ejecutado_prog_semanal',
        'ejecutado_rolling_mean_24h', 'ejecutado_rolling_max_24h', 'ejecutado_rolling_std_24h',
        'ejecutado_rolling_mean_7d', 'ejecutado_rolling_max_7d',
        'tendencia_24h', 'tendencia_7d', 'volatilidad_24h',
        'es_hora_pico', 'es_hora_valle', 'es_fin_semana', 'dia_del_mes',
        'es_lunes', 'es_viernes',
        'distancia_max_mes', 'cerca_del_maximo', 'demanda_hora_promedio', 'demanda_hora_std'
    ]
    
    X_train = datos_entrenamiento_features[features]
    y_train = datos_entrenamiento_features['EJECUTADO']
    
    # Entrenar modelo
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Predicciones en datos de entrenamiento
    y_pred_train = model.predict(X_train)
    
    # Métricas en entrenamiento
    mse_train = np.mean((y_train - y_pred_train) ** 2)
    rmse_train = np.sqrt(mse_train)
    mae_train = np.mean(np.abs(y_train - y_pred_train))
    r2_train = 1 - (np.sum((y_train - y_pred_train) ** 2) / np.sum((y_train - y.mean()) ** 2))
    
    print(f'\n📊 MÉTRICAS EN ENTRENAMIENTO:')
    print(f'   MSE: {mse_train:.2f}')
    print(f'   RMSE: {rmse_train:.2f}')
    print(f'   MAE: {mae_train:.2f}')
    print(f'   R²: {r2_train:.4f}')
    
    # Predicciones en datos de validación
    datos_validacion_features = crear_caracteristicas_avanzadas(datos_validacion, fecha_inicio_validacion)
    X_val = datos_validacion_features[features]
    y_val = datos_validacion_features['EJECUTADO']
    
    y_pred_val = model.predict(X_val)
    
    # Métricas en validación
    mse_val = np.mean((y_val - y_pred_val) ** 2)
    rmse_val = np.sqrt(mse_val)
    mae_val = np.mean(np.abs(y_val - y_pred_val))
    r2_val = 1 - (np.sum((y_val - y_pred_val) ** 2) / np.sum((y_val - y_val.mean()) ** 2))
    
    print(f'\n📊 MÉTRICAS EN VALIDACIÓN:')
    print(f'   MSE: {mse_val:.2f}')
    print(f'   RMSE: {rmse_val:.2f}')
    print(f'   MAE: {mae_val:.2f}')
    print(f'   R²: {r2_val:.4f}')
    
    # Análisis de sobreajuste
    print(f'\n🚨 ANÁLISIS DE SOBREAJUSTE:')
    print(f'   Diferencia MSE (Val - Train): {mse_val - mse_train:.2f}')
    print(f'   Diferencia RMSE (Val - Train): {rmse_val - rmse_train:.2f}')
    print(f'   Diferencia R² (Train - Val): {r2_train - r2_val:.4f}')
    
    # Calcular ratio de sobreajuste
    mse_ratio = mse_val / mse_train if mse_train > 0 else float('inf')
    r2_drop = r2_train - r2_val
    
    print(f'   Ratio MSE (Val/Train): {mse_ratio:.2f}')
    print(f'   Caída en R²: {r2_drop:.4f}')
    
    # Determinar nivel de sobreajuste
    if mse_ratio > 10 or r2_drop > 0.1:
        print(f'   🚨 SOBREAJUSTE EXTREMO detectado!')
    elif mse_ratio > 5 or r2_drop > 0.05:
        print(f'   ⚠️  SOBREAJUSTE MODERADO detectado')
    else:
        print(f'   ✅ Sobreajuste mínimo o aceptable')
    
    return {
        'fecha_inicio': fecha_inicio_validacion,
        'fecha_fin': fecha_fin_validacion,
        'mse_train': mse_train,
        'rmse_train': rmse_train,
        'mae_train': mae_train,
        'r2_train': r2_train,
        'mse_val': mse_val,
        'rmse_val': rmse_val,
        'mae_val': mae_val,
        'r2_val': r2_val,
        'mse_ratio': mse_ratio,
        'r2_drop': r2_drop,
        'datos_entrenamiento': len(datos_entrenamiento),
        'datos_validacion': len(datos_validacion)
    }

def ejecutar_validacion_temporal_completa():
    """
    Ejecuta validación temporal en múltiples períodos
    """
    print('🔍 VALIDACIÓN TEMPORAL COMPLETA - CONFIRMACIÓN DE SOBREAJUSTE')
    print('=' * 80)
    print('🎯 Objetivo: Confirmar si el modelo está sobreajustado')
    print('📊 Método: Validación temporal en múltiples períodos')
    print('🚨 Criterio: Si MSE_val >> MSE_train o R² cae drásticamente = SOBREAJUSTE')
    
    # Cargar datos
    print('\n🔄 Cargando datos...')
    df = pd.read_csv('DemandaCOES.csv')
    df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
    df.set_index('FECHA', inplace=True)
    df = df.dropna()
    
    print(f'📊 Datos cargados: {len(df)} registros')
    print(f'📅 Rango temporal: {df.index.min()} a {df.index.max()}')
    
    # Definir períodos de validación (cada 3 meses)
    fechas_validacion = [
        ('2024-01-01', '2024-03-31'),
        ('2024-04-01', '2024-06-30'),
        ('2024-07-01', '2024-09-30'),
        ('2024-10-01', '2024-12-31'),
        ('2025-01-01', '2025-03-31'),
        ('2025-04-01', '2025-06-30')
    ]
    
    resultados_validacion = []
    
    for i, (fecha_inicio_str, fecha_fin_str) in enumerate(fechas_validacion):
        fecha_inicio = pd.to_datetime(fecha_inicio_str)
        fecha_fin = pd.to_datetime(fecha_fin_str)
        
        print(f'\n{"="*60}')
        print(f'📅 PERÍODO {i+1}/6: {fecha_inicio.strftime("%Y-%m-%d")} a {fecha_fin.strftime("%Y-%m-%d")}')
        print(f'{"="*60}')
        
        resultado = validacion_temporal_modelo(df, fecha_inicio, fecha_fin)
        
        if resultado:
            resultados_validacion.append(resultado)
    
    if resultados_validacion:
        # Crear DataFrame de resultados
        df_resultados = pd.DataFrame(resultados_validacion)
        
        # Guardar resultados
        df_resultados.to_csv('validacion_temporal_resultados.csv', index=False)
        
        print(f'\n📊 RESUMEN DE VALIDACIÓN TEMPORAL')
        print('=' * 80)
        
        print(f'📈 Promedio MSE Train: {df_resultados["mse_train"].mean():.2f}')
        print(f'📈 Promedio MSE Val: {df_resultados["mse_val"].mean():.2f}')
        print(f'📈 Promedio R² Train: {df_resultados["r2_train"].mean():.4f}')
        print(f'📈 Promedio R² Val: {df_resultados["r2_val"].mean():.4f}')
        
        print(f'\n🚨 ANÁLISIS DE SOBREAJUSTE:')
        print(f'   Ratio MSE promedio (Val/Train): {df_resultados["mse_ratio"].mean():.2f}')
        print(f'   Caída R² promedio: {df_resultados["r2_drop"].mean():.4f}')
        
        # Contar casos de sobreajuste
        sobreajuste_extremo = (df_resultados['mse_ratio'] > 10) | (df_resultados['r2_drop'] > 0.1)
        sobreajuste_moderado = ((df_resultados['mse_ratio'] > 5) | (df_resultados['r2_drop'] > 0.05)) & ~sobreajuste_extremo
        
        print(f'   Casos de sobreajuste extremo: {sobreajuste_extremo.sum()}/6')
        print(f'   Casos de sobreajuste moderado: {sobreajuste_moderado.sum()}/6')
        print(f'   Casos aceptables: {(~sobreajuste_extremo & ~sobreajuste_moderado).sum()}/6')
        
        # Generar gráficos
        print(f'\n📈 Generando gráficos de validación...')
        
        plt.figure(figsize=(15, 12))
        
        # Gráfico 1: Comparación MSE Train vs Val
        plt.subplot(2, 3, 1)
        x_pos = np.arange(len(df_resultados))
        plt.bar(x_pos - 0.2, df_resultados['mse_train'], 0.4, label='Train', alpha=0.7, color='blue')
        plt.bar(x_pos + 0.2, df_resultados['mse_val'], 0.4, label='Validation', alpha=0.7, color='red')
        plt.title('MSE: Train vs Validation', fontweight='bold')
        plt.xlabel('Período de Validación')
        plt.ylabel('MSE')
        plt.legend()
        plt.xticks(x_pos, [f'P{i+1}' for i in range(len(df_resultados))])
        plt.grid(True, alpha=0.3)
        
        # Gráfico 2: Comparación R² Train vs Val
        plt.subplot(2, 3, 2)
        plt.bar(x_pos - 0.2, df_resultados['r2_train'], 0.4, label='Train', alpha=0.7, color='green')
        plt.bar(x_pos + 0.2, df_resultados['r2_val'], 0.4, label='Validation', alpha=0.7, color='orange')
        plt.title('R²: Train vs Validation', fontweight='bold')
        plt.xlabel('Período de Validación')
        plt.ylabel('R²')
        plt.legend()
        plt.xticks(x_pos, [f'P{i+1}' for i in range(len(df_resultados))])
        plt.grid(True, alpha=0.3)
        
        # Gráfico 3: Ratio MSE (Val/Train)
        plt.subplot(2, 3, 3)
        plt.bar(x_pos, df_resultados['mse_ratio'], alpha=0.7, color='purple')
        plt.axhline(y=5, color='orange', linestyle='--', label='Sobreajuste moderado')
        plt.axhline(y=10, color='red', linestyle='--', label='Sobreajuste extremo')
        plt.title('Ratio MSE (Val/Train)', fontweight='bold')
        plt.xlabel('Período de Validación')
        plt.ylabel('Ratio MSE')
        plt.legend()
        plt.xticks(x_pos, [f'P{i+1}' for i in range(len(df_resultados))])
        plt.grid(True, alpha=0.3)
        
        # Gráfico 4: Caída en R²
        plt.subplot(2, 3, 4)
        plt.bar(x_pos, df_resultados['r2_drop'], alpha=0.7, color='brown')
        plt.axhline(y=0.05, color='orange', linestyle='--', label='Sobreajuste moderado')
        plt.axhline(y=0.1, color='red', linestyle='--', label='Sobreajuste extremo')
        plt.title('Caída en R² (Train - Val)', fontweight='bold')
        plt.xlabel('Período de Validación')
        plt.ylabel('Caída en R²')
        plt.legend()
        plt.xticks(x_pos, [f'P{i+1}' for i in range(len(df_resultados))])
        plt.grid(True, alpha=0.3)
        
        # Gráfico 5: Evolución temporal de métricas
        plt.subplot(2, 3, 5)
        plt.plot(df_resultados['fecha_inicio'], df_resultados['rmse_train'], 'b-o', label='RMSE Train', linewidth=2)
        plt.plot(df_resultados['fecha_inicio'], df_resultados['rmse_val'], 'r-o', label='RMSE Val', linewidth=2)
        plt.title('Evolución Temporal RMSE', fontweight='bold')
        plt.xlabel('Fecha de Inicio Validación')
        plt.ylabel('RMSE')
        plt.legend()
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Gráfico 6: Resumen de sobreajuste
        plt.subplot(2, 3, 6)
        categorias = ['Aceptable', 'Moderado', 'Extremo']
        valores = [
            (~sobreajuste_extremo & ~sobreajuste_moderado).sum(),
            sobreajuste_moderado.sum(),
            sobreajuste_extremo.sum()
        ]
        colores = ['green', 'orange', 'red']
        plt.pie(valores, labels=categorias, colors=colores, autopct='%1.0f', startangle=90)
        plt.title('Distribución de Sobreajuste', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('validacion_temporal_resultados.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f'💾 Resultados guardados en: validacion_temporal_resultados.csv')
        print(f'📊 Gráficos guardados en: validacion_temporal_resultados.png')
        
        # CONCLUSIÓN FINAL
        print(f'\n🎯 CONCLUSIÓN DE LA VALIDACIÓN TEMPORAL:')
        print('=' * 80)
        
        if sobreajuste_extremo.sum() >= 3:
            print('🚨 SOBREAJUSTE EXTREMO CONFIRMADO')
            print('   - El modelo está memorizando los datos de entrenamiento')
            print('   - Las métricas de validación son mucho peores que las de entrenamiento')
            print('   - El modelo no generaliza bien a nuevos datos')
            print('   - RECOMENDACIÓN: Reducir características y aumentar regularización')
        elif sobreajuste_moderado.sum() >= 3:
            print('⚠️  SOBREAJUSTE MODERADO CONFIRMADO')
            print('   - El modelo muestra signos de sobreajuste')
            print('   - Las métricas de validación son peores que las de entrenamiento')
            print('   - RECOMENDACIÓN: Ajustar hiperparámetros o reducir características')
        else:
            print('✅ SOBREAJUSTE MÍNIMO O ACEPTABLE')
            print('   - El modelo generaliza razonablemente bien')
            print('   - Las métricas de validación son similares a las de entrenamiento')
            print('   - RECOMENDACIÓN: El modelo puede ser útil')
    
    else:
        print('❌ No se pudieron completar las validaciones')

if __name__ == "__main__":
    ejecutar_validacion_temporal_completa() 