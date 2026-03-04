import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def crear_caracteristicas_ultra_simples(df):
    """
    Crea características ultra-simples SIN tendencias
    """
    df_features = df.copy()
    
    # 1. CARACTERÍSTICAS TEMPORALES BÁSICAS (solo las esenciales)
    df_features['hora'] = df_features.index.hour
    df_features['dia_semana'] = df_features.index.dayofweek
    df_features['mes'] = df_features.index.month
    
    # 2. CARACTERÍSTICAS CÍCLICAS (solo las más importantes)
    df_features['hora_sin'] = np.sin(2 * np.pi * df_features['hora'] / 24)
    df_features['hora_cos'] = np.cos(2 * np.pi * df_features['hora'] / 24)
    df_features['dia_semana_sin'] = np.sin(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['dia_semana_cos'] = np.cos(2 * np.pi * df_features['dia_semana'] / 7)
    
    # 3. CARACTERÍSTICAS DE PROGRAMACIÓN (solo promedios históricos)
    df_features['prog_diaria_hora'] = df_features.groupby('hora')['PROG. DIARIA'].transform('mean')
    df_features['prog_semanal_hora'] = df_features.groupby('hora')['PROG. SEMANAL'].transform('mean')
    
    # 4. INDICADORES SIMPLES
    df_features['es_hora_pico'] = ((df_features['hora'] >= 18) & (df_features['hora'] <= 23)).astype(int)
    df_features['es_fin_semana'] = (df_features['dia_semana'] >= 5).astype(int)
    
    return df_features

def crear_serie_temporal_entrenamiento_ultra_simple(df_historico, fecha_prediccion):
    """
    Crea la serie temporal de entrenamiento ultra-simple
    """
    print(f"   🔧 Creando serie temporal ultra-simple para {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # SOLO datos históricos reales hasta la fecha de predicción
    serie_temporal = df_historico[df_historico.index < fecha_prediccion].copy()
    
    # Añadir características ultra-simples
    serie_temporal = crear_caracteristicas_ultra_simples(serie_temporal)
    
    print(f"      📊 Datos reales: {len(serie_temporal)} registros (hasta {fecha_prediccion.strftime('%Y-%m-%d %H:%M')})")
    print(f"      🔧 Características ultra-simples: temporales básicas + programación + indicadores")
    print(f"      ✅ Serie temporal con features: {len(serie_temporal)} registros totales")
    
    return serie_temporal

def crear_serie_temporal_julio_2025_ultra_simple(df_historico, fecha_prediccion):
    """
    Crea la serie temporal para julio 2025 ultra-simple
    """
    julio_2025 = pd.date_range(
        start='2025-07-01 00:00:00',
        end='2025-07-31 23:30:00',
        freq='30min'
    )
    
    serie_julio = pd.DataFrame(index=julio_2025)
    
    # Para cada intervalo en julio 2025
    for fecha in julio_2025:
        if fecha < fecha_prediccion:
            # Si la fecha ya pasó, usar datos reales si están disponibles
            if fecha in df_historico.index:
                serie_julio.loc[fecha, 'EJECUTADO'] = df_historico.loc[fecha, 'EJECUTADO']
                serie_julio.loc[fecha, 'PROG. DIARIA'] = df_historico.loc[fecha, 'PROG. DIARIA']
                serie_julio.loc[fecha, 'PROG. SEMANAL'] = df_historico.loc[fecha, 'PROG. SEMANAL']
            else:
                # Si no hay datos reales, usar NaN (no predecir)
                serie_julio.loc[fecha, 'EJECUTADO'] = np.nan
                serie_julio.loc[fecha, 'PROG. DIARIA'] = np.nan
                serie_julio.loc[fecha, 'PROG. SEMANAL'] = np.nan
        else:
            # Si la fecha no ha pasado, usar NaN (no predecir)
            serie_julio.loc[fecha, 'EJECUTADO'] = np.nan
            serie_julio.loc[fecha, 'PROG. DIARIA'] = np.nan
            serie_julio.loc[fecha, 'PROG. SEMANAL'] = np.nan
    
    # Añadir características ultra-simples
    serie_julio = crear_caracteristicas_ultra_simples(serie_julio)
    
    return serie_julio

def predecir_maximo_ultra_simple(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 usando modelo ultra-simple
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Crear serie temporal de entrenamiento ultra-simple
    serie_entrenamiento = crear_serie_temporal_entrenamiento_ultra_simple(df_historico, fecha_prediccion)
    
    if len(serie_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(serie_entrenamiento)} registros)")
        return None, None, None, None, None, None
    
    # Variables de entrada (solo 10 características ultra-simples)
    features = [
        'hora', 'dia_semana', 'mes',
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
        'prog_diaria_hora', 'prog_semanal_hora',
        'es_hora_pico', 'es_fin_semana'
    ]
    
    X = serie_entrenamiento[features]
    y = serie_entrenamiento['EJECUTADO']
    
    print(f"   🔧 Variables utilizadas: {len(features)} características ultra-simples")
    print(f"   📊 Datos de entrenamiento: {len(X)} registros")
    
    try:
        # Configurar XGBoost con MUCHA regularización
        model = xgb.XGBRegressor(
            n_estimators=50,      # Reducido
            max_depth=3,          # MUY reducido
            learning_rate=0.05,   # Reducido
            reg_alpha=1.0,        # Aumentado
            reg_lambda=5.0,       # Aumentado
            random_state=42
        )
        
        # Entrenar modelo
        model.fit(X, y)
        
        # Métricas de entrenamiento
        y_pred_train = model.predict(X)
        mse = np.mean((y - y_pred_train) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y - y_pred_train))
        r2 = 1 - (np.sum((y - y_pred_train) ** 2) / np.sum((y - y.mean()) ** 2))
        
        print(f"   ✅ Modelo ultra-simple entrenado")
        print(f"   📊 Métricas de entrenamiento:")
        print(f"      MSE: {mse:.2f}")
        print(f"      RMSE: {rmse:.2f}")
        print(f"      MAE: {mae:.2f}")
        print(f"      R²: {r2:.4f}")
        
        # Crear serie temporal de julio 2025 para predicción
        serie_julio = crear_serie_temporal_julio_2025_ultra_simple(df_historico, fecha_prediccion)
        
        # Solo predecir para fechas que no han pasado
        fechas_futuras = serie_julio[serie_julio.index >= fecha_prediccion]
        
        if len(fechas_futuras) > 0:
            # Preparar datos para predicción
            X_pred = fechas_futuras[features]
            
            # Hacer predicciones
            predicciones = model.predict(X_pred)
            fechas_futuras['PREDICCION'] = predicciones
            
            # Encontrar máximo entre 18:00-23:00
            horario_pico = (fechas_futuras.index.hour >= 18) & (fechas_futuras.index.hour <= 23)
            julio_18_23 = fechas_futuras[horario_pico]
            
            if len(julio_18_23) > 0:
                max_predicho = julio_18_23['PREDICCION'].max()
                fecha_max_predicho = julio_18_23.loc[julio_18_23['PREDICCION'].idxmax()].name
                
                print(f"   ✅ Máximo julio 2025 (18:00-23:00): {max_predicho:.2f} MW")
                print(f"   📅 Fecha del máximo: {fecha_max_predicho.strftime('%Y-%m-%d %H:%M')}")
                
                # Mostrar importancia de características
                feature_importance = pd.DataFrame({
                    'feature': features,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                print(f"   🏆 Top 5 características más importantes:")
                for i, row in feature_importance.head(5).iterrows():
                    print(f"      {row['feature']}: {row['importance']:.4f}")
                
                return max_predicho, fecha_max_predicho, mse, rmse, mae, r2
            else:
                print(f"   ❌ No hay datos en horario 18:00-23:00")
                return None, None, None, None, None, None
        else:
            print(f"   ❌ No hay fechas futuras para predecir")
            return None, None, None, None, None, None
            
    except Exception as e:
        print(f"   ❌ Error en predicción: {str(e)}")
        return None, None, None, None, None, None

def ejecutar_modelo_ultra_simple():
    """
    Ejecuta el modelo ultra-simple para todas las predicciones de julio 2025
    """
    print('🚀 MODELO ULTRA-SIMPLE - PREDICCIÓN MÁXIMO JULIO 2025 (18:00-23:00)')
    print('=' * 80)
    print('🎯 Modelo ultra-simple:')
    print('   - Variable objetivo: EJECUTADO (demanda)')
    print('   - Variables independientes: 10 características ultra-simples')
    print('   - SIN características de tendencia (causa del sobreajuste)')
    print('   - Conjunto: SOLO datos reales hasta la fecha de predicción')
    print('   - Regularización: MUY alta para evitar sobreajuste')
    
    # Cargar datos
    print('\n🔄 Cargando datos del archivo CSV...')
    df = pd.read_csv('DemandaCOES.csv')
    df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
    df.set_index('FECHA', inplace=True)
    
    print(f'📊 Datos cargados: {len(df)} registros')
    
    # Verificar datos válidos
    df = df.dropna()
    print(f'✅ Datos procesados: {len(df)} registros válidos')
    
    # Fechas de predicción (cada día de julio a las 00:00)
    fechas_prediccion = pd.date_range(
        start='2025-07-01 00:00:00',
        end='2025-07-31 00:00:00',
        freq='D'
    )
    
    print(f'\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - MODELO ULTRA-SIMPLE')
    print('=' * 80)
    
    # Almacenar resultados
    resultados = []
    
    for i, fecha_prediccion in enumerate(fechas_prediccion):
        print(f'\n{"="*50}')
        print(f'📅 DÍA {i+1}/31 - {fecha_prediccion.strftime("%Y-%m-%d %H:%M")}')
        print(f'{"="*50}')
        
        max_predicho, fecha_max_predicho, mse, rmse, mae, r2 = predecir_maximo_ultra_simple(df, fecha_prediccion)
        
        if max_predicho is not None:
            resultados.append({
                'fecha_prediccion': fecha_prediccion,
                'max_julio_predicho': max_predicho,
                'fecha_max_julio_predicha': fecha_max_predicho,
                'datos_entrenamiento': len(df[df.index < fecha_prediccion]),
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'dia_max': fecha_max_predicho.day,
                'hora_max': fecha_max_predicho.hour
            })
        else:
            print(f'   ❌ Error en la predicción del día {i+1}')
    
    if resultados:
        # Crear DataFrame de resultados
        df_resultados = pd.DataFrame(resultados)
        
        # Guardar resultados
        df_resultados.to_csv('predicciones_ultra_simple_julio_2025.csv', index=False)
        
        print(f'\n✅ Predicciones completadas: {len(resultados)} predicciones exitosas')
        
        # Análisis de resultados
        print(f'\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - MODELO ULTRA-SIMPLE')
        print('=' * 80)
        
        valores_maximos = df_resultados['max_julio_predicho']
        print(f'📈 Rango de valores máximos: {valores_maximos.min():.2f} - {valores_maximos.max():.2f} MW')
        print(f'📊 Promedio de valores máximos: {valores_maximos.mean():.2f} MW')
        print(f'📏 Desviación estándar: {valores_maximos.std():.2f} MW')
        
        print(f'\n📊 Métricas promedio del modelo:')
        print(f'   MSE promedio: {df_resultados["mse"].mean():.2f}')
        print(f'   RMSE promedio: {df_resultados["rmse"].mean():.2f}')
        print(f'   MAE promedio: {df_resultados["mae"].mean():.2f}')
        print(f'   R² promedio: {df_resultados["r2"].mean():.4f}')
        
        print(f'\n📅 Análisis de fechas del máximo:')
        dias_max = df_resultados['dia_max']
        horas_max = df_resultados['hora_max']
        print(f'   Fecha más temprana predicha: {df_resultados["fecha_max_julio_predicha"].min()}')
        print(f'   Fecha más tardía predicha: {df_resultados["fecha_max_julio_predicha"].max()}')
        print(f'   Día más frecuente predicho: {dias_max.mode().iloc[0] if len(dias_max.mode()) > 0 else "N/A"} de julio')
        print(f'   Hora más frecuente predicha: {horas_max.mode().iloc[0] if len(horas_max.mode()) > 0 else "N/A"}:00')
        
        print(f'\n💾 Predicciones guardadas en: predicciones_ultra_simple_julio_2025.csv')
        
        # Generar gráficos
        print(f'\n📈 Generando gráficos...')
        
        plt.figure(figsize=(15, 10))
        
        # Gráfico 1: Evolución de predicciones
        plt.subplot(2, 2, 1)
        plt.plot(df_resultados['fecha_prediccion'], df_resultados['max_julio_predicho'], 'b-o', linewidth=2, markersize=4)
        plt.title('Evolución de Predicciones del Máximo - Julio 2025 (Ultra-Simple)', fontsize=12, fontweight='bold')
        plt.xlabel('Fecha de Predicción')
        plt.ylabel('Máximo Predicho (MW)')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        # Gráfico 2: Distribución de días predichos
        plt.subplot(2, 2, 2)
        dias_counts = dias_max.value_counts().sort_index()
        plt.bar(dias_counts.index, dias_counts.values, color='lightgreen', alpha=0.7)
        plt.title('Distribución de Días Predichos como Máximo (Ultra-Simple)', fontsize=12, fontweight='bold')
        plt.xlabel('Día de Julio')
        plt.ylabel('Frecuencia')
        plt.grid(True, alpha=0.3)
        
        # Gráfico 3: Métricas de calidad
        plt.subplot(2, 2, 3)
        metricas = ['mse', 'rmse', 'mae']
        valores_metricas = [df_resultados[metrica].mean() for metrica in metricas]
        plt.bar(metricas, valores_metricas, color=['red', 'orange', 'green'], alpha=0.7)
        plt.title('Métricas Promedio del Modelo Ultra-Simple', fontsize=12, fontweight='bold')
        plt.ylabel('Valor')
        plt.grid(True, alpha=0.3)
        
        # Gráfico 4: R² por día
        plt.subplot(2, 2, 4)
        plt.plot(df_resultados['fecha_prediccion'], df_resultados['r2'], 'g-o', linewidth=2, markersize=4)
        plt.title('Evolución del R² - Julio 2025 (Ultra-Simple)', fontsize=12, fontweight='bold')
        plt.xlabel('Fecha de Predicción')
        plt.ylabel('R²')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('predicciones_ultra_simple_julio_2025.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f'📊 Gráficos guardados en: predicciones_ultra_simple_julio_2025.png')
        
        # COMPARACIÓN CON MODELO ANTERIOR
        print(f'\n🔄 COMPARACIÓN CON MODELO ANTERIOR (SOBREAJUSTADO):')
        print('=' * 80)
        print(f'   Modelo Anterior (34 características):')
        print(f'   - R² promedio: ~0.9998 (SOBREAJUSTADO)')
        print(f'   - RMSE promedio: ~8.74 MW (IRREAL)')
        print(f'   - Ratio MSE Val/Train: 300.70x (SOBREAJUSTE EXTREMO)')
        print(f'   ')
        print(f'   Modelo Ultra-Simple (10 características):')
        print(f'   - R² promedio: {df_resultados["r2"].mean():.4f}')
        print(f'   - RMSE promedio: {df_resultados["rmse"].mean():.2f} MW')
        print(f'   - Características: SIN tendencias problemáticas')
        print(f'   - Regularización: MUY alta')
        
    else:
        print(f'❌ No se pudieron completar las predicciones')

if __name__ == "__main__":
    ejecutar_modelo_ultra_simple() 