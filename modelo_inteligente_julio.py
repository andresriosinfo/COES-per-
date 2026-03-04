import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def crear_caracteristicas_inteligentes(df, fecha_prediccion):
    """
    Crea características inteligentes específicas para predecir picos
    """
    df_features = df.copy()
    
    # 1. CARACTERÍSTICAS TEMPORALES BÁSICAS
    df_features['hora'] = df_features.index.hour
    df_features['dia_semana'] = df_features.index.dayofweek
    df_features['dia_mes'] = df_features.index.day
    df_features['mes'] = df_features.index.month
    df_features['año'] = df_features.index.year
    
    # 2. CARACTERÍSTICAS CÍCLICAS
    df_features['hora_sin'] = np.sin(2 * np.pi * df_features['hora'] / 24)
    df_features['hora_cos'] = np.cos(2 * np.pi * df_features['hora'] / 24)
    df_features['dia_semana_sin'] = np.sin(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['dia_semana_cos'] = np.cos(2 * np.pi * df_features['dia_semana'] / 7)
    
    # 3. CARACTERÍSTICAS DE PROGRAMACIÓN
    df_features['prog_diaria_hora'] = df_features.groupby('hora')['PROG. DIARIA'].transform('mean')
    df_features['prog_semanal_hora'] = df_features.groupby('hora')['PROG. SEMANAL'].transform('mean')
    
    # 4. CARACTERÍSTICAS ESPECÍFICAS PARA PICOS
    # Indicadores de horario pico
    df_features['es_hora_pico'] = ((df_features['hora'] >= 18) & (df_features['hora'] <= 23)).astype(int)
    df_features['es_fin_semana'] = (df_features['dia_semana'] >= 5).astype(int)
    
    # Características específicas del día
    df_features['es_viernes'] = (df_features['dia_semana'] == 4).astype(int)
    df_features['es_lunes'] = (df_features['dia_semana'] == 0).astype(int)
    df_features['es_dia_laboral'] = (df_features['dia_semana'] < 5).astype(int)
    
    # Características de posición en el mes
    df_features['es_fin_mes'] = (df_features['dia_mes'] >= 25).astype(int)
    df_features['es_inicio_mes'] = (df_features['dia_mes'] <= 5).astype(int)
    df_features['es_mitad_mes'] = ((df_features['dia_mes'] >= 10) & (df_features['dia_mes'] <= 20)).astype(int)
    
    # 5. CARACTERÍSTICAS DE CONTEXTO SEMANAL
    # Día de la semana específico (one-hot encoding)
    for i in range(7):
        df_features[f'es_dia_{i}'] = (df_features['dia_semana'] == i).astype(int)
    
    # 6. CARACTERÍSTICAS DE PATRONES ESPECÍFICOS
    # Combinaciones específicas que podrían indicar picos
    df_features['es_viernes_hora_pico'] = df_features['es_viernes'] * df_features['es_hora_pico']
    df_features['es_fin_mes_hora_pico'] = df_features['es_fin_mes'] * df_features['es_hora_pico']
    df_features['es_viernes_fin_mes'] = df_features['es_viernes'] * df_features['es_fin_mes']
    df_features['es_viernes_fin_mes_hora_pico'] = df_features['es_viernes'] * df_features['es_fin_mes'] * df_features['es_hora_pico']
    
    # 7. CARACTERÍSTICAS DE PROGRAMACIÓN RELATIVA
    # Diferencias entre programación y promedios históricos
    df_features['prog_diaria_relativa'] = df_features['PROG. DIARIA'] - df_features['prog_diaria_hora']
    df_features['prog_semanal_relativa'] = df_features['PROG. SEMANAL'] - df_features['prog_semanal_hora']
    
    # 8. CARACTERÍSTICAS DE TENDENCIA SEMANAL (sin sobreajuste)
    # Promedio de la semana actual vs semana anterior
    df_features['semana_actual'] = df_features.index.isocalendar().week
    df_features['año_semana'] = df_features.index.year
    
    # 9. CARACTERÍSTICAS DE ANOMALÍAS
    # Indicadores de valores inusuales en programación
    df_features['prog_diaria_alta'] = (df_features['prog_diaria_relativa'] > df_features['prog_diaria_relativa'].quantile(0.75)).astype(int)
    df_features['prog_semanal_alta'] = (df_features['prog_semanal_relativa'] > df_features['prog_semanal_relativa'].quantile(0.75)).astype(int)
    
    # 10. CARACTERÍSTICAS DE PATRONES TEMPORALES
    # Hora específica del día
    df_features['es_18h'] = (df_features['hora'] == 18).astype(int)
    df_features['es_19h'] = (df_features['hora'] == 19).astype(int)
    df_features['es_20h'] = (df_features['hora'] == 20).astype(int)
    df_features['es_21h'] = (df_features['hora'] == 21).astype(int)
    df_features['es_22h'] = (df_features['hora'] == 22).astype(int)
    df_features['es_23h'] = (df_features['hora'] == 23).astype(int)
    
    return df_features

def crear_serie_temporal_entrenamiento_inteligente(df_historico, fecha_prediccion):
    """
    Crea la serie temporal de entrenamiento con características inteligentes
    """
    print(f"   🔧 Creando serie temporal inteligente para {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # SOLO datos históricos reales hasta la fecha de predicción
    serie_temporal = df_historico[df_historico.index < fecha_prediccion].copy()
    
    # Añadir características inteligentes
    serie_temporal = crear_caracteristicas_inteligentes(serie_temporal, fecha_prediccion)
    
    print(f"      📊 Datos reales: {len(serie_temporal)} registros (hasta {fecha_prediccion.strftime('%Y-%m-%d %H:%M')})")
    print(f"      🔧 Características inteligentes: temporales + programación + patrones específicos")
    print(f"      ✅ Serie temporal con features: {len(serie_temporal)} registros totales")
    
    return serie_temporal

def crear_serie_temporal_julio_2025_inteligente(df_historico, fecha_prediccion):
    """
    Crea la serie temporal para julio 2025 con características inteligentes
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
    
    # Añadir características inteligentes
    serie_julio = crear_caracteristicas_inteligentes(serie_julio, fecha_prediccion)
    
    return serie_julio

def predecir_maximo_inteligente(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 usando modelo inteligente
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Crear serie temporal de entrenamiento inteligente
    serie_entrenamiento = crear_serie_temporal_entrenamiento_inteligente(df_historico, fecha_prediccion)
    
    if len(serie_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(serie_entrenamiento)} registros)")
        return None, None, None, None, None, None
    
    # Variables de entrada (características inteligentes)
    features = [
        # Temporales básicas
        'hora', 'dia_semana', 'dia_mes', 'mes', 'año',
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
        
        # Programación
        'prog_diaria_hora', 'prog_semanal_hora', 'prog_diaria_relativa', 'prog_semanal_relativa',
        
        # Indicadores básicos
        'es_hora_pico', 'es_fin_semana', 'es_viernes', 'es_lunes', 'es_dia_laboral',
        'es_fin_mes', 'es_inicio_mes', 'es_mitad_mes',
        
        # Días específicos
        'es_dia_0', 'es_dia_1', 'es_dia_2', 'es_dia_3', 'es_dia_4', 'es_dia_5', 'es_dia_6',
        
        # Patrones específicos
        'es_viernes_hora_pico', 'es_fin_mes_hora_pico', 'es_viernes_fin_mes', 'es_viernes_fin_mes_hora_pico',
        
        # Anomalías
        'prog_diaria_alta', 'prog_semanal_alta',
        
        # Horas específicas
        'es_18h', 'es_19h', 'es_20h', 'es_21h', 'es_22h', 'es_23h'
    ]
    
    X = serie_entrenamiento[features]
    y = serie_entrenamiento['EJECUTADO']
    
    print(f"   🔧 Variables utilizadas: {len(features)} características inteligentes")
    print(f"   📊 Datos de entrenamiento: {len(X)} registros")
    
    try:
        # Configurar XGBoost con regularización moderada
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            reg_alpha=0.5,
            reg_lambda=2.0,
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
        
        print(f"   ✅ Modelo inteligente entrenado")
        print(f"   📊 Métricas de entrenamiento:")
        print(f"      MSE: {mse:.2f}")
        print(f"      RMSE: {rmse:.2f}")
        print(f"      MAE: {mae:.2f}")
        print(f"      R²: {r2:.4f}")
        
        # Crear serie temporal de julio 2025 para predicción
        serie_julio = crear_serie_temporal_julio_2025_inteligente(df_historico, fecha_prediccion)
        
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
                
                print(f"   🏆 Top 10 características más importantes:")
                for i, row in feature_importance.head(10).iterrows():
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

def ejecutar_modelo_inteligente():
    """
    Ejecuta el modelo inteligente para todas las predicciones de julio 2025
    """
    print('🚀 MODELO INTELIGENTE - PREDICCIÓN MÁXIMO JULIO 2025 (18:00-23:00)')
    print('=' * 80)
    print('🎯 Modelo inteligente:')
    print('   - Variable objetivo: EJECUTADO (demanda)')
    print('   - Variables independientes: 35+ características inteligentes')
    print('   - Características específicas para picos: viernes, fin de mes, patrones')
    print('   - Conjunto: SOLO datos reales hasta la fecha de predicción')
    print('   - Regularización: Moderada para balance entre precisión y generalización')
    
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
    
    print(f'\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - MODELO INTELIGENTE')
    print('=' * 80)
    
    # Almacenar resultados
    resultados = []
    
    for i, fecha_prediccion in enumerate(fechas_prediccion):
        print(f'\n{"="*50}')
        print(f'📅 DÍA {i+1}/31 - {fecha_prediccion.strftime("%Y-%m-%d %H:%M")}')
        print(f'{"="*50}')
        
        max_predicho, fecha_max_predicho, mse, rmse, mae, r2 = predecir_maximo_inteligente(df, fecha_prediccion)
        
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
        df_resultados.to_csv('predicciones_inteligente_julio_2025.csv', index=False)
        
        print(f'\n✅ Predicciones completadas: {len(resultados)} predicciones exitosas')
        
        # Análisis de resultados
        print(f'\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - MODELO INTELIGENTE')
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
        
        # Análisis específico del 25 de julio
        predicciones_25 = df_resultados[df_resultados['dia_max'] == 25]
        if len(predicciones_25) > 0:
            print(f'\n🎯 ANÁLISIS ESPECÍFICO DEL 25 DE JULIO:')
            print(f'   📊 Predicciones que identificaron el 25 de julio: {len(predicciones_25)}')
            print(f'   📈 Promedio de valores predichos para el 25: {predicciones_25["max_julio_predicho"].mean():.2f} MW')
            print(f'   📅 Días de predicción que identificaron el 25:')
            for _, row in predicciones_25.iterrows():
                print(f'      {row["fecha_prediccion"].strftime("%Y-%m-%d")}: {row["max_julio_predicho"]:.2f} MW')
        
        print(f'\n💾 Predicciones guardadas en: predicciones_inteligente_julio_2025.csv')
        
        # Generar gráficos
        print(f'\n📈 Generando gráficos...')
        
        plt.figure(figsize=(15, 10))
        
        # Gráfico 1: Evolución de predicciones
        plt.subplot(2, 2, 1)
        plt.plot(df_resultados['fecha_prediccion'], df_resultados['max_julio_predicho'], 'b-o', linewidth=2, markersize=4)
        plt.title('Evolución de Predicciones del Máximo - Julio 2025 (Inteligente)', fontsize=12, fontweight='bold')
        plt.xlabel('Fecha de Predicción')
        plt.ylabel('Máximo Predicho (MW)')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        # Gráfico 2: Distribución de días predichos
        plt.subplot(2, 2, 2)
        dias_counts = dias_max.value_counts().sort_index()
        plt.bar(dias_counts.index, dias_counts.values, color='orange', alpha=0.7)
        plt.title('Distribución de Días Predichos como Máximo (Inteligente)', fontsize=12, fontweight='bold')
        plt.xlabel('Día de Julio')
        plt.ylabel('Frecuencia')
        plt.grid(True, alpha=0.3)
        
        # Gráfico 3: Métricas de calidad
        plt.subplot(2, 2, 3)
        metricas = ['mse', 'rmse', 'mae']
        valores_metricas = [df_resultados[metrica].mean() for metrica in metricas]
        plt.bar(metricas, valores_metricas, color=['red', 'orange', 'green'], alpha=0.7)
        plt.title('Métricas Promedio del Modelo Inteligente', fontsize=12, fontweight='bold')
        plt.ylabel('Valor')
        plt.grid(True, alpha=0.3)
        
        # Gráfico 4: R² por día
        plt.subplot(2, 2, 4)
        plt.plot(df_resultados['fecha_prediccion'], df_resultados['r2'], 'g-o', linewidth=2, markersize=4)
        plt.title('Evolución del R² - Julio 2025 (Inteligente)', fontsize=12, fontweight='bold')
        plt.xlabel('Fecha de Predicción')
        plt.ylabel('R²')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('predicciones_inteligente_julio_2025.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f'📊 Gráficos guardados en: predicciones_inteligente_julio_2025.png')
        
        # COMPARACIÓN CON MODELOS ANTERIORES
        print(f'\n🔄 COMPARACIÓN CON MODELOS ANTERIORES:')
        print('=' * 80)
        print(f'   Modelo Ultra-Simple (10 características):')
        print(f'   - R² promedio: ~0.8064')
        print(f'   - RMSE promedio: ~258 MW')
        print(f'   - Día más frecuente: 7 de julio')
        print(f'   ')
        print(f'   Modelo Inteligente (35+ características):')
        print(f'   - R² promedio: {df_resultados["r2"].mean():.4f}')
        print(f'   - RMSE promedio: {df_resultados["rmse"].mean():.2f} MW')
        print(f'   - Día más frecuente: {dias_max.mode().iloc[0] if len(dias_max.mode()) > 0 else "N/A"} de julio')
        print(f'   - Predicciones del 25 de julio: {len(predicciones_25)}')
        
    else:
        print(f'❌ No se pudieron completar las predicciones')

if __name__ == "__main__":
    ejecutar_modelo_inteligente() 