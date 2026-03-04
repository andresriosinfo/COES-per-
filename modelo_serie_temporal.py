import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def crear_serie_temporal_entrenamiento(df_historico, fecha_prediccion):
    """
    Crea la serie temporal de entrenamiento con fecha vs EJECUTADO
    """
    print(f"   🔧 Creando serie temporal de entrenamiento para {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # 1. Datos históricos hasta la fecha de predicción
    ejecutado_historico = df_historico[df_historico.index < fecha_prediccion].copy()
    print(f"      📊 EJECUTADO histórico: {len(ejecutado_historico)} registros (hasta {fecha_prediccion.strftime('%Y-%m-%d %H:%M')})")
    
    # 2. PROG. DIARIA del día de predicción
    dia_prediccion = fecha_prediccion.date()
    fechas_dia = pd.date_range(
        start=fecha_prediccion,
        end=fecha_prediccion + timedelta(days=1) - timedelta(minutes=30),
        freq='30min'
    )
    
    # Obtener programación promedio histórica para el día
    dia_semana = fecha_prediccion.weekday()
    programacion_dia = ejecutado_historico[ejecutado_historico.index.dayofweek == dia_semana]
    prog_diaria_promedio = programacion_dia.groupby(programacion_dia.index.hour)['PROG. DIARIA'].mean()
    
    prog_diaria_dia = pd.DataFrame(index=fechas_dia)
    for fecha in fechas_dia:
        prog_diaria_dia.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)
    
    print(f"      📋 PROG. DIARIA del día: {len(prog_diaria_dia)} registros")
    
    # 3. PROG. SEMANAL de la semana (excluyendo el día de predicción)
    fechas_semana = pd.date_range(
        start=fecha_prediccion + timedelta(days=1),
        end=fecha_prediccion + timedelta(days=7),
        freq='30min'
    )
    
    # Obtener programación semanal promedio histórica
    programacion_semanal = ejecutado_historico[ejecutado_historico.index.dayofweek.isin([1,2,3,4,5,6])]
    prog_semanal_promedio = programacion_semanal.groupby(programacion_semanal.index.hour)['PROG. SEMANAL'].mean()
    
    prog_semanal_semana = pd.DataFrame(index=fechas_semana)
    for fecha in fechas_semana:
        prog_semanal_semana.loc[fecha, 'EJECUTADO'] = prog_semanal_promedio.get(fecha.hour, 6800)
    
    print(f"      📊 PROG. SEMANAL de la semana: {len(prog_semanal_semana)} registros (excluyendo {dia_prediccion})")
    
    # 4. Combinar todos los datos para crear la serie temporal
    serie_temporal = pd.concat([
        ejecutado_historico[['EJECUTADO']],
        prog_diaria_dia[['EJECUTADO']],
        prog_semanal_semana[['EJECUTADO']]
    ])
    
    # Ordenar por fecha
    serie_temporal = serie_temporal.sort_index()
    
    print(f"      ✅ Serie temporal de entrenamiento: {len(serie_temporal)} registros totales")
    
    return serie_temporal

def crear_serie_temporal_julio_2025(df_historico, fecha_prediccion):
    """
    Crea la serie temporal para julio 2025 (fecha vs EJECUTADO)
    """
    julio_2025 = pd.date_range(
        start='2025-07-01 00:00:00',
        end='2025-07-31 23:30:00',
        freq='30min'
    )
    
    serie_julio = pd.DataFrame(index=julio_2025)
    
    # Obtener programación promedio histórica
    julio_historico = df_historico[df_historico.index.month == 7].copy()
    if len(julio_historico) == 0:
        julio_historico = df_historico.copy()
    
    prog_diaria_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. DIARIA'].mean()
    prog_semanal_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. SEMANAL'].mean()
    
    # Para cada intervalo en julio 2025
    for fecha in julio_2025:
        if fecha < fecha_prediccion:
            # Si la fecha ya pasó, usar datos reales si están disponibles
            if fecha in df_historico.index:
                serie_julio.loc[fecha, 'EJECUTADO'] = df_historico.loc[fecha, 'EJECUTADO']
            else:
                # Si no hay datos reales, usar programación promedio
                serie_julio.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)
        else:
            # Si la fecha no ha pasado, usar programación
            serie_julio.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)
    
    return serie_julio

def predecir_maximo_serie_temporal(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 usando serie temporal (fecha vs EJECUTADO)
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Crear serie temporal de entrenamiento
    serie_entrenamiento = crear_serie_temporal_entrenamiento(df_historico, fecha_prediccion)
    
    if len(serie_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(serie_entrenamiento)} registros)")
        return None, None, None, None, None, None
    
    # Crear variable temporal (timestamp como número)
    serie_entrenamiento['timestamp'] = serie_entrenamiento.index.astype(np.int64) // 10**9
    
    # SOLO UNA VARIABLE: timestamp (tiempo)
    X = serie_entrenamiento[['timestamp']]
    y = serie_entrenamiento['EJECUTADO']
    
    print(f"   🔧 Variable utilizada: TIMESTAMP (tiempo)")
    print(f"   📊 Datos de entrenamiento: {len(X)} registros")
    
    try:
        # Configurar XGBoost para serie temporal
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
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
        
        print(f"   ✅ Modelo de serie temporal entrenado")
        print(f"   📊 Métricas de entrenamiento:")
        print(f"      MSE: {mse:.2f}")
        print(f"      RMSE: {rmse:.2f}")
        print(f"      MAE: {mae:.2f}")
        print(f"      R²: {r2:.4f}")
        
        # Crear serie temporal de julio 2025 para predicción
        serie_julio = crear_serie_temporal_julio_2025(df_historico, fecha_prediccion)
        
        # Agregar timestamp
        serie_julio['timestamp'] = serie_julio.index.astype(np.int64) // 10**9
        
        # Preparar datos para predicción
        X_pred = serie_julio[['timestamp']]
        
        # Hacer predicciones
        predicciones = model.predict(X_pred)
        serie_julio['PREDICCION'] = predicciones
        
        # Encontrar máximo entre 18:00-23:00
        horario_pico = (serie_julio.index.hour >= 18) & (serie_julio.index.hour <= 23)
        julio_18_23 = serie_julio[horario_pico]
        
        if len(julio_18_23) > 0:
            max_predicho = julio_18_23['PREDICCION'].max()
            fecha_max_predicho = julio_18_23.loc[julio_18_23['PREDICCION'].idxmax()].name
            
            print(f"   ✅ Máximo julio 2025 (18:00-23:00): {max_predicho:.2f} MW")
            print(f"   📅 Fecha del máximo: {fecha_max_predicho.strftime('%Y-%m-%d %H:%M')}")
            
            return max_predicho, fecha_max_predicho, mse, rmse, mae, r2
        else:
            print(f"   ❌ No hay datos en horario 18:00-23:00")
            return None, None, None, None, None, None
            
    except Exception as e:
        print(f"   ❌ Error en predicción: {str(e)}")
        return None, None, None, None, None, None

def ejecutar_modelo_serie_temporal():
    """
    Ejecuta el modelo de serie temporal para todas las predicciones de julio 2025
    """
    print('🚀 MODELO SERIE TEMPORAL - PREDICCIÓN MÁXIMO JULIO 2025 (18:00-23:00)')
    print('=' * 70)
    print('🎯 Serie temporal de entrenamiento:')
    print('   - Variable independiente: TIMESTAMP (tiempo)')
    print('   - Variable objetivo: EJECUTADO (demanda)')
    print('   - Conjunto móvil: EJECUTADO histórico + PROG. DIARIA + PROG. SEMANAL')
    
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
    
    print(f'\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - SERIE TEMPORAL')
    print('=' * 70)
    
    # Almacenar resultados
    resultados = []
    
    for i, fecha_prediccion in enumerate(fechas_prediccion):
        print(f'\n{"="*50}')
        print(f'📅 DÍA {i+1}/31 - {fecha_prediccion.strftime("%Y-%m-%d %H:%M")}')
        print(f'{"="*50}')
        
        max_predicho, fecha_max_predicho, mse, rmse, mae, r2 = predecir_maximo_serie_temporal(df, fecha_prediccion)
        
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
        df_resultados.to_csv('predicciones_serie_temporal_julio_2025.csv', index=False)
        
        print(f'\n✅ Predicciones completadas: {len(resultados)} predicciones exitosas')
        
        # Análisis de resultados
        print(f'\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - SERIE TEMPORAL')
        print('=' * 70)
        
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
        
        print(f'\n💾 Predicciones guardadas en: predicciones_serie_temporal_julio_2025.csv')
        
        # Generar gráficos
        print(f'\n📈 Generando gráficos...')
        
        plt.figure(figsize=(15, 10))
        
        # Gráfico 1: Evolución de predicciones
        plt.subplot(2, 2, 1)
        plt.plot(df_resultados['fecha_prediccion'], df_resultados['max_julio_predicho'], 'b-o', linewidth=2, markersize=4)
        plt.title('Evolución de Predicciones del Máximo - Julio 2025', fontsize=12, fontweight='bold')
        plt.xlabel('Fecha de Predicción')
        plt.ylabel('Máximo Predicho (MW)')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        # Gráfico 2: Distribución de días predichos
        plt.subplot(2, 2, 2)
        dias_counts = dias_max.value_counts().sort_index()
        plt.bar(dias_counts.index, dias_counts.values, color='skyblue', alpha=0.7)
        plt.title('Distribución de Días Predichos como Máximo', fontsize=12, fontweight='bold')
        plt.xlabel('Día de Julio')
        plt.ylabel('Frecuencia')
        plt.grid(True, alpha=0.3)
        
        # Gráfico 3: Métricas de calidad
        plt.subplot(2, 2, 3)
        metricas = ['mse', 'rmse', 'mae']
        valores_metricas = [df_resultados[metrica].mean() for metrica in metricas]
        plt.bar(metricas, valores_metricas, color=['red', 'orange', 'green'], alpha=0.7)
        plt.title('Métricas Promedio del Modelo', fontsize=12, fontweight='bold')
        plt.ylabel('Valor')
        plt.grid(True, alpha=0.3)
        
        # Gráfico 4: R² por día
        plt.subplot(2, 2, 4)
        plt.plot(df_resultados['fecha_prediccion'], df_resultados['r2'], 'g-o', linewidth=2, markersize=4)
        plt.title('Evolución del R² - Julio 2025', fontsize=12, fontweight='bold')
        plt.xlabel('Fecha de Predicción')
        plt.ylabel('R²')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('predicciones_serie_temporal_julio_2025.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f'📊 Gráficos guardados en: predicciones_serie_temporal_julio_2025.png')
        
    else:
        print(f'❌ No se pudieron completar las predicciones')

if __name__ == "__main__":
    ejecutar_modelo_serie_temporal() 