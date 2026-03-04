import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def crear_caracteristicas_temporales(df):
    """
    Crea características temporales adicionales para mejorar el modelo
    """
    df_temp = df.copy()
    
    # Características temporales básicas
    df_temp['hora'] = df_temp.index.hour
    df_temp['minuto'] = df_temp.index.minute
    df_temp['dia_semana'] = df_temp.index.dayofweek
    df_temp['dia_mes'] = df_temp.index.day
    df_temp['mes'] = df_temp.index.month
    
    # Características cíclicas
    df_temp['hora_sin'] = np.sin(2 * np.pi * df_temp['hora'] / 24)
    df_temp['hora_cos'] = np.cos(2 * np.pi * df_temp['hora'] / 24)
    df_temp['dia_semana_sin'] = np.sin(2 * np.pi * df_temp['dia_semana'] / 7)
    df_temp['dia_semana_cos'] = np.cos(2 * np.pi * df_temp['dia_semana'] / 7)
    
    # Características de horario pico
    df_temp['es_hora_pico'] = ((df_temp['hora'] >= 18) & (df_temp['hora'] <= 23)).astype(int)
    df_temp['es_fin_semana'] = (df_temp['dia_semana'] >= 5).astype(int)
    
    # Características de diferencia
    df_temp['diff_prog_diaria_semanal'] = df_temp['PROG. DIARIA'] - df_temp['PROG. SEMANAL']
    df_temp['ratio_prog_diaria_semanal'] = df_temp['PROG. DIARIA'] / df_temp['PROG. SEMANAL']
    
    # Características de tendencia (usando datos históricos)
    if 'EJECUTADO' in df_temp.columns:
        # Solo para datos de entrenamiento
        df_temp['ejecutado_lag1'] = df_temp['EJECUTADO'].shift(1)
        df_temp['ejecutado_lag2'] = df_temp['EJECUTADO'].shift(2)
        df_temp['ejecutado_lag24'] = df_temp['EJECUTADO'].shift(48)  # 24 horas atrás (48 intervalos de 30 min)
        
        # Promedio móvil
        df_temp['ejecutado_ma_3'] = df_temp['EJECUTADO'].rolling(window=3).mean()
        df_temp['ejecutado_ma_6'] = df_temp['EJECUTADO'].rolling(window=6).mean()
    
    return df_temp

def crear_conjunto_entrenamiento_movil_mejorado(df_historico, fecha_prediccion):
    """
    Crea el conjunto de entrenamiento móvil con características temporales
    """
    print(f"   🔧 Creando conjunto de entrenamiento móvil mejorado para {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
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
        prog_diaria_dia.loc[fecha, 'PROG. DIARIA'] = prog_diaria_promedio.get(fecha.hour, 7000)
        prog_diaria_dia.loc[fecha, 'PROG. SEMANAL'] = 6800  # Valor por defecto
        prog_diaria_dia.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)  # Placeholder
    
    print(f"      📋 PROG. DIARIA del día: {len(prog_diaria_dia)} registros")
    
    # 3. PROG. SEMANAL de la semana (excluyendo el día de predicción)
    fechas_semana = pd.date_range(
        start=fecha_prediccion + timedelta(days=1),
        end=fecha_prediccion + timedelta(days=7),
        freq='30min'
    )
    
    # Obtener programación semanal promedio histórica
    programacion_semanal = ejecutado_historico[ejecutado_historico.index.dayofweek.isin([1,2,3,4,5,6])]  # Lunes a domingo
    prog_semanal_promedio = programacion_semanal.groupby(programacion_semanal.index.hour)['PROG. SEMANAL'].mean()
    
    prog_semanal_semana = pd.DataFrame(index=fechas_semana)
    for fecha in fechas_semana:
        prog_semanal_semana.loc[fecha, 'PROG. DIARIA'] = prog_diaria_promedio.get(fecha.hour, 7000)
        prog_semanal_semana.loc[fecha, 'PROG. SEMANAL'] = prog_semanal_promedio.get(fecha.hour, 6800)
        prog_semanal_semana.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)  # Placeholder
    
    print(f"      📊 PROG. SEMANAL de la semana: {len(prog_semanal_semana)} registros (excluyendo {dia_prediccion})")
    
    # 4. Combinar todos los datos
    conjunto_entrenamiento = pd.concat([
        ejecutado_historico,
        prog_diaria_dia,
        prog_semanal_semana
    ])
    
    # Ordenar por fecha
    conjunto_entrenamiento = conjunto_entrenamiento.sort_index()
    
    # 5. Crear características temporales
    conjunto_entrenamiento = crear_caracteristicas_temporales(conjunto_entrenamiento)
    
    # 6. Limpiar datos faltantes
    conjunto_entrenamiento = conjunto_entrenamiento.dropna()
    
    print(f"      ✅ Conjunto de entrenamiento móvil mejorado: {len(conjunto_entrenamiento)} registros totales")
    
    return conjunto_entrenamiento

def crear_datos_julio_2025_movil_mejorado(df_historico, fecha_prediccion):
    """
    Crea los datos para julio 2025 con características temporales
    """
    julio_2025 = pd.date_range(
        start='2025-07-01 00:00:00',
        end='2025-07-31 23:30:00',
        freq='30min'
    )
    
    df_julio = pd.DataFrame(index=julio_2025)
    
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
                df_julio.loc[fecha, 'EJECUTADO'] = df_historico.loc[fecha, 'EJECUTADO']
                df_julio.loc[fecha, 'PROG. DIARIA'] = df_historico.loc[fecha, 'PROG. DIARIA']
                df_julio.loc[fecha, 'PROG. SEMANAL'] = df_historico.loc[fecha, 'PROG. SEMANAL']
            else:
                # Si no hay datos reales, usar programación promedio
                df_julio.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)
                df_julio.loc[fecha, 'PROG. DIARIA'] = prog_diaria_promedio.get(fecha.hour, 7000)
                df_julio.loc[fecha, 'PROG. SEMANAL'] = prog_semanal_promedio.get(fecha.hour, 6800)
        else:
            # Si la fecha no ha pasado, usar programación
            df_julio.loc[fecha, 'EJECUTADO'] = prog_diaria_promedio.get(fecha.hour, 7000)
            df_julio.loc[fecha, 'PROG. DIARIA'] = prog_diaria_promedio.get(fecha.hour, 7000)
            df_julio.loc[fecha, 'PROG. SEMANAL'] = prog_semanal_promedio.get(fecha.hour, 6800)
    
    # Crear características temporales
    df_julio = crear_caracteristicas_temporales(df_julio)
    
    return df_julio

def predecir_maximo_julio_movil_mejorado(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 con modelo móvil mejorado
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Crear conjunto de entrenamiento móvil mejorado
    datos_entrenamiento = crear_conjunto_entrenamiento_movil_mejorado(df_historico, fecha_prediccion)
    
    if len(datos_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
        return None, None, None, None
    
    # Variables de entrada mejoradas
    variables_entrada = [
        'PROG. DIARIA', 'PROG. SEMANAL',
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
        'es_hora_pico', 'es_fin_semana',
        'diff_prog_diaria_semanal', 'ratio_prog_diaria_semanal'
    ]
    
    # Agregar variables de lag si están disponibles
    if 'ejecutado_lag1' in datos_entrenamiento.columns:
        variables_entrada.extend(['ejecutado_lag1', 'ejecutado_lag2', 'ejecutado_lag24'])
    if 'ejecutado_ma_3' in datos_entrenamiento.columns:
        variables_entrada.extend(['ejecutado_ma_3', 'ejecutado_ma_6'])
    
    X = datos_entrenamiento[variables_entrada]
    y = datos_entrenamiento['EJECUTADO']
    
    print(f"   🔧 Variables utilizadas: {len(variables_entrada)} características")
    print(f"   📊 Datos de entrenamiento móvil mejorado: {len(X)} registros")
    
    try:
        # Configurar XGBoost mejorado
        model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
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
        
        print(f"   ✅ Modelo XGBoost móvil mejorado entrenado")
        print(f"   📊 Métricas de entrenamiento:")
        print(f"      MSE: {mse:.2f}")
        print(f"      RMSE: {rmse:.2f}")
        print(f"      MAE: {mae:.2f}")
        print(f"      R²: {r2:.4f}")
        
        # Importancia de características
        importancia = model.feature_importances_
        indices = np.argsort(importancia)[::-1]
        
        print(f"   🔍 Importancia de características (top 5):")
        for i in range(min(5, len(variables_entrada))):
            print(f"      {variables_entrada[indices[i]]}: {importancia[indices[i]]:.4f}")
        
        # Crear datos de julio 2025 para predicción
        df_julio = crear_datos_julio_2025_movil_mejorado(df_historico, fecha_prediccion)
        
        # Preparar datos para predicción
        X_pred = df_julio[variables_entrada]
        
        # Hacer predicciones
        predicciones = model.predict(X_pred)
        df_julio['PREDICCION'] = predicciones
        
        # Encontrar máximo entre 18:00-23:00
        horario_pico = (df_julio.index.hour >= 18) & (df_julio.index.hour <= 23)
        julio_18_23 = df_julio[horario_pico]
        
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

def ejecutar_modelo_movil_mejorado():
    """
    Ejecuta el modelo móvil mejorado para todas las predicciones de julio 2025
    """
    print('🚀 MODELO MÓVIL MEJORADO - PREDICCIÓN MÁXIMO JULIO 2025 (18:00-23:00)')
    print('=' * 80)
    print('🎯 Conjunto de entrenamiento móvil mejorado:')
    print('   - EJECUTADO: Histórico hasta 00:00 del día')
    print('   - PROG. DIARIA: Programación del día')
    print('   - PROG. SEMANAL: Programación de la semana (excluyendo el día)')
    print('   - Características temporales: hora, día semana, horario pico, etc.')
    print('   - Variables de lag y promedio móvil')
    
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
    
    print(f'\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - MODELO MÓVIL MEJORADO')
    print('=' * 80)
    
    # Almacenar resultados
    resultados = []
    
    for i, fecha_prediccion in enumerate(fechas_prediccion):
        print(f'\n{"="*50}')
        print(f'📅 DÍA {i+1}/31 - {fecha_prediccion.strftime("%Y-%m-%d %H:%M")}')
        print(f'{"="*50}')
        
        max_predicho, fecha_max_predicho, mse, rmse, mae, r2 = predecir_maximo_julio_movil_mejorado(df, fecha_prediccion)
        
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
        df_resultados.to_csv('predicciones_movil_mejorado_julio_2025.csv', index=False)
        
        print(f'\n✅ Predicciones completadas: {len(resultados)} predicciones exitosas')
        
        # Análisis de resultados
        print(f'\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - MODELO MÓVIL MEJORADO')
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
        
        print(f'\n💾 Predicciones guardadas en: predicciones_movil_mejorado_julio_2025.csv')
        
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
        plt.savefig('predicciones_movil_mejorado_julio_2025.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f'📊 Gráficos guardados en: predicciones_movil_mejorado_julio_2025.png')
        
    else:
        print(f'❌ No se pudieron completar las predicciones')

if __name__ == "__main__":
    ejecutar_modelo_movil_mejorado() 