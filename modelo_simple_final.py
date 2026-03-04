import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def crear_conjunto_entrenamiento_simple(df_historico, fecha_prediccion):
    """
    Crea el conjunto de entrenamiento simple con SOLO las 3 variables
    """
    print(f"   🔧 Creando conjunto de entrenamiento simple para {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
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
    
    print(f"      ✅ Conjunto de entrenamiento simple: {len(conjunto_entrenamiento)} registros totales")
    
    return conjunto_entrenamiento

def crear_datos_julio_2025_simple(df_historico, fecha_prediccion):
    """
    Crea los datos para julio 2025 con SOLO las 3 variables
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
    
    return df_julio

def predecir_maximo_julio_simple(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 con modelo simple (SOLO 3 variables)
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Crear conjunto de entrenamiento simple
    datos_entrenamiento = crear_conjunto_entrenamiento_simple(df_historico, fecha_prediccion)
    
    if len(datos_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
        return None, None, None, None, None, None
    
    # SOLO LAS 3 VARIABLES PRINCIPALES
    X = datos_entrenamiento[['PROG. DIARIA', 'PROG. SEMANAL']]
    y = datos_entrenamiento['EJECUTADO']
    
    print(f"   🔧 Variables utilizadas: PROG. DIARIA, PROG. SEMANAL")
    print(f"   📊 Datos de entrenamiento simple: {len(X)} registros")
    
    try:
        # Configurar XGBoost simple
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
        
        print(f"   ✅ Modelo XGBoost simple entrenado")
        print(f"   📊 Métricas de entrenamiento:")
        print(f"      MSE: {mse:.2f}")
        print(f"      RMSE: {rmse:.2f}")
        print(f"      MAE: {mae:.2f}")
        print(f"      R²: {r2:.4f}")
        
        # Importancia de características
        importancia = model.feature_importances_
        indices = np.argsort(importancia)[::-1]
        
        print(f"   🔍 Importancia de características:")
        for i in range(len(['PROG. DIARIA', 'PROG. SEMANAL'])):
            print(f"      {['PROG. DIARIA', 'PROG. SEMANAL'][indices[i]]}: {importancia[indices[i]]:.4f}")
        
        # Crear datos de julio 2025 para predicción
        df_julio = crear_datos_julio_2025_simple(df_historico, fecha_prediccion)
        
        # Preparar datos para predicción
        X_pred = df_julio[['PROG. DIARIA', 'PROG. SEMANAL']]
        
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

def ejecutar_modelo_simple():
    """
    Ejecuta el modelo simple para todas las predicciones de julio 2025
    """
    print('🚀 MODELO SIMPLE - PREDICCIÓN MÁXIMO JULIO 2025 (18:00-23:00)')
    print('=' * 70)
    print('🎯 Conjunto de entrenamiento simple:')
    print('   - EJECUTADO: Histórico hasta 00:00 del día')
    print('   - PROG. DIARIA: Programación del día')
    print('   - PROG. SEMANAL: Programación de la semana (excluyendo el día)')
    print('   - SOLO 3 VARIABLES: Sin características adicionales')
    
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
    
    print(f'\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - MODELO SIMPLE')
    print('=' * 70)
    
    # Almacenar resultados
    resultados = []
    
    for i, fecha_prediccion in enumerate(fechas_prediccion):
        print(f'\n{"="*50}')
        print(f'📅 DÍA {i+1}/31 - {fecha_prediccion.strftime("%Y-%m-%d %H:%M")}')
        print(f'{"="*50}')
        
        max_predicho, fecha_max_predicho, mse, rmse, mae, r2 = predecir_maximo_julio_simple(df, fecha_prediccion)
        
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
        df_resultados.to_csv('predicciones_simple_final_julio_2025.csv', index=False)
        
        print(f'\n✅ Predicciones completadas: {len(resultados)} predicciones exitosas')
        
        # Análisis de resultados
        print(f'\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - MODELO SIMPLE')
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
        
        print(f'\n💾 Predicciones guardadas en: predicciones_simple_final_julio_2025.csv')
        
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
        plt.savefig('predicciones_simple_final_julio_2025.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f'📊 Gráficos guardados en: predicciones_simple_final_julio_2025.png')
        
    else:
        print(f'❌ No se pudieron completar las predicciones')

if __name__ == "__main__":
    ejecutar_modelo_simple() 