import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def cargar_datos():
    """
    Carga y procesa los datos del archivo CSV de COES
    """
    print("🔄 Cargando datos del archivo CSV...")
    
    try:
        df = pd.read_csv('DemandaCOES.csv')
        print(f"📊 Datos cargados: {len(df)} registros")
        
        df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
        df['EJECUTADO'] = pd.to_numeric(df['EJECUTADO'], errors='coerce')
        df['PROG. DIARIA'] = pd.to_numeric(df['PROG. DIARIA'], errors='coerce')
        df['PROG. SEMANAL'] = pd.to_numeric(df['PROG. SEMANAL'], errors='coerce')
        
        df = df.dropna(subset=['FECHA', 'EJECUTADO', 'PROG. DIARIA', 'PROG. SEMANAL'])
        df = df.set_index('FECHA')
        
        print(f"✅ Datos procesados: {len(df)} registros válidos")
        return df
        
    except Exception as e:
        print(f"❌ Error al cargar datos: {e}")
        return None

def crear_conjunto_entrenamiento_movil(df_historico, fecha_prediccion):
    """
    Crea el conjunto de entrenamiento móvil para una fecha específica
    """
    print(f"   🔧 Creando conjunto de entrenamiento móvil para {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # 1. EJECUTADO: Datos históricos hasta las 00:00 del día de predicción
    ejecutado_historico = df_historico[df_historico.index < fecha_prediccion].copy()
    print(f"      📊 EJECUTADO histórico: {len(ejecutado_historico)} registros (hasta {fecha_prediccion.strftime('%Y-%m-%d %H:%M')})")
    
    # 2. PROG. DIARIA: Programación del día de predicción
    dia_prediccion = fecha_prediccion.date()
    prog_diaria_dia = df_historico[df_historico.index.date == dia_prediccion].copy()
    
    if len(prog_diaria_dia) == 0:
        # Si no hay datos para ese día, usar promedio histórico
        julio_historico = df_historico[df_historico.index.month == 7].copy()
        if len(julio_historico) == 0:
            julio_historico = df_historico.copy()
        
        prog_diaria_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. DIARIA'].mean()
        
        # Crear datos para el día de predicción
        horas_dia = pd.date_range(
            start=fecha_prediccion.replace(hour=0, minute=0, second=0),
            end=fecha_prediccion.replace(hour=23, minute=30, second=0),
            freq='30min'
        )
        
        prog_diaria_dia = pd.DataFrame(index=horas_dia)
        for fecha in horas_dia:
            prog_diaria_dia.loc[fecha, 'PROG. DIARIA'] = prog_diaria_promedio.get(fecha.hour, 7000)
            prog_diaria_dia.loc[fecha, 'PROG. SEMANAL'] = prog_diaria_promedio.get(fecha.hour, 6800)
    
    print(f"      📋 PROG. DIARIA del día: {len(prog_diaria_dia)} registros")
    
    # 3. PROG. SEMANAL: Programación de la semana (7 días desde el día de predicción), EXCLUYENDO el día de predicción
    fecha_fin_semana = fecha_prediccion + timedelta(days=7)
    prog_semanal_semana = df_historico[
        (df_historico.index >= fecha_prediccion) & 
        (df_historico.index < fecha_fin_semana) &
        (df_historico.index.date != dia_prediccion)
    ].copy()
    
    if len(prog_semanal_semana) == 0:
        # Si no hay datos para la semana, usar promedio histórico
        julio_historico = df_historico[df_historico.index.month == 7].copy()
        if len(julio_historico) == 0:
            julio_historico = df_historico.copy()
        
        prog_semanal_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. SEMANAL'].mean()
        
        # Crear datos para la semana (excluyendo el día de predicción)
        fechas_semana = pd.date_range(
            start=fecha_prediccion + timedelta(days=1),
            end=fecha_prediccion + timedelta(days=7),
            freq='30min'
        )
        
        prog_semanal_semana = pd.DataFrame(index=fechas_semana)
        for fecha in fechas_semana:
            prog_semanal_semana.loc[fecha, 'PROG. SEMANAL'] = prog_semanal_promedio.get(fecha.hour, 6800)
    
    print(f"      📊 PROG. SEMANAL de la semana: {len(prog_semanal_semana)} registros (excluyendo {dia_prediccion})")
    
    # 4. Combinar todos los datos
    conjunto_entrenamiento = pd.concat([
        ejecutado_historico,
        prog_diaria_dia,
        prog_semanal_semana
    ])
    
    # Ordenar por fecha
    conjunto_entrenamiento = conjunto_entrenamiento.sort_index()
    
    print(f"      ✅ Conjunto de entrenamiento móvil: {len(conjunto_entrenamiento)} registros totales")
    
    return conjunto_entrenamiento

def crear_datos_julio_2025_movil(df_historico, fecha_prediccion):
    """
    Crea los datos para julio 2025 con la lógica móvil correcta
    """
    julio_2025 = pd.date_range(
        start='2025-07-01 00:00:00',
        end='2025-07-31 23:30:00',
        freq='30min'
    )
    
    df_julio = pd.DataFrame(index=julio_2025)
    
    # Obtener programación promedio histórica para julio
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

def predecir_maximo_julio_movil(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 con conjunto de entrenamiento móvil
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Crear conjunto de entrenamiento móvil
    datos_entrenamiento = crear_conjunto_entrenamiento_movil(df_historico, fecha_prediccion)
    
    if len(datos_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
        return None, None, None, None
    
    # SOLO USAR LAS 3 VARIABLES PRINCIPALES
    X = datos_entrenamiento[['PROG. DIARIA', 'PROG. SEMANAL']]
    y = datos_entrenamiento['EJECUTADO']
    
    print(f"   🔧 Variables utilizadas: PROG. DIARIA, PROG. SEMANAL")
    print(f"   📊 Datos de entrenamiento móvil: {len(X)} registros")
    
    try:
        # Configurar XGBoost simple
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
        
        # Entrenar modelo
        model.fit(X, y)
        print(f"   ✅ Modelo XGBoost móvil entrenado")
        
        # Evaluar modelo
        y_pred_train = model.predict(X)
        metricas = {
            'MSE': mean_squared_error(y, y_pred_train),
            'RMSE': np.sqrt(mean_squared_error(y, y_pred_train)),
            'MAE': mean_absolute_error(y, y_pred_train),
            'R2': r2_score(y, y_pred_train)
        }
        
        print(f"   📊 Métricas de entrenamiento:")
        print(f"      MSE: {metricas['MSE']:.2f}")
        print(f"      RMSE: {metricas['RMSE']:.2f}")
        print(f"      MAE: {metricas['MAE']:.2f}")
        print(f"      R²: {metricas['R2']:.4f}")
        
        # Análisis de importancia
        importancia = model.feature_importances_
        print(f"   🔍 Importancia de características:")
        print(f"      PROG. DIARIA: {importancia[0]:.4f}")
        print(f"      PROG. SEMANAL: {importancia[1]:.4f}")
        
        # Crear datos para julio 2025
        df_julio = crear_datos_julio_2025_movil(df_historico, fecha_prediccion)
        
        # Preparar datos para predicción
        X_pred = df_julio[['PROG. DIARIA', 'PROG. SEMANAL']]
        
        # Hacer predicciones
        predicciones_julio = model.predict(X_pred)
        
        # Filtrar solo horario 18:00-23:00
        horario_pico = (df_julio.index.hour >= 18) & (df_julio.index.hour <= 23)
        predicciones_pico = predicciones_julio[horario_pico]
        fechas_pico = df_julio.index[horario_pico]
        
        # Encontrar el máximo en horario pico
        max_valor = np.max(predicciones_pico)
        idx_max = np.argmax(predicciones_pico)
        fecha_max = fechas_pico[idx_max]
        
        print(f"   ✅ Máximo julio 2025 (18:00-23:00): {max_valor:.2f} MW")
        print(f"   📅 Fecha del máximo: {fecha_max.strftime('%Y-%m-%d %H:%M')}")
        
        return max_valor, fecha_max, len(X), metricas
        
    except Exception as e:
        print(f"   ❌ Error en predicción: {e}")
        return None, None, None, None

def ejecutar_predicciones_julio_movil(df):
    """
    Ejecuta predicciones diarias en julio 2025 con conjunto de entrenamiento móvil
    """
    print("\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - MODELO MÓVIL")
    print("=" * 70)
    print("🎯 Conjunto de entrenamiento móvil:")
    print("   - EJECUTADO: Histórico hasta 00:00 del día")
    print("   - PROG. DIARIA: Programación del día")
    print("   - PROG. SEMANAL: Programación de la semana (excluyendo el día)")
    
    # Definir fechas de predicción
    fechas_prediccion = pd.date_range(
        start='2025-07-01 00:00:00',
        end='2025-07-31 00:00:00',
        freq='D'
    )
    
    predicciones = []
    
    for i, fecha_pred in enumerate(fechas_prediccion):
        print(f"\n{'='*50}")
        print(f"📅 DÍA {i+1}/31 - {fecha_pred.strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*50}")
        
        # Predecir máximo de julio
        max_valor, fecha_max, datos_entrenamiento, metricas = predecir_maximo_julio_movil(df, fecha_pred)
        
        if max_valor is not None:
            predicciones.append({
                'fecha_prediccion': fecha_pred,
                'max_julio_predicho': max_valor,
                'fecha_max_julio_predicha': fecha_max,
                'datos_entrenamiento': datos_entrenamiento,
                'mse': metricas['MSE'],
                'rmse': metricas['RMSE'],
                'mae': metricas['MAE'],
                'r2': metricas['R2']
            })
    
    print(f"\n✅ Predicciones completadas: {len(predicciones)} predicciones exitosas")
    return predicciones

def analizar_predicciones_movil(predicciones):
    """
    Analiza las predicciones del modelo móvil
    """
    if not predicciones:
        print("❌ No hay predicciones para analizar")
        return
    
    print("\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - MODELO MÓVIL")
    print("=" * 60)
    
    df_pred = pd.DataFrame(predicciones)
    
    # Estadísticas básicas
    print(f"📈 Rango de valores máximos: {df_pred['max_julio_predicho'].min():.2f} - {df_pred['max_julio_predicho'].max():.2f} MW")
    print(f"📊 Promedio de valores máximos: {df_pred['max_julio_predicho'].mean():.2f} MW")
    print(f"📏 Desviación estándar: {df_pred['max_julio_predicho'].std():.2f} MW")
    
    # Métricas promedio
    print(f"\n📊 Métricas promedio del modelo:")
    print(f"   MSE promedio: {df_pred['mse'].mean():.2f}")
    print(f"   RMSE promedio: {df_pred['rmse'].mean():.2f}")
    print(f"   MAE promedio: {df_pred['mae'].mean():.2f}")
    print(f"   R² promedio: {df_pred['r2'].mean():.4f}")
    
    # Análisis de fechas
    print(f"\n📅 Análisis de fechas del máximo:")
    print(f"   Fecha más temprana predicha: {df_pred['fecha_max_julio_predicha'].min().strftime('%Y-%m-%d %H:%M')}")
    print(f"   Fecha más tardía predicha: {df_pred['fecha_max_julio_predicha'].max().strftime('%Y-%m-%d %H:%M')}")
    
    # Frecuencia de días
    df_pred['dia_max'] = df_pred['fecha_max_julio_predicha'].dt.day
    dia_mas_frecuente = df_pred['dia_max'].mode().iloc[0] if len(df_pred['dia_max'].mode()) > 0 else df_pred['dia_max'].median()
    print(f"   Día más frecuente predicho: {int(dia_mas_frecuente)} de julio")
    
    # Frecuencia de horas
    df_pred['hora_max'] = df_pred['fecha_max_julio_predicha'].dt.hour
    hora_mas_frecuente = df_pred['hora_max'].mode().iloc[0] if len(df_pred['hora_max'].mode()) > 0 else df_pred['hora_max'].median()
    print(f"   Hora más frecuente predicha: {int(hora_mas_frecuente)}:00")
    
    # Guardar predicciones
    df_pred.to_csv('predicciones_movil_julio_2025.csv', index=False)
    print(f"\n💾 Predicciones guardadas en: predicciones_movil_julio_2025.csv")
    
    return df_pred

def graficar_resultados_movil(df_pred):
    """
    Genera gráficos de los resultados del modelo móvil
    """
    print("\n📈 Generando gráficos...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Evolución de valores máximos
    axes[0, 0].plot(df_pred['fecha_prediccion'], df_pred['max_julio_predicho'], 
                   marker='o', linewidth=2, markersize=6, color='#2E86AB')
    axes[0, 0].set_title('Evolución de Valores Máximos - Modelo Móvil', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Fecha de Predicción')
    axes[0, 0].set_ylabel('Valor Máximo (MW)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Evolución de fechas del máximo
    axes[0, 1].plot(df_pred['fecha_prediccion'], df_pred['fecha_max_julio_predicha'], 
                   marker='o', linewidth=2, markersize=6, color='#A23B72')
    axes[0, 1].set_title('Evolución de Fechas del Máximo - Modelo Móvil', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Fecha de Predicción')
    axes[0, 1].set_ylabel('Fecha del Máximo')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Distribución de días
    axes[1, 0].hist(df_pred['dia_max'], bins=range(1, 32, 1), alpha=0.7, color='#F18F01', edgecolor='black')
    axes[1, 0].axvline(df_pred['dia_max'].median(), color='red', linestyle='--', linewidth=2,
                      label=f'Mediana: día {int(df_pred["dia_max"].median())}')
    axes[1, 0].set_title('Distribución de Días del Máximo - Modelo Móvil', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Día de Julio')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].legend()
    
    # 4. Evolución de R²
    axes[1, 1].plot(df_pred['fecha_prediccion'], df_pred['r2'], 
                   marker='o', linewidth=2, markersize=6, color='#F18F01')
    axes[1, 1].set_title('Evolución de R² - Modelo Móvil', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Fecha de Predicción')
    axes[1, 1].set_ylabel('R²')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('predicciones_movil_julio_2025.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: predicciones_movil_julio_2025.png")

def main():
    """
    Función principal
    """
    print("🚀 MODELO MÓVIL - PREDICCIÓN MÁXIMO JULIO 2025 (18:00-23:00)")
    print("=" * 70)
    print("🎯 Conjunto de entrenamiento móvil:")
    print("   - EJECUTADO: Histórico hasta 00:00 del día")
    print("   - PROG. DIARIA: Programación del día")
    print("   - PROG. SEMANAL: Programación de la semana (excluyendo el día)")
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Ejecutar predicciones diarias en julio
    predicciones = ejecutar_predicciones_julio_movil(df)
    
    # Analizar predicciones
    df_pred = analizar_predicciones_movil(predicciones)
    
    # Generar gráficos
    graficar_resultados_movil(df_pred)
    
    print("\n✅ ANÁLISIS COMPLETADO")
    print("📁 Archivos generados:")
    print("  - predicciones_movil_julio_2025.csv: Predicciones con modelo móvil")
    print("  - predicciones_movil_julio_2025.png: Gráficos de evolución")

if __name__ == "__main__":
    main() 