import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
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
    Crea el conjunto de entrenamiento móvil con la lógica correcta
    """
    print(f"   🔧 Creando conjunto de entrenamiento móvil en {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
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

def crear_caracteristicas_avanzadas(df_entrenamiento):
    """
    Crea características avanzadas para mejorar la variabilidad de las predicciones
    """
    df_features = df_entrenamiento.copy()
    
    # Características temporales básicas
    df_features['hora'] = df_features.index.hour
    df_features['dia_semana'] = df_features.index.dayofweek
    df_features['mes'] = df_features.index.month
    df_features['dia_mes'] = df_features.index.day
    
    # Características de demanda específicas del contexto
    df_features['es_hora_pico'] = ((df_features['hora'] >= 18) & (df_features['hora'] <= 23)).astype(int)
    df_features['es_hora_valle'] = ((df_features['hora'] >= 2) & (df_features['hora'] <= 6)).astype(int)
    df_features['es_fin_semana'] = df_features['dia_semana'].isin([5, 6]).astype(int)
    df_features['es_lunes'] = (df_features['dia_semana'] == 0).astype(int)
    df_features['es_invierno'] = df_features['mes'].isin([6, 7, 8]).astype(int)
    
    # Características cíclicas para mejorar variabilidad
    df_features['hora_sin'] = np.sin(2 * np.pi * df_features['hora'] / 24)
    df_features['hora_cos'] = np.cos(2 * np.pi * df_features['hora'] / 24)
    df_features['dia_semana_sin'] = np.sin(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['dia_semana_cos'] = np.cos(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['mes_sin'] = np.sin(2 * np.pi * df_features['mes'] / 12)
    df_features['mes_cos'] = np.cos(2 * np.pi * df_features['mes'] / 12)
    
    # Características de programación vs ejecutado (si hay datos históricos)
    if 'EJECUTADO' in df_features.columns:
        # Solo para datos históricos donde tenemos EJECUTADO
        mask_historico = df_features['EJECUTADO'].notna()
        df_features.loc[mask_historico, 'ratio_prog_ejec'] = df_features.loc[mask_historico, 'PROG. DIARIA'] / df_features.loc[mask_historico, 'EJECUTADO']
        df_features.loc[mask_historico, 'diferencia_prog_ejec'] = df_features.loc[mask_historico, 'PROG. DIARIA'] - df_features.loc[mask_historico, 'EJECUTADO']
        
        # Llenar NaN con valores por defecto
        df_features['ratio_prog_ejec'] = df_features['ratio_prog_ejec'].fillna(1.0)
        df_features['diferencia_prog_ejec'] = df_features['diferencia_prog_ejec'].fillna(0.0)
    else:
        # Para datos futuros, usar valores por defecto
        df_features['ratio_prog_ejec'] = 1.0
        df_features['diferencia_prog_ejec'] = 0.0
    
    # Características de tendencia y estacionalidad
    if len(df_features) > 48:  # Al menos 1 día de datos
        # Tendencia local (últimas 24 horas)
        df_features['tendencia_24h'] = 0.0
        if 'EJECUTADO' in df_features.columns:
            for i in range(48, len(df_features)):
                if df_features.iloc[i]['EJECUTADO'] is not None and df_features.iloc[i-48]['EJECUTADO'] is not None:
                    df_features.iloc[i, df_features.columns.get_loc('tendencia_24h')] = (
                        df_features.iloc[i]['EJECUTADO'] - df_features.iloc[i-48]['EJECUTADO']
                    )
    
    return df_features

def predecir_maximo_julio_xgboost_mejorado(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 usando XGBoost mejorado con características avanzadas
    """
    print(f"\n📅 Predicción XGBoost Mejorado desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Crear conjunto de entrenamiento móvil
    datos_entrenamiento = crear_conjunto_entrenamiento_movil(df_historico, fecha_prediccion)
    
    if len(datos_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
        return None, None, None, None
    
    # Crear características avanzadas
    datos_features = crear_caracteristicas_avanzadas(datos_entrenamiento)
    
    print(f"   🔧 Variables utilizadas: PROG. DIARIA, PROG. SEMANAL + características avanzadas del contexto")
    print(f"   📊 Datos de entrenamiento móvil: {len(datos_features)} registros")
    
    try:
        # Preparar datos para XGBoost
        df_xgb = datos_features.reset_index()
        
        # Características para XGBoost (características avanzadas)
        features_xgb = [
            'hora', 'dia_semana', 'mes', 'dia_mes', 'es_hora_pico', 'es_hora_valle',
            'es_fin_semana', 'es_lunes', 'es_invierno', 'ratio_prog_ejec',
            'diferencia_prog_ejec', 'PROG. DIARIA', 'PROG. SEMANAL',
            'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
            'mes_sin', 'mes_cos', 'tendencia_24h'
        ]
        
        # Filtrar solo registros con valores válidos
        df_xgb_valid = df_xgb.dropna(subset=['EJECUTADO'] + features_xgb)
        
        if len(df_xgb_valid) < 100:
            print(f"   ⚠️  Datos insuficientes para XGBoost (solo {len(df_xgb_valid)} registros)")
            return None, None, None, None
        
        X_train = df_xgb_valid[features_xgb].values
        y_train = df_xgb_valid['EJECUTADO'].values
        
        print(f"   🎯 Entrenando XGBoost Mejorado con {len(df_xgb_valid)} registros válidos...")
        
        # Configurar XGBoost con parámetros más robustos
        xgb_model = XGBRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
        
        # Entrenar XGBoost
        xgb_model.fit(X_train, y_train)
        print(f"   ✅ XGBoost Mejorado entrenado")
        
        # Evaluar modelo en datos de entrenamiento
        y_pred_train = xgb_model.predict(X_train)
        
        metricas = {
            'MSE': mean_squared_error(y_train, y_pred_train),
            'RMSE': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'MAE': mean_absolute_error(y_train, y_pred_train),
            'R2': r2_score(y_train, y_pred_train)
        }
        
        print(f"   📊 Métricas XGBoost Mejorado:")
        print(f"      MSE: {metricas['MSE']:.2f}")
        print(f"      RMSE: {metricas['RMSE']:.2f}")
        print(f"      MAE: {metricas['MAE']:.2f}")
        print(f"      R²: {metricas['R2']:.4f}")
        
        # Predicción para julio 2025
        print(f"   🔮 Generando predicciones para julio 2025...")
        
        # Crear datos para julio 2025
        julio_2025 = pd.date_range(
            start='2025-07-01 00:00:00',
            end='2025-07-31 23:30:00',
            freq='30min'
        )
        
        # Crear DataFrame para predicción
        df_julio = pd.DataFrame({'ds': julio_2025})
        
        # Obtener programación promedio histórica para julio
        julio_historico = df_historico[df_historico.index.month == 7].copy()
        if len(julio_historico) == 0:
            julio_historico = df_historico.copy()
        
        prog_diaria_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. DIARIA'].mean()
        prog_semanal_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. SEMANAL'].mean()
        
        # Crear características avanzadas para julio 2025
        df_julio['hora'] = df_julio['ds'].dt.hour
        df_julio['dia_semana'] = df_julio['ds'].dt.dayofweek
        df_julio['mes'] = df_julio['ds'].dt.month
        df_julio['dia_mes'] = df_julio['ds'].dt.day
        df_julio['es_hora_pico'] = ((df_julio['hora'] >= 18) & (df_julio['hora'] <= 23)).astype(int)
        df_julio['es_hora_valle'] = ((df_julio['hora'] >= 2) & (df_julio['hora'] <= 6)).astype(int)
        df_julio['es_fin_semana'] = df_julio['dia_semana'].isin([5, 6]).astype(int)
        df_julio['es_lunes'] = (df_julio['dia_semana'] == 0).astype(int)
        df_julio['es_invierno'] = df_julio['mes'].isin([6, 7, 8]).astype(int)
        df_julio['ratio_prog_ejec'] = 1.0
        df_julio['diferencia_prog_ejec'] = 0.0
        
        # Características cíclicas
        df_julio['hora_sin'] = np.sin(2 * np.pi * df_julio['hora'] / 24)
        df_julio['hora_cos'] = np.cos(2 * np.pi * df_julio['hora'] / 24)
        df_julio['dia_semana_sin'] = np.sin(2 * np.pi * df_julio['dia_semana'] / 7)
        df_julio['dia_semana_cos'] = np.cos(2 * np.pi * df_julio['dia_semana'] / 7)
        df_julio['mes_sin'] = np.sin(2 * np.pi * df_julio['mes'] / 12)
        df_julio['mes_cos'] = np.cos(2 * np.pi * df_julio['mes'] / 12)
        df_julio['tendencia_24h'] = 0.0
        
        # Agregar regresores usando map para evitar problemas de índice
        df_julio['PROG. DIARIA'] = df_julio['ds'].dt.hour.map(lambda x: prog_diaria_promedio.get(x, 7000))
        df_julio['PROG. SEMANAL'] = df_julio['ds'].dt.hour.map(lambda x: prog_semanal_promedio.get(x, 6800))
        
        # Verificar que no haya valores NaN
        df_julio = df_julio.fillna(0)
        
        # Hacer predicciones
        features_julio = df_julio[features_xgb].values
        predicciones_julio = xgb_model.predict(features_julio)
        
        # Filtrar solo horario 18:00-23:00
        horario_pico = (df_julio['ds'].dt.hour >= 18) & (df_julio['ds'].dt.hour <= 23)
        predicciones_pico = predicciones_julio[horario_pico]
        fechas_pico = df_julio.loc[horario_pico, 'ds']
        
        # Encontrar el máximo en horario pico
        max_valor = np.max(predicciones_pico)
        idx_max = np.argmax(predicciones_pico)
        fecha_max = fechas_pico.iloc[idx_max]
        
        print(f"   ✅ Máximo julio 2025 (18:00-23:00): {max_valor:.2f} MW")
        print(f"   📅 Fecha del máximo: {fecha_max.strftime('%Y-%m-%d %H:%M')}")
        
        # Métricas finales
        metricas_finales = {
            'MSE': metricas['MSE'],
            'RMSE': metricas['RMSE'],
            'MAE': metricas['MAE'],
            'R2': metricas['R2'],
            'modelo_usado': 'XGBoost Mejorado con características avanzadas'
        }
        
        return max_valor, fecha_max, len(df_xgb_valid), metricas_finales
        
    except Exception as e:
        print(f"   ❌ Error en predicción XGBoost Mejorado: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None

def ejecutar_predicciones_julio_xgboost_mejorado(df):
    """
    Ejecuta predicciones diarias en julio 2025 con XGBoost mejorado
    """
    print("\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - XGBOOST MEJORADO")
    print("=" * 70)
    print("🎯 Arquitectura XGBoost Mejorada:")
    print("   - Base: EJECUTADO histórico hasta 00:00 del día")
    print("   - Regresor 1: PROG. DIARIA del día (muy precisa)")
    print("   - Regresor 2: PROG. SEMANAL de la semana (contexto)")
    print("   - Características avanzadas: cíclicas, tendencia, día del mes")
    print("   - Modelo: XGBoost con parámetros robustos")
    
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
        
        # Predecir máximo de julio con XGBoost mejorado
        max_valor, fecha_max, datos_entrenamiento, metricas = predecir_maximo_julio_xgboost_mejorado(df, fecha_pred)
        
        if max_valor is not None:
            predicciones.append({
                'fecha_prediccion': fecha_pred,
                'max_julio_predicho': max_valor,
                'fecha_max_julio_predicha': fecha_max,
                'datos_entrenamiento': datos_entrenamiento,
                'mse': metricas['MSE'],
                'rmse': metricas['RMSE'],
                'mae': metricas['MAE'],
                'r2': metricas['R2'],
                'modelo_usado': metricas['modelo_usado']
            })
    
    print(f"\n✅ Predicciones XGBoost Mejorado completadas: {len(predicciones)} predicciones exitosas")
    return predicciones

def analizar_predicciones_xgboost_mejorado(predicciones):
    """
    Analiza las predicciones del modelo XGBoost mejorado
    """
    if not predicciones:
        print("❌ No hay predicciones para analizar")
        return
    
    print("\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - XGBOOST MEJORADO")
    print("=" * 60)
    
    df_pred = pd.DataFrame(predicciones)
    
    # Estadísticas básicas
    print(f"📈 Rango de valores máximos: {df_pred['max_julio_predicho'].min():.2f} - {df_pred['max_julio_predicho'].max():.2f} MW")
    print(f"📊 Promedio de valores máximos: {df_pred['max_julio_predicho'].mean():.2f} MW")
    print(f"📏 Desviación estándar: {df_pred['max_julio_predicho'].std():.2f} MW")
    
    # Métricas promedio
    print(f"\n📊 Métricas promedio del modelo XGBoost Mejorado:")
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
    
    # Análisis de variabilidad
    print(f"\n📊 Análisis de variabilidad:")
    print(f"   Días únicos predichos: {df_pred['dia_max'].nunique()}/31")
    print(f"   Horas únicas predichas: {df_pred['hora_max'].nunique()}/6")
    
    # Análisis del modelo usado
    print(f"\n🤖 Análisis del modelo usado:")
    print(df_pred['modelo_usado'].value_counts())
    
    # Guardar predicciones
    df_pred.to_csv('predicciones_xgboost_mejorado_julio_2025.csv', index=False)
    print(f"\n💾 Predicciones guardadas en: predicciones_xgboost_mejorado_julio_2025.csv")
    
    return df_pred

def graficar_resultados_xgboost_mejorado(df_pred):
    """
    Genera gráficos de los resultados del modelo XGBoost mejorado
    """
    print("\n📈 Generando gráficos del modelo XGBoost Mejorado...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Evolución de valores máximos
    axes[0, 0].plot(df_pred['fecha_prediccion'], df_pred['max_julio_predicho'], 
                   marker='o', linewidth=2, markersize=6, color='#2E86AB')
    axes[0, 0].set_title('Evolución de Valores Máximos - XGBoost Mejorado', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Fecha de Predicción')
    axes[0, 0].set_ylabel('Valor Máximo (MW)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Evolución de fechas del máximo
    axes[0, 1].plot(df_pred['fecha_prediccion'], df_pred['fecha_max_julio_predicha'], 
                   marker='o', linewidth=2, markersize=6, color='#A23B72')
    axes[0, 1].set_title('Evolución de Fechas del Máximo - XGBoost Mejorado', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Fecha de Predicción')
    axes[0, 1].set_ylabel('Fecha del Máximo')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Distribución de días
    axes[1, 0].hist(df_pred['dia_max'], bins=range(1, 32, 1), alpha=0.7, color='#F18F01', edgecolor='black')
    axes[1, 0].axvline(df_pred['dia_max'].median(), color='red', linestyle='--', linewidth=2,
                      label=f'Mediana: día {int(df_pred["dia_max"].median())}')
    axes[1, 0].set_title('Distribución de Días del Máximo - XGBoost Mejorado', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Día de Julio')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].legend()
    
    # 4. Evolución de R²
    axes[1, 1].plot(df_pred['fecha_prediccion'], df_pred['r2'], 
                   marker='o', linewidth=2, markersize=6, color='#F18F01')
    axes[1, 1].set_title('Evolución de R² - XGBoost Mejorado', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Fecha de Predicción')
    axes[1, 1].set_ylabel('R²')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('predicciones_xgboost_mejorado_julio_2025.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: predicciones_xgboost_mejorado_julio_2025.png")

def main():
    """
    Función principal
    """
    print("🚀 XGBOOST MEJORADO CON CARACTERÍSTICAS AVANZADAS - PREDICCIÓN MÁXIMO JULIO 2025")
    print("=" * 70)
    print("🎯 Arquitectura mejorada con características avanzadas:")
    print("   - Base: EJECUTADO histórico hasta 00:00 del día")
    print("   - Regresor 1: PROG. DIARIA del día (muy precisa)")
    print("   - Regresor 2: PROG. SEMANAL de la semana (contexto)")
    print("   - Características avanzadas: cíclicas, tendencia, día del mes")
    print("   - Modelo: XGBoost con parámetros robustos para mayor variabilidad")
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Ejecutar predicciones diarias en julio con XGBoost mejorado
    predicciones = ejecutar_predicciones_julio_xgboost_mejorado(df)
    
    # Analizar predicciones
    df_pred = analizar_predicciones_xgboost_mejorado(predicciones)
    
    # Generar gráficos
    if df_pred is not None:
        graficar_resultados_xgboost_mejorado(df_pred)
    
    print("\n✅ ANÁLISIS COMPLETADO CON XGBOOST MEJORADO")
    print("📁 Archivos generados:")
    print("  - predicciones_xgboost_mejorado_julio_2025.csv: Predicciones con XGBoost mejorado")
    print("  - predicciones_xgboost_mejorado_julio_2025.png: Gráficos de evolución")

if __name__ == "__main__":
    main()
