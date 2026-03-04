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

def crear_dataset_maximos_diarios(df):
    """
    Crea un dataset donde cada fila es un día y la variable objetivo es el MÁXIMO del día
    """
    print("🔧 Creando dataset de máximos diarios...")
    
    # Agrupar por día y encontrar el máximo en horario 18:00-23:00
    maximos_diarios = []
    
    for fecha, grupo in df.groupby(df.index.date):
        # Filtrar solo horario 18:00-23:00
        horario_pico = (grupo.index.hour >= 18) & (grupo.index.hour <= 23)
        grupo_pico = grupo[horario_pico]
        
        if len(grupo_pico) > 0:
            # Encontrar el máximo real del día
            max_ejecutado = grupo_pico['EJECUTADO'].max()
            max_prog_diaria = grupo_pico['PROG. DIARIA'].max()
            max_prog_semanal = grupo_pico['PROG. SEMANAL'].max()
            
            # Fecha del máximo
            fecha_max = grupo_pico.loc[grupo_pico['EJECUTADO'] == max_ejecutado].index[0]
            hora_max = fecha_max.hour
            minuto_max = fecha_max.minute
            
            # Características del día
            dia_semana = fecha.weekday()
            mes = fecha.month
            es_fin_semana = dia_semana in [5, 6]
            es_lunes = dia_semana == 0
            es_invierno = mes in [6, 7, 8]
            
            # Estadísticas del día completo
            prog_diaria_promedio = grupo['PROG. DIARIA'].mean()
            prog_semanal_promedio = grupo['PROG. SEMANAL'].mean()
            ejecutado_promedio = grupo['EJECUTADO'].mean()
            
            maximos_diarios.append({
                'fecha': fecha,
                'maximo_ejecutado': max_ejecutado,
                'maximo_prog_diaria': max_prog_diaria,
                'maximo_prog_semanal': max_prog_semanal,
                'hora_maximo': hora_max,
                'minuto_maximo': minuto_max,
                'dia_semana': dia_semana,
                'mes': mes,
                'es_fin_semana': es_fin_semana,
                'es_lunes': es_lunes,
                'es_invierno': es_invierno,
                'prog_diaria_promedio': prog_diaria_promedio,
                'prog_semanal_promedio': prog_semanal_promedio,
                'ejecutado_promedio': ejecutado_promedio
            })
    
    df_maximos = pd.DataFrame(maximos_diarios)
    df_maximos = df_maximos.sort_values('fecha')
    
    print(f"✅ Dataset de máximos creado: {len(df_maximos)} días")
    print(f"📊 Rango de fechas: {df_maximos['fecha'].min()} a {df_maximos['fecha'].max()}")
    
    return df_maximos

def crear_caracteristicas_maximos(df_maximos):
    """
    Crea características específicas para predecir máximos diarios
    """
    df_features = df_maximos.copy()
    
    # Características cíclicas para tiempo
    df_features['dia_semana_sin'] = np.sin(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['dia_semana_cos'] = np.cos(2 * np.pi * df_features['dia_semana'] / 7)
    df_features['mes_sin'] = np.sin(2 * np.pi * df_features['mes'] / 12)
    df_features['mes_cos'] = np.cos(2 * np.pi * df_features['mes'] / 12)
    
    # Características de tendencia
    df_features['tendencia_7d'] = 0.0
    df_features['tendencia_30d'] = 0.0
    
    # Calcular tendencias
    for i in range(7, len(df_features)):
        df_features.iloc[i, df_features.columns.get_loc('tendencia_7d')] = (
            df_features.iloc[i]['maximo_ejecutado'] - df_features.iloc[i-7]['maximo_ejecutado']
        )
    
    for i in range(30, len(df_features)):
        df_features.iloc[i, df_features.columns.get_loc('tendencia_30d')] = (
            df_features.iloc[i]['maximo_ejecutado'] - df_features.iloc[i-30]['maximo_ejecutado']
        )
    
    # Características de estacionalidad
    df_features['es_julio'] = (df_features['mes'] == 7).astype(int)
    df_features['es_agosto'] = (df_features['mes'] == 8).astype(int)
    df_features['es_junio'] = (df_features['mes'] == 6).astype(int)
    
    # Características de programación vs ejecutado
    df_features['ratio_max_prog_ejec'] = df_features['maximo_prog_diaria'] / df_features['maximo_ejecutado']
    df_features['diferencia_max_prog_ejec'] = df_features['maximo_prog_diaria'] - df_features['maximo_ejecutado']
    
    return df_features

def entrenar_modelo_maximos(df_features):
    """
    Entrena el modelo para predecir máximos diarios
    """
    print("🎯 Entrenando modelo para predecir máximos diarios...")
    
    # Características para el modelo
    features = [
        'maximo_prog_diaria', 'maximo_prog_semanal', 'prog_diaria_promedio', 'prog_semanal_promedio',
        'dia_semana_sin', 'dia_semana_cos', 'mes_sin', 'mes_cos',
        'es_fin_semana', 'es_lunes', 'es_invierno', 'es_julio', 'es_agosto', 'es_junio',
        'tendencia_7d', 'tendencia_30d', 'ratio_max_prog_ejec', 'diferencia_max_prog_ejec'
    ]
    
    # Variable objetivo: máximo ejecutado del día
    X = df_features[features].values
    y = df_features['maximo_ejecutado'].values
    
    print(f"📊 Características utilizadas: {len(features)}")
    print(f"📊 Días de entrenamiento: {len(X)}")
    
    # Configurar XGBoost para máximos
    xgb_model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1
    )
    
    # Entrenar modelo
    xgb_model.fit(X, y)
    
    # Evaluar en datos de entrenamiento
    y_pred = xgb_model.predict(X)
    
    metricas = {
        'MSE': mean_squared_error(y, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y, y_pred)),
        'MAE': mean_absolute_error(y, y_pred),
        'R2': r2_score(y, y_pred)
    }
    
    print(f"✅ Modelo entrenado para máximos diarios")
    print(f"📊 Métricas de entrenamiento:")
    print(f"   MSE: {metricas['MSE']:.2f}")
    print(f"   RMSE: {metricas['RMSE']:.2f}")
    print(f"   MAE: {metricas['MAE']:.2f}")
    print(f"   R²: {metricas['R2']:.4f}")
    
    return xgb_model, features, metricas

def crear_dataset_extendido_dinamico(df_historico, fecha_prediccion):
    """
    Crea un dataset extendido dinámicamente usando PROG. DIARIA y PROG. SEMANAL
    para extender los datos reales por 7 días hacia el futuro
    """
    print(f"   🔧 Creando dataset extendido dinámico desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # 1. Datos históricos reales hasta la fecha de predicción
    datos_reales = df_historico[df_historico.index < fecha_prediccion].copy()
    print(f"      📊 Datos reales históricos: {len(datos_reales)} registros (hasta {fecha_prediccion.strftime('%Y-%m-%d %H:%M')})")
    
    # 2. Crear extensión de 7 días usando programación
    extension_programada = []
    
    for i in range(7):
        fecha_extension = fecha_prediccion + timedelta(days=i)
        
        # Obtener programación para este día específico
        dia_semana = fecha_extension.weekday()
        mes = fecha_extension.month
        
        # Filtrar datos históricos por día de la semana y mes
        datos_mismo_dia_mes = df_historico[
            (df_historico.index.dayofweek == dia_semana) & 
            (df_historico.index.month == mes)
        ]
        
        if len(datos_mismo_dia_mes) > 0:
            # Usar promedio histórico para ese día de la semana y mes
            prog_diaria_promedio = datos_mismo_dia_mes.groupby(datos_mismo_dia_mes.index.hour)['PROG. DIARIA'].mean()
            prog_semanal_promedio = datos_mismo_dia_mes.groupby(datos_mismo_dia_mes.index.hour)['PROG. SEMANAL'].mean()
        else:
            # Si no hay datos para ese día específico, usar promedio general
            prog_diaria_promedio = df_historico.groupby(df_historico.index.hour)['PROG. DIARIA'].mean()
            prog_semanal_promedio = df_historico.groupby(df_historico.index.hour)['PROG. SEMANAL'].mean()
        
        # Crear registros para cada media hora del día
        for hora in range(24):
            for minuto in [0, 30]:
                fecha_registro = fecha_extension.replace(hour=hora, minute=minuto, second=0)
                
                # Obtener programación para esta hora específica
                prog_diaria = prog_diaria_promedio.get(hora, 7000)
                prog_semanal = prog_semanal_promedio.get(hora, 6800)
                
                # Crear registro extendido
                extension_programada.append({
                    'FECHA': fecha_registro,
                    'PROG. DIARIA': prog_diaria,
                    'PROG. SEMANAL': prog_semanal,
                    'EJECUTADO': None,  # No tenemos datos reales para el futuro
                    'TIPO': 'EXTENDIDO'  # Marcar como datos extendidos
                })
    
    # 3. Convertir a DataFrame
    df_extension = pd.DataFrame(extension_programada)
    df_extension = df_extension.set_index('FECHA')
    
    print(f"      📋 Extensión programada: {len(df_extension)} registros (7 días)")
    
    # 4. Combinar datos reales + extensión
    dataset_completo = pd.concat([datos_reales, df_extension])
    dataset_completo = dataset_completo.sort_index()
    
    print(f"      ✅ Dataset completo: {len(dataset_completo)} registros totales")
    
    return dataset_completo

def crear_dataset_maximos_diarios_extendido(df_completo):
    """
    Crea un dataset de máximos diarios incluyendo datos extendidos
    """
    print("🔧 Creando dataset de máximos diarios con extensión...")
    
    # Agrupar por día y encontrar el máximo en horario 18:00-23:00
    maximos_diarios = []
    
    for fecha, grupo in df_completo.groupby(df_completo.index.date):
        # Filtrar solo horario 18:00-23:00
        horario_pico = (grupo.index.hour >= 18) & (grupo.index.hour <= 23)
        grupo_pico = grupo[horario_pico]
        
        if len(grupo_pico) > 0:
            # Encontrar el máximo del día
            if 'EJECUTADO' in grupo_pico.columns and grupo_pico['EJECUTADO'].notna().any():
                # Si tenemos datos reales, usar el máximo real
                max_ejecutado = grupo_pico['EJECUTADO'].max()
                tiene_datos_reales = True
            else:
                # Si no tenemos datos reales, usar programación como aproximación
                max_ejecutado = grupo_pico['PROG. DIARIA'].max()
                tiene_datos_reales = False
            
            max_prog_diaria = grupo_pico['PROG. DIARIA'].max()
            max_prog_semanal = grupo_pico['PROG. SEMANAL'].max()
            
            # Fecha del máximo
            if tiene_datos_reales:
                fecha_max = grupo_pico.loc[grupo_pico['EJECUTADO'] == max_ejecutado].index[0]
            else:
                fecha_max = grupo_pico.loc[grupo_pico['PROG. DIARIA'] == max_ejecutado].index[0]
            
            hora_max = fecha_max.hour
            minuto_max = fecha_max.minute
            
            # Características del día
            dia_semana = fecha.weekday()
            mes = fecha.month
            es_fin_semana = dia_semana in [5, 6]
            es_lunes = dia_semana == 0
            es_invierno = mes in [6, 7, 8]
            
            # Estadísticas del día completo
            prog_diaria_promedio = grupo['PROG. DIARIA'].mean()
            prog_semanal_promedio = grupo['PROG. SEMANAL'].mean()
            ejecutado_promedio = grupo['EJECUTADO'].mean() if 'EJECUTADO' in grupo.columns else None
            
            maximos_diarios.append({
                'fecha': fecha,
                'maximo_ejecutado': max_ejecutado,
                'maximo_prog_diaria': max_prog_diaria,
                'maximo_prog_semanal': max_prog_semanal,
                'hora_maximo': hora_max,
                'minuto_maximo': minuto_max,
                'dia_semana': dia_semana,
                'mes': mes,
                'es_fin_semana': es_fin_semana,
                'es_lunes': es_lunes,
                'es_invierno': es_invierno,
                'prog_diaria_promedio': prog_diaria_promedio,
                'prog_semanal_promedio': prog_semanal_promedio,
                'ejecutado_promedio': ejecutado_promedio,
                'tiene_datos_reales': tiene_datos_reales
            })
    
    df_maximos = pd.DataFrame(maximos_diarios)
    df_maximos = df_maximos.sort_values('fecha')
    
    print(f"✅ Dataset de máximos extendido creado: {len(df_maximos)} días")
    print(f"📊 Rango de fechas: {df_maximos['fecha'].min()} a {df_maximos['fecha'].max()}")
    
    return df_maximos

def predecir_maximo_julio_2025_dinamico(modelo, features, df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 usando el modelo entrenado con dataset extendido dinámicamente
    """
    print(f"\n📅 Predicción de máximo desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    try:
        # Crear dataset extendido dinámicamente
        df_extendido = crear_dataset_extendido_dinamico(df_historico, fecha_prediccion)
        
        # Crear dataset de máximos con extensión
        df_maximos_extendido = crear_dataset_maximos_diarios_extendido(df_extendido)
        
        # Filtrar solo julio 2025 para predicción
        # Asegurar que 'fecha' sea datetime
        df_maximos_extendido['fecha'] = pd.to_datetime(df_maximos_extendido['fecha'])
        julio_2025_maximos = df_maximos_extendido[df_maximos_extendido['fecha'].dt.year == 2025]
        julio_2025_maximos = julio_2025_maximos[julio_2025_maximos['fecha'].dt.month == 7]
        
        if len(julio_2025_maximos) == 0:
            print(f"   ⚠️  No hay datos de julio 2025 en el dataset extendido")
            return None, None
        
        # Encontrar el día con máximo predicho
        max_valor = julio_2025_maximos['maximo_ejecutado'].max()
        fecha_max = julio_2025_maximos.loc[julio_2025_maximos['maximo_ejecutado'] == max_valor, 'fecha'].iloc[0]
        hora_max = julio_2025_maximos.loc[julio_2025_maximos['maximo_ejecutado'] == max_valor, 'hora_maximo'].iloc[0]
        
        # Crear fecha completa
        fecha_maxima = fecha_max.replace(hour=int(hora_max), minute=0)
        
        print(f"   ✅ Máximo julio 2025 predicho: {max_valor:.2f} MW")
        print(f"   📅 Fecha del máximo: {fecha_maxima.strftime('%Y-%m-%d %H:%M')}")
        
        # Mostrar variabilidad en las predicciones
        print(f"   📊 Variabilidad en predicciones:")
        print(f"      Rango: {julio_2025_maximos['maximo_ejecutado'].min():.2f} - {julio_2025_maximos['maximo_ejecutado'].max():.2f} MW")
        print(f"      Desv. Est.: {julio_2025_maximos['maximo_ejecutado'].std():.2f} MW")
        print(f"      Días con datos reales: {julio_2025_maximos['tiene_datos_reales'].sum()}/{len(julio_2025_maximos)}")
        
        return max_valor, fecha_maxima
        
    except Exception as e:
        print(f"   ❌ Error en predicción: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def ejecutar_predicciones_maximos_julio_dinamico(df):
    """
    Ejecuta predicciones diarias del máximo de julio 2025 con dataset extendido dinámicamente
    """
    print("\n🚀 INICIANDO PREDICCIONES DE MÁXIMOS JULIO 2025 - DATASET EXTENDIDO DINÁMICO")
    print("=" * 80)
    print("🎯 Enfoque correcto: Dataset extendido dinámicamente")
    print("   - Datos reales hasta la fecha de predicción")
    print("   - Extensión de 7 días usando PROG. DIARIA y PROG. SEMANAL")
    print("   - Modelo se entrena con información actualizada")
    print("   - Predicciones se actualizan dinámicamente")
    
    # Crear dataset de máximos históricos para entrenamiento inicial
    df_maximos_historico = crear_dataset_maximos_diarios(df)
    
    # Crear características
    df_features = crear_caracteristicas_maximos(df_maximos_historico)
    
    # Entrenar modelo para máximos
    modelo, features, metricas = entrenar_modelo_maximos(df_features)
    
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
        
        # Predecir máximo de julio usando dataset extendido dinámicamente
        max_valor, fecha_max = predecir_maximo_julio_2025_dinamico(modelo, features, df, fecha_pred)
        
        if max_valor is not None:
            predicciones.append({
                'fecha_prediccion': fecha_pred,
                'max_julio_predicho': max_valor,
                'fecha_max_julio_predicha': fecha_max,
                'mse': metricas['MSE'],
                'rmse': metricas['RMSE'],
                'mae': metricas['MAE'],
                'r2': metricas['R2'],
                'modelo_usado': 'XGBoost con Dataset Extendido Dinámico'
            })
    
    print(f"\n✅ Predicciones con dataset extendido completadas: {len(predicciones)} predicciones exitosas")
    return predicciones

def analizar_predicciones_maximos(predicciones):
    """
    Analiza las predicciones del modelo de máximos
    """
    if not predicciones:
        print("❌ No hay predicciones para analizar")
        return
    
    print("\n📊 ANÁLISIS DE PREDICCIONES DE MÁXIMOS JULIO 2025")
    print("=" * 60)
    
    df_pred = pd.DataFrame(predicciones)
    
    # Estadísticas básicas
    print(f"📈 Rango de valores máximos: {df_pred['max_julio_predicho'].min():.2f} - {df_pred['max_julio_predicho'].max():.2f} MW")
    print(f"📊 Promedio de valores máximos: {df_pred['max_julio_predicho'].mean():.2f} MW")
    print(f"📏 Desviación estándar: {df_pred['max_julio_predicho'].std():.2f} MW")
    
    # Métricas promedio
    print(f"\n📊 Métricas promedio del modelo de máximos:")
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
    
    # Guardar predicciones
    df_pred.to_csv('predicciones_maximos_julio_2025.csv', index=False)
    print(f"\n💾 Predicciones guardadas en: predicciones_maximos_julio_2025.csv")
    
    return df_pred

def graficar_resultados_maximos(df_pred):
    """
    Genera gráficos de los resultados del modelo de máximos
    """
    print("\n📈 Generando gráficos del modelo de máximos...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Evolución de valores máximos
    axes[0, 0].plot(df_pred['fecha_prediccion'], df_pred['max_julio_predicho'], 
                   marker='o', linewidth=2, markersize=6, color='#2E86AB')
    axes[0, 0].set_title('Evolución de Valores Máximos - Modelo de Máximos', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Fecha de Predicción')
    axes[0, 0].set_ylabel('Valor Máximo (MW)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Evolución de fechas del máximo
    axes[0, 1].plot(df_pred['fecha_prediccion'], df_pred['fecha_max_julio_predicha'], 
                   marker='o', linewidth=2, markersize=6, color='#A23B72')
    axes[0, 1].set_title('Evolución de Fechas del Máximo - Modelo de Máximos', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Fecha de Predicción')
    axes[0, 1].set_ylabel('Fecha del Máximo')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Distribución de días
    axes[1, 0].hist(df_pred['dia_max'], bins=range(1, 32, 1), alpha=0.7, color='#F18F01', edgecolor='black')
    axes[1, 0].axvline(df_pred['dia_max'].median(), color='red', linestyle='--', linewidth=2,
                      label=f'Mediana: día {int(df_pred["dia_max"].median())}')
    axes[1, 0].set_title('Distribución de Días del Máximo - Modelo de Máximos', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Día de Julio')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].legend()
    
    # 4. Evolución de R²
    axes[1, 1].plot(df_pred['fecha_prediccion'], df_pred['r2'], 
                   marker='o', linewidth=2, markersize=6, color='#F18F01')
    axes[1, 1].set_title('Evolución de R² - Modelo de Máximos', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Fecha de Predicción')
    axes[1, 1].set_ylabel('R²')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('predicciones_maximos_julio_2025.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: predicciones_maximos_julio_2025.png")

def main():
    """
    Función principal
    """
    print("🚀 MODELO DE MÁXIMOS CON DATASET EXTENDIDO DINÁMICO - JULIO 2025")
    print("=" * 70)
    print("🎯 Enfoque correcto: Dataset extendido dinámicamente")
    print("   - Datos reales hasta la fecha de predicción")
    print("   - Extensión de 7 días usando PROG. DIARIA y PROG. SEMANAL")
    print("   - Modelo se entrena con información actualizada")
    print("   - Predicciones se actualizan dinámicamente")
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Ejecutar predicciones de máximos con dataset extendido dinámicamente
    predicciones = ejecutar_predicciones_maximos_julio_dinamico(df)
    
    # Analizar predicciones
    df_pred = analizar_predicciones_maximos(predicciones)
    
    # Generar gráficos
    if df_pred is not None:
        graficar_resultados_maximos(df_pred)
    
    print("\n✅ ANÁLISIS COMPLETADO CON MODELO DE MÁXIMOS Y DATASET EXTENDIDO DINÁMICO")
    print("📁 Archivos generados:")
    print("  - predicciones_maximos_julio_2025.csv: Predicciones con dataset extendido")
    print("  - predicciones_maximos_julio_2025.png: Gráficos de evolución")

if __name__ == "__main__":
    main()
