import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def cargar_datos():
    """
    Carga y procesa los datos del archivo CSV de COES
    """
    print("🔄 Cargando datos del archivo CSV...")
    
    try:
        # Leer el archivo CSV
        df = pd.read_csv('DemandaCOES.csv')
        print(f"📊 Datos cargados: {len(df)} registros")
        
        # Convertir fecha
        df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
        
        # Convertir columnas numéricas
        df['EJECUTADO'] = pd.to_numeric(df['EJECUTADO'], errors='coerce')
        df['PROG. DIARIA'] = pd.to_numeric(df['PROG. DIARIA'], errors='coerce')
        df['PROG. SEMANAL'] = pd.to_numeric(df['PROG. SEMANAL'], errors='coerce')
        
        # Limpiar datos nulos
        df = df.dropna(subset=['FECHA', 'EJECUTADO', 'PROG. DIARIA', 'PROG. SEMANAL'])
        
        # Establecer FECHA como índice
        df = df.set_index('FECHA')
        
        print(f"✅ Datos procesados: {len(df)} registros válidos")
        print(f"📅 Rango de fechas: {df.index.min()} a {df.index.max()}")
        
        return df
        
    except Exception as e:
        print(f"❌ Error al cargar datos: {e}")
        return None

def crear_caracteristicas_avanzadas(df):
    """
    Crea características avanzadas específicas para detectar picos de demanda
    """
    # Características temporales cíclicas
    df['hora_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hora_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['dia_semana_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df['dia_semana_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df['mes_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    df['mes_cos'] = np.cos(2 * np.pi * df.index.month / 12)
    df['dia_mes_sin'] = np.sin(2 * np.pi * df.index.day / 31)
    df['dia_mes_cos'] = np.cos(2 * np.pi * df.index.day / 31)
    
    # Características de tendencia
    df['tendencia'] = range(len(df))
    df['tendencia_cuadratica'] = df['tendencia'] ** 2
    df['tendencia_cubica'] = df['tendencia'] ** 3
    
    # Características específicas para picos de demanda
    df['es_hora_pico'] = ((df.index.hour >= 18) & (df.index.hour <= 23)).astype(int)
    df['es_hora_valle'] = ((df.index.hour >= 2) & (df.index.hour <= 6)).astype(int)
    df['es_fin_semana'] = (df.index.dayofweek >= 5).astype(int)
    df['es_lunes'] = (df.index.dayofweek == 0).astype(int)
    df['es_viernes'] = (df.index.dayofweek == 4).astype(int)
    
    # Características de demanda con diferentes lags
    for lag in [1, 2, 3, 6, 12, 24, 48, 72, 168]:  # 1h, 2h, 3h, 6h, 12h, 1d, 2d, 3d, 1sem
        df[f'ejecutado_lag{lag}'] = df['EJECUTADO'].shift(lag)
        df[f'prog_diaria_lag{lag}'] = df['PROG. DIARIA'].shift(lag)
        df[f'prog_semanal_lag{lag}'] = df['PROG. SEMANAL'].shift(lag)
    
    # Diferencias entre valores
    df['diff_ejecutado_prog_diaria'] = df['EJECUTADO'] - df['PROG. DIARIA']
    df['diff_prog_diaria_semanal'] = df['PROG. DIARIA'] - df['PROG. SEMANAL']
    df['diff_ejecutado_prog_semanal'] = df['EJECUTADO'] - df['PROG. SEMANAL']
    
    # Ratios
    df['ratio_ejecutado_prog_diaria'] = df['EJECUTADO'] / df['PROG. DIARIA']
    df['ratio_prog_diaria_semanal'] = df['PROG. DIARIA'] / df['PROG. SEMANAL']
    
    # Estadísticas móviles más específicas
    for window in [6, 12, 24, 48, 72, 168]:  # 6h, 12h, 1d, 2d, 3d, 1sem
        df[f'ejecutado_media_{window}h'] = df['EJECUTADO'].rolling(window=window).mean()
        df[f'ejecutado_max_{window}h'] = df['EJECUTADO'].rolling(window=window).max()
        df[f'ejecutado_min_{window}h'] = df['EJECUTADO'].rolling(window=window).min()
        df[f'ejecutado_std_{window}h'] = df['EJECUTADO'].rolling(window=window).std()
        df[f'ejecutado_mediana_{window}h'] = df['EJECUTADO'].rolling(window=window).median()
        df[f'prog_diaria_media_{window}h'] = df['PROG. DIARIA'].rolling(window=window).mean()
        df[f'prog_semanal_media_{window}h'] = df['PROG. SEMANAL'].rolling(window=window).mean()
    
    # Características de volatilidad
    df['volatilidad_ejecutado'] = df['EJECUTADO'].rolling(window=24).std() / df['EJECUTADO'].rolling(window=24).mean()
    df['volatilidad_prog_diaria'] = df['PROG. DIARIA'].rolling(window=24).std() / df['PROG. DIARIA'].rolling(window=24).mean()
    
    # Características de momentum (cambio de tendencia)
    df['momentum_ejecutado_1h'] = df['EJECUTADO'] - df['EJECUTADO'].shift(1)
    df['momentum_ejecutado_6h'] = df['EJECUTADO'] - df['EJECUTADO'].shift(6)
    df['momentum_ejecutado_24h'] = df['EJECUTADO'] - df['EJECUTADO'].shift(24)
    
    # Características de aceleración (segunda derivada)
    df['aceleracion_ejecutado'] = df['momentum_ejecutado_1h'] - df['momentum_ejecutado_1h'].shift(1)
    
    # Características de estacionalidad semanal
    df['promedio_semanal_hora'] = df.groupby([df.index.dayofweek, df.index.hour])['EJECUTADO'].transform('mean')
    df['desviacion_semanal_hora'] = df['EJECUTADO'] - df['promedio_semanal_hora']
    
    # Características de estacionalidad mensual
    df['promedio_mensual_hora'] = df.groupby([df.index.month, df.index.hour])['EJECUTADO'].transform('mean')
    df['desviacion_mensual_hora'] = df['EJECUTADO'] - df['promedio_mensual_hora']
    
    # Características de picos históricos
    df['percentil_90_24h'] = df['EJECUTADO'].rolling(window=24).quantile(0.9)
    df['percentil_95_24h'] = df['EJECUTADO'].rolling(window=24).quantile(0.95)
    df['percentil_99_24h'] = df['EJECUTADO'].rolling(window=24).quantile(0.99)
    
    # Características de distancia a picos
    df['distancia_pico_90'] = df['EJECUTADO'] - df['percentil_90_24h']
    df['distancia_pico_95'] = df['EJECUTADO'] - df['percentil_95_24h']
    df['distancia_pico_99'] = df['EJECUTADO'] - df['percentil_99_24h']
    
    # Características de temperatura (proxy basado en estacionalidad)
    df['temperatura_proxy'] = 20 + 10 * np.sin(2 * np.pi * (df.index.dayofyear - 172) / 365)
    df['temperatura_proxy_cuadratica'] = df['temperatura_proxy'] ** 2
    
    return df

def crear_datos_julio_2025(df_historico, fecha_prediccion):
    """
    Crea los datos para julio 2025 con la lógica correcta
    """
    # Crear DataFrame para julio 2025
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

def validacion_cruzada_temporal(X, y, n_splits=5):
    """
    Realiza validación cruzada temporal
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    
    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        
        r2 = r2_score(y_val, y_pred)
        scores.append(r2)
    
    return np.mean(scores), np.std(scores)

def predecir_maximo_julio(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 con modelo mejorado
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Filtrar datos históricos hasta la fecha de predicción
    datos_entrenamiento = df_historico[df_historico.index < fecha_prediccion].copy()
    
    if len(datos_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
        return None, None, None, None, None
    
    # Crear características avanzadas
    datos_entrenamiento = crear_caracteristicas_avanzadas(datos_entrenamiento)
    datos_entrenamiento = datos_entrenamiento.dropna()
    
    # Definir características para el modelo
    features = [
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
        'mes_sin', 'mes_cos', 'dia_mes_sin', 'dia_mes_cos',
        'tendencia', 'tendencia_cuadratica', 'tendencia_cubica',
        'es_hora_pico', 'es_hora_valle', 'es_fin_semana', 'es_lunes', 'es_viernes',
        'ejecutado_lag1', 'ejecutado_lag2', 'ejecutado_lag3', 'ejecutado_lag6',
        'ejecutado_lag12', 'ejecutado_lag24', 'ejecutado_lag48', 'ejecutado_lag72', 'ejecutado_lag168',
        'prog_diaria_lag1', 'prog_diaria_lag2', 'prog_diaria_lag3', 'prog_diaria_lag6',
        'prog_diaria_lag12', 'prog_diaria_lag24', 'prog_diaria_lag48', 'prog_diaria_lag72', 'prog_diaria_lag168',
        'prog_semanal_lag1', 'prog_semanal_lag2', 'prog_semanal_lag3', 'prog_semanal_lag6',
        'prog_semanal_lag12', 'prog_semanal_lag24', 'prog_semanal_lag48', 'prog_semanal_lag72', 'prog_semanal_lag168',
        'diff_ejecutado_prog_diaria', 'diff_prog_diaria_semanal', 'diff_ejecutado_prog_semanal',
        'ratio_ejecutado_prog_diaria', 'ratio_prog_diaria_semanal',
        'ejecutado_media_6h', 'ejecutado_media_12h', 'ejecutado_media_24h', 'ejecutado_media_48h', 'ejecutado_media_72h', 'ejecutado_media_168h',
        'ejecutado_max_6h', 'ejecutado_max_12h', 'ejecutado_max_24h', 'ejecutado_max_48h', 'ejecutado_max_72h', 'ejecutado_max_168h',
        'ejecutado_min_6h', 'ejecutado_min_12h', 'ejecutado_min_24h', 'ejecutado_min_48h', 'ejecutado_min_72h', 'ejecutado_min_168h',
        'ejecutado_std_6h', 'ejecutado_std_12h', 'ejecutado_std_24h', 'ejecutado_std_48h', 'ejecutado_std_72h', 'ejecutado_std_168h',
        'ejecutado_mediana_6h', 'ejecutado_mediana_12h', 'ejecutado_mediana_24h', 'ejecutado_mediana_48h', 'ejecutado_mediana_72h', 'ejecutado_mediana_168h',
        'prog_diaria_media_6h', 'prog_diaria_media_12h', 'prog_diaria_media_24h', 'prog_diaria_media_48h', 'prog_diaria_media_72h', 'prog_diaria_media_168h',
        'prog_semanal_media_6h', 'prog_semanal_media_12h', 'prog_semanal_media_24h', 'prog_semanal_media_48h', 'prog_semanal_media_72h', 'prog_semanal_media_168h',
        'volatilidad_ejecutado', 'volatilidad_prog_diaria',
        'momentum_ejecutado_1h', 'momentum_ejecutado_6h', 'momentum_ejecutado_24h',
        'aceleracion_ejecutado',
        'promedio_semanal_hora', 'desviacion_semanal_hora',
        'promedio_mensual_hora', 'desviacion_mensual_hora',
        'percentil_90_24h', 'percentil_95_24h', 'percentil_99_24h',
        'distancia_pico_90', 'distancia_pico_95', 'distancia_pico_99',
        'temperatura_proxy', 'temperatura_proxy_cuadratica',
        'PROG. DIARIA', 'PROG. SEMANAL'
    ]
    
    # Verificar características disponibles
    features_disponibles = [f for f in features if f in datos_entrenamiento.columns]
    print(f"   🔧 Características disponibles: {len(features_disponibles)} de {len(features)}")
    
    X = datos_entrenamiento[features_disponibles]
    y = datos_entrenamiento['EJECUTADO']
    
    try:
        # Validación cruzada temporal
        cv_score_mean, cv_score_std = validacion_cruzada_temporal(X, y)
        print(f"   📊 Validación cruzada temporal: R² = {cv_score_mean:.4f} ± {cv_score_std:.4f}")
        
        # Configurar XGBoost mejorado
        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=10,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
        
        # Entrenar modelo
        model.fit(X, y)
        print(f"   ✅ Modelo XGBoost mejorado entrenado con {len(X)} registros")
        
        # Evaluar modelo en datos de entrenamiento
        y_pred_train = model.predict(X)
        metricas_train = {
            'MSE': mean_squared_error(y, y_pred_train),
            'RMSE': np.sqrt(mean_squared_error(y, y_pred_train)),
            'MAE': mean_absolute_error(y, y_pred_train),
            'R2': r2_score(y, y_pred_train)
        }
        
        print(f"   📊 Métricas de entrenamiento:")
        print(f"      MSE: {metricas_train['MSE']:.2f}")
        print(f"      RMSE: {metricas_train['RMSE']:.2f}")
        print(f"      MAE: {metricas_train['MAE']:.2f}")
        print(f"      R²: {metricas_train['R2']:.4f}")
        
        # Análisis de importancia de características
        importancia = model.feature_importances_
        indices_importantes = np.argsort(importancia)[-10:]  # Top 10 características
        print(f"   🔍 Top 10 características más importantes:")
        for i, idx in enumerate(reversed(indices_importantes)):
            print(f"      {i+1}. {features_disponibles[idx]}: {importancia[idx]:.4f}")
        
        # Crear datos para julio 2025
        df_julio = crear_datos_julio_2025(df_historico, fecha_prediccion)
        
        # Crear características para predicción
        df_julio = crear_caracteristicas_avanzadas(df_julio)
        
        # Rellenar valores nulos
        for col in df_julio.columns:
            if col.startswith('ejecutado_') or col.startswith('prog_diaria_') or col.startswith('prog_semanal_'):
                if 'lag' in col:
                    df_julio[col] = df_julio[col].fillna(df_julio['PROG. DIARIA'])
                elif 'media' in col or 'max' in col or 'min' in col or 'std' in col or 'mediana' in col:
                    df_julio[col] = df_julio[col].fillna(df_julio['PROG. DIARIA'])
        
        # Rellenar características específicas
        df_julio['momentum_ejecutado_1h'] = df_julio['momentum_ejecutado_1h'].fillna(0)
        df_julio['momentum_ejecutado_6h'] = df_julio['momentum_ejecutado_6h'].fillna(0)
        df_julio['momentum_ejecutado_24h'] = df_julio['momentum_ejecutado_24h'].fillna(0)
        df_julio['aceleracion_ejecutado'] = df_julio['aceleracion_ejecutado'].fillna(0)
        
        X_pred = df_julio[features_disponibles].fillna(0)
        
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
        print(f"   📊 Datos de entrenamiento: {len(X)} registros")
        
        return max_valor, fecha_max, len(X), metricas_train, cv_score_mean
        
    except Exception as e:
        print(f"   ❌ Error en predicción: {e}")
        return None, None, None, None, None

def ejecutar_predicciones_julio(df):
    """
    Ejecuta predicciones diarias en julio 2025
    """
    print("\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - MODELO MEJORADO")
    print("=" * 70)
    
    # Definir fechas de predicción (cada día en julio a las 00:00)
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
        max_valor, fecha_max, datos_entrenamiento, metricas, cv_score = predecir_maximo_julio(df, fecha_pred)
        
        if max_valor is not None:
            # Guardar predicción
            predicciones.append({
                'fecha_prediccion': fecha_pred,
                'max_julio_predicho': max_valor,
                'fecha_max_julio_predicha': fecha_max,
                'datos_entrenamiento': datos_entrenamiento,
                'mse': metricas['MSE'],
                'rmse': metricas['RMSE'],
                'mae': metricas['MAE'],
                'r2': metricas['R2'],
                'cv_score': cv_score
            })
    
    print(f"\n✅ Predicciones completadas: {len(predicciones)} predicciones exitosas")
    return predicciones

def analizar_predicciones(predicciones):
    """
    Analiza las predicciones
    """
    if not predicciones:
        print("❌ No hay predicciones para analizar")
        return
    
    print("\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - MODELO MEJORADO")
    print("=" * 60)
    
    df_pred = pd.DataFrame(predicciones)
    
    # Estadísticas básicas del valor máximo
    print(f"📈 Rango de valores máximos: {df_pred['max_julio_predicho'].min():.2f} - {df_pred['max_julio_predicho'].max():.2f} MW")
    print(f"📊 Promedio de valores máximos: {df_pred['max_julio_predicho'].mean():.2f} MW")
    print(f"📏 Desviación estándar: {df_pred['max_julio_predicho'].std():.2f} MW")
    
    # Métricas promedio del modelo
    print(f"\n📊 Métricas promedio del modelo:")
    print(f"   MSE promedio: {df_pred['mse'].mean():.2f}")
    print(f"   RMSE promedio: {df_pred['rmse'].mean():.2f}")
    print(f"   MAE promedio: {df_pred['mae'].mean():.2f}")
    print(f"   R² promedio: {df_pred['r2'].mean():.4f}")
    print(f"   CV Score promedio: {df_pred['cv_score'].mean():.4f}")
    
    # Análisis de fechas del máximo
    print(f"\n📅 Análisis de fechas del máximo:")
    print(f"   Fecha más temprana predicha: {df_pred['fecha_max_julio_predicha'].min().strftime('%Y-%m-%d %H:%M')}")
    print(f"   Fecha más tardía predicha: {df_pred['fecha_max_julio_predicha'].max().strftime('%Y-%m-%d %H:%M')}")
    
    # Frecuencia de días predichos
    df_pred['dia_max'] = df_pred['fecha_max_julio_predicha'].dt.day
    dia_mas_frecuente = df_pred['dia_max'].mode().iloc[0] if len(df_pred['dia_max'].mode()) > 0 else df_pred['dia_max'].median()
    print(f"   Día más frecuente predicho: {int(dia_mas_frecuente)} de julio")
    
    # Frecuencia de horas predichas
    df_pred['hora_max'] = df_pred['fecha_max_julio_predicha'].dt.hour
    hora_mas_frecuente = df_pred['hora_max'].mode().iloc[0] if len(df_pred['hora_max'].mode()) > 0 else df_pred['hora_max'].median()
    print(f"   Hora más frecuente predicha: {int(hora_mas_frecuente)}:00")
    
    # Guardar predicciones
    df_pred.to_csv('predicciones_mejorado_julio_2025.csv', index=False)
    print(f"\n💾 Predicciones guardadas en: predicciones_mejorado_julio_2025.csv")
    
    return df_pred

def graficar_resultados(df_pred):
    """
    Genera gráficos de los resultados
    """
    print("\n📈 Generando gráficos...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Evolución de valores máximos
    axes[0, 0].plot(df_pred['fecha_prediccion'], df_pred['max_julio_predicho'], 
                   marker='o', linewidth=2, markersize=6, color='#2E86AB')
    axes[0, 0].set_title('Evolución de Valores Máximos - Julio 2025', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Fecha de Predicción')
    axes[0, 0].set_ylabel('Valor Máximo (MW)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Evolución de fechas del máximo
    axes[0, 1].plot(df_pred['fecha_prediccion'], df_pred['fecha_max_julio_predicha'], 
                   marker='o', linewidth=2, markersize=6, color='#A23B72')
    axes[0, 1].set_title('Evolución de Fechas del Máximo - Julio 2025', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Fecha de Predicción')
    axes[0, 1].set_ylabel('Fecha del Máximo')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Evolución de R²
    axes[0, 2].plot(df_pred['fecha_prediccion'], df_pred['r2'], 
                   marker='o', linewidth=2, markersize=6, color='#F18F01')
    axes[0, 2].set_title('Evolución de R² - Calidad del Modelo', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Fecha de Predicción')
    axes[0, 2].set_ylabel('R²')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Distribución de días
    axes[1, 0].hist(df_pred['dia_max'], bins=range(1, 32, 1), alpha=0.7, color='#F18F01', edgecolor='black')
    axes[1, 0].axvline(df_pred['dia_max'].median(), color='red', linestyle='--', linewidth=2,
                      label=f'Mediana: día {int(df_pred["dia_max"].median())}')
    axes[1, 0].set_title('Distribución de Días del Máximo', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Día de Julio')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].legend()
    
    # 5. Distribución de horas
    axes[1, 1].hist(df_pred['hora_max'], bins=range(18, 24, 1), alpha=0.7, color='#C73E1D', edgecolor='black')
    axes[1, 1].axvline(df_pred['hora_max'].median(), color='red', linestyle='--', linewidth=2,
                      label=f'Mediana: {int(df_pred["hora_max"].median())}:00')
    axes[1, 1].set_title('Distribución de Horas del Máximo (18:00-23:00)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Hora del Día')
    axes[1, 1].set_ylabel('Frecuencia')
    axes[1, 1].legend()
    
    # 6. Evolución de CV Score
    axes[1, 2].plot(df_pred['fecha_prediccion'], df_pred['cv_score'], 
                   marker='o', linewidth=2, markersize=6, color='#2E86AB')
    axes[1, 2].set_title('Evolución de CV Score - Validación Cruzada', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Fecha de Predicción')
    axes[1, 2].set_ylabel('CV Score (R²)')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('predicciones_mejorado_julio_2025.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: predicciones_mejorado_julio_2025.png")

def main():
    """
    Función principal
    """
    print("🚀 MODELO MEJORADO - PREDICCIÓN MÁXIMO JULIO 2025 (18:00-23:00)")
    print("=" * 70)
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Ejecutar predicciones diarias en julio
    predicciones = ejecutar_predicciones_julio(df)
    
    # Analizar predicciones
    df_pred = analizar_predicciones(predicciones)
    
    # Generar gráficos
    graficar_resultados(df_pred)
    
    print("\n✅ ANÁLISIS COMPLETADO")
    print("📁 Archivos generados:")
    print("  - predicciones_mejorado_julio_2025.csv: Predicciones con métricas mejoradas")
    print("  - predicciones_mejorado_julio_2025.png: Gráficos de evolución")

if __name__ == "__main__":
    main() 