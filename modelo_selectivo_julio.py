import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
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

def crear_caracteristicas_selectivas(df):
    """
    Crea solo las características más importantes y focalizadas
    """
    # 1. CARACTERÍSTICAS TEMPORALES BÁSICAS (8 variables)
    df['hora_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hora_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['dia_semana_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df['dia_semana_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df['mes_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    df['mes_cos'] = np.cos(2 * np.pi * df.index.month / 12)
    df['dia_mes_sin'] = np.sin(2 * np.pi * df.index.day / 31)
    df['dia_mes_cos'] = np.cos(2 * np.pi * df.index.day / 31)
    
    # 2. CARACTERÍSTICAS DE DEMANDA RECIENTE (6 variables)
    # Solo lags más importantes: 1h, 6h, 24h, 168h (1 semana)
    for lag in [1, 6, 24, 168]:
        df[f'ejecutado_lag{lag}'] = df['EJECUTADO'].shift(lag)
    
    # 3. CARACTERÍSTICAS DE PROGRAMACIÓN (6 variables)
    for lag in [1, 6, 24, 168]:
        df[f'prog_diaria_lag{lag}'] = df['PROG. DIARIA'].shift(lag)
        df[f'prog_semanal_lag{lag}'] = df['PROG. SEMANAL'].shift(lag)
    
    # 4. CARACTERÍSTICAS DE DIFERENCIA (3 variables)
    df['diff_ejecutado_prog_diaria'] = df['EJECUTADO'] - df['PROG. DIARIA']
    df['diff_prog_diaria_semanal'] = df['PROG. DIARIA'] - df['PROG. SEMANAL']
    df['ratio_ejecutado_prog_diaria'] = df['EJECUTADO'] / df['PROG. DIARIA']
    
    # 5. CARACTERÍSTICAS DE ESTADÍSTICAS MÓVILES (8 variables)
    # Solo ventanas más importantes: 6h, 24h, 168h
    for window in [6, 24, 168]:
        df[f'ejecutado_media_{window}h'] = df['EJECUTADO'].rolling(window=window).mean()
        df[f'ejecutado_max_{window}h'] = df['EJECUTADO'].rolling(window=window).max()
    
    # 6. CARACTERÍSTICAS DE MOMENTUM (3 variables)
    df['momentum_ejecutado_1h'] = df['EJECUTADO'] - df['EJECUTADO'].shift(1)
    df['momentum_ejecutado_6h'] = df['EJECUTADO'] - df['EJECUTADO'].shift(6)
    df['momentum_ejecutado_24h'] = df['EJECUTADO'] - df['EJECUTADO'].shift(24)
    
    # 7. CARACTERÍSTICAS DE PICO (4 variables)
    df['es_hora_pico'] = ((df.index.hour >= 18) & (df.index.hour <= 23)).astype(int)
    df['es_fin_semana'] = (df.index.dayofweek >= 5).astype(int)
    df['es_lunes'] = (df.index.dayofweek == 0).astype(int)
    df['es_viernes'] = (df.index.dayofweek == 4).astype(int)
    
    # 8. CARACTERÍSTICAS DE ESTACIONALIDAD (4 variables)
    df['promedio_semanal_hora'] = df.groupby([df.index.dayofweek, df.index.hour])['EJECUTADO'].transform('mean')
    df['desviacion_semanal_hora'] = df['EJECUTADO'] - df['promedio_semanal_hora']
    df['promedio_mensual_hora'] = df.groupby([df.index.month, df.index.hour])['EJECUTADO'].transform('mean')
    df['desviacion_mensual_hora'] = df['EJECUTADO'] - df['promedio_mensual_hora']
    
    # 9. CARACTERÍSTICAS DE PICO HISTÓRICO (2 variables)
    df['percentil_95_24h'] = df['EJECUTADO'].rolling(window=24).quantile(0.95)
    df['distancia_pico_95'] = df['EJECUTADO'] - df['percentil_95_24h']
    
    # 10. CARACTERÍSTICAS DE TEMPERATURA (2 variables)
    df['temperatura_proxy'] = 20 + 10 * np.sin(2 * np.pi * (df.index.dayofyear - 172) / 365)
    df['temperatura_proxy_cuadratica'] = df['temperatura_proxy'] ** 2
    
    return df

def seleccionar_mejores_caracteristicas(X, y, k=20):
    """
    Selecciona las k mejores características usando SelectKBest
    """
    print(f"🔍 Seleccionando las {k} mejores características de {X.shape[1]} disponibles...")
    
    # Aplicar selección de características
    selector = SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    
    # Obtener nombres de características seleccionadas
    selected_features = X.columns[selector.get_support()].tolist()
    feature_scores = selector.scores_[selector.get_support()]
    
    # Mostrar características seleccionadas con sus scores
    print(f"✅ Características seleccionadas ({len(selected_features)}):")
    for i, (feature, score) in enumerate(zip(selected_features, feature_scores)):
        print(f"   {i+1:2d}. {feature:25s} (score: {score:.2f})")
    
    return X_selected, selected_features

def crear_datos_julio_2025(df_historico, fecha_prediccion):
    """
    Crea los datos para julio 2025 con la lógica correcta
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

def predecir_maximo_julio(df_historico, fecha_prediccion, caracteristicas_seleccionadas):
    """
    Predice el máximo de julio 2025 con modelo selectivo
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Filtrar datos históricos hasta la fecha de predicción
    datos_entrenamiento = df_historico[df_historico.index < fecha_prediccion].copy()
    
    if len(datos_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
        return None, None, None, None
    
    # Crear características selectivas
    datos_entrenamiento = crear_caracteristicas_selectivas(datos_entrenamiento)
    datos_entrenamiento = datos_entrenamiento.dropna()
    
    # Preparar datos para entrenamiento
    X = datos_entrenamiento[caracteristicas_seleccionadas]
    y = datos_entrenamiento['EJECUTADO']
    
    print(f"   🔧 Características utilizadas: {len(caracteristicas_seleccionadas)}")
    print(f"   📊 Datos de entrenamiento: {len(X)} registros")
    
    try:
        # Configurar XGBoost optimizado
        model = xgb.XGBRegressor(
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
        model.fit(X, y)
        print(f"   ✅ Modelo XGBoost selectivo entrenado")
        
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
        indices_importantes = np.argsort(importancia)[-5:]  # Top 5 características
        print(f"   🔍 Top 5 características más importantes:")
        for i, idx in enumerate(reversed(indices_importantes)):
            print(f"      {i+1}. {caracteristicas_seleccionadas[idx]}: {importancia[idx]:.4f}")
        
        # Crear datos para julio 2025
        df_julio = crear_datos_julio_2025(df_historico, fecha_prediccion)
        df_julio = crear_caracteristicas_selectivas(df_julio)
        
        # Rellenar valores nulos
        for col in df_julio.columns:
            if df_julio[col].isnull().any():
                if 'lag' in col or 'media' in col or 'max' in col:
                    df_julio[col] = df_julio[col].fillna(df_julio['PROG. DIARIA'])
                elif 'momentum' in col:
                    df_julio[col] = df_julio[col].fillna(0)
        
        X_pred = df_julio[caracteristicas_seleccionadas].fillna(0)
        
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

def ejecutar_predicciones_julio(df):
    """
    Ejecuta predicciones diarias en julio 2025 con modelo selectivo
    """
    print("\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025 - MODELO SELECTIVO")
    print("=" * 70)
    
    # Primero, determinar las mejores características usando todos los datos históricos
    print("🔍 DETERMINANDO MEJORES CARACTERÍSTICAS...")
    df_completo = crear_caracteristicas_selectivas(df.copy())
    df_completo = df_completo.dropna()
    
    # Definir todas las características disponibles
    todas_caracteristicas = [
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
        'mes_sin', 'mes_cos', 'dia_mes_sin', 'dia_mes_cos',
        'ejecutado_lag1', 'ejecutado_lag6', 'ejecutado_lag24', 'ejecutado_lag168',
        'prog_diaria_lag1', 'prog_diaria_lag6', 'prog_diaria_lag24', 'prog_diaria_lag168',
        'prog_semanal_lag1', 'prog_semanal_lag6', 'prog_semanal_lag24', 'prog_semanal_lag168',
        'diff_ejecutado_prog_diaria', 'diff_prog_diaria_semanal', 'ratio_ejecutado_prog_diaria',
        'ejecutado_media_6h', 'ejecutado_media_24h', 'ejecutado_media_168h',
        'ejecutado_max_6h', 'ejecutado_max_24h', 'ejecutado_max_168h',
        'momentum_ejecutado_1h', 'momentum_ejecutado_6h', 'momentum_ejecutado_24h',
        'es_hora_pico', 'es_fin_semana', 'es_lunes', 'es_viernes',
        'promedio_semanal_hora', 'desviacion_semanal_hora',
        'promedio_mensual_hora', 'desviacion_mensual_hora',
        'percentil_95_24h', 'distancia_pico_95',
        'temperatura_proxy', 'temperatura_proxy_cuadratica',
        'PROG. DIARIA', 'PROG. SEMANAL'
    ]
    
    # Verificar características disponibles
    caracteristicas_disponibles = [f for f in todas_caracteristicas if f in df_completo.columns]
    print(f"📊 Características disponibles: {len(caracteristicas_disponibles)}")
    
    # Seleccionar las mejores características
    X_completo = df_completo[caracteristicas_disponibles]
    y_completo = df_completo['EJECUTADO']
    
    _, caracteristicas_seleccionadas = seleccionar_mejores_caracteristicas(X_completo, y_completo, k=20)
    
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
        max_valor, fecha_max, datos_entrenamiento, metricas = predecir_maximo_julio(
            df, fecha_pred, caracteristicas_seleccionadas
        )
        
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

def analizar_predicciones(predicciones):
    """
    Analiza las predicciones
    """
    if not predicciones:
        print("❌ No hay predicciones para analizar")
        return
    
    print("\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025 - MODELO SELECTIVO")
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
    df_pred.to_csv('predicciones_selectivo_julio_2025.csv', index=False)
    print(f"\n💾 Predicciones guardadas en: predicciones_selectivo_julio_2025.csv")
    
    return df_pred

def graficar_resultados(df_pred):
    """
    Genera gráficos de los resultados
    """
    print("\n📈 Generando gráficos...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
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
    
    # 3. Distribución de días
    axes[1, 0].hist(df_pred['dia_max'], bins=range(1, 32, 1), alpha=0.7, color='#F18F01', edgecolor='black')
    axes[1, 0].axvline(df_pred['dia_max'].median(), color='red', linestyle='--', linewidth=2,
                      label=f'Mediana: día {int(df_pred["dia_max"].median())}')
    axes[1, 0].set_title('Distribución de Días del Máximo', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Día de Julio')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].legend()
    
    # 4. Evolución de R²
    axes[1, 1].plot(df_pred['fecha_prediccion'], df_pred['r2'], 
                   marker='o', linewidth=2, markersize=6, color='#F18F01')
    axes[1, 1].set_title('Evolución de R² - Calidad del Modelo', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Fecha de Predicción')
    axes[1, 1].set_ylabel('R²')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('predicciones_selectivo_julio_2025.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: predicciones_selectivo_julio_2025.png")

def main():
    """
    Función principal
    """
    print("🚀 MODELO SELECTIVO - PREDICCIÓN MÁXIMO JULIO 2025 (18:00-23:00)")
    print("=" * 70)
    print("🎯 Características: Solo las 20 más importantes para evitar overfitting")
    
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
    print("  - predicciones_selectivo_julio_2025.csv: Predicciones con características selectivas")
    print("  - predicciones_selectivo_julio_2025.png: Gráficos de evolución")

if __name__ == "__main__":
    main() 