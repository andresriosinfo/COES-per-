import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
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

def crear_caracteristicas(df):
    """
    Crea características básicas para el modelo
    """
    # Características temporales
    df['hora_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hora_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['dia_semana_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df['dia_semana_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df['mes_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    df['mes_cos'] = np.cos(2 * np.pi * df.index.month / 12)
    
    # Características de tendencia
    df['tendencia'] = range(len(df))
    
    # Características de demanda
    df['ejecutado_lag1'] = df['EJECUTADO'].shift(1)
    df['ejecutado_lag24'] = df['EJECUTADO'].shift(24)
    df['ejecutado_lag168'] = df['EJECUTADO'].shift(168)
    
    # Características de programación
    df['prog_diaria_lag1'] = df['PROG. DIARIA'].shift(1)
    df['prog_semanal_lag1'] = df['PROG. SEMANAL'].shift(1)
    
    # Diferencias
    df['diff_ejecutado_prog_diaria'] = df['EJECUTADO'] - df['PROG. DIARIA']
    df['diff_prog_diaria_semanal'] = df['PROG. DIARIA'] - df['PROG. SEMANAL']
    
    # Estadísticas móviles
    df['ejecutado_media_24h'] = df['EJECUTADO'].rolling(window=24).mean()
    df['ejecutado_max_24h'] = df['EJECUTADO'].rolling(window=24).max()
    df['ejecutado_std_24h'] = df['EJECUTADO'].rolling(window=24).std()
    
    return df

def crear_datos_julio_2025(df_historico, fecha_prediccion):
    """
    Crea los datos para julio 2025 con la lógica correcta:
    - Si la fecha ya pasó: usar datos reales (EJECUTADO)
    - Si la fecha no ha pasado: usar programación (PROG. DIARIA, PROG. SEMANAL)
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

def predecir_maximo_julio(df_historico, fecha_prediccion):
    """
    Predice el máximo de julio 2025 desde una fecha específica
    """
    print(f"\n📅 Predicción desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # Filtrar datos históricos hasta la fecha de predicción
    datos_entrenamiento = df_historico[df_historico.index < fecha_prediccion].copy()
    
    if len(datos_entrenamiento) < 1000:
        print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
        return None, None, None
    
    # Crear características para datos de entrenamiento
    datos_entrenamiento = crear_caracteristicas(datos_entrenamiento)
    datos_entrenamiento = datos_entrenamiento.dropna()
    
    # Definir características para el modelo
    features = [
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
        'mes_sin', 'mes_cos', 'tendencia', 'ejecutado_lag1', 'ejecutado_lag24',
        'ejecutado_lag168', 'prog_diaria_lag1', 'prog_semanal_lag1',
        'diff_ejecutado_prog_diaria', 'diff_prog_diaria_semanal',
        'ejecutado_media_24h', 'ejecutado_max_24h', 'ejecutado_std_24h',
        'PROG. DIARIA', 'PROG. SEMANAL'
    ]
    
    # Verificar características disponibles
    features_disponibles = [f for f in features if f in datos_entrenamiento.columns]
    print(f"   🔧 Características disponibles: {len(features_disponibles)} de {len(features)}")
    
    X = datos_entrenamiento[features_disponibles]
    y = datos_entrenamiento['EJECUTADO']
    
    try:
        # Entrenar modelo
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        model.fit(X, y)
        print(f"   ✅ Modelo entrenado con {len(X)} registros")
        
        # Crear datos para julio 2025 con la lógica correcta
        df_julio = crear_datos_julio_2025(df_historico, fecha_prediccion)
        
        # Crear características para predicción
        df_julio = crear_caracteristicas(df_julio)
        
        # Rellenar valores nulos
        df_julio['ejecutado_lag1'] = df_julio['ejecutado_lag1'].fillna(df_julio['PROG. DIARIA'])
        df_julio['ejecutado_lag24'] = df_julio['ejecutado_lag24'].fillna(df_julio['PROG. DIARIA'])
        df_julio['ejecutado_lag168'] = df_julio['ejecutado_lag168'].fillna(df_julio['PROG. DIARIA'])
        df_julio['prog_diaria_lag1'] = df_julio['prog_diaria_lag1'].fillna(df_julio['PROG. DIARIA'])
        df_julio['prog_semanal_lag1'] = df_julio['prog_semanal_lag1'].fillna(df_julio['PROG. SEMANAL'])
        df_julio['ejecutado_media_24h'] = df_julio['ejecutado_media_24h'].fillna(df_julio['PROG. DIARIA'])
        df_julio['ejecutado_max_24h'] = df_julio['ejecutado_max_24h'].fillna(df_julio['PROG. DIARIA'])
        df_julio['ejecutado_std_24h'] = df_julio['ejecutado_std_24h'].fillna(0)
        
        X_pred = df_julio[features_disponibles].fillna(0)
        
        # Hacer predicciones
        predicciones_julio = model.predict(X_pred)
        
        # Encontrar el máximo y su fecha/hora
        max_valor = np.max(predicciones_julio)
        idx_max = np.argmax(predicciones_julio)
        fecha_max = df_julio.index[idx_max]
        
        print(f"   ✅ Máximo julio 2025 predicho: {max_valor:.2f} MW")
        print(f"   📅 Fecha del máximo: {fecha_max.strftime('%Y-%m-%d %H:%M')}")
        print(f"   📊 Datos de entrenamiento: {len(X)} registros")
        
        return max_valor, fecha_max, len(X)
        
    except Exception as e:
        print(f"   ❌ Error en predicción: {e}")
        return None, None, None

def ejecutar_predicciones_julio(df):
    """
    Ejecuta predicciones diarias en julio 2025
    """
    print("\n🚀 INICIANDO PREDICCIONES DIARIAS EN JULIO 2025")
    print("=" * 60)
    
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
        max_valor, fecha_max, datos_entrenamiento = predecir_maximo_julio(df, fecha_pred)
        
        if max_valor is not None:
            # Guardar predicción
            predicciones.append({
                'fecha_prediccion': fecha_pred,
                'max_julio_predicho': max_valor,
                'fecha_max_julio_predicha': fecha_max,
                'datos_entrenamiento': datos_entrenamiento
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
    
    print("\n📊 ANÁLISIS DE PREDICCIONES JULIO 2025")
    print("=" * 50)
    
    df_pred = pd.DataFrame(predicciones)
    
    # Estadísticas básicas
    print(f"📈 Rango de valores máximos: {df_pred['max_julio_predicho'].min():.2f} - {df_pred['max_julio_predicho'].max():.2f} MW")
    print(f"📊 Promedio de valores máximos: {df_pred['max_julio_predicho'].mean():.2f} MW")
    print(f"📏 Desviación estándar: {df_pred['max_julio_predicho'].std():.2f} MW")
    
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
    df_pred.to_csv('predicciones_julio_2025_correcto.csv', index=False)
    print(f"\n💾 Predicciones guardadas en: predicciones_julio_2025_correcto.csv")
    
    return df_pred

def graficar_resultados(df_pred):
    """
    Genera gráficos de los resultados
    """
    print("\n📈 Generando gráficos...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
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
    
    # 4. Distribución de horas
    axes[1, 1].hist(df_pred['hora_max'], bins=range(0, 25, 1), alpha=0.7, color='#C73E1D', edgecolor='black')
    axes[1, 1].axvline(df_pred['hora_max'].median(), color='red', linestyle='--', linewidth=2,
                      label=f'Mediana: {int(df_pred["hora_max"].median())}:00')
    axes[1, 1].set_title('Distribución de Horas del Máximo', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Hora del Día')
    axes[1, 1].set_ylabel('Frecuencia')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('predicciones_julio_2025_correcto.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: predicciones_julio_2025_correcto.png")

def main():
    """
    Función principal
    """
    print("🚀 MODELO DE PREDICCIÓN JULIO 2025 - LÓGICA CORRECTA")
    print("=" * 60)
    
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
    print("  - predicciones_julio_2025_correcto.csv: Predicciones día a día en julio")
    print("  - predicciones_julio_2025_correcto.png: Gráficos de evolución")

if __name__ == "__main__":
    main() 