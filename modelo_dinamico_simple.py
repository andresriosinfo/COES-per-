import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def cargar_datos():
    """
    Carga y procesa los datos del COES
    """
    print("🔄 Cargando y procesando datos del COES...")
    
    try:
        # Leer el archivo Excel
        df_raw = pd.read_excel('DemandaCOES.xlsx.xls', engine='openpyxl', header=None)
        
        # Buscar la fila con los encabezados reales
        header_row = None
        for i in range(min(10, len(df_raw))):
            row_values = df_raw.iloc[i].astype(str)
            if 'FECHA' in row_values.values and 'EJECUTADO' in row_values.values:
                header_row = i
                break
        
        if header_row is None:
            print("❌ No se encontraron encabezados válidos")
            return None
        
        # Leer con los encabezados correctos
        df = pd.read_excel('DemandaCOES.xlsx.xls', engine='openpyxl', header=header_row)
        df.columns = df.columns.str.strip()
        
        print(f"📊 Datos cargados: {len(df)} registros")
        
        # Convertir fecha (formato dd/mm/yyyy)
        df['fecha'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
        
        # Convertir columnas numéricas
        df['ejecutado'] = pd.to_numeric(df['EJECUTADO'], errors='coerce')
        df['prog_diaria'] = pd.to_numeric(df['PROG. DIARIA'], errors='coerce')
        df['prog_semanal'] = pd.to_numeric(df['PROG. SEMANAL'], errors='coerce')
        
        # Limpiar datos
        df = df.dropna(subset=['fecha', 'ejecutado', 'prog_diaria', 'prog_semanal'])
        
        # Extraer componentes de fecha
        df['año'] = df['fecha'].dt.year
        df['mes'] = df['fecha'].dt.month
        df['dia'] = df['fecha'].dt.day
        df['hora'] = df['fecha'].dt.hour
        df['dia_semana'] = df['fecha'].dt.dayofweek
        
        print(f"✅ Datos procesados: {len(df)} registros")
        print(f"📅 Período: {df['fecha'].min()} a {df['fecha'].max()}")
        
        return df
        
    except Exception as e:
        print(f"❌ Error al cargar datos: {e}")
        return None

def crear_caracteristicas(df):
    """
    Crea características para el modelo
    """
    # Características temporales
    df['hora_sin'] = np.sin(2 * np.pi * df['hora'] / 24)
    df['hora_cos'] = np.cos(2 * np.pi * df['hora'] / 24)
    df['dia_semana_sin'] = np.sin(2 * np.pi * df['dia_semana'] / 7)
    df['dia_semana_cos'] = np.cos(2 * np.pi * df['dia_semana'] / 7)
    df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
    df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)
    
    # Características de tendencia
    df['tendencia'] = range(len(df))
    
    # Características de demanda
    df['ejecutado_lag1'] = df['ejecutado'].shift(1)
    df['ejecutado_lag24'] = df['ejecutado'].shift(24)
    df['ejecutado_lag168'] = df['ejecutado'].shift(168)
    
    # Características de programación
    df['prog_diaria_lag1'] = df['prog_diaria'].shift(1)
    df['prog_semanal_lag1'] = df['prog_semanal'].shift(1)
    
    # Diferencias
    df['diff_ejecutado_prog_diaria'] = df['ejecutado'] - df['prog_diaria']
    df['diff_prog_diaria_semanal'] = df['prog_diaria'] - df['prog_semanal']
    
    # Estadísticas móviles
    df['ejecutado_media_24h'] = df['ejecutado'].rolling(window=24).mean()
    df['ejecutado_max_24h'] = df['ejecutado'].rolling(window=24).max()
    df['ejecutado_std_24h'] = df['ejecutado'].rolling(window=24).std()
    
    return df

def ejecutar_predicciones_dinamicas(df):
    """
    Ejecuta predicciones dinámicas para julio 2025
    """
    print("\n🚀 INICIANDO PREDICCIONES DINÁMICAS PARA JULIO 2025")
    print("=" * 60)
    
    # Definir fechas de predicción (cada 3 días para mayor velocidad)
    fechas_prediccion = pd.date_range(
        start='2025-06-01',
        end='2025-07-31',
        freq='3D'
    )
    
    predicciones = []
    
    for i, fecha_pred in enumerate(fechas_prediccion):
        print(f"\n📅 Predicción {i+1}/{len(fechas_prediccion)} - {fecha_pred.strftime('%Y-%m-%d')}")
        
        # Filtrar datos hasta la fecha de predicción
        datos_entrenamiento = df[df['fecha'] < fecha_pred].copy()
        
        if len(datos_entrenamiento) < 1000:
            print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
            continue
        
        # Crear características
        datos_entrenamiento = crear_caracteristicas(datos_entrenamiento)
        datos_entrenamiento = datos_entrenamiento.dropna()
        
        # Definir características para el modelo
        features = [
            'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
            'mes_sin', 'mes_cos', 'tendencia', 'ejecutado_lag1', 'ejecutado_lag24',
            'ejecutado_lag168', 'prog_diaria_lag1', 'prog_semanal_lag1',
            'diff_ejecutado_prog_diaria', 'diff_prog_diaria_semanal',
            'ejecutado_media_24h', 'ejecutado_max_24h', 'ejecutado_std_24h',
            'prog_diaria', 'prog_semanal'
        ]
        
        # Verificar características disponibles
        features_disponibles = [f for f in features if f in datos_entrenamiento.columns]
        print(f"   🔧 Características disponibles: {len(features_disponibles)} de {len(features)}")
        
        X = datos_entrenamiento[features_disponibles]
        y = datos_entrenamiento['ejecutado']
        
        try:
            # Entrenar modelo
            model = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
            model.fit(X, y)
            
            # Predecir julio 2025
            julio_2025 = pd.date_range(
                start='2025-07-01 00:30:00',
                end='2025-07-31 23:30:00',
                freq='30min'
            )
            
            df_julio = pd.DataFrame({'fecha': julio_2025})
            df_julio['año'] = df_julio['fecha'].dt.year
            df_julio['mes'] = df_julio['fecha'].dt.month
            df_julio['dia'] = df_julio['fecha'].dt.day
            df_julio['hora'] = df_julio['fecha'].dt.hour
            df_julio['dia_semana'] = df_julio['fecha'].dt.dayofweek
            
            # Obtener programación promedio
            julio_historico = df[(df['mes'] == 7) & (df['año'] < 2025)].copy()
            if len(julio_historico) == 0:
                julio_historico = df.copy()
            
            prog_diaria_promedio = julio_historico.groupby('hora')['prog_diaria'].mean()
            prog_semanal_promedio = julio_historico.groupby('hora')['prog_semanal'].mean()
            
            df_julio['prog_diaria'] = df_julio['hora'].map(prog_diaria_promedio)
            df_julio['prog_semanal'] = df_julio['hora'].map(prog_semanal_promedio)
            
            # Crear características para predicción
            df_julio = crear_caracteristicas(df_julio)
            
            # Rellenar valores nulos
            df_julio['ejecutado_lag1'] = df_julio['ejecutado_lag1'].fillna(df_julio['prog_diaria'])
            df_julio['ejecutado_lag24'] = df_julio['ejecutado_lag24'].fillna(df_julio['prog_diaria'])
            df_julio['ejecutado_lag168'] = df_julio['ejecutado_lag168'].fillna(df_julio['prog_diaria'])
            df_julio['prog_diaria_lag1'] = df_julio['prog_diaria_lag1'].fillna(df_julio['prog_diaria'])
            df_julio['prog_semanal_lag1'] = df_julio['prog_semanal_lag1'].fillna(df_julio['prog_semanal'])
            df_julio['ejecutado_media_24h'] = df_julio['ejecutado_media_24h'].fillna(df_julio['prog_diaria'])
            df_julio['ejecutado_max_24h'] = df_julio['ejecutado_max_24h'].fillna(df_julio['prog_diaria'])
            df_julio['ejecutado_std_24h'] = df_julio['ejecutado_std_24h'].fillna(0)
            
            X_pred = df_julio[features_disponibles].fillna(0)
            
            # Hacer predicciones
            predicciones_julio = model.predict(X_pred)
            max_julio = np.max(predicciones_julio)
            
            # Guardar predicción
            predicciones.append({
                'fecha_prediccion': fecha_pred,
                'max_julio_predicho': max_julio,
                'datos_entrenamiento': len(X)
            })
            
            print(f"   ✅ Máximo julio 2025 predicho: {max_julio:.2f} MW")
            print(f"   📊 Datos de entrenamiento: {len(X)} registros")
            
        except Exception as e:
            print(f"   ❌ Error en predicción: {e}")
            continue
    
    print(f"\n✅ Predicciones completadas: {len(predicciones)} predicciones exitosas")
    return predicciones

def analizar_y_graficar(predicciones):
    """
    Analiza y grafica las predicciones
    """
    if not predicciones:
        print("❌ No hay predicciones para analizar")
        return
    
    print("\n📊 ANÁLISIS DE EVOLUCIÓN DE PREDICCIONES")
    print("=" * 50)
    
    df_pred = pd.DataFrame(predicciones)
    
    # Estadísticas básicas
    print(f"📈 Rango de predicciones: {df_pred['max_julio_predicho'].min():.2f} - {df_pred['max_julio_predicho'].max():.2f} MW")
    print(f"📊 Promedio de predicciones: {df_pred['max_julio_predicho'].mean():.2f} MW")
    print(f"📏 Desviación estándar: {df_pred['max_julio_predicho'].std():.2f} MW")
    
    # Evolución temporal
    print(f"\n🔄 Evolución temporal:")
    print(f"   Primera predicción ({df_pred['fecha_prediccion'].min().strftime('%Y-%m-%d')}): {df_pred.iloc[0]['max_julio_predicho']:.2f} MW")
    print(f"   Última predicción ({df_pred['fecha_prediccion'].max().strftime('%Y-%m-%d')}): {df_pred.iloc[-1]['max_julio_predicho']:.2f} MW")
    print(f"   Diferencia: {df_pred.iloc[-1]['max_julio_predicho'] - df_pred.iloc[0]['max_julio_predicho']:.2f} MW")
    
    # Guardar predicciones
    df_pred.to_csv('predicciones_dinamicas_julio_2025.csv', index=False)
    print(f"\n💾 Predicciones guardadas en: predicciones_dinamicas_julio_2025.csv")
    
    # Generar gráficos
    print("\n📈 Generando gráficos...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Evolución de predicciones
    axes[0, 0].plot(df_pred['fecha_prediccion'], df_pred['max_julio_predicho'], 
                   marker='o', linewidth=2, markersize=4, color='#2E86AB')
    axes[0, 0].set_title('Evolución de Predicciones - Máximo Julio 2025', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Fecha de Predicción')
    axes[0, 0].set_ylabel('Máximo Predicho (MW)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Distribución de predicciones
    axes[0, 1].hist(df_pred['max_julio_predicho'], bins=10, alpha=0.7, color='#A23B72')
    axes[0, 1].axvline(df_pred['max_julio_predicho'].mean(), color='red', linestyle='--', 
                      label=f'Promedio: {df_pred["max_julio_predicho"].mean():.0f} MW')
    axes[0, 1].set_title('Distribución de Predicciones', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Máximo Predicho (MW)')
    axes[0, 1].set_ylabel('Frecuencia')
    axes[0, 1].legend()
    
    # 3. Datos de entrenamiento vs predicción
    axes[1, 0].scatter(df_pred['datos_entrenamiento'], df_pred['max_julio_predicho'], 
                      alpha=0.6, color='#F18F01')
    axes[1, 0].set_title('Datos de Entrenamiento vs Predicción', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Registros de Entrenamiento')
    axes[1, 0].set_ylabel('Máximo Predicho (MW)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Cambio en predicciones
    df_pred['cambio_prediccion'] = df_pred['max_julio_predicho'].diff()
    axes[1, 1].plot(df_pred['fecha_prediccion'][1:], df_pred['cambio_prediccion'][1:], 
                   marker='o', linewidth=2, markersize=4, color='#C73E1D')
    axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    axes[1, 1].set_title('Cambio en Predicciones', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Fecha de Predicción')
    axes[1, 1].set_ylabel('Cambio en Predicción (MW)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('evolucion_predicciones_julio_2025.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: evolucion_predicciones_julio_2025.png")

def main():
    """
    Función principal
    """
    print("🚀 MODELO DE PREDICCIÓN DINÁMICA SIMPLE - COES PERÚ")
    print("=" * 60)
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Ejecutar predicciones dinámicas
    predicciones = ejecutar_predicciones_dinamicas(df)
    
    # Analizar y graficar resultados
    analizar_y_graficar(predicciones)
    
    print("\n✅ ANÁLISIS COMPLETADO")
    print("📁 Archivos generados:")
    print("  - predicciones_dinamicas_julio_2025.csv: Predicciones día a día")
    print("  - evolucion_predicciones_julio_2025.png: Gráficos de evolución")

if __name__ == "__main__":
    main() 