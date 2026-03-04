import pandas as pd
import numpy as np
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
    
    # 2. CARACTERÍSTICAS DE DEMANDA RECIENTE (4 variables)
    for lag in [1, 6, 24, 168]:
        df[f'ejecutado_lag{lag}'] = df['EJECUTADO'].shift(lag)
    
    # 3. CARACTERÍSTICAS DE PROGRAMACIÓN (8 variables)
    for lag in [1, 6, 24, 168]:
        df[f'prog_diaria_lag{lag}'] = df['PROG. DIARIA'].shift(lag)
        df[f'prog_semanal_lag{lag}'] = df['PROG. SEMANAL'].shift(lag)
    
    # 4. CARACTERÍSTICAS DE DIFERENCIA (3 variables)
    df['diff_ejecutado_prog_diaria'] = df['EJECUTADO'] - df['PROG. DIARIA']
    df['diff_prog_diaria_semanal'] = df['PROG. DIARIA'] - df['PROG. SEMANAL']
    df['ratio_ejecutado_prog_diaria'] = df['EJECUTADO'] / df['PROG. DIARIA']
    
    # 5. CARACTERÍSTICAS DE ESTADÍSTICAS MÓVILES (6 variables)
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

def mostrar_ejemplo_datos_entrenamiento():
    """
    Muestra un ejemplo detallado de los datos de entrenamiento
    """
    print("🔍 MOSTRANDO EJEMPLO DE DATOS DE ENTRENAMIENTO")
    print("=" * 60)
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Crear características
    df_con_caracteristicas = crear_caracteristicas_selectivas(df.copy())
    
    # Seleccionar un día específico para mostrar (por ejemplo, un día de julio)
    fecha_ejemplo = '2024-07-15'
    datos_dia = df_con_caracteristicas[df_con_caracteristicas.index.date == pd.to_datetime(fecha_ejemplo).date()]
    
    if len(datos_dia) == 0:
        # Si no hay datos de julio, tomar cualquier día
        datos_dia = df_con_caracteristicas.head(48)  # 24 horas * 2 (intervalos de 30 min)
    
    print(f"📅 Ejemplo de datos para: {datos_dia.index[0].strftime('%Y-%m-%d')}")
    print(f"📊 Total de registros en el día: {len(datos_dia)}")
    print(f"⏰ Intervalos: cada 30 minutos")
    print()
    
    # Mostrar las primeras 10 filas con todas las características
    print("📋 PRIMERAS 10 FILAS DEL DÍA (TODAS LAS CARACTERÍSTICAS):")
    print("-" * 80)
    
    # Seleccionar columnas importantes para mostrar
    columnas_mostrar = [
        'EJECUTADO', 'PROG. DIARIA', 'PROG. SEMANAL',
        'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
        'ejecutado_lag1', 'ejecutado_lag6', 'ejecutado_lag24',
        'prog_diaria_lag1', 'prog_diaria_lag6',
        'diff_ejecutado_prog_diaria', 'ratio_ejecutado_prog_diaria',
        'ejecutado_media_6h', 'ejecutado_max_6h',
        'momentum_ejecutado_1h', 'momentum_ejecutado_6h',
        'es_hora_pico', 'es_fin_semana',
        'promedio_semanal_hora', 'desviacion_semanal_hora',
        'percentil_95_24h', 'distancia_pico_95',
        'temperatura_proxy'
    ]
    
    # Verificar qué columnas están disponibles
    columnas_disponibles = [col for col in columnas_mostrar if col in datos_dia.columns]
    
    # Mostrar datos formateados
    datos_mostrar = datos_dia[columnas_disponibles].head(10).round(2)
    
    # Agregar información de fecha/hora
    datos_mostrar.insert(0, 'HORA', datos_mostrar.index.strftime('%H:%M'))
    datos_mostrar.insert(0, 'FECHA', datos_mostrar.index.strftime('%Y-%m-%d'))
    
    print(datos_mostrar.to_string())
    
    print("\n" + "=" * 80)
    print("📊 RESUMEN ESTADÍSTICO DEL DÍA:")
    print("-" * 40)
    
    # Estadísticas básicas del día
    print(f"📈 Demanda máxima del día: {datos_dia['EJECUTADO'].max():.2f} MW")
    print(f"📉 Demanda mínima del día: {datos_dia['EJECUTADO'].min():.2f} MW")
    print(f"📊 Demanda promedio del día: {datos_dia['EJECUTADO'].mean():.2f} MW")
    print(f"🕐 Hora del pico: {datos_dia.loc[datos_dia['EJECUTADO'].idxmax()].name.strftime('%H:%M')}")
    print(f"📅 Día de la semana: {datos_dia.index[0].strftime('%A')}")
    
    print("\n" + "=" * 80)
    print("🔧 CARACTERÍSTICAS UTILIZADAS POR EL MODELO:")
    print("-" * 50)
    
    # Listar todas las características creadas
    caracteristicas_totales = [
        "1. TEMPORALES (8): hora_sin, hora_cos, dia_semana_sin, dia_semana_cos, mes_sin, mes_cos, dia_mes_sin, dia_mes_cos",
        "2. DEMANDA LAG (4): ejecutado_lag1, ejecutado_lag6, ejecutado_lag24, ejecutado_lag168",
        "3. PROGRAMACIÓN LAG (8): prog_diaria_lag1, prog_diaria_lag6, prog_diaria_lag24, prog_diaria_lag168, prog_semanal_lag1, prog_semanal_lag6, prog_semanal_lag24, prog_semanal_lag168",
        "4. DIFERENCIAS (3): diff_ejecutado_prog_diaria, diff_prog_diaria_semanal, ratio_ejecutado_prog_diaria",
        "5. ESTADÍSTICAS MÓVILES (6): ejecutado_media_6h, ejecutado_media_24h, ejecutado_media_168h, ejecutado_max_6h, ejecutado_max_24h, ejecutado_max_168h",
        "6. MOMENTUM (3): momentum_ejecutado_1h, momentum_ejecutado_6h, momentum_ejecutado_24h",
        "7. PICO (4): es_hora_pico, es_fin_semana, es_lunes, es_viernes",
        "8. ESTACIONALIDAD (4): promedio_semanal_hora, desviacion_semanal_hora, promedio_mensual_hora, desviacion_mensual_hora",
        "9. PICO HISTÓRICO (2): percentil_95_24h, distancia_pico_95",
        "10. TEMPERATURA (2): temperatura_proxy, temperatura_proxy_cuadratica",
        "11. VARIABLES ORIGINALES (2): PROG. DIARIA, PROG. SEMANAL"
    ]
    
    for caracteristica in caracteristicas_totales:
        print(f"   {caracteristica}")
    
    print(f"\n📊 TOTAL: {len(df_con_caracteristicas.columns) - 3} características + 3 variables originales")
    
    print("\n" + "=" * 80)
    print("🎯 CARACTERÍSTICAS SELECCIONADAS POR EL MODELO:")
    print("-" * 50)
    
    # Mostrar las características que realmente usa el modelo selectivo
    caracteristicas_modelo = [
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
    
    caracteristicas_disponibles = [f for f in caracteristicas_modelo if f in df_con_caracteristicas.columns]
    print(f"✅ El modelo selectivo usa las {len(caracteristicas_disponibles)} características más importantes de {len(caracteristicas_disponibles)} disponibles")
    
    # Mostrar ejemplo de una fila específica (hora pico)
    print("\n" + "=" * 80)
    print("🎯 EJEMPLO DE UNA FILA EN HORA PICO (19:00):")
    print("-" * 50)
    
    # Buscar una hora pico
    hora_pico = datos_dia[datos_dia['es_hora_pico'] == 1]
    if len(hora_pico) > 0:
        fila_ejemplo = hora_pico.iloc[0]
        print(f"📅 Fecha: {fila_ejemplo.name.strftime('%Y-%m-%d %H:%M')}")
        print(f"⚡ Demanda: {fila_ejemplo['EJECUTADO']:.2f} MW")
        print(f"📋 Programación Diaria: {fila_ejemplo['PROG. DIARIA']:.2f} MW")
        print(f"📊 Programación Semanal: {fila_ejemplo['PROG. SEMANAL']:.2f} MW")
        print(f"🕐 Es hora pico: {'Sí' if fila_ejemplo['es_hora_pico'] == 1 else 'No'}")
        print(f"📈 Momentum 1h: {fila_ejemplo['momentum_ejecutado_1h']:.2f} MW")
        print(f"🌡️ Temperatura proxy: {fila_ejemplo['temperatura_proxy']:.1f}°C")
        print(f"📊 Promedio semanal hora: {fila_ejemplo['promedio_semanal_hora']:.2f} MW")
        print(f"📏 Desviación semanal: {fila_ejemplo['desviacion_semanal_hora']:.2f} MW")
    
    print("\n✅ Análisis completado. Este es el formato de datos que usa el modelo para entrenar.")

def main():
    """
    Función principal
    """
    mostrar_ejemplo_datos_entrenamiento()

if __name__ == "__main__":
    main() 