import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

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

def crear_dataset_extendido_dinamico(df_historico, fecha_prediccion):
    """
    Crea un dataset extendido dinámicamente usando PROG. DIARIA y PROG. SEMANAL
    """
    print(f"   🔧 Creando dataset extendido dinámico desde {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # 1. Datos históricos reales hasta la fecha de predicción
    datos_reales = df_historico[df_historico.index < fecha_prediccion].copy()
    datos_reales['TIPO'] = 'HISTORICO'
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
                    'TIPO': 'EXTENDIDO'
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

def analizar_maximos_horario_pico(df_completo, fecha_prediccion):
    """
    Analiza los máximos en horario 18:00-23:00 para julio 2025
    """
    print(f"   🎯 Analizando máximos en horario 18:00-23:00...")
    
    # Filtrar solo julio 2025
    julio_2025 = df_completo[df_completo.index.year == 2025]
    julio_2025 = julio_2025[julio_2025.index.month == 7]
    
    # Filtrar solo horario 18:00-23:00
    horario_pico = (julio_2025.index.hour >= 18) & (julio_2025.index.hour <= 23)
    julio_pico = julio_2025[horario_pico]
    
    # Agrupar por día y encontrar máximos
    maximos_diarios = []
    
    for fecha, grupo in julio_pico.groupby(julio_pico.index.date):
        if len(grupo) > 0:
            # Encontrar máximo del día
            if grupo['EJECUTADO'].notna().any():
                max_ejecutado = grupo['EJECUTADO'].max()
                tipo_dato = "REAL"
                fecha_max = grupo.loc[grupo['EJECUTADO'] == max_ejecutado].index[0]
            else:
                max_ejecutado = grupo['PROG. DIARIA'].max()
                tipo_dato = "EXTENDIDO"
                fecha_max = grupo.loc[grupo['PROG. DIARIA'] == max_ejecutado].index[0]
            
            max_prog_diaria = grupo['PROG. DIARIA'].max()
            max_prog_semanal = grupo['PROG. SEMANAL'].max()
            
            maximos_diarios.append({
                'fecha': fecha,
                'maximo': max_ejecutado,
                'fecha_max': fecha_max,
                'max_prog_diaria': max_prog_diaria,
                'max_prog_semanal': max_prog_semanal,
                'tipo': tipo_dato
            })
    
    df_maximos = pd.DataFrame(maximos_diarios)
    df_maximos = df_maximos.sort_values('fecha')
    
    # Encontrar el máximo de todo julio
    if len(df_maximos) > 0:
        idx_max = df_maximos['maximo'].idxmax()
        max_julio = df_maximos.loc[idx_max]
        
        print(f"      🏆 Máximo julio 2025: {max_julio['maximo']:.2f} MW")
        print(f"      📅 Fecha del máximo: {max_julio['fecha_max'].strftime('%Y-%m-%d %H:%M')}")
        print(f"      🏷️  Tipo: {max_julio['tipo']}")
        
        # Mostrar estadísticas
        print(f"      📊 Estadísticas:")
        print(f"         Rango: {df_maximos['maximo'].min():.2f} - {df_maximos['maximo'].max():.2f} MW")
        print(f"         Promedio: {df_maximos['maximo'].mean():.2f} MW")
        print(f"         Desv. Est.: {df_maximos['maximo'].std():.2f} MW")
        print(f"         Días con datos reales: {df_maximos[df_maximos['tipo'] == 'REAL'].shape[0]}")
        print(f"         Días con datos extendidos: {df_maximos[df_maximos['tipo'] == 'EXTENDIDO'].shape[0]}")
    
    return df_maximos

def guardar_dataset_csv(df_completo, fecha_prediccion, df_maximos):
    """
    Guarda el dataset completo y los máximos en archivos CSV
    """
    # Crear carpeta si no existe
    carpeta = 'datasets_dinamicos'
    if not os.path.exists(carpeta):
        os.makedirs(carpeta)
    
    # Nombre del archivo
    fecha_str = fecha_prediccion.strftime('%Y%m%d')
    nombre_dataset = f"{carpeta}/dataset_{fecha_str}.csv"
    nombre_maximos = f"{carpeta}/maximos_{fecha_str}.csv"
    
    # Guardar dataset completo
    df_guardar = df_completo.reset_index()
    df_guardar.to_csv(nombre_dataset, index=False)
    
    # Guardar máximos
    if len(df_maximos) > 0:
        df_maximos.to_csv(nombre_maximos, index=False)
    
    print(f"      💾 Archivos guardados:")
    print(f"         Dataset: {nombre_dataset}")
    print(f"         Máximos: {nombre_maximos}")
    
    return nombre_dataset, nombre_maximos

def main():
    """
    Función principal
    """
    print("🗂️ GENERANDO ARCHIVOS CSV DE DATASETS DINÁMICOS")
    print("=" * 70)
    print("🎯 Objetivo: Crear archivos CSV para cada día mostrando:")
    print("   - Datos históricos reales")
    print("   - Extensión con PROG. DIARIA y PROG. SEMANAL")
    print("   - Máximos en horario 18:00-23:00")
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Fechas de análisis (cada 5 días para no generar demasiados archivos)
    fechas_analisis = pd.date_range(
        start='2025-07-01 00:00:00',
        end='2025-07-31 00:00:00',
        freq='5D'
    )
    
    # Agregar fechas importantes
    fechas_importantes = [
        '2025-07-01 00:00:00',
        '2025-07-15 00:00:00',
        '2025-07-25 00:00:00',
        '2025-07-31 00:00:00'
    ]
    
    todas_fechas = list(fechas_analisis) + [pd.to_datetime(f) for f in fechas_importantes]
    todas_fechas = sorted(list(set(todas_fechas)))  # Eliminar duplicados
    
    print(f"\n📅 Generando datasets para {len(todas_fechas)} fechas...")
    
    for i, fecha_pred in enumerate(todas_fechas):
        print(f"\n{'='*60}")
        print(f"📅 FECHA {i+1}/{len(todas_fechas)} - {fecha_pred.strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*60}")
        
        # Crear dataset extendido
        df_extendido = crear_dataset_extendido_dinamico(df, fecha_pred)
        
        # Analizar máximos en horario pico
        df_maximos = analizar_maximos_horario_pico(df_extendido, fecha_pred)
        
        # Guardar archivos CSV
        guardar_dataset_csv(df_extendido, fecha_pred, df_maximos)
        
        print(f"   ✅ Completado para {fecha_pred.strftime('%Y-%m-%d')}")
    
    print(f"\n🎉 GENERACIÓN COMPLETADA!")
    print(f"📁 Archivos guardados en carpeta: datasets_dinamicos/")
    print(f"📊 Total de datasets generados: {len(todas_fechas)}")

if __name__ == "__main__":
    main()

