import pandas as pd
import numpy as np
from datetime import datetime, timedelta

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

def analizar_dataset_extendido(df_completo, fecha_prediccion):
    """
    Analiza en detalle el dataset extendido
    """
    print(f"\n🔍 ANÁLISIS DETALLADO DEL DATASET EXTENDIDO")
    print("=" * 60)
    
    # 1. Análisis temporal
    print(f"📅 Rango temporal del dataset:")
    print(f"   Inicio: {df_completo.index.min()}")
    print(f"   Fin: {df_completo.index.max()}")
    print(f"   Duración: {(df_completo.index.max() - df_completo.index.min()).days} días")
    
    # 2. Análisis de julio 2025
    julio_2025 = df_completo[df_completo.index.year == 2025]
    julio_2025 = julio_2025[julio_2025.index.month == 7]
    
    print(f"\n📊 Julio 2025 en el dataset:")
    print(f"   Total registros: {len(julio_2025)}")
    print(f"   Rango: {julio_2025.index.min()} a {julio_2025.index.max()}")
    
    # 3. Análisis por tipo de datos
    if 'TIPO' in df_completo.columns:
        print(f"\n🏷️  Tipos de datos:")
        print(df_completo['TIPO'].value_counts())
    
    # 4. Análisis de datos reales vs extendidos en julio
    julio_real = julio_2025[julio_2025['EJECUTADO'].notna()]
    julio_extendido = julio_2025[julio_2025['EJECUTADO'].isna()]
    
    print(f"\n📈 Julio 2025 - Datos reales vs extendidos:")
    print(f"   Datos reales: {len(julio_real)} registros")
    print(f"   Datos extendidos: {len(julio_extendido)} registros")
    
    # 5. Análisis de máximos por día en julio
    print(f"\n🎯 Máximos diarios en julio 2025:")
    maximos_julio = []
    
    for fecha, grupo in julio_2025.groupby(julio_2025.index.date):
        # Filtrar solo horario 18:00-23:00
        horario_pico = (grupo.index.hour >= 18) & (grupo.index.hour <= 23)
        grupo_pico = grupo[horario_pico]
        
        if len(grupo_pico) > 0:
            if grupo_pico['EJECUTADO'].notna().any():
                max_valor = grupo_pico['EJECUTADO'].max()
                tipo_dato = "REAL"
            else:
                max_valor = grupo_pico['PROG. DIARIA'].max()
                tipo_dato = "EXTENDIDO"
            
            max_prog_diaria = grupo_pico['PROG. DIARIA'].max()
            max_prog_semanal = grupo_pico['PROG. SEMANAL'].max()
            
            maximos_julio.append({
                'fecha': fecha,
                'maximo': max_valor,
                'max_prog_diaria': max_prog_diaria,
                'max_prog_semanal': max_prog_semanal,
                'tipo': tipo_dato
            })
    
    df_maximos_julio = pd.DataFrame(maximos_julio)
    df_maximos_julio = df_maximos_julio.sort_values('fecha')
    
    print(f"   Días analizados: {len(df_maximos_julio)}")
    print(f"   Rango de máximos: {df_maximos_julio['maximo'].min():.2f} - {df_maximos_julio['maximo'].max():.2f} MW")
    
    # Mostrar primeros días
    print(f"\n📅 Primeros 5 días de julio:")
    for _, row in df_maximos_julio.head().iterrows():
        print(f"   {row['fecha'].strftime('%Y-%m-%d')}: {row['maximo']:.2f} MW ({row['tipo']})")
    
    # Mostrar últimos días
    print(f"\n📅 Últimos 5 días de julio:")
    for _, row in df_maximos_julio.tail().iterrows():
        print(f"   {row['fecha'].strftime('%Y-%m-%d')}: {row['maximo']:.2f} MW ({row['tipo']})")
    
    return df_maximos_julio

def main():
    """
    Función principal
    """
    print("🔍 ANÁLISIS DETALLADO DEL DATASET EXTENDIDO")
    print("=" * 60)
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Analizar dataset extendido para diferentes fechas
    fechas_analisis = [
        '2025-07-01 00:00:00',
        '2025-07-15 00:00:00',
        '2025-07-25 00:00:00',
        '2025-07-31 00:00:00'
    ]
    
    for fecha_str in fechas_analisis:
        fecha = pd.to_datetime(fecha_str)
        print(f"\n{'='*60}")
        print(f"📅 ANÁLISIS DESDE {fecha.strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*60}")
        
        # Crear dataset extendido
        df_extendido = crear_dataset_extendido_dinamico(df, fecha)
        
        # Analizar dataset
        df_maximos = analizar_dataset_extendido(df_extendido, fecha)
        
        print(f"\n✅ Análisis completado para {fecha.strftime('%Y-%m-%d')}")

if __name__ == "__main__":
    main()
