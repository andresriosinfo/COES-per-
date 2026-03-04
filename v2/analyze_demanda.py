import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_demanda_data(csv_file):
    """
    Analiza los datos de demanda eléctrica del COES
    """
    print("=== ANÁLISIS DETALLADO DE DATOS DE DEMANDA COES ===\n")
    
    # Leer el CSV
    df = pd.read_csv(csv_file)
    
    # Limpiar los datos - eliminar filas vacías y renombrar columnas
    df_clean = df.dropna(how='all')
    
    # Encontrar la fila con los nombres de columnas
    header_row = df_clean[df_clean.iloc[:, 0] == 'FECHA'].index[0]
    
    # Recrear el DataFrame con los nombres correctos
    df_final = df_clean.iloc[header_row+1:].copy()
    df_final.columns = ['FECHA', 'EJECUTADO', 'PROG_DIARIA', 'PROG_SEMANAL']
    df_final = df_final.reset_index(drop=True)
    
    # Convertir tipos de datos
    df_final['FECHA'] = pd.to_datetime(df_final['FECHA'], format='%d/%m/%Y %H:%M')
    df_final['EJECUTADO'] = pd.to_numeric(df_final['EJECUTADO'], errors='coerce')
    df_final['PROG_DIARIA'] = pd.to_numeric(df_final['PROG_DIARIA'], errors='coerce')
    df_final['PROG_SEMANAL'] = pd.to_numeric(df_final['PROG_SEMANAL'], errors='coerce')
    
    # Eliminar filas con valores nulos
    df_final = df_final.dropna()
    
    print(f"📊 RESUMEN GENERAL:")
    print(f"   • Total de registros: {len(df_final):,}")
    print(f"   • Período: {df_final['FECHA'].min().strftime('%d/%m/%Y')} - {df_final['FECHA'].max().strftime('%d/%m/%Y')}")
    print(f"   • Duración: {(df_final['FECHA'].max() - df_final['FECHA'].min()).days} días")
    print(f"   • Frecuencia: Cada 30 minutos")
    
    print(f"\n📈 ESTADÍSTICAS DE DEMANDA EJECUTADA:")
    print(f"   • Promedio: {df_final['EJECUTADO'].mean():.2f} MW")
    print(f"   • Mediana: {df_final['EJECUTADO'].median():.2f} MW")
    print(f"   • Máximo: {df_final['EJECUTADO'].max():.2f} MW")
    print(f"   • Mínimo: {df_final['EJECUTADO'].min():.2f} MW")
    print(f"   • Desviación estándar: {df_final['EJECUTADO'].std():.2f} MW")
    
    print(f"\n📊 COMPARACIÓN CON PROGRAMACIONES:")
    ejecutado_mean = df_final['EJECUTADO'].mean()
    diaria_mean = df_final['PROG_DIARIA'].mean()
    semanal_mean = df_final['PROG_SEMANAL'].mean()
    
    print(f"   • Demanda Ejecutada promedio: {ejecutado_mean:.2f} MW")
    print(f"   • Programación Diaria promedio: {diaria_mean:.2f} MW")
    print(f"   • Programación Semanal promedio: {semanal_mean:.2f} MW")
    print(f"   • Diferencia Ejecutado vs Diaria: {ejecutado_mean - diaria_mean:.2f} MW ({((ejecutado_mean - diaria_mean)/diaria_mean*100):.2f}%)")
    print(f"   • Diferencia Ejecutado vs Semanal: {ejecutado_mean - semanal_mean:.2f} MW ({((ejecutado_mean - semanal_mean)/semanal_mean*100):.2f}%)")
    
    # Análisis por hora del día
    df_final['HORA'] = df_final['FECHA'].dt.hour
    hourly_stats = df_final.groupby('HORA')['EJECUTADO'].agg(['mean', 'min', 'max', 'std']).round(2)
    
    print(f"\n🕐 ANÁLISIS POR HORA DEL DÍA:")
    print("   Hora | Promedio | Mínimo | Máximo | Desv.Est")
    print("   -----|----------|--------|--------|----------")
    for hora in hourly_stats.index:
        stats = hourly_stats.loc[hora]
        print(f"   {hora:2d}:00 | {stats['mean']:8.2f} | {stats['min']:6.2f} | {stats['max']:6.2f} | {stats['std']:8.2f}")
    
    # Análisis por día de la semana
    df_final['DIA_SEMANA'] = df_final['FECHA'].dt.day_name()
    df_final['DIA_NUM'] = df_final['FECHA'].dt.dayofweek
    daily_stats = df_final.groupby(['DIA_NUM', 'DIA_SEMANA'])['EJECUTADO'].mean().round(2)
    
    print(f"\n📅 ANÁLISIS POR DÍA DE LA SEMANA:")
    dias = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
    for i, dia in enumerate(dias):
        if i in daily_stats.index.get_level_values(0):
            valor = daily_stats.loc[i].iloc[0]  # Obtener el primer valor de la serie
            print(f"   • {dia}: {valor:.2f} MW")
    
    # Identificar picos y valles
    max_demanda = df_final.loc[df_final['EJECUTADO'].idxmax()]
    min_demanda = df_final.loc[df_final['EJECUTADO'].idxmin()]
    
    print(f"\n⚡ PUNTOS EXTREMOS:")
    print(f"   • PICO MÁXIMO: {max_demanda['EJECUTADO']:.2f} MW el {max_demanda['FECHA'].strftime('%d/%m/%Y %H:%M')}")
    print(f"   • VALLE MÍNIMO: {min_demanda['EJECUTADO']:.2f} MW el {min_demanda['FECHA'].strftime('%d/%m/%Y %H:%M')}")
    
    # Calcular factor de carga
    factor_carga = df_final['EJECUTADO'].mean() / df_final['EJECUTADO'].max() * 100
    print(f"   • Factor de carga: {factor_carga:.2f}%")
    
    return df_final

if __name__ == "__main__":
    df = analyze_demanda_data("DemandaCOES.csv")
    
    # Guardar datos limpios
    df.to_csv("DemandaCOES_limpio.csv", index=False)
    print(f"\n✅ Datos limpios guardados en: DemandaCOES_limpio.csv")
