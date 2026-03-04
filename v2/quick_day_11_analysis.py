import pandas as pd
import numpy as np
from datetime import datetime
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def quick_day_11_analysis():
    """Análisis rápido del día 11"""
    print("🔍 ANÁLISIS RÁPIDO DEL DÍA 11")
    print("=" * 50)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    
    # Datos de julio
    july_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"📊 Datos de julio: {len(july_data)} registros")
    
    # Análisis del día 11
    day_11_data = july_data[july_data['FECHA_DATE'] == datetime(2025, 7, 11).date()]
    day_25_data = july_data[july_data['FECHA_DATE'] == datetime(2025, 7, 25).date()]
    
    print(f"\n📅 COMPARACIÓN DÍA 11 vs DÍA 25:")
    print(f"   DÍA 11:")
    print(f"      • PROG_DIARIA promedio: {day_11_data['PROG_DIARIA'].mean():.2f} MW")
    print(f"      • PROG_SEMANAL promedio: {day_11_data['PROG_SEMANAL'].mean():.2f} MW")
    print(f"      • EJECUTADO promedio: {day_11_data['EJECUTADO'].mean():.2f} MW")
    print(f"      • EJECUTADO máximo: {day_11_data['EJECUTADO'].max():.2f} MW")
    
    print(f"   DÍA 25:")
    print(f"      • PROG_DIARIA promedio: {day_25_data['PROG_DIARIA'].mean():.2f} MW")
    print(f"      • PROG_SEMANAL promedio: {day_25_data['PROG_SEMANAL'].mean():.2f} MW")
    print(f"      • EJECUTADO promedio: {day_25_data['EJECUTADO'].mean():.2f} MW")
    print(f"      • EJECUTADO máximo: {day_25_data['EJECUTADO'].max():.2f} MW")
    
    # Top 10 días por programación diaria
    daily_prog_diaria = july_data.groupby('FECHA_DATE')['PROG_DIARIA'].max().sort_values(ascending=False)
    print(f"\n🔥 TOP 10 DÍAS POR PROGRAMACIÓN DIARIA:")
    for i, (date, value) in enumerate(daily_prog_diaria.head(10).items(), 1):
        day_num = date.day
        print(f"   {i:2d}. Día {day_num:2d}: {value:.2f} MW")
    
    # Top 10 días por demanda ejecutada
    daily_ejecutado = july_data.groupby('FECHA_DATE')['EJECUTADO'].max().sort_values(ascending=False)
    print(f"\n🔥 TOP 10 DÍAS POR DEMANDA EJECUTADA:")
    for i, (date, value) in enumerate(daily_ejecutado.head(10).items(), 1):
        day_num = date.day
        print(f"   {i:2d}. Día {day_num:2d}: {value:.2f} MW")
    
    # Análisis de correlación
    corr_prog_diaria = july_data['PROG_DIARIA'].corr(july_data['EJECUTADO'])
    corr_prog_semanal = july_data['PROG_SEMANAL'].corr(july_data['EJECUTADO'])
    
    print(f"\n📈 CORRELACIONES:")
    print(f"   • PROG_DIARIA vs EJECUTADO: {corr_prog_diaria:.4f}")
    print(f"   • PROG_SEMANAL vs EJECUTADO: {corr_prog_semanal:.4f}")
    
    # Día de la semana
    print(f"\n📅 DÍAS DE LA SEMANA:")
    print(f"   • Día 11 es: {day_11_data['DIA_SEMANA'].iloc[0]}")
    print(f"   • Día 25 es: {day_25_data['DIA_SEMANA'].iloc[0]}")
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")

if __name__ == "__main__":
    quick_day_11_analysis()


