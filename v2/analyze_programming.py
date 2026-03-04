import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

def analyze_programming_structure():
    """
    Analiza la estructura de las programaciones diarias y semanales
    """
    df = pd.read_csv("DemandaCOES_limpio.csv")
    df['FECHA'] = pd.to_datetime(df['FECHA'])
    
    print("=== ANÁLISIS DE ESTRUCTURA DE PROGRAMACIONES ===\n")
    
    # Analizar programación diaria
    print("📊 PROGRAMACIÓN DIARIA:")
    daily_prog = df.groupby(df['FECHA'].dt.date)['PROG_DIARIA'].first()
    print(f"   • Total de días con programación: {len(daily_prog)}")
    print(f"   • Valores únicos por día: {daily_prog.nunique()}")
    print(f"   • Ejemplo de valores por día:")
    for i, (fecha, valor) in enumerate(daily_prog.head(5).items()):
        print(f"     - {fecha}: {valor:.2f} MW")
    
    # Verificar si la programación diaria es constante durante el día
    print(f"\n🔍 VERIFICACIÓN DE CONSTANCIA DIARIA:")
    sample_days = df['FECHA'].dt.date.unique()[:3]
    for fecha in sample_days:
        day_data = df[df['FECHA'].dt.date == fecha]
        unique_daily_prog = day_data['PROG_DIARIA'].nunique()
        print(f"   • {fecha}: {unique_daily_prog} valores únicos de programación diaria")
        if unique_daily_prog == 1:
            print(f"     ✓ Constante: {day_data['PROG_DIARIA'].iloc[0]:.2f} MW")
        else:
            print(f"     ⚠ Variación: {day_data['PROG_DIARIA'].min():.2f} - {day_data['PROG_DIARIA'].max():.2f} MW")
    
    # Analizar programación semanal
    print(f"\n📊 PROGRAMACIÓN SEMANAL:")
    weekly_prog = df.groupby(df['FECHA'].dt.date)['PROG_SEMANAL'].first()
    print(f"   • Total de días con programación: {len(weekly_prog)}")
    print(f"   • Valores únicos por día: {weekly_prog.nunique()}")
    
    # Verificar si la programación semanal es constante durante el día
    print(f"\n🔍 VERIFICACIÓN DE CONSTANCIA SEMANAL:")
    for fecha in sample_days:
        day_data = df[df['FECHA'].dt.date == fecha]
        unique_weekly_prog = day_data['PROG_SEMANAL'].nunique()
        print(f"   • {fecha}: {unique_weekly_prog} valores únicos de programación semanal")
        if unique_weekly_prog == 1:
            print(f"     ✓ Constante: {day_data['PROG_SEMANAL'].iloc[0]:.2f} MW")
        else:
            print(f"     ⚠ Variación: {day_data['PROG_SEMANAL'].min():.2f} - {day_data['PROG_SEMANAL'].max():.2f} MW")
    
    # Analizar patrones temporales de programaciones
    print(f"\n📈 ANÁLISIS TEMPORAL DE PROGRAMACIONES:")
    
    # Programación diaria por día de la semana
    df['DIA_SEMANA'] = df['FECHA'].dt.day_name()
    df['DIA_NUM'] = df['FECHA'].dt.dayofweek
    daily_prog_by_weekday = df.groupby(['DIA_NUM', 'DIA_SEMANA'])['PROG_DIARIA'].mean()
    
    print("   Programación Diaria promedio por día de la semana:")
    dias = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
    for i, dia in enumerate(dias):
        if i in daily_prog_by_weekday.index.get_level_values(0):
            valor = daily_prog_by_weekday.loc[i].iloc[0]
            print(f"     • {dia}: {valor:.2f} MW")
    
    # Programación semanal por día de la semana
    weekly_prog_by_weekday = df.groupby(['DIA_NUM', 'DIA_SEMANA'])['PROG_SEMANAL'].mean()
    
    print("   Programación Semanal promedio por día de la semana:")
    for i, dia in enumerate(dias):
        if i in weekly_prog_by_weekday.index.get_level_values(0):
            valor = weekly_prog_by_weekday.loc[i].iloc[0]
            print(f"     • {dia}: {valor:.2f} MW")
    
    # Analizar diferencias entre programaciones
    print(f"\n📊 COMPARACIÓN DE PROGRAMACIONES:")
    df['DIF_PROG'] = df['PROG_DIARIA'] - df['PROG_SEMANAL']
    print(f"   • Diferencia promedio (Diaria - Semanal): {df['DIF_PROG'].mean():.2f} MW")
    print(f"   • Desviación estándar: {df['DIF_PROG'].std():.2f} MW")
    print(f"   • Rango: {df['DIF_PROG'].min():.2f} a {df['DIF_PROG'].max():.2f} MW")
    
    return df

if __name__ == "__main__":
    df = analyze_programming_structure()
