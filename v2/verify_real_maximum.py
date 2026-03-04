import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def verify_real_maximum():
    """
    Verificar cuál es realmente el máximo del mes
    """
    print("🔍 VERIFICACIÓN DEL MÁXIMO REAL DEL MES")
    print("=" * 50)
    
    pipeline = DynamicDatasetPipeline()
    
    # Obtener datos de julio 2025
    july_data = pipeline.df[
        (pipeline.df['FECHA'].dt.month == 7) & 
        (pipeline.df['FECHA'].dt.year == 2025)
    ].copy()
    
    print(f"📊 Datos de julio 2025: {len(july_data)} registros")
    
    if len(july_data) > 0:
        # Filtrar solo horario vespertino (18:00-23:00)
        evening_data = july_data[(july_data['HORA'] >= 18) & (july_data['HORA'] <= 23)]
        
        print(f"📊 Datos vespertinos: {len(evening_data)} registros")
        
        if len(evening_data) > 0:
            # Encontrar el máximo real
            max_real_idx = evening_data['EJECUTADO'].idxmax()
            max_real_row = evening_data.loc[max_real_idx]
            
            print(f"\n🏆 MÁXIMO REAL DE JULIO 2025:")
            print(f"   • Fecha: {max_real_row['FECHA'].date()}")
            print(f"   • Hora: {int(max_real_row['HORA']):02d}:{int(max_real_row['MINUTO']):02d}")
            print(f"   • EJECUTADO: {max_real_row['EJECUTADO']:.2f} MW")
            print(f"   • PROG_DIARIA: {max_real_row['PROG_DIARIA']:.2f} MW")
            print(f"   • PROG_SEMANAL: {max_real_row['PROG_SEMANAL']:.2f} MW")
            
            # Top 10 máximos reales
            top_10_real = evening_data.nlargest(10, 'EJECUTADO')
            print(f"\n🔥 TOP 10 MÁXIMOS REALES:")
            for i, (_, row) in enumerate(top_10_real.iterrows(), 1):
                print(f"   {i:2d}. {row['FECHA'].date()} a las {int(row['HORA']):02d}:{int(row['MINUTO']):02d}: {row['EJECUTADO']:.2f} MW")
            
            # Verificar específicamente el día 25
            july_25_data = evening_data[evening_data['FECHA_DATE'] == datetime(2025, 7, 25).date()]
            if len(july_25_data) > 0:
                july_25_max = july_25_data['EJECUTADO'].max()
                july_25_max_idx = july_25_data['EJECUTADO'].idxmax()
                july_25_max_row = july_25_data.loc[july_25_max_idx]
                
                print(f"\n🎯 ANÁLISIS ESPECÍFICO DEL DÍA 25:")
                print(f"   • Máximo vespertino: {july_25_max:.2f} MW")
                print(f"   • Hora: {int(july_25_max_row['HORA']):02d}:{int(july_25_max_row['MINUTO']):02d}")
                print(f"   • PROG_DIARIA: {july_25_max_row['PROG_DIARIA']:.2f} MW")
                print(f"   • PROG_SEMANAL: {july_25_max_row['PROG_SEMANAL']:.2f} MW")
                
                # Verificar si es el máximo del mes
                if july_25_max == max_real_row['EJECUTADO']:
                    print(f"   ✅ CONFIRMADO: El día 25 SÍ es el máximo del mes")
                else:
                    print(f"   ❌ El día 25 NO es el máximo del mes")
                    print(f"   📊 Diferencia con el máximo real: {max_real_row['EJECUTADO'] - july_25_max:.2f} MW")
                    
                    # Encontrar la posición del día 25 en el ranking
                    july_25_rank = (evening_data['EJECUTADO'] > july_25_max).sum() + 1
                    print(f"   📊 Posición del día 25: #{july_25_rank}")
            
            # Verificar específicamente el día 21
            july_21_data = evening_data[evening_data['FECHA_DATE'] == datetime(2025, 7, 21).date()]
            if len(july_21_data) > 0:
                july_21_max = july_21_data['EJECUTADO'].max()
                july_21_max_idx = july_21_data['EJECUTADO'].idxmax()
                july_21_max_row = july_21_data.loc[july_21_max_idx]
                
                print(f"\n🎯 ANÁLISIS ESPECÍFICO DEL DÍA 21:")
                print(f"   • Máximo vespertino: {july_21_max:.2f} MW")
                print(f"   • Hora: {int(july_21_max_row['HORA']):02d}:{int(july_21_max_row['MINUTO']):02d}")
                print(f"   • PROG_DIARIA: {july_21_max_row['PROG_DIARIA']:.2f} MW")
                print(f"   • PROG_SEMANAL: {july_21_max_row['PROG_SEMANAL']:.2f} MW")
                
                # Comparar día 21 vs día 25
                if july_21_max > july_25_max:
                    print(f"   ✅ El día 21 SÍ es mayor que el día 25")
                    print(f"   📊 Diferencia: {july_21_max - july_25_max:.2f} MW")
                else:
                    print(f"   ❌ El día 21 NO es mayor que el día 25")
                    print(f"   📊 Diferencia: {july_25_max - july_21_max:.2f} MW")
            
            # Análisis por día del mes
            print(f"\n📅 MÁXIMO VESPERTINO POR DÍA DE JULIO:")
            daily_maxes = evening_data.groupby(evening_data['FECHA_DATE']).agg({
                'EJECUTADO': 'max'
            })
            
            # Para cada día, encontrar la hora exacta del máximo
            daily_details = []
            for date in daily_maxes.index:
                day_data = evening_data[evening_data['FECHA_DATE'] == date]
                max_idx = day_data['EJECUTADO'].idxmax()
                max_row = day_data.loc[max_idx]
                daily_details.append({
                    'date': date,
                    'max_value': max_row['EJECUTADO'],
                    'hour': max_row['HORA'],
                    'minute': max_row['MINUTO']
                })
            
            # Ordenar por demanda máxima
            daily_details_sorted = sorted(daily_details, key=lambda x: x['max_value'], reverse=True)
            
            print("   Día  | Máximo Vespertino | Hora")
            print("   -----|-------------------|------")
            for i, day_info in enumerate(daily_details_sorted[:10], 1):
                print(f"   {day_info['date'].day:2d}   | {day_info['max_value']:8.2f} MW      | {int(day_info['hour']):02d}:{int(day_info['minute']):02d}")
            
        else:
            print("❌ No hay datos vespertinos para julio 2025")
    else:
        print("❌ No hay datos para julio 2025")

if __name__ == "__main__":
    print("🚀 VERIFICACIÓN DEL MÁXIMO REAL")
    print("=" * 40)
    
    verify_real_maximum()
    
    print(f"\n🎉 VERIFICACIÓN COMPLETADA")
    print("=" * 30)


