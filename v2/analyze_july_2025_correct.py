import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def analyze_july_2025_evening_maximum():
    """
    Analiza correctamente el máximo vespertino de julio 2025
    """
    print("🔍 ANÁLISIS CORRECTO DEL MÁXIMO VESPERTINO DE JULIO 2025")
    print("=" * 55)
    
    # Crear pipeline
    pipeline = DynamicDatasetPipeline()
    
    # Obtener datos de julio 2025 (no 2023!)
    july_data = pipeline.df[pipeline.df['FECHA'].dt.month == 7]
    july_data = july_data[july_data['FECHA'].dt.year == 2025]
    
    print(f"📊 Datos de julio 2025: {len(july_data)} registros")
    
    if len(july_data) > 0:
        # Filtrar solo horario vespertino (18:00-23:00)
        evening_data = july_data[(july_data['HORA'] >= 18) & (july_data['HORA'] <= 23)]
        
        print(f"📊 Datos vespertinos (18:00-23:00): {len(evening_data)} registros")
        
        if len(evening_data) > 0:
            # Encontrar el máximo real en horario vespertino
            max_real_idx = evening_data['EJECUTADO'].idxmax()
            max_real_row = evening_data.loc[max_real_idx]
            
            print(f"\n🏆 MÁXIMO REAL EN HORARIO VESPERTINO (18:00-23:00) - JULIO 2025:")
            print(f"   • Fecha: {max_real_row['FECHA'].date()}")
            print(f"   • Hora: {int(max_real_row['HORA']):02d}:{int(max_real_row['MINUTO']):02d}")
            print(f"   • Valor: {max_real_row['EJECUTADO']:.2f} MW")
            
            # Top 10 máximos reales en horario vespertino
            top_10_real = evening_data.nlargest(10, 'EJECUTADO')
            print(f"\n🔥 TOP 10 MÁXIMOS REALES EN HORARIO VESPERTINO:")
            for i, (_, row) in enumerate(top_10_real.iterrows(), 1):
                print(f"   {i:2d}. {row['FECHA'].date()} a las {int(row['HORA']):02d}:{int(row['MINUTO']):02d}: {row['EJECUTADO']:.2f} MW")
            
            # Análisis por día - encontrar el máximo de cada día en horario vespertino
            print(f"\n📅 MÁXIMO VESPERTINO POR DÍA DE JULIO 2025:")
            daily_maxes = evening_data.groupby(evening_data['FECHA'].dt.date).agg({
                'EJECUTADO': 'max'
            })
            
            # Para cada día, encontrar la hora exacta del máximo
            daily_details = []
            for date in daily_maxes.index:
                day_data = evening_data[evening_data['FECHA'].dt.date == date]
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
            
            # Verificar específicamente el día 25
            july_25_data = evening_data[evening_data['FECHA'].dt.date == datetime(2025, 7, 25).date()]
            if len(july_25_data) > 0:
                july_25_max = july_25_data['EJECUTADO'].max()
                july_25_max_idx = july_25_data['EJECUTADO'].idxmax()
                july_25_max_row = july_25_data.loc[july_25_max_idx]
                
                print(f"\n🎯 ANÁLISIS ESPECÍFICO DEL 25 DE JULIO 2025:")
                print(f"   • Máximo vespertino: {july_25_max:.2f} MW")
                print(f"   • Hora: {int(july_25_max_row['HORA']):02d}:{int(july_25_max_row['MINUTO']):02d}")
                
                # Verificar si es el máximo del mes
                if july_25_max == max_real_row['EJECUTADO']:
                    print(f"   ✅ CONFIRMADO: El 25 de julio SÍ es el máximo del mes")
                    print(f"   ✅ COINCIDE CON EL REPORTE DE COES")
                else:
                    print(f"   ❌ El 25 de julio NO es el máximo del mes")
                    print(f"   📊 Diferencia con el máximo real: {max_real_row['EJECUTADO'] - july_25_max:.2f} MW")
                    print(f"   📊 Posición del día 25: #{[i for i, d in enumerate(daily_details_sorted, 1) if d['date'].day == 25][0]}")
            else:
                print(f"\n❌ No hay datos para el 25 de julio 2025")
            
            return max_real_row, daily_details_sorted
        else:
            print("❌ No hay datos vespertinos para julio 2025")
            return None, None
    else:
        print("❌ No hay datos para julio 2025")
        return None, None

def check_data_availability():
    """
    Verifica qué datos están disponibles
    """
    print("🔍 VERIFICACIÓN DE DATOS DISPONIBLES")
    print("=" * 35)
    
    pipeline = DynamicDatasetPipeline()
    
    # Verificar años disponibles
    years = pipeline.df['FECHA'].dt.year.unique()
    print(f"📊 Años disponibles: {sorted(years)}")
    
    # Verificar meses disponibles para 2025
    if 2025 in years:
        data_2025 = pipeline.df[pipeline.df['FECHA'].dt.year == 2025]
        months_2025 = data_2025['FECHA'].dt.month.unique()
        print(f"📊 Meses disponibles en 2025: {sorted(months_2025)}")
        
        # Verificar julio 2025 específicamente
        july_2025 = data_2025[data_2025['FECHA'].dt.month == 7]
        print(f"📊 Registros de julio 2025: {len(july_2025)}")
        
        if len(july_2025) > 0:
            print(f"📊 Rango de fechas en julio 2025:")
            print(f"   • Desde: {july_2025['FECHA'].min()}")
            print(f"   • Hasta: {july_2025['FECHA'].max()}")
            
            # Verificar si hay datos del 25 de julio
            july_25 = july_2025[july_2025['FECHA'].dt.date == datetime(2025, 7, 25).date()]
            print(f"📊 Registros del 25 de julio 2025: {len(july_25)}")
            
            if len(july_25) > 0:
                evening_25 = july_25[(july_25['HORA'] >= 18) & (july_25['HORA'] <= 23)]
                print(f"📊 Registros vespertinos del 25 de julio: {len(evening_25)}")
                
                if len(evening_25) > 0:
                    max_25 = evening_25['EJECUTADO'].max()
                    max_25_idx = evening_25['EJECUTADO'].idxmax()
                    max_25_row = evening_25.loc[max_25_idx]
                    print(f"📊 Máximo vespertino del 25 de julio: {max_25:.2f} MW a las {int(max_25_row['HORA']):02d}:{int(max_25_row['MINUTO']):02d}")
        else:
            print("❌ No hay datos de julio 2025")
    else:
        print("❌ No hay datos de 2025")

if __name__ == "__main__":
    print("🚀 ANÁLISIS CORRECTO DEL MÁXIMO VESPERTINO DE JULIO 2025")
    print("=" * 60)
    print("Verificando el verdadero máximo en horario 18:00-23:00 para 2025")
    print()
    
    # Verificar datos disponibles
    check_data_availability()
    
    print("\n" + "="*60)
    
    # Análisis correcto para 2025
    max_real, daily_maxes = analyze_july_2025_evening_maximum()
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 30)
    print("✅ Máximo vespertino real de julio 2025 identificado")
    print("✅ Verificación con reporte de COES realizada")
