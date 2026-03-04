import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def compare_programming_accuracy():
    """
    Compara la precisión de programación diaria, semanal y promedio
    """
    print("🔍 COMPARACIÓN DE PRECISIÓN DE PROGRAMACIONES")
    print("=" * 55)
    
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
            # Calcular promedio entre programación diaria y semanal
            evening_data['PROG_PROMEDIO'] = (evening_data['PROG_DIARIA'] + evening_data['PROG_SEMANAL']) / 2
            
            # Calcular métricas para cada tipo de programación
            mae_diaria = mean_absolute_error(evening_data['EJECUTADO'], evening_data['PROG_DIARIA'])
            mae_semanal = mean_absolute_error(evening_data['EJECUTADO'], evening_data['PROG_SEMANAL'])
            mae_promedio = mean_absolute_error(evening_data['EJECUTADO'], evening_data['PROG_PROMEDIO'])
            
            rmse_diaria = np.sqrt(mean_squared_error(evening_data['EJECUTADO'], evening_data['PROG_DIARIA']))
            rmse_semanal = np.sqrt(mean_squared_error(evening_data['EJECUTADO'], evening_data['PROG_SEMANAL']))
            rmse_promedio = np.sqrt(mean_squared_error(evening_data['EJECUTADO'], evening_data['PROG_PROMEDIO']))
            
            r2_diaria = r2_score(evening_data['EJECUTADO'], evening_data['PROG_DIARIA'])
            r2_semanal = r2_score(evening_data['EJECUTADO'], evening_data['PROG_SEMANAL'])
            r2_promedio = r2_score(evening_data['EJECUTADO'], evening_data['PROG_PROMEDIO'])
            
            print(f"\n📊 MÉTRICAS DE PRECISIÓN (HORARIO VESPERTINO):")
            print("=" * 60)
            print(f"{'Métrica':<15} {'Diaria':<12} {'Semanal':<12} {'Promedio':<12} {'Mejor':<10}")
            print("-" * 60)
            print(f"{'MAE (MW)':<15} {mae_diaria:<12.2f} {mae_semanal:<12.2f} {mae_promedio:<12.2f} {min(mae_diaria, mae_semanal, mae_promedio):<10.2f}")
            print(f"{'RMSE (MW)':<15} {rmse_diaria:<12.2f} {rmse_semanal:<12.2f} {rmse_promedio:<12.2f} {min(rmse_diaria, rmse_semanal, rmse_promedio):<10.2f}")
            print(f"{'R²':<15} {r2_diaria:<12.4f} {r2_semanal:<12.4f} {r2_promedio:<12.4f} {max(r2_diaria, r2_semanal, r2_promedio):<10.4f}")
            
            # Determinar cuál es mejor
            if mae_diaria == min(mae_diaria, mae_semanal, mae_promedio):
                mejor_mae = "Diaria"
            elif mae_semanal == min(mae_diaria, mae_semanal, mae_promedio):
                mejor_mae = "Semanal"
            else:
                mejor_mae = "Promedio"
            
            if r2_diaria == max(r2_diaria, r2_semanal, r2_promedio):
                mejor_r2 = "Diaria"
            elif r2_semanal == max(r2_diaria, r2_semanal, r2_promedio):
                mejor_r2 = "Semanal"
            else:
                mejor_r2 = "Promedio"
            
            print(f"\n🏆 RESUMEN:")
            print(f"   • Mejor MAE: {mejor_mae}")
            print(f"   • Mejor R²: {mejor_r2}")
            
            # Análisis específico del día 25
            print(f"\n🎯 ANÁLISIS ESPECÍFICO DEL DÍA 25:")
            july_25_data = evening_data[evening_data['FECHA_DATE'] == datetime(2025, 7, 25).date()]
            
            if len(july_25_data) > 0:
                print("   Hora | EJECUTADO | PROG_DIARIA | PROG_SEMANAL | PROG_PROMEDIO | Error Diaria | Error Semanal | Error Promedio")
                print("   -----|-----------|-------------|--------------|---------------|--------------|---------------|----------------")
                
                for _, row in july_25_data.iterrows():
                    hora = int(row['HORA'])
                    minuto = int(row['MINUTO'])
                    ejecutado = row['EJECUTADO']
                    prog_diaria = row['PROG_DIARIA']
                    prog_semanal = row['PROG_SEMANAL']
                    prog_promedio = row['PROG_PROMEDIO']
                    
                    error_diaria = abs(ejecutado - prog_diaria)
                    error_semanal = abs(ejecutado - prog_semanal)
                    error_promedio = abs(ejecutado - prog_promedio)
                    
                    print(f"   {hora:02d}:{minuto:02d} | {ejecutado:8.2f} | {prog_diaria:8.2f} | {prog_semanal:8.2f} | {prog_promedio:8.2f} | {error_diaria:8.2f} | {error_semanal:8.2f} | {error_promedio:8.2f}")
                
                # Encontrar el máximo del día 25
                max_idx = july_25_data['EJECUTADO'].idxmax()
                max_row = july_25_data.loc[max_idx]
                
                print(f"\n🏆 MÁXIMO DEL DÍA 25:")
                print(f"   • Hora: {int(max_row['HORA']):02d}:{int(max_row['MINUTO']):02d}")
                print(f"   • EJECUTADO: {max_row['EJECUTADO']:.2f} MW")
                print(f"   • PROG_DIARIA: {max_row['PROG_DIARIA']:.2f} MW")
                print(f"   • PROG_SEMANAL: {max_row['PROG_SEMANAL']:.2f} MW")
                print(f"   • PROG_PROMEDIO: {max_row['PROG_PROMEDIO']:.2f} MW")
                
                error_diaria_max = abs(max_row['EJECUTADO'] - max_row['PROG_DIARIA'])
                error_semanal_max = abs(max_row['EJECUTADO'] - max_row['PROG_SEMANAL'])
                error_promedio_max = abs(max_row['EJECUTADO'] - max_row['PROG_PROMEDIO'])
                
                print(f"\n📊 ERRORES EN EL MÁXIMO:")
                print(f"   • Error Diaria: {error_diaria_max:.2f} MW")
                print(f"   • Error Semanal: {error_semanal_max:.2f} MW")
                print(f"   • Error Promedio: {error_promedio_max:.2f} MW")
                
                if error_diaria_max == min(error_diaria_max, error_semanal_max, error_promedio_max):
                    mejor_max = "Diaria"
                elif error_semanal_max == min(error_diaria_max, error_semanal_max, error_promedio_max):
                    mejor_max = "Semanal"
                else:
                    mejor_max = "Promedio"
                
                print(f"   • Mejor aproximación: {mejor_max}")
            
            # Análisis por día del mes
            print(f"\n📅 ANÁLISIS POR DÍA DEL MES:")
            daily_stats = evening_data.groupby(evening_data['FECHA_DATE']).agg({
                'EJECUTADO': 'max',
                'PROG_DIARIA': 'max',
                'PROG_SEMANAL': 'max',
                'PROG_PROMEDIO': 'max'
            })
            
            daily_stats['ERROR_DIARIA'] = abs(daily_stats['EJECUTADO'] - daily_stats['PROG_DIARIA'])
            daily_stats['ERROR_SEMANAL'] = abs(daily_stats['EJECUTADO'] - daily_stats['PROG_SEMANAL'])
            daily_stats['ERROR_PROMEDIO'] = abs(daily_stats['EJECUTADO'] - daily_stats['PROG_PROMEDIO'])
            
            print("   Día | EJECUTADO | PROG_DIARIA | PROG_SEMANAL | PROG_PROMEDIO | Error Diaria | Error Semanal | Error Promedio")
            print("   ----|-----------|-------------|--------------|---------------|--------------|---------------|----------------")
            
            for date, row in daily_stats.iterrows():
                dia = date.day
                ejecutado = row['EJECUTADO']
                prog_diaria = row['PROG_DIARIA']
                prog_semanal = row['PROG_SEMANAL']
                prog_promedio = row['PROG_PROMEDIO']
                error_diaria = row['ERROR_DIARIA']
                error_semanal = row['ERROR_SEMANAL']
                error_promedio = row['ERROR_PROMEDIO']
                
                print(f"   {dia:2d}  | {ejecutado:8.2f} | {prog_diaria:8.2f} | {prog_semanal:8.2f} | {prog_promedio:8.2f} | {error_diaria:8.2f} | {error_semanal:8.2f} | {error_promedio:8.2f}")
            
            # Estadísticas generales por día
            print(f"\n📊 ESTADÍSTICAS GENERALES POR DÍA:")
            print(f"   • MAE Diaria promedio: {daily_stats['ERROR_DIARIA'].mean():.2f} MW")
            print(f"   • MAE Semanal promedio: {daily_stats['ERROR_SEMANAL'].mean():.2f} MW")
            print(f"   • MAE Promedio promedio: {daily_stats['ERROR_PROMEDIO'].mean():.2f} MW")
            
            mejor_mae_diario = "Diaria" if daily_stats['ERROR_DIARIA'].mean() == min(daily_stats['ERROR_DIARIA'].mean(), daily_stats['ERROR_SEMANAL'].mean(), daily_stats['ERROR_PROMEDIO'].mean()) else "Semanal" if daily_stats['ERROR_SEMANAL'].mean() == min(daily_stats['ERROR_DIARIA'].mean(), daily_stats['ERROR_SEMANAL'].mean(), daily_stats['ERROR_PROMEDIO'].mean()) else "Promedio"
            
            print(f"   • Mejor aproximación diaria: {mejor_mae_diario}")
            
        else:
            print("❌ No hay datos vespertinos para julio 2025")
    else:
        print("❌ No hay datos para julio 2025")

if __name__ == "__main__":
    print("🚀 ANÁLISIS DE PRECISIÓN DE PROGRAMACIONES")
    print("=" * 50)
    print("Comparando programación diaria, semanal y promedio")
    print()
    
    compare_programming_accuracy()
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 30)
    print("✅ Precisión de programaciones evaluada")
    print("✅ Promedio calculado y comparado")
    print("✅ Análisis específico del día 25 realizado")

