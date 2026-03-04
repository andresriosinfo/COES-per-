import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from efficient_hybrid_predictor import EfficientHybridPredictor
import matplotlib.pyplot as plt
import seaborn as sns

def test_july_predictions():
    """
    Prueba el modelo para predecir diariamente en julio y encontrar el máximo
    """
    print("🌞 PRUEBA DE PREDICCIÓN DIARIA EN JULIO")
    print("=" * 50)
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
    # Definir julio 2023
    july_start = datetime(2023, 7, 1).date()
    july_end = datetime(2023, 7, 31).date()
    
    print(f"📅 Analizando período: {july_start} - {july_end}")
    
    # Almacenar resultados
    daily_results = []
    daily_maxes = []
    
    # Procesar cada día de julio
    current_date = july_start
    while current_date <= july_end:
        print(f"\n🔍 Procesando día: {current_date}")
        
        # Predecir demanda para el día
        predictions = model.predict_daily_demand_simple(current_date)
        
        if predictions is not None:
            # Calcular máximo del día
            daily_values = [pred['prediccion_final'] for pred in predictions.values()]
            daily_max = max(daily_values)
            
            # Calcular máximo vespertino (18:00-23:00)
            evening_values = [pred['prediccion_final'] for hora, pred in predictions.items() if 18 <= hora <= 23]
            evening_max = max(evening_values) if evening_values else None
            
            # Evaluar predicción
            metrics = model.evaluate_prediction(current_date, predictions)
            
            # Obtener valores reales para comparación
            real_data = pipeline.df[pipeline.df['FECHA_DATE'] == current_date]
            real_daily_max = real_data['EJECUTADO'].max() if len(real_data) > 0 else None
            
            real_evening_data = real_data[(real_data['HORA'] >= 18) & (real_data['HORA'] <= 23)]
            real_evening_max = real_evening_data['EJECUTADO'].max() if len(real_evening_data) > 0 else None
            
            # Almacenar resultados
            day_result = {
                'date': current_date,
                'day_of_week': current_date.weekday(),
                'day_name': current_date.strftime('%A'),
                'predicted_daily_max': daily_max,
                'predicted_evening_max': evening_max,
                'real_daily_max': real_daily_max,
                'real_evening_max': real_evening_max,
                'daily_max_error': abs(daily_max - real_daily_max) if real_daily_max else None,
                'evening_max_error': abs(evening_max - real_evening_max) if evening_max and real_evening_max else None,
                'mae': metrics['mae_pred'] if metrics else None,
                'r2': metrics['r2_pred'] if metrics else None
            }
            
            daily_results.append(day_result)
            daily_maxes.append(daily_max)
            
            print(f"   📊 Máximo diario predicho: {daily_max:.2f} MW")
            print(f"   🌅 Máximo vespertino predicho: {evening_max:.2f} MW" if evening_max else "   🌅 Sin datos vespertinos")
            if real_daily_max:
                print(f"   📈 Máximo real: {real_daily_max:.2f} MW")
                print(f"   ❌ Error máximo diario: {day_result['daily_max_error']:.2f} MW")
            if metrics:
                print(f"   📊 MAE: {metrics['mae_pred']:.2f} MW, R²: {metrics['r2_pred']:.4f}")
        
        current_date += timedelta(days=1)
    
    return daily_results, daily_maxes

def analyze_july_results(daily_results):
    """
    Analiza los resultados de julio
    """
    print(f"\n📈 ANÁLISIS DE RESULTADOS DE JULIO")
    print("=" * 40)
    
    if not daily_results:
        print("❌ No hay resultados para analizar")
        return
    
    # Convertir a DataFrame para análisis
    df_results = pd.DataFrame(daily_results)
    
    # Estadísticas generales
    print(f"📊 ESTADÍSTICAS GENERALES:")
    print(f"   • Días procesados: {len(df_results)}")
    print(f"   • Máximo predicho del mes: {df_results['predicted_daily_max'].max():.2f} MW")
    print(f"   • Mínimo predicho del mes: {df_results['predicted_daily_max'].min():.2f} MW")
    print(f"   • Promedio mensual: {df_results['predicted_daily_max'].mean():.2f} MW")
    
    # Análisis por día de la semana
    print(f"\n📅 ANÁLISIS POR DÍA DE LA SEMANA:")
    weekday_stats = df_results.groupby('day_name')['predicted_daily_max'].agg([
        'mean', 'max', 'min', 'count'
    ]).round(2)
    
    for day, stats in weekday_stats.iterrows():
        print(f"   • {day}: Promedio {stats['mean']:.2f} MW, Máximo {stats['max']:.2f} MW")
    
    # Encontrar el día con máximo predicho
    max_day_idx = df_results['predicted_daily_max'].idxmax()
    max_day = df_results.loc[max_day_idx]
    
    print(f"\n🏆 DÍA CON MÁXIMO PREDICHO:")
    print(f"   • Fecha: {max_day['date']} ({max_day['day_name']})")
    print(f"   • Máximo predicho: {max_day['predicted_daily_max']:.2f} MW")
    print(f"   • Máximo vespertino: {max_day['predicted_evening_max']:.2f} MW")
    
    if max_day['real_daily_max']:
        print(f"   • Máximo real: {max_day['real_daily_max']:.2f} MW")
        print(f"   • Error: {max_day['daily_max_error']:.2f} MW")
    
    # Análisis de errores
    valid_errors = df_results[df_results['daily_max_error'].notna()]
    if len(valid_errors) > 0:
        print(f"\n📊 ANÁLISIS DE ERRORES:")
        print(f"   • Error promedio: {valid_errors['daily_max_error'].mean():.2f} MW")
        print(f"   • Error máximo: {valid_errors['daily_max_error'].max():.2f} MW")
        print(f"   • Error mínimo: {valid_errors['daily_max_error'].min():.2f} MW")
        print(f"   • Desviación estándar: {valid_errors['daily_max_error'].std():.2f} MW")
    
    # Top 5 días con mayor demanda predicha
    print(f"\n🔥 TOP 5 DÍAS CON MAYOR DEMANDA PREDICHA:")
    top_5 = df_results.nlargest(5, 'predicted_daily_max')
    for i, (_, row) in enumerate(top_5.iterrows(), 1):
        print(f"   {i}. {row['date']} ({row['day_name']}): {row['predicted_daily_max']:.2f} MW")
    
    return df_results

def create_july_visualizations(daily_results):
    """
    Crea visualizaciones de los resultados de julio
    """
    print(f"\n📊 CREANDO VISUALIZACIONES DE JULIO...")
    
    df_results = pd.DataFrame(daily_results)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Análisis de Predicciones Diarias - Julio 2023', fontsize=16, fontweight='bold')
    
    # 1. Evolución diaria de la demanda máxima
    ax1 = axes[0, 0]
    ax1.plot(df_results['date'], df_results['predicted_daily_max'], marker='o', linewidth=2, markersize=4, label='Predicho')
    if 'real_daily_max' in df_results.columns:
        real_data = df_results[df_results['real_daily_max'].notna()]
        if len(real_data) > 0:
            ax1.plot(real_data['date'], real_data['real_daily_max'], marker='s', linewidth=2, markersize=4, label='Real', alpha=0.7)
    ax1.set_title('Evolución Diaria de la Demanda Máxima')
    ax1.set_xlabel('Fecha')
    ax1.set_ylabel('Demanda Máxima (MW)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Distribución por día de la semana
    ax2 = axes[0, 1]
    weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    weekday_data = df_results.groupby('day_name')['predicted_daily_max'].mean().reindex(weekday_order)
    ax2.bar(weekday_data.index, weekday_data.values, color='skyblue', alpha=0.7)
    ax2.set_title('Demanda Máxima Promedio por Día de la Semana')
    ax2.set_xlabel('Día de la Semana')
    ax2.set_ylabel('Demanda Máxima Promedio (MW)')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # 3. Comparación de errores
    ax3 = axes[1, 0]
    valid_errors = df_results[df_results['daily_max_error'].notna()]
    if len(valid_errors) > 0:
        ax3.hist(valid_errors['daily_max_error'], bins=10, color='lightcoral', alpha=0.7, edgecolor='black')
        ax3.axvline(valid_errors['daily_max_error'].mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Promedio: {valid_errors["daily_max_error"].mean():.2f} MW')
        ax3.set_title('Distribución de Errores de Predicción')
        ax3.set_xlabel('Error Absoluto (MW)')
        ax3.set_ylabel('Frecuencia')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. Máximo vespertino vs máximo diario
    ax4 = axes[1, 1]
    evening_data = df_results[df_results['predicted_evening_max'].notna()]
    if len(evening_data) > 0:
        ax4.scatter(evening_data['predicted_daily_max'], evening_data['predicted_evening_max'], 
                   alpha=0.6, s=50, color='green')
        ax4.plot([7000, 8000], [7000, 8000], 'r--', alpha=0.7, label='Línea perfecta')
        ax4.set_title('Máximo Vespertino vs Máximo Diario')
        ax4.set_xlabel('Máximo Diario Predicho (MW)')
        ax4.set_ylabel('Máximo Vespertino Predicho (MW)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('Analisis_Julio_Predicciones.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Visualización guardada en: Analisis_Julio_Predicciones.png")

def find_july_maximum_patterns(daily_results):
    """
    Encuentra patrones en los máximos de julio
    """
    print(f"\n🔍 ANÁLISIS DE PATRONES DE MÁXIMOS EN JULIO")
    print("=" * 45)
    
    df_results = pd.DataFrame(daily_results)
    
    # Análisis de tendencias
    print(f"📈 TENDENCIAS:")
    
    # Primera vs segunda quincena
    primera_quincena = df_results[df_results['date'].dt.day <= 15]
    segunda_quincena = df_results[df_results['date'].dt.day > 15]
    
    if len(primera_quincena) > 0 and len(segunda_quincena) > 0:
        print(f"   • Primera quincena promedio: {primera_quincena['predicted_daily_max'].mean():.2f} MW")
        print(f"   • Segunda quincena promedio: {segunda_quincena['predicted_daily_max'].mean():.2f} MW")
        print(f"   • Diferencia: {segunda_quincena['predicted_daily_max'].mean() - primera_quincena['predicted_daily_max'].mean():.2f} MW")
    
    # Análisis de días laborables vs fines de semana
    laborables = df_results[df_results['day_of_week'] < 5]
    fines_semana = df_results[df_results['day_of_week'] >= 5]
    
    if len(laborables) > 0 and len(fines_semana) > 0:
        print(f"   • Días laborables promedio: {laborables['predicted_daily_max'].mean():.2f} MW")
        print(f"   • Fines de semana promedio: {fines_semana['predicted_daily_max'].mean():.2f} MW")
        print(f"   • Diferencia: {laborables['predicted_daily_max'].mean() - fines_semana['predicted_daily_max'].mean():.2f} MW")
    
    # Identificar días con mayor variabilidad
    df_results['variabilidad'] = df_results['predicted_daily_max'].rolling(window=3, center=True).std()
    dias_variables = df_results.nlargest(3, 'variabilidad')
    
    print(f"\n📊 DÍAS CON MAYOR VARIABILIDAD:")
    for i, (_, row) in enumerate(dias_variables.iterrows(), 1):
        print(f"   {i}. {row['date']} ({row['day_name']}): {row['predicted_daily_max']:.2f} MW")

def main():
    """
    Función principal para ejecutar la prueba de julio
    """
    print("🌞 INICIANDO PRUEBA DE PREDICCIÓN DIARIA EN JULIO")
    print("=" * 60)
    
    # Ejecutar prueba
    daily_results, daily_maxes = test_july_predictions()
    
    if daily_results:
        # Analizar resultados
        df_results = analyze_july_results(daily_results)
        
        # Crear visualizaciones
        create_july_visualizations(daily_results)
        
        # Encontrar patrones
        find_july_maximum_patterns(daily_results)
        
        print(f"\n🎉 PRUEBA DE JULIO COMPLETADA")
        print("=" * 30)
        print("✅ Predicciones diarias generadas")
        print("✅ Análisis de resultados completado")
        print("✅ Visualizaciones creadas")
        print("✅ Patrones identificados")
        
        return df_results
    else:
        print("❌ No se pudieron generar predicciones para julio")
        return None

if __name__ == "__main__":
    results = main()
