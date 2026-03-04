import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

def cargar_predicciones():
    """
    Carga las predicciones de ambos modelos
    """
    print("🔄 Cargando predicciones de ambos modelos...")
    
    try:
        # Cargar predicciones XGBoost
        df_xgb = pd.read_csv('predicciones_movil_julio_2025.csv')
        df_xgb['fecha_prediccion'] = pd.to_datetime(df_xgb['fecha_prediccion'])
        df_xgb['fecha_max_julio_predicha'] = pd.to_datetime(df_xgb['fecha_max_julio_predicha'])
        print(f"✅ XGBoost: {len(df_xgb)} predicciones cargadas")
        
        # Cargar predicciones Prophet
        df_prophet = pd.read_csv('predicciones_prophet_julio_2025.csv')
        df_prophet['fecha_prediccion'] = pd.to_datetime(df_prophet['fecha_prediccion'])
        df_prophet['fecha_max_julio_predicha'] = pd.to_datetime(df_prophet['fecha_max_julio_predicha'])
        print(f"✅ Prophet: {len(df_prophet)} predicciones cargadas")
        
        return df_xgb, df_prophet
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("💡 Asegúrate de ejecutar ambos modelos primero:")
        print("   python modelo_movil_correcto.py")
        print("   python modelo_prophet.py")
        return None, None

def comparar_metricas(df_xgb, df_prophet):
    """
    Compara las métricas de ambos modelos
    """
    print("\n📊 COMPARACIÓN DE MÉTRICAS")
    print("=" * 50)
    
    # Métricas promedio
    print("🔍 MÉTRICAS PROMEDIO:")
    print(f"{'Métrica':<15} {'XGBoost':<15} {'Prophet':<15} {'Diferencia':<15}")
    print("-" * 60)
    
    metricas = ['mse', 'rmse', 'mae', 'r2']
    nombres = ['MSE', 'RMSE', 'MAE', 'R²']
    
    for metrica, nombre in zip(metricas, nombres):
        xgb_val = df_xgb[metrica].mean()
        prophet_val = df_prophet[metrica].mean()
        diff = prophet_val - xgb_val
        
        print(f"{nombre:<15} {xgb_val:<15.2f} {prophet_val:<15.2f} {diff:<15.2f}")
    
    # Análisis de estabilidad
    print(f"\n📈 ESTABILIDAD DE PREDICCIONES:")
    print(f"{'Métrica':<20} {'XGBoost':<15} {'Prophet':<15}")
    print("-" * 50)
    
    # Desviación estándar de valores máximos
    xgb_std = df_xgb['max_julio_predicho'].std()
    prophet_std = df_prophet['max_julio_predicho'].std()
    print(f"{'Std Valores Máximos':<20} {xgb_std:<15.2f} {prophet_std:<15.2f}")
    
    # Desviación estándar de R²
    xgb_r2_std = df_xgb['r2'].std()
    prophet_r2_std = df_prophet['r2'].std()
    print(f"{'Std R²':<20} {xgb_r2_std:<15.4f} {prophet_r2_std:<15.4f}")

def comparar_predicciones(df_xgb, df_prophet):
    """
    Compara las predicciones específicas de ambos modelos
    """
    print("\n🎯 COMPARACIÓN DE PREDICCIONES")
    print("=" * 50)
    
    # Valores máximos
    print("📊 VALORES MÁXIMOS PREDICHOS:")
    print(f"{'Estadística':<20} {'XGBoost':<15} {'Prophet':<15} {'Diferencia':<15}")
    print("-" * 65)
    
    # Mínimo
    xgb_min = df_xgb['max_julio_predicho'].min()
    prophet_min = df_prophet['max_julio_predicho'].min()
    diff_min = prophet_min - xgb_min
    print(f"{'Mínimo':<20} {xgb_min:<15.2f} {prophet_min:<15.2f} {diff_min:<15.2f}")
    
    # Máximo
    xgb_max = df_xgb['max_julio_predicho'].max()
    prophet_max = df_prophet['max_julio_predicho'].max()
    diff_max = prophet_max - xgb_max
    print(f"{'Máximo':<20} {xgb_max:<15.2f} {prophet_max:<15.2f} {diff_max:<15.2f}")
    
    # Promedio
    xgb_mean = df_xgb['max_julio_predicho'].mean()
    prophet_mean = df_prophet['max_julio_predicho'].mean()
    diff_mean = prophet_mean - xgb_mean
    print(f"{'Promedio':<20} {xgb_mean:<15.2f} {prophet_mean:<15.2f} {diff_mean:<15.2f}")
    
    # Mediana
    xgb_median = df_xgb['max_julio_predicho'].median()
    prophet_median = df_prophet['max_julio_predicho'].median()
    diff_median = prophet_median - xgb_median
    print(f"{'Mediana':<20} {xgb_median:<15.2f} {prophet_median:<15.2f} {diff_median:<15.2f}")
    
    # Fechas del máximo
    print(f"\n📅 FECHAS DEL MÁXIMO PREDICHAS:")
    print(f"{'Estadística':<20} {'XGBoost':<25} {'Prophet':<25}")
    print("-" * 70)
    
    # Día más frecuente
    xgb_dia = df_xgb['fecha_max_julio_predicha'].dt.day.mode().iloc[0] if len(df_xgb['fecha_max_julio_predicha'].dt.day.mode()) > 0 else df_xgb['fecha_max_julio_predicha'].dt.day.median()
    prophet_dia = df_prophet['fecha_max_julio_predicha'].dt.day.mode().iloc[0] if len(df_prophet['fecha_max_julio_predicha'].dt.day.mode()) > 0 else df_prophet['fecha_max_julio_predicha'].dt.day.median()
    print(f"{'Día más frecuente':<20} {int(xgb_dia):<25} {int(prophet_dia):<25}")
    
    # Hora más frecuente
    xgb_hora = df_xgb['fecha_max_julio_predicha'].dt.hour.mode().iloc[0] if len(df_xgb['fecha_max_julio_predicha'].dt.hour.mode()) > 0 else df_xgb['fecha_max_julio_predicha'].dt.hour.median()
    prophet_hora = df_prophet['fecha_max_julio_predicha'].dt.hour.mode().iloc[0] if len(df_prophet['fecha_max_julio_predicha'].dt.hour.mode()) > 0 else df_prophet['fecha_max_julio_predicha'].dt.hour.median()
    print(f"{'Hora más frecuente':<20} {int(xgb_hora):<25} {int(prophet_hora):<25}")

def graficar_comparacion(df_xgb, df_prophet):
    """
    Genera gráficos comparativos entre ambos modelos
    """
    print("\n📈 Generando gráficos comparativos...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Comparación de valores máximos
    axes[0, 0].plot(df_xgb['fecha_prediccion'], df_xgb['max_julio_predicho'], 
                   marker='o', linewidth=2, markersize=6, color='#2E86AB', label='XGBoost')
    axes[0, 0].plot(df_prophet['fecha_prediccion'], df_prophet['max_julio_predicho'], 
                   marker='s', linewidth=2, markersize=6, color='#A23B72', label='Prophet')
    axes[0, 0].set_title('Comparación de Valores Máximos', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Fecha de Predicción')
    axes[0, 0].set_ylabel('Valor Máximo (MW)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # 2. Comparación de R²
    axes[0, 1].plot(df_xgb['fecha_prediccion'], df_xgb['r2'], 
                   marker='o', linewidth=2, markersize=6, color='#2E86AB', label='XGBoost')
    axes[0, 1].plot(df_prophet['fecha_prediccion'], df_prophet['r2'], 
                   marker='s', linewidth=2, markersize=6, color='#A23B72', label='Prophet')
    axes[0, 1].set_title('Comparación de R²', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Fecha de Predicción')
    axes[0, 1].set_ylabel('R²')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # 3. Distribución de valores máximos
    axes[1, 0].hist(df_xgb['max_julio_predicho'], bins=20, alpha=0.7, color='#2E86AB', 
                   label='XGBoost', edgecolor='black')
    axes[1, 0].hist(df_prophet['max_julio_predicho'], bins=20, alpha=0.7, color='#A23B72', 
                   label='Prophet', edgecolor='black')
    axes[1, 0].set_title('Distribución de Valores Máximos', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Valor Máximo (MW)')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].legend()
    
    # 4. Comparación de días del máximo
    xgb_dias = df_xgb['fecha_max_julio_predicha'].dt.day
    prophet_dias = df_prophet['fecha_max_julio_predicha'].dt.day
    
    axes[1, 1].hist(xgb_dias, bins=range(1, 32, 1), alpha=0.7, color='#2E86AB', 
                   label='XGBoost', edgecolor='black')
    axes[1, 1].hist(prophet_dias, bins=range(1, 32, 1), alpha=0.7, color='#A23B72', 
                   label='Prophet', edgecolor='black')
    axes[1, 1].set_title('Distribución de Días del Máximo', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Día de Julio')
    axes[1, 1].set_ylabel('Frecuencia')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('comparacion_modelos.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos comparativos guardados en: comparacion_modelos.png")

def generar_resumen_comparativo(df_xgb, df_prophet):
    """
    Genera un resumen comparativo en formato CSV
    """
    print("\n💾 Generando resumen comparativo...")
    
    # Crear DataFrame comparativo
    df_comparacion = pd.DataFrame({
        'fecha_prediccion': df_xgb['fecha_prediccion'],
        'xgb_max_julio': df_xgb['max_julio_predicho'],
        'prophet_max_julio': df_prophet['max_julio_predicho'],
        'diferencia_max': df_prophet['max_julio_predicho'] - df_xgb['max_julio_predicho'],
        'xgb_fecha_max': df_xgb['fecha_max_julio_predicha'],
        'prophet_fecha_max': df_prophet['fecha_max_julio_predicha'],
        'xgb_r2': df_xgb['r2'],
        'prophet_r2': df_prophet['r2'],
        'diferencia_r2': df_prophet['r2'] - df_xgb['r2']
    })
    
    # Guardar comparación
    df_comparacion.to_csv('comparacion_modelos_julio_2025.csv', index=False)
    print("✅ Resumen comparativo guardado en: comparacion_modelos_julio_2025.csv")
    
    return df_comparacion

def main():
    """
    Función principal
    """
    print("🚀 COMPARACIÓN DE MODELOS: XGBOOST vs PROPHET")
    print("=" * 60)
    print("📊 Analizando predicciones de julio 2025")
    
    # Cargar predicciones
    df_xgb, df_prophet = cargar_predicciones()
    
    if df_xgb is None or df_prophet is None:
        return
    
    # Comparar métricas
    comparar_metricas(df_xgb, df_prophet)
    
    # Comparar predicciones
    comparar_predicciones(df_xgb, df_prophet)
    
    # Generar gráficos
    graficar_comparacion(df_xgb, df_prophet)
    
    # Generar resumen
    df_comparacion = generar_resumen_comparativo(df_xgb, df_prophet)
    
    print("\n✅ COMPARACIÓN COMPLETADA")
    print("📁 Archivos generados:")
    print("  - comparacion_modelos.png: Gráficos comparativos")
    print("  - comparacion_modelos_julio_2025.csv: Resumen comparativo detallado")
    
    # Resumen final
    print(f"\n🎯 RESUMEN FINAL:")
    print(f"   XGBoost - R² promedio: {df_xgb['r2'].mean():.4f}")
    print(f"   Prophet - R² promedio: {df_prophet['r2'].mean():.4f}")
    
    if df_prophet['r2'].mean() > df_xgb['r2'].mean():
        print(f"   🏆 Prophet tiene mejor R² promedio (+{df_prophet['r2'].mean() - df_xgb['r2'].mean():.4f})")
    else:
        print(f"   🏆 XGBoost tiene mejor R² promedio (+{df_xgb['r2'].mean() - df_prophet['r2'].mean():.4f})")

if __name__ == "__main__":
    main()
