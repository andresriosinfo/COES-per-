import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def analizar_comparacion_modelos():
    """
    Analiza la comparación entre el modelo ultra-simple y el modelo inteligente
    """
    print('🔍 ANÁLISIS COMPARATIVO: MODELO ULTRA-SIMPLE vs MODELO INTELIGENTE')
    print('=' * 80)
    
    # Cargar resultados de ambos modelos
    print('📊 Cargando resultados de ambos modelos...')
    
    try:
        df_ultra_simple = pd.read_csv('predicciones_ultra_simple_julio_2025.csv')
        df_inteligente = pd.read_csv('predicciones_inteligente_julio_2025.csv')
        
        print(f'✅ Modelo Ultra-Simple: {len(df_ultra_simple)} predicciones')
        print(f'✅ Modelo Inteligente: {len(df_inteligente)} predicciones')
        
    except FileNotFoundError as e:
        print(f'❌ Error al cargar archivos: {e}')
        return
    
    # Convertir fechas
    df_ultra_simple['fecha_prediccion'] = pd.to_datetime(df_ultra_simple['fecha_prediccion'])
    df_ultra_simple['fecha_max_julio_predicha'] = pd.to_datetime(df_ultra_simple['fecha_max_julio_predicha'])
    df_inteligente['fecha_prediccion'] = pd.to_datetime(df_inteligente['fecha_prediccion'])
    df_inteligente['fecha_max_julio_predicha'] = pd.to_datetime(df_inteligente['fecha_max_julio_predicha'])
    
    # 1. COMPARACIÓN DE MÉTRICAS GENERALES
    print(f'\n📊 COMPARACIÓN DE MÉTRICAS GENERALES:')
    print('=' * 50)
    
    print(f'   MODELO ULTRA-SIMPLE:')
    print(f'   - R² promedio: {df_ultra_simple["r2"].mean():.4f}')
    print(f'   - RMSE promedio: {df_ultra_simple["rmse"].mean():.2f} MW')
    print(f'   - MAE promedio: {df_ultra_simple["mae"].mean():.2f} MW')
    print(f'   - Rango de valores máximos: {df_ultra_simple["max_julio_predicho"].min():.2f} - {df_ultra_simple["max_julio_predicho"].max():.2f} MW')
    
    print(f'\n   MODELO INTELIGENTE:')
    print(f'   - R² promedio: {df_inteligente["r2"].mean():.4f}')
    print(f'   - RMSE promedio: {df_inteligente["rmse"].mean():.2f} MW')
    print(f'   - MAE promedio: {df_inteligente["mae"].mean():.2f} MW')
    print(f'   - Rango de valores máximos: {df_inteligente["max_julio_predicho"].min():.2f} - {df_inteligente["max_julio_predicho"].max():.2f} MW')
    
    # 2. ANÁLISIS ESPECÍFICO DEL 25 DE JULIO
    print(f'\n🎯 ANÁLISIS ESPECÍFICO DEL 25 DE JULIO:')
    print('=' * 50)
    
    # Modelo Ultra-Simple
    predicciones_25_ultra = df_ultra_simple[df_ultra_simple['dia_max'] == 25]
    print(f'   MODELO ULTRA-SIMPLE:')
    print(f'   - Predicciones que identificaron el 25 de julio: {len(predicciones_25_ultra)}')
    if len(predicciones_25_ultra) > 0:
        print(f'   - Promedio de valores predichos para el 25: {predicciones_25_ultra["max_julio_predicho"].mean():.2f} MW')
        print(f'   - Días de predicción que identificaron el 25:')
        for _, row in predicciones_25_ultra.iterrows():
            print(f'      {row["fecha_prediccion"].strftime("%Y-%m-%d")}: {row["max_julio_predicho"]:.2f} MW')
    else:
        print(f'   - ❌ NO identificó el 25 de julio en ninguna predicción')
    
    # Modelo Inteligente
    predicciones_25_inteligente = df_inteligente[df_inteligente['dia_max'] == 25]
    print(f'\n   MODELO INTELIGENTE:')
    print(f'   - Predicciones que identificaron el 25 de julio: {len(predicciones_25_inteligente)}')
    if len(predicciones_25_inteligente) > 0:
        print(f'   - Promedio de valores predichos para el 25: {predicciones_25_inteligente["max_julio_predicho"].mean():.2f} MW')
        print(f'   - Días de predicción que identificaron el 25:')
        for _, row in predicciones_25_inteligente.iterrows():
            print(f'      {row["fecha_prediccion"].strftime("%Y-%m-%d")}: {row["max_julio_predicho"]:.2f} MW')
    else:
        print(f'   - ❌ NO identificó el 25 de julio en ninguna predicción')
    
    # 3. ANÁLISIS DE DÍAS PREDICHOS
    print(f'\n📅 ANÁLISIS DE DÍAS PREDICHOS COMO MÁXIMO:')
    print('=' * 50)
    
    # Modelo Ultra-Simple
    dias_ultra = df_ultra_simple['dia_max'].value_counts().sort_index()
    print(f'   MODELO ULTRA-SIMPLE - Distribución de días:')
    for dia, count in dias_ultra.items():
        print(f'      Día {dia}: {count} predicciones')
    
    # Modelo Inteligente
    dias_inteligente = df_inteligente['dia_max'].value_counts().sort_index()
    print(f'\n   MODELO INTELIGENTE - Distribución de días:')
    for dia, count in dias_inteligente.items():
        print(f'      Día {dia}: {count} predicciones')
    
    # 4. ANÁLISIS DE EVOLUCIÓN TEMPORAL
    print(f'\n📈 ANÁLISIS DE EVOLUCIÓN TEMPORAL:')
    print('=' * 50)
    
    # Verificar si el modelo mejoró la predicción a medida que avanzó julio
    print(f'   EVOLUCIÓN DE PREDICCIONES DEL 25 DE JULIO:')
    
    # Buscar predicciones del 25 en diferentes momentos del mes
    momentos_clave = ['2025-07-01', '2025-07-10', '2025-07-20', '2025-07-25', '2025-07-31']
    
    for momento in momentos_clave:
        fecha_momento = pd.to_datetime(momento)
        
        # Modelo Ultra-Simple
        pred_ultra = df_ultra_simple[df_ultra_simple['fecha_prediccion'] == fecha_momento]
        if len(pred_ultra) > 0:
            dia_pred_ultra = pred_ultra.iloc[0]['dia_max']
            valor_pred_ultra = pred_ultra.iloc[0]['max_julio_predicho']
            marca_ultra = " ✅" if dia_pred_ultra == 25 else ""
            print(f'      {momento} - Ultra-Simple: Día {dia_pred_ultra} ({valor_pred_ultra:.2f} MW){marca_ultra}')
        
        # Modelo Inteligente
        pred_int = df_inteligente[df_inteligente['fecha_prediccion'] == fecha_momento]
        if len(pred_int) > 0:
            dia_pred_int = pred_int.iloc[0]['dia_max']
            valor_pred_int = pred_int.iloc[0]['max_julio_predicho']
            marca_int = " ✅" if dia_pred_int == 25 else ""
            print(f'      {momento} - Inteligente:  Día {dia_pred_int} ({valor_pred_int:.2f} MW){marca_int}')
    
    # 5. GENERAR GRÁFICOS COMPARATIVOS
    print(f'\n📊 Generando gráficos comparativos...')
    
    plt.figure(figsize=(15, 12))
    
    # Gráfico 1: Evolución de predicciones
    plt.subplot(2, 3, 1)
    plt.plot(df_ultra_simple['fecha_prediccion'], df_ultra_simple['max_julio_predicho'], 
             'b-o', linewidth=2, markersize=4, label='Ultra-Simple', alpha=0.7)
    plt.plot(df_inteligente['fecha_prediccion'], df_inteligente['max_julio_predicho'], 
             'r-o', linewidth=2, markersize=4, label='Inteligente', alpha=0.7)
    plt.title('Evolución de Predicciones - Comparación', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('Máximo Predicho (MW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Gráfico 2: Distribución de días predichos
    plt.subplot(2, 3, 2)
    x = np.arange(len(dias_ultra))
    width = 0.35
    plt.bar(x - width/2, dias_ultra.values, width, label='Ultra-Simple', alpha=0.7, color='blue')
    plt.bar(x + width/2, dias_inteligente.values, width, label='Inteligente', alpha=0.7, color='red')
    plt.title('Distribución de Días Predichos', fontsize=12, fontweight='bold')
    plt.xlabel('Día de Julio')
    plt.ylabel('Frecuencia')
    plt.xticks(x, dias_ultra.index)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfico 3: Comparación de métricas R²
    plt.subplot(2, 3, 3)
    plt.plot(df_ultra_simple['fecha_prediccion'], df_ultra_simple['r2'], 
             'b-o', linewidth=2, markersize=4, label='Ultra-Simple', alpha=0.7)
    plt.plot(df_inteligente['fecha_prediccion'], df_inteligente['r2'], 
             'r-o', linewidth=2, markersize=4, label='Inteligente', alpha=0.7)
    plt.title('Evolución del R² - Comparación', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('R²')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Gráfico 4: Comparación de RMSE
    plt.subplot(2, 3, 4)
    plt.plot(df_ultra_simple['fecha_prediccion'], df_ultra_simple['rmse'], 
             'b-o', linewidth=2, markersize=4, label='Ultra-Simple', alpha=0.7)
    plt.plot(df_inteligente['fecha_prediccion'], df_inteligente['rmse'], 
             'r-o', linewidth=2, markersize=4, label='Inteligente', alpha=0.7)
    plt.title('Evolución del RMSE - Comparación', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('RMSE (MW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Gráfico 5: Boxplot de valores máximos
    plt.subplot(2, 3, 5)
    data_box = [df_ultra_simple['max_julio_predicho'], df_inteligente['max_julio_predicho']]
    plt.boxplot(data_box, labels=['Ultra-Simple', 'Inteligente'])
    plt.title('Distribución de Valores Máximos', fontsize=12, fontweight='bold')
    plt.ylabel('Máximo Predicho (MW)')
    plt.grid(True, alpha=0.3)
    
    # Gráfico 6: Predicciones del 25 de julio
    plt.subplot(2, 3, 6)
    # Crear datos para el gráfico
    fechas_25_ultra = predicciones_25_ultra['fecha_prediccion'] if len(predicciones_25_ultra) > 0 else pd.Series()
    valores_25_ultra = predicciones_25_ultra['max_julio_predicho'] if len(predicciones_25_ultra) > 0 else pd.Series()
    fechas_25_int = predicciones_25_inteligente['fecha_prediccion'] if len(predicciones_25_inteligente) > 0 else pd.Series()
    valores_25_int = predicciones_25_inteligente['max_julio_predicho'] if len(predicciones_25_inteligente) > 0 else pd.Series()
    
    if len(fechas_25_ultra) > 0:
        plt.plot(fechas_25_ultra, valores_25_ultra, 'b-o', linewidth=2, markersize=6, label='Ultra-Simple (25)', alpha=0.7)
    if len(fechas_25_int) > 0:
        plt.plot(fechas_25_int, valores_25_int, 'r-o', linewidth=2, markersize=6, label='Inteligente (25)', alpha=0.7)
    
    plt.title('Predicciones del 25 de Julio', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('Valor Predicho (MW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('comparacion_modelos_julio_2025.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f'📊 Gráficos guardados en: comparacion_modelos_julio_2025.png')
    
    # 6. CONCLUSIONES
    print(f'\n🎯 CONCLUSIONES DE LA COMPARACIÓN:')
    print('=' * 80)
    
    # Mejora en métricas
    mejora_r2 = df_inteligente['r2'].mean() - df_ultra_simple['r2'].mean()
    mejora_rmse = df_ultra_simple['rmse'].mean() - df_inteligente['rmse'].mean()
    
    print(f'   📊 MEJORAS EN MÉTRICAS:')
    print(f'   - R²: {mejora_r2:+.4f} ({mejora_r2/df_ultra_simple["r2"].mean()*100:+.2f}%)')
    print(f'   - RMSE: {mejora_rmse:+.2f} MW ({mejora_rmse/df_ultra_simple["rmse"].mean()*100:+.2f}%)')
    
    # Mejora en predicción del 25 de julio
    mejora_25 = len(predicciones_25_inteligente) - len(predicciones_25_ultra)
    print(f'\n   🎯 MEJORA EN PREDICCIÓN DEL 25 DE JULIO:')
    print(f'   - Ultra-Simple: {len(predicciones_25_ultra)} predicciones correctas')
    print(f'   - Inteligente: {len(predicciones_25_inteligente)} predicciones correctas')
    print(f'   - Diferencia: {mejora_25:+d} predicciones')
    
    if mejora_25 > 0:
        print(f'   ✅ El modelo inteligente MEJORÓ la predicción del 25 de julio')
    elif mejora_25 < 0:
        print(f'   ❌ El modelo inteligente EMPEORÓ la predicción del 25 de julio')
    else:
        print(f'   ➖ Ambos modelos tuvieron el mismo rendimiento para el 25 de julio')
    
    # Análisis de estabilidad
    std_ultra = df_ultra_simple['max_julio_predicho'].std()
    std_int = df_inteligente['max_julio_predicho'].std()
    
    print(f'\n   📏 ESTABILIDAD DE PREDICCIONES:')
    print(f'   - Ultra-Simple: Desv. Est. = {std_ultra:.2f} MW')
    print(f'   - Inteligente: Desv. Est. = {std_int:.2f} MW')
    
    if std_int < std_ultra:
        print(f'   ✅ El modelo inteligente es MÁS ESTABLE')
    else:
        print(f'   ❌ El modelo inteligente es MENOS ESTABLE')
    
    # Recomendación final
    print(f'\n   💡 RECOMENDACIÓN FINAL:')
    if mejora_25 > 0 and mejora_r2 > 0:
        print(f'   🏆 El MODELO INTELIGENTE es SUPERIOR en todos los aspectos')
    elif mejora_25 > 0:
        print(f'   🎯 El MODELO INTELIGENTE es mejor para predecir el 25 de julio')
    elif mejora_r2 > 0:
        print(f'   📊 El MODELO INTELIGENTE tiene mejor R² pero no mejora el 25 de julio')
    else:
        print(f'   ⚠️  El MODELO ULTRA-SIMPLE podría ser preferible')

if __name__ == "__main__":
    analizar_comparacion_modelos() 