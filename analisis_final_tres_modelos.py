import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def analisis_final_tres_modelos():
    """
    Análisis comparativo final de los tres modelos
    """
    print('🏆 ANÁLISIS COMPARATIVO FINAL: TRES MODELOS')
    print('=' * 80)
    
    # Cargar resultados de los tres modelos
    print('📊 Cargando resultados de los tres modelos...')
    
    try:
        df_ultra = pd.read_csv('predicciones_ultra_simple_julio_2025.csv')
        df_int = pd.read_csv('predicciones_inteligente_julio_2025.csv')
        df_hibrido = pd.read_csv('predicciones_hibrido_julio_2025.csv')
        
        print(f'✅ Modelo Ultra-Simple: {len(df_ultra)} predicciones')
        print(f'✅ Modelo Inteligente: {len(df_int)} predicciones')
        print(f'✅ Modelo Híbrido: {len(df_hibrido)} predicciones')
        
    except FileNotFoundError as e:
        print(f'❌ Error al cargar archivos: {e}')
        return
    
    # Convertir fechas
    df_ultra['fecha_prediccion'] = pd.to_datetime(df_ultra['fecha_prediccion'])
    df_int['fecha_prediccion'] = pd.to_datetime(df_int['fecha_prediccion'])
    df_hibrido['fecha_prediccion'] = pd.to_datetime(df_hibrido['fecha_prediccion'])
    
    # 1. COMPARACIÓN DE MÉTRICAS GENERALES
    print(f'\n📊 COMPARACIÓN DE MÉTRICAS GENERALES:')
    print('=' * 80)
    
    print(f'   MODELO ULTRA-SIMPLE (11 características):')
    print(f'   - R² promedio: {df_ultra["r2"].mean():.4f}')
    print(f'   - RMSE promedio: {df_ultra["rmse"].mean():.2f} MW')
    print(f'   - MAE promedio: {df_ultra["mae"].mean():.2f} MW')
    print(f'   - Rango valores: {df_ultra["max_julio_predicho"].min():.2f} - {df_ultra["max_julio_predicho"].max():.2f} MW')
    print(f'   - Desv. Estándar: {df_ultra["max_julio_predicho"].std():.2f} MW')
    
    print(f'\n   MODELO INTELIGENTE (40 características):')
    print(f'   - R² promedio: {df_int["r2"].mean():.4f}')
    print(f'   - RMSE promedio: {df_int["rmse"].mean():.2f} MW')
    print(f'   - MAE promedio: {df_int["mae"].mean():.2f} MW')
    print(f'   - Rango valores: {df_int["max_julio_predicho"].min():.2f} - {df_int["max_julio_predicho"].max():.2f} MW')
    print(f'   - Desv. Estándar: {df_int["max_julio_predicho"].std():.2f} MW')
    
    print(f'\n   MODELO HÍBRIDO (40 características):')
    print(f'   - R² promedio: {df_hibrido["r2"].mean():.4f}')
    print(f'   - RMSE promedio: {df_hibrido["rmse"].mean():.2f} MW')
    print(f'   - MAE promedio: {df_hibrido["mae"].mean():.2f} MW')
    print(f'   - Rango valores: {df_hibrido["max_julio_predicho"].min():.2f} - {df_hibrido["max_julio_predicho"].max():.2f} MW')
    print(f'   - Desv. Estándar: {df_hibrido["max_julio_predicho"].std():.2f} MW')
    
    # 2. ANÁLISIS ESPECÍFICO DEL 25 DE JULIO
    print(f'\n🎯 ANÁLISIS ESPECÍFICO DEL 25 DE JULIO:')
    print('=' * 80)
    
    # Modelo Ultra-Simple
    pred_25_ultra = df_ultra[df_ultra['dia_max'] == 25]
    print(f'   MODELO ULTRA-SIMPLE:')
    print(f'   - Predicciones del 25 de julio: {len(pred_25_ultra)}')
    if len(pred_25_ultra) > 0:
        print(f'   - Valor promedio predicho: {pred_25_ultra["max_julio_predicho"].mean():.2f} MW')
        print(f'   - Días que predijeron el 25:')
        for _, row in pred_25_ultra.iterrows():
            print(f'      {row["fecha_prediccion"].strftime("%Y-%m-%d")}: {row["max_julio_predicho"]:.2f} MW')
    else:
        print(f'   - ❌ NO identificó el 25 de julio en ninguna predicción')
    
    # Modelo Inteligente
    pred_25_int = df_int[df_int['dia_max'] == 25]
    print(f'\n   MODELO INTELIGENTE:')
    print(f'   - Predicciones del 25 de julio: {len(pred_25_int)}')
    if len(pred_25_int) > 0:
        print(f'   - Valor promedio predicho: {pred_25_int["max_julio_predicho"].mean():.2f} MW')
        print(f'   - Días que predijeron el 25:')
        for _, row in pred_25_int.iterrows():
            print(f'      {row["fecha_prediccion"].strftime("%Y-%m-%d")}: {row["max_julio_predicho"]:.2f} MW')
    else:
        print(f'   - ❌ NO identificó el 25 de julio en ninguna predicción')
    
    # Modelo Híbrido
    pred_25_hibrido = df_hibrido[df_hibrido['dia_max'] == 25]
    print(f'\n   MODELO HÍBRIDO:')
    print(f'   - Predicciones del 25 de julio: {len(pred_25_hibrido)}')
    if len(pred_25_hibrido) > 0:
        print(f'   - Valor promedio predicho: {pred_25_hibrido["max_julio_predicho"].mean():.2f} MW')
        print(f'   - Días que predijeron el 25:')
        for _, row in pred_25_hibrido.iterrows():
            print(f'      {row["fecha_prediccion"].strftime("%Y-%m-%d")}: {row["max_julio_predicho"]:.2f} MW')
    else:
        print(f'   - ❌ NO identificó el 25 de julio en ninguna predicción')
    
    # 3. DISTRIBUCIÓN DE DÍAS PREDICHOS
    print(f'\n📅 DISTRIBUCIÓN DE DÍAS PREDICHOS COMO MÁXIMO:')
    print('=' * 80)
    
    dias_ultra = df_ultra['dia_max'].value_counts().sort_index()
    dias_int = df_int['dia_max'].value_counts().sort_index()
    dias_hibrido = df_hibrido['dia_max'].value_counts().sort_index()
    
    print(f'   MODELO ULTRA-SIMPLE:')
    for dia, count in dias_ultra.items():
        print(f'      Día {dia}: {count} predicciones')
    
    print(f'\n   MODELO INTELIGENTE:')
    for dia, count in dias_int.items():
        print(f'      Día {dia}: {count} predicciones')
    
    print(f'\n   MODELO HÍBRIDO:')
    for dia, count in dias_hibrido.items():
        print(f'      Día {dia}: {count} predicciones')
    
    # 4. EVOLUCIÓN TEMPORAL CLAVE
    print(f'\n📈 EVOLUCIÓN TEMPORAL EN MOMENTOS CLAVE:')
    print('=' * 80)
    
    momentos = ['2025-07-01', '2025-07-10', '2025-07-20', '2025-07-25', '2025-07-31']
    
    for momento in momentos:
        fecha = pd.to_datetime(momento)
        
        # Buscar predicciones
        pred_ultra = df_ultra[df_ultra['fecha_prediccion'] == fecha]
        pred_int = df_int[df_int['fecha_prediccion'] == fecha]
        pred_hibrido = df_hibrido[df_hibrido['fecha_prediccion'] == fecha]
        
        if len(pred_ultra) > 0 and len(pred_int) > 0 and len(pred_hibrido) > 0:
            dia_ultra = pred_ultra.iloc[0]['dia_max']
            valor_ultra = pred_ultra.iloc[0]['max_julio_predicho']
            dia_int = pred_int.iloc[0]['dia_max']
            valor_int = pred_int.iloc[0]['max_julio_predicho']
            dia_hibrido = pred_hibrido.iloc[0]['dia_max']
            valor_hibrido = pred_hibrido.iloc[0]['max_julio_predicho']
            
            marca_ultra = " ✅" if dia_ultra == 25 else ""
            marca_int = " ✅" if dia_int == 25 else ""
            marca_hibrido = " ✅" if dia_hibrido == 25 else ""
            
            print(f'   {momento}:')
            print(f'      Ultra-Simple: Día {dia_ultra} ({valor_ultra:.2f} MW){marca_ultra}')
            print(f'      Inteligente:  Día {dia_int} ({valor_int:.2f} MW){marca_int}')
            print(f'      Híbrido:     Día {dia_hibrido} ({valor_hibrido:.2f} MW){marca_hibrido}')
    
    # 5. CÁLCULO DE MEJORAS
    print(f'\n📊 ANÁLISIS DE MEJORAS:')
    print('=' * 80)
    
    # Mejoras en métricas
    mejora_r2_int = df_int['r2'].mean() - df_ultra['r2'].mean()
    mejora_rmse_int = df_ultra['rmse'].mean() - df_int['rmse'].mean()
    mejora_r2_hibrido = df_hibrido['r2'].mean() - df_ultra['r2'].mean()
    mejora_rmse_hibrido = df_ultra['rmse'].mean() - df_hibrido['rmse'].mean()
    
    print(f'   MEJORAS RESPECTO AL ULTRA-SIMPLE:')
    print(f'   Modelo Inteligente:')
    print(f'   - R²: {mejora_r2_int:+.4f} ({mejora_r2_int/df_ultra["r2"].mean()*100:+.2f}%)')
    print(f'   - RMSE: {mejora_rmse_int:+.2f} MW ({mejora_rmse_int/df_ultra["rmse"].mean()*100:+.2f}%)')
    print(f'   ')
    print(f'   Modelo Híbrido:')
    print(f'   - R²: {mejora_r2_hibrido:+.4f} ({mejora_r2_hibrido/df_ultra["r2"].mean()*100:+.2f}%)')
    print(f'   - RMSE: {mejora_rmse_hibrido:+.2f} MW ({mejora_rmse_hibrido/df_ultra["rmse"].mean()*100:+.2f}%)')
    
    # Mejora en predicción del 25
    mejora_25_int = len(pred_25_int) - len(pred_25_ultra)
    mejora_25_hibrido = len(pred_25_hibrido) - len(pred_25_ultra)
    
    print(f'\n   MEJORA EN PREDICCIÓN DEL 25 DE JULIO:')
    print(f'   - Modelo Inteligente: {mejora_25_int:+d} predicciones correctas')
    print(f'   - Modelo Híbrido: {mejora_25_hibrido:+d} predicciones correctas')
    
    # Estabilidad
    std_ultra = df_ultra['max_julio_predicho'].std()
    std_int = df_int['max_julio_predicho'].std()
    std_hibrido = df_hibrido['max_julio_predicho'].std()
    
    print(f'\n   ESTABILIDAD (Desv. Estándar):')
    print(f'   - Ultra-Simple: {std_ultra:.2f} MW')
    print(f'   - Inteligente: {std_int:.2f} MW')
    print(f'   - Híbrido: {std_hibrido:.2f} MW')
    
    # 6. GENERAR GRÁFICO COMPARATIVO
    print(f'\n📊 Generando gráfico comparativo...')
    
    plt.figure(figsize=(15, 12))
    
    # Gráfico 1: Evolución de predicciones
    plt.subplot(2, 3, 1)
    plt.plot(df_ultra['fecha_prediccion'], df_ultra['max_julio_predicho'], 
             'b-o', linewidth=2, markersize=4, label='Ultra-Simple', alpha=0.7)
    plt.plot(df_int['fecha_prediccion'], df_int['max_julio_predicho'], 
             'r-o', linewidth=2, markersize=4, label='Inteligente', alpha=0.7)
    plt.plot(df_hibrido['fecha_prediccion'], df_hibrido['max_julio_predicho'], 
             'g-o', linewidth=2, markersize=4, label='Híbrido', alpha=0.7)
    plt.title('Evolución de Predicciones - Comparación', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('Máximo Predicho (MW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Gráfico 2: Distribución de días predichos
    plt.subplot(2, 3, 2)
    x = np.arange(len(dias_ultra))
    width = 0.25
    plt.bar(x - width, dias_ultra.values, width, label='Ultra-Simple', alpha=0.7, color='blue')
    plt.bar(x, dias_int.values, width, label='Inteligente', alpha=0.7, color='red')
    plt.bar(x + width, dias_hibrido.values, width, label='Híbrido', alpha=0.7, color='green')
    plt.title('Distribución de Días Predichos', fontsize=12, fontweight='bold')
    plt.xlabel('Día de Julio')
    plt.ylabel('Frecuencia')
    plt.xticks(x, dias_ultra.index)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfico 3: Comparación R²
    plt.subplot(2, 3, 3)
    plt.plot(df_ultra['fecha_prediccion'], df_ultra['r2'], 
             'b-o', linewidth=2, markersize=4, label='Ultra-Simple', alpha=0.7)
    plt.plot(df_int['fecha_prediccion'], df_int['r2'], 
             'r-o', linewidth=2, markersize=4, label='Inteligente', alpha=0.7)
    plt.plot(df_hibrido['fecha_prediccion'], df_hibrido['r2'], 
             'g-o', linewidth=2, markersize=4, label='Híbrido', alpha=0.7)
    plt.title('Evolución del R² - Comparación', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('R²')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Gráfico 4: Comparación RMSE
    plt.subplot(2, 3, 4)
    plt.plot(df_ultra['fecha_prediccion'], df_ultra['rmse'], 
             'b-o', linewidth=2, markersize=4, label='Ultra-Simple', alpha=0.7)
    plt.plot(df_int['fecha_prediccion'], df_int['rmse'], 
             'r-o', linewidth=2, markersize=4, label='Inteligente', alpha=0.7)
    plt.plot(df_hibrido['fecha_prediccion'], df_hibrido['rmse'], 
             'g-o', linewidth=2, markersize=4, label='Híbrido', alpha=0.7)
    plt.title('Evolución del RMSE - Comparación', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('RMSE (MW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Gráfico 5: Boxplot comparativo
    plt.subplot(2, 3, 5)
    data = [df_ultra['max_julio_predicho'], df_int['max_julio_predicho'], df_hibrido['max_julio_predicho']]
    plt.boxplot(data, labels=['Ultra-Simple', 'Inteligente', 'Híbrido'])
    plt.title('Distribución de Valores Máximos', fontsize=12, fontweight='bold')
    plt.ylabel('Máximo Predicho (MW)')
    plt.grid(True, alpha=0.3)
    
    # Gráfico 6: Resumen de métricas
    plt.subplot(2, 3, 6)
    metricas = ['R²', 'RMSE', 'MAE']
    valores_ultra = [df_ultra['r2'].mean(), df_ultra['rmse'].mean(), df_ultra['mae'].mean()]
    valores_int = [df_int['r2'].mean(), df_int['rmse'].mean(), df_int['mae'].mean()]
    valores_hibrido = [df_hibrido['r2'].mean(), df_hibrido['rmse'].mean(), df_hibrido['mae'].mean()]
    
    x = np.arange(len(metricas))
    width = 0.25
    plt.bar(x - width, valores_ultra, width, label='Ultra-Simple', alpha=0.7, color='blue')
    plt.bar(x, valores_int, width, label='Inteligente', alpha=0.7, color='red')
    plt.bar(x + width, valores_hibrido, width, label='Híbrido', alpha=0.7, color='green')
    plt.title('Métricas Promedio', fontsize=12, fontweight='bold')
    plt.xlabel('Métrica')
    plt.ylabel('Valor')
    plt.xticks(x, metricas)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comparacion_final_tres_modelos.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f'📊 Gráfico guardado en: comparacion_final_tres_modelos.png')
    
    # 7. CONCLUSIONES FINALES
    print(f'\n🎯 CONCLUSIONES FINALES:')
    print('=' * 80)
    
    print(f'   📊 RENDIMIENTO GENERAL:')
    print(f'   - Ultra-Simple: R²={df_ultra["r2"].mean():.4f}, RMSE={df_ultra["rmse"].mean():.2f} MW')
    print(f'   - Inteligente: R²={df_int["r2"].mean():.4f}, RMSE={df_int["rmse"].mean():.2f} MW')
    print(f'   - Híbrido: R²={df_hibrido["r2"].mean():.4f}, RMSE={df_hibrido["rmse"].mean():.2f} MW')
    
    print(f'\n   🎯 PREDICCIÓN DEL 25 DE JULIO:')
    print(f'   - Ultra-Simple: {len(pred_25_ultra)} predicciones correctas')
    print(f'   - Inteligente: {len(pred_25_int)} predicciones correctas')
    print(f'   - Híbrido: {len(pred_25_hibrido)} predicciones correctas')
    
    print(f'\n   📏 ESTABILIDAD:')
    print(f'   - Ultra-Simple: {std_ultra:.2f} MW (más estable)')
    print(f'   - Inteligente: {std_int:.2f} MW (menos estable)')
    print(f'   - Híbrido: {std_hibrido:.2f} MW (estabilidad intermedia)')
    
    print(f'\n   🏆 GANADORES POR CATEGORÍA:')
    
    # Mejor R²
    if df_int['r2'].mean() > df_hibrido['r2'].mean() and df_int['r2'].mean() > df_ultra['r2'].mean():
        print(f'   - Mejor R²: MODELO INTELIGENTE ({df_int["r2"].mean():.4f})')
    elif df_hibrido['r2'].mean() > df_ultra['r2'].mean():
        print(f'   - Mejor R²: MODELO HÍBRIDO ({df_hibrido["r2"].mean():.4f})')
    else:
        print(f'   - Mejor R²: MODELO ULTRA-SIMPLE ({df_ultra["r2"].mean():.4f})')
    
    # Mejor RMSE
    if df_int['rmse'].mean() < df_hibrido['rmse'].mean() and df_int['rmse'].mean() < df_ultra['rmse'].mean():
        print(f'   - Mejor RMSE: MODELO INTELIGENTE ({df_int["rmse"].mean():.2f} MW)')
    elif df_hibrido['rmse'].mean() < df_ultra['rmse'].mean():
        print(f'   - Mejor RMSE: MODELO HÍBRIDO ({df_hibrido["rmse"].mean():.2f} MW)')
    else:
        print(f'   - Mejor RMSE: MODELO ULTRA-SIMPLE ({df_ultra["rmse"].mean():.2f} MW)')
    
    # Mejor predicción del 25 de julio
    max_pred_25 = max(len(pred_25_ultra), len(pred_25_int), len(pred_25_hibrido))
    if len(pred_25_hibrido) == max_pred_25:
        print(f'   - Mejor predicción del 25: MODELO HÍBRIDO ({len(pred_25_hibrido)} predicciones)')
    elif len(pred_25_ultra) == max_pred_25:
        print(f'   - Mejor predicción del 25: MODELO ULTRA-SIMPLE ({len(pred_25_ultra)} predicciones)')
    else:
        print(f'   - Mejor predicción del 25: MODELO INTELIGENTE ({len(pred_25_int)} predicciones)')
    
    # Más estable
    min_std = min(std_ultra, std_int, std_hibrido)
    if std_ultra == min_std:
        print(f'   - Más estable: MODELO ULTRA-SIMPLE ({std_ultra:.2f} MW)')
    elif std_hibrido == min_std:
        print(f'   - Más estable: MODELO HÍBRIDO ({std_hibrido:.2f} MW)')
    else:
        print(f'   - Más estable: MODELO INTELIGENTE ({std_int:.2f} MW)')
    
    print(f'\n   💡 RECOMENDACIÓN FINAL:')
    
    # Lógica de recomendación
    score_ultra = 0
    score_int = 0
    score_hibrido = 0
    
    # Puntuación por R²
    if df_int['r2'].mean() > df_hibrido['r2'].mean() and df_int['r2'].mean() > df_ultra['r2'].mean():
        score_int += 2
    elif df_hibrido['r2'].mean() > df_ultra['r2'].mean():
        score_hibrido += 2
    else:
        score_ultra += 2
    
    # Puntuación por RMSE
    if df_int['rmse'].mean() < df_hibrido['rmse'].mean() and df_int['rmse'].mean() < df_ultra['rmse'].mean():
        score_int += 2
    elif df_hibrido['rmse'].mean() < df_ultra['rmse'].mean():
        score_hibrido += 2
    else:
        score_ultra += 2
    
    # Puntuación por predicción del 25 (peso triple)
    if len(pred_25_hibrido) > len(pred_25_int) and len(pred_25_hibrido) > len(pred_25_ultra):
        score_hibrido += 6
    elif len(pred_25_ultra) > len(pred_25_int):
        score_ultra += 6
    else:
        score_int += 6
    
    # Puntuación por estabilidad
    if std_ultra < std_hibrido and std_ultra < std_int:
        score_ultra += 1
    elif std_hibrido < std_int:
        score_hibrido += 1
    else:
        score_int += 1
    
    print(f'   Puntuación final:')
    print(f'   - Ultra-Simple: {score_ultra} puntos')
    print(f'   - Inteligente: {score_int} puntos')
    print(f'   - Híbrido: {score_hibrido} puntos')
    
    if score_hibrido >= max(score_ultra, score_int):
        print(f'   🏆 RECOMENDAMOS EL MODELO HÍBRIDO')
        print(f'   - Combina las mejores características de ambos modelos')
        print(f'   - Mejor predicción del 25 de julio')
        print(f'   - Balance óptimo entre precisión y estabilidad')
    elif score_ultra >= score_int:
        print(f'   🏆 RECOMENDAMOS EL MODELO ULTRA-SIMPLE')
        print(f'   - Mayor estabilidad')
        print(f'   - Menor riesgo de sobreajuste')
        print(f'   - Simplicidad interpretable')
    else:
        print(f'   🏆 RECOMENDAMOS EL MODELO INTELIGENTE')
        print(f'   - Mejor R² general')
        print(f'   - Menor error')
        print(f'   - Más características para patrones complejos')

if __name__ == "__main__":
    analisis_final_tres_modelos() 