import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def resumen_final_modelos():
    """
    Resumen final de los resultados de ambos modelos
    """
    print('📊 RESUMEN FINAL: MODELO ULTRA-SIMPLE vs MODELO INTELIGENTE')
    print('=' * 80)
    
    # Cargar resultados
    try:
        df_ultra = pd.read_csv('predicciones_ultra_simple_julio_2025.csv')
        df_int = pd.read_csv('predicciones_inteligente_julio_2025.csv')
        
        print(f'✅ Datos cargados correctamente')
        print(f'   - Modelo Ultra-Simple: {len(df_ultra)} predicciones')
        print(f'   - Modelo Inteligente: {len(df_int)} predicciones')
        
    except Exception as e:
        print(f'❌ Error al cargar datos: {e}')
        return
    
    # Convertir fechas
    df_ultra['fecha_prediccion'] = pd.to_datetime(df_ultra['fecha_prediccion'])
    df_int['fecha_prediccion'] = pd.to_datetime(df_int['fecha_prediccion'])
    
    # 1. MÉTRICAS GENERALES
    print(f'\n📊 MÉTRICAS GENERALES:')
    print('=' * 50)
    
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
    
    # 2. ANÁLISIS DEL 25 DE JULIO
    print(f'\n🎯 ANÁLISIS ESPECÍFICO DEL 25 DE JULIO:')
    print('=' * 50)
    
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
    
    # 3. DISTRIBUCIÓN DE DÍAS PREDICHOS
    print(f'\n📅 DISTRIBUCIÓN DE DÍAS PREDICHOS COMO MÁXIMO:')
    print('=' * 50)
    
    dias_ultra = df_ultra['dia_max'].value_counts().sort_index()
    dias_int = df_int['dia_max'].value_counts().sort_index()
    
    print(f'   MODELO ULTRA-SIMPLE:')
    for dia, count in dias_ultra.items():
        print(f'      Día {dia}: {count} predicciones')
    
    print(f'\n   MODELO INTELIGENTE:')
    for dia, count in dias_int.items():
        print(f'      Día {dia}: {count} predicciones')
    
    # 4. EVOLUCIÓN TEMPORAL CLAVE
    print(f'\n📈 EVOLUCIÓN TEMPORAL EN MOMENTOS CLAVE:')
    print('=' * 50)
    
    momentos = ['2025-07-01', '2025-07-10', '2025-07-20', '2025-07-25', '2025-07-31']
    
    for momento in momentos:
        fecha = pd.to_datetime(momento)
        
        # Buscar predicciones
        pred_ultra = df_ultra[df_ultra['fecha_prediccion'] == fecha]
        pred_int = df_int[df_int['fecha_prediccion'] == fecha]
        
        if len(pred_ultra) > 0 and len(pred_int) > 0:
            dia_ultra = pred_ultra.iloc[0]['dia_max']
            valor_ultra = pred_ultra.iloc[0]['max_julio_predicho']
            dia_int = pred_int.iloc[0]['dia_max']
            valor_int = pred_int.iloc[0]['max_julio_predicho']
            
            marca_ultra = " ✅" if dia_ultra == 25 else ""
            marca_int = " ✅" if dia_int == 25 else ""
            
            print(f'   {momento}:')
            print(f'      Ultra-Simple: Día {dia_ultra} ({valor_ultra:.2f} MW){marca_ultra}')
            print(f'      Inteligente:  Día {dia_int} ({valor_int:.2f} MW){marca_int}')
    
    # 5. CÁLCULO DE MEJORAS
    print(f'\n📊 ANÁLISIS DE MEJORAS:')
    print('=' * 50)
    
    # Mejoras en métricas
    mejora_r2 = df_int['r2'].mean() - df_ultra['r2'].mean()
    mejora_rmse = df_ultra['rmse'].mean() - df_int['rmse'].mean()
    mejora_mae = df_ultra['mae'].mean() - df_int['mae'].mean()
    
    print(f'   MEJORAS EN MÉTRICAS:')
    print(f'   - R²: {mejora_r2:+.4f} ({mejora_r2/df_ultra["r2"].mean()*100:+.2f}%)')
    print(f'   - RMSE: {mejora_rmse:+.2f} MW ({mejora_rmse/df_ultra["rmse"].mean()*100:+.2f}%)')
    print(f'   - MAE: {mejora_mae:+.2f} MW ({mejora_mae/df_ultra["mae"].mean()*100:+.2f}%)')
    
    # Mejora en predicción del 25
    mejora_25 = len(pred_25_int) - len(pred_25_ultra)
    print(f'\n   MEJORA EN PREDICCIÓN DEL 25 DE JULIO:')
    print(f'   - Diferencia: {mejora_25:+d} predicciones correctas')
    
    # Estabilidad
    std_ultra = df_ultra['max_julio_predicho'].std()
    std_int = df_int['max_julio_predicho'].std()
    mejora_estabilidad = std_ultra - std_int
    
    print(f'\n   ESTABILIDAD:')
    print(f'   - Mejora en estabilidad: {mejora_estabilidad:+.2f} MW')
    
    # 6. GENERAR GRÁFICO COMPARATIVO
    print(f'\n📊 Generando gráfico comparativo...')
    
    plt.figure(figsize=(15, 10))
    
    # Gráfico 1: Evolución de predicciones
    plt.subplot(2, 3, 1)
    plt.plot(df_ultra['fecha_prediccion'], df_ultra['max_julio_predicho'], 
             'b-o', linewidth=2, markersize=4, label='Ultra-Simple', alpha=0.7)
    plt.plot(df_int['fecha_prediccion'], df_int['max_julio_predicho'], 
             'r-o', linewidth=2, markersize=4, label='Inteligente', alpha=0.7)
    plt.title('Evolución de Predicciones', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('Máximo Predicho (MW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Gráfico 2: Distribución de días
    plt.subplot(2, 3, 2)
    x = np.arange(len(dias_ultra))
    width = 0.35
    plt.bar(x - width/2, dias_ultra.values, width, label='Ultra-Simple', alpha=0.7, color='blue')
    plt.bar(x + width/2, dias_int.values, width, label='Inteligente', alpha=0.7, color='red')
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
    plt.title('Evolución del R²', fontsize=12, fontweight='bold')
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
    plt.title('Evolución del RMSE', fontsize=12, fontweight='bold')
    plt.xlabel('Fecha de Predicción')
    plt.ylabel('RMSE (MW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Gráfico 5: Boxplot comparativo
    plt.subplot(2, 3, 5)
    data = [df_ultra['max_julio_predicho'], df_int['max_julio_predicho']]
    plt.boxplot(data, labels=['Ultra-Simple', 'Inteligente'])
    plt.title('Distribución de Valores Máximos', fontsize=12, fontweight='bold')
    plt.ylabel('Máximo Predicho (MW)')
    plt.grid(True, alpha=0.3)
    
    # Gráfico 6: Resumen de métricas
    plt.subplot(2, 3, 6)
    metricas = ['R²', 'RMSE', 'MAE']
    valores_ultra = [df_ultra['r2'].mean(), df_ultra['rmse'].mean(), df_ultra['mae'].mean()]
    valores_int = [df_int['r2'].mean(), df_int['rmse'].mean(), df_int['mae'].mean()]
    
    x = np.arange(len(metricas))
    width = 0.35
    plt.bar(x - width/2, valores_ultra, width, label='Ultra-Simple', alpha=0.7, color='blue')
    plt.bar(x + width/2, valores_int, width, label='Inteligente', alpha=0.7, color='red')
    plt.title('Métricas Promedio', fontsize=12, fontweight='bold')
    plt.xlabel('Métrica')
    plt.ylabel('Valor')
    plt.xticks(x, metricas)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('resumen_comparativo_modelos.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f'📊 Gráfico guardado en: resumen_comparativo_modelos.png')
    
    # 7. CONCLUSIONES FINALES
    print(f'\n🎯 CONCLUSIONES FINALES:')
    print('=' * 80)
    
    print(f'   📊 RENDIMIENTO GENERAL:')
    if mejora_r2 > 0:
        print(f'   ✅ El modelo inteligente tiene mejor R² (+{mejora_r2:.4f})')
    else:
        print(f'   ❌ El modelo ultra-simple tiene mejor R² ({mejora_r2:.4f})')
    
    if mejora_rmse > 0:
        print(f'   ✅ El modelo inteligente tiene mejor RMSE (-{mejora_rmse:.2f} MW)')
    else:
        print(f'   ❌ El modelo ultra-simple tiene mejor RMSE ({mejora_rmse:.2f} MW)')
    
    print(f'\n   🎯 PREDICCIÓN DEL 25 DE JULIO:')
    if mejora_25 > 0:
        print(f'   ✅ El modelo inteligente identificó mejor el 25 de julio (+{mejora_25} predicciones)')
    elif mejora_25 < 0:
        print(f'   ❌ El modelo ultra-simple identificó mejor el 25 de julio ({mejora_25} predicciones)')
    else:
        print(f'   ➖ Ambos modelos tuvieron el mismo rendimiento para el 25 de julio')
    
    print(f'\n   📏 ESTABILIDAD:')
    if mejora_estabilidad > 0:
        print(f'   ✅ El modelo inteligente es más estable (-{mejora_estabilidad:.2f} MW de desv. estándar)')
    else:
        print(f'   ❌ El modelo ultra-simple es más estable ({mejora_estabilidad:.2f} MW de desv. estándar)')
    
    print(f'\n   💡 RECOMENDACIÓN:')
    if mejora_25 > 0 and mejora_r2 > 0:
        print(f'   🏆 El MODELO INTELIGENTE es SUPERIOR en todos los aspectos')
        print(f'   - Mejor predicción del 25 de julio')
        print(f'   - Mejor R² general')
        print(f'   - Más características para capturar patrones complejos')
    elif mejora_25 > 0:
        print(f'   🎯 El MODELO INTELIGENTE es mejor para predecir el 25 de julio')
        print(f'   - Aunque tiene R² similar, identifica mejor el pico específico')
    elif mejora_r2 > 0:
        print(f'   📊 El MODELO INTELIGENTE tiene mejor R² pero no mejora el 25 de julio')
        print(f'   - Mejor ajuste general pero no captura el patrón específico')
    else:
        print(f'   ⚠️  El MODELO ULTRA-SIMPLE podría ser preferible')
        print(f'   - Más simple, similar rendimiento, menos riesgo de sobreajuste')
    
    print(f'\n   🔧 CARACTERÍSTICAS CLAVE:')
    print(f'   - Ultra-Simple: 11 características, alta regularización')
    print(f'   - Inteligente: 40 características, patrones específicos para picos')
    print(f'   - Ambos usan solo datos reales hasta la fecha de predicción')

if __name__ == "__main__":
    resumen_final_modelos() 