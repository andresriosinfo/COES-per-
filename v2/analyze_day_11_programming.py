import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def analyze_day_11_programming():
    """Analizar por qué el día 11 es tan predicho"""
    print("🔍 ANÁLISIS DEL DÍA 11 - ¿POR QUÉ ES TAN PREDICHO?")
    print("=" * 60)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    print(f"✅ Datos cargados: {len(pipeline.df)} registros")
    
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
    
    if len(day_11_data) == 0:
        print("❌ No hay datos del día 11")
        return
    
    print(f"\n📅 ANÁLISIS DEL DÍA 11 DE JULIO:")
    print(f"   Registros: {len(day_11_data)}")
    
    # Estadísticas del día 11
    print(f"\n📊 ESTADÍSTICAS DEL DÍA 11:")
    print(f"   • PROG_DIARIA promedio: {day_11_data['PROG_DIARIA'].mean():.2f} MW")
    print(f"   • PROG_SEMANAL promedio: {day_11_data['PROG_SEMANAL'].mean():.2f} MW")
    print(f"   • EJECUTADO promedio: {day_11_data['EJECUTADO'].mean():.2f} MW")
    print(f"   • PROG_DIARIA máximo: {day_11_data['PROG_DIARIA'].max():.2f} MW")
    print(f"   • PROG_SEMANAL máximo: {day_11_data['PROG_SEMANAL'].max():.2f} MW")
    print(f"   • EJECUTADO máximo: {day_11_data['EJECUTADO'].max():.2f} MW")
    
    # Comparar con otros días
    print(f"\n🔄 COMPARACIÓN CON OTROS DÍAS:")
    
    # Día 25 (el real máximo)
    day_25_data = july_data[july_data['FECHA_DATE'] == datetime(2025, 7, 25).date()]
    if len(day_25_data) > 0:
        print(f"   📅 DÍA 25 (REAL MÁXIMO):")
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
    
    # Top 10 días por programación semanal
    daily_prog_semanal = july_data.groupby('FECHA_DATE')['PROG_SEMANAL'].max().sort_values(ascending=False)
    print(f"\n🔥 TOP 10 DÍAS POR PROGRAMACIÓN SEMANAL:")
    for i, (date, value) in enumerate(daily_prog_semanal.head(10).items(), 1):
        day_num = date.day
        print(f"   {i:2d}. Día {day_num:2d}: {value:.2f} MW")
    
    # Top 10 días por demanda ejecutada
    daily_ejecutado = july_data.groupby('FECHA_DATE')['EJECUTADO'].max().sort_values(ascending=False)
    print(f"\n🔥 TOP 10 DÍAS POR DEMANDA EJECUTADA:")
    for i, (date, value) in enumerate(daily_ejecutado.head(10).items(), 1):
        day_num = date.day
        print(f"   {i:2d}. Día {day_num:2d}: {value:.2f} MW")
    
    # Análisis de correlación
    print(f"\n📈 ANÁLISIS DE CORRELACIÓN:")
    
    # Correlación entre programación y ejecutado
    corr_prog_diaria = july_data['PROG_DIARIA'].corr(july_data['EJECUTADO'])
    corr_prog_semanal = july_data['PROG_SEMANAL'].corr(july_data['EJECUTADO'])
    
    print(f"   • Correlación PROG_DIARIA vs EJECUTADO: {corr_prog_diaria:.4f}")
    print(f"   • Correlación PROG_SEMANAL vs EJECUTADO: {corr_prog_semanal:.4f}")
    
    # Análisis de diferencias
    print(f"\n🔍 ANÁLISIS DE DIFERENCIAS:")
    
    # Diferencia entre programación y ejecutado
    july_data['DIF_PROG_DIARIA'] = july_data['PROG_DIARIA'] - july_data['EJECUTADO']
    july_data['DIF_PROG_SEMANAL'] = july_data['PROG_SEMANAL'] - july_data['EJECUTADO']
    
    # Recalcular day_11_data con las nuevas columnas
    day_11_data = july_data[july_data['FECHA_DATE'] == datetime(2025, 7, 11).date()]
    
    # Día 11
    day_11_dif_diaria = day_11_data['DIF_PROG_DIARIA'].mean()
    day_11_dif_semanal = day_11_data['DIF_PROG_SEMANAL'].mean()
    
    print(f"   📅 DÍA 11:")
    print(f"      • Diferencia PROG_DIARIA - EJECUTADO: {day_11_dif_diaria:.2f} MW")
    print(f"      • Diferencia PROG_SEMANAL - EJECUTADO: {day_11_dif_semanal:.2f} MW")
    
    # Día 25
    if len(day_25_data) > 0:
        day_25_dif_diaria = day_25_data['DIF_PROG_DIARIA'].mean()
        day_25_dif_semanal = day_25_data['DIF_PROG_SEMANAL'].mean()
        
        print(f"   📅 DÍA 25:")
        print(f"      • Diferencia PROG_DIARIA - EJECUTADO: {day_25_dif_diaria:.2f} MW")
        print(f"      • Diferencia PROG_SEMANAL - EJECUTADO: {day_25_dif_semanal:.2f} MW")
    
    # Análisis de patrones por día de la semana
    print(f"\n📅 ANÁLISIS POR DÍA DE LA SEMANA:")
    
    # Día 11 es jueves
    day_11_weekday = day_11_data['DIA_SEMANA'].iloc[0]
    print(f"   • Día 11 es: {day_11_weekday}")
    
    # Día 25 es viernes
    if len(day_25_data) > 0:
        day_25_weekday = day_25_data['DIA_SEMANA'].iloc[0]
        print(f"   • Día 25 es: {day_25_weekday}")
    
    # Estadísticas por día de la semana
    weekday_stats = july_data.groupby('DIA_SEMANA').agg({
        'PROG_DIARIA': ['mean', 'max'],
        'PROG_SEMANAL': ['mean', 'max'],
        'EJECUTADO': ['mean', 'max']
    }).round(2)
    
    print(f"\n📊 ESTADÍSTICAS POR DÍA DE LA SEMANA:")
    print(weekday_stats)
    
    # Análisis de horas pico
    print(f"\n⏰ ANÁLISIS DE HORAS PICO (18:00-23:00):")
    
    # Día 11 por hora
    day_11_hourly = day_11_data.groupby('HORA').agg({
        'PROG_DIARIA': 'mean',
        'PROG_SEMANAL': 'mean',
        'EJECUTADO': 'mean'
    }).round(2)
    
    print(f"\n📅 DÍA 11 POR HORA:")
    print(day_11_hourly)
    
    # Día 25 por hora
    if len(day_25_data) > 0:
        day_25_hourly = day_25_data.groupby('HORA').agg({
            'PROG_DIARIA': 'mean',
            'PROG_SEMANAL': 'mean',
            'EJECUTADO': 'mean'
        }).round(2)
        
        print(f"\n📅 DÍA 25 POR HORA:")
        print(day_25_hourly)
    
    # Análisis de modelo
    print(f"\n🤖 ANÁLISIS DEL MODELO:")
    
    # Entrenar modelo rápido para ver importancia
    features = ['HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO', 'PROG_DIARIA', 'PROG_SEMANAL']
    
    # Datos históricos para entrenamiento
    train_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] < datetime(2025, 7, 1).date()) &
        (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date() - timedelta(days=30)) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    if len(train_data) > 0:
        X_train = train_data[features].values
        y_train = train_data['EJECUTADO'].values
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Importancia de características
        feature_importance = model.feature_importances_
        feature_names = features
        
        print(f"\n📊 IMPORTANCIA DE CARACTERÍSTICAS:")
        importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
        
        for i, (name, importance) in enumerate(importance_sorted, 1):
            percentage = importance * 100
            print(f"   {i:2d}. {name:15s}: {importance:.4f} ({percentage:5.1f}%)")
        
        # Predecir día 11
        X_day_11 = day_11_data[features].values
        y_pred_day_11 = model.predict(X_day_11)
        
        print(f"\n🎯 PREDICCIÓN DEL DÍA 11:")
        print(f"   • Valor promedio predicho: {y_pred_day_11.mean():.2f} MW")
        print(f"   • Valor máximo predicho: {y_pred_day_11.max():.2f} MW")
        print(f"   • Valor real promedio: {day_11_data['EJECUTADO'].mean():.2f} MW")
        print(f"   • Valor real máximo: {day_11_data['EJECUTADO'].max():.2f} MW")
    
    print(f"\n🎉 ANÁLISIS DEL DÍA 11 COMPLETADO")
    print("=" * 60)

if __name__ == "__main__":
    analyze_day_11_programming()
