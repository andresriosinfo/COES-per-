import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def analyze_model_features():
    """Analizar qué características está usando realmente el modelo"""
    print("🔍 ANÁLISIS: ¿QUÉ CARACTERÍSTICAS USA REALMENTE EL MODELO?")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    
    # Variables que estamos usando
    features = [
        'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL', 'TEMPERATURA'
    ]
    
    print(f"🔧 Características que estamos usando: {len(features)}")
    for i, feat in enumerate(features, 1):
        print(f"   {i:2d}. {feat}")
    
    # Analizar un día específico (día 15 de julio)
    current_date = datetime(2025, 7, 15).date()
    
    # Datos históricos para entrenamiento
    train_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] < current_date) &
        (pipeline.df['FECHA_DATE'] >= current_date - timedelta(days=30)) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    # Datos de julio para prueba
    test_data = pipeline.df[
        (pipeline.df['FECHA_DATE'] >= datetime(2025, 7, 1).date()) &
        (pipeline.df['FECHA_DATE'] <= datetime(2025, 7, 31).date()) &
        (pipeline.df['HORA'] >= 18) &
        (pipeline.df['HORA'] <= 23)
    ].copy()
    
    print(f"\n📊 Datos de entrenamiento: {len(train_data)} registros")
    print(f"📊 Datos de prueba: {len(test_data)} registros")
    
    # Agregar temperatura
    def add_temperature(df):
        df = df.copy()
        temperatures = []
        
        for _, row in df.iterrows():
            month = row['MES']
            hour = row['HORA']
            
            # Temperatura promedio de Lima en julio
            if month == 7:  # Julio
                base_temp = 16.5
                if hour in range(0, 6):  # Madrugada
                    temp_factor = 0.85
                elif hour in range(6, 12):  # Mañana
                    temp_factor = 0.95
                elif hour in range(12, 18):  # Tarde
                    temp_factor = 1.05
                else:  # Noche
                    temp_factor = 0.90
                
                temperature = base_temp + (temp_factor - 1) * 3
            else:
                temperature = 16.5
            
            temperatures.append(temperature)
        
        df['TEMPERATURA'] = temperatures
        return df
    
    train_data_temp = add_temperature(train_data)
    test_data_temp = add_temperature(test_data)
    
    # Preparar datos
    X_train = train_data_temp[features].values
    y_train = train_data_temp['EJECUTADO'].values
    X_test = test_data_temp[features].values
    y_test = test_data_temp['EJECUTADO'].values
    
    print(f"\n📊 Forma de los datos:")
    print(f"   • X_train: {X_train.shape}")
    print(f"   • y_train: {y_train.shape}")
    print(f"   • X_test: {X_test.shape}")
    print(f"   • y_test: {y_test.shape}")
    
    # Entrenar modelo
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features=0.8,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    
    print(f"\n🌲 Entrenando modelo...")
    model.fit(X_train, y_train)
    print(f"✅ Modelo entrenado")
    
    # Análisis de importancia de características
    feature_importance = model.feature_importances_
    feature_names = features
    
    print(f"\n📊 IMPORTANCIA DE CARACTERÍSTICAS:")
    print("=" * 70)
    importance_sorted = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
    
    for i, (name, importance) in enumerate(importance_sorted, 1):
        percentage = importance * 100
        print(f"   {i:2d}. {name:15s}: {importance:.4f} ({percentage:5.1f}%)")
    
    # Análisis detallado de cada característica
    print(f"\n🔍 ANÁLISIS DETALLADO DE CARACTERÍSTICAS:")
    print("=" * 70)
    
    # 1. Programación Diaria
    prog_diaria_importance = next((imp for name, imp in importance_sorted if name == 'PROG_DIARIA'), 0)
    print(f"\n1️⃣ PROGRAMACIÓN DIARIA:")
    print(f"   • Importancia: {prog_diaria_importance:.4f} ({prog_diaria_importance*100:.1f}%)")
    
    # Estadísticas de programación diaria
    prog_diaria_stats = test_data_temp.groupby('FECHA_DATE')['PROG_DIARIA'].max()
    print(f"   • Valor promedio: {prog_diaria_stats.mean():.2f} MW")
    print(f"   • Valor mínimo: {prog_diaria_stats.min():.2f} MW")
    print(f"   • Valor máximo: {prog_diaria_stats.max():.2f} MW")
    print(f"   • Día 11: {prog_diaria_stats.get(datetime(2025, 7, 11).date(), 0):.2f} MW")
    print(f"   • Día 25: {prog_diaria_stats.get(datetime(2025, 7, 25).date(), 0):.2f} MW")
    
    # 2. Programación Semanal
    prog_semanal_importance = next((imp for name, imp in importance_sorted if name == 'PROG_SEMANAL'), 0)
    print(f"\n2️⃣ PROGRAMACIÓN SEMANAL:")
    print(f"   • Importancia: {prog_semanal_importance:.4f} ({prog_semanal_importance*100:.1f}%)")
    
    # Estadísticas de programación semanal
    prog_semanal_stats = test_data_temp.groupby('FECHA_DATE')['PROG_SEMANAL'].max()
    print(f"   • Valor promedio: {prog_semanal_stats.mean():.2f} MW")
    print(f"   • Valor mínimo: {prog_semanal_stats.min():.2f} MW")
    print(f"   • Valor máximo: {prog_semanal_stats.max():.2f} MW")
    print(f"   • Día 11: {prog_semanal_stats.get(datetime(2025, 7, 11).date(), 0):.2f} MW")
    print(f"   • Día 25: {prog_semanal_stats.get(datetime(2025, 7, 25).date(), 0):.2f} MW")
    
    # 3. Temperatura
    temp_importance = next((imp for name, imp in importance_sorted if name == 'TEMPERATURA'), 0)
    print(f"\n3️⃣ TEMPERATURA:")
    print(f"   • Importancia: {temp_importance:.4f} ({temp_importance*100:.1f}%)")
    
    # Estadísticas de temperatura
    temp_stats = test_data_temp.groupby('FECHA_DATE')['TEMPERATURA'].mean()
    print(f"   • Valor promedio: {temp_stats.mean():.1f}°C")
    print(f"   • Valor mínimo: {temp_stats.min():.1f}°C")
    print(f"   • Valor máximo: {temp_stats.max():.1f}°C")
    print(f"   • Variabilidad: {temp_stats.max() - temp_stats.min():.1f}°C")
    
    # 4. Otras características
    print(f"\n4️⃣ OTRAS CARACTERÍSTICAS:")
    for name, importance in importance_sorted:
        if name not in ['PROG_DIARIA', 'PROG_SEMANAL', 'TEMPERATURA']:
            percentage = importance * 100
            print(f"   • {name}: {importance:.4f} ({percentage:.1f}%)")
    
    # Análisis de correlación
    print(f"\n📈 CORRELACIONES:")
    print("=" * 70)
    
    # Correlación entre características y demanda ejecutada
    corr_prog_diaria = test_data_temp['PROG_DIARIA'].corr(test_data_temp['EJECUTADO'])
    corr_prog_semanal = test_data_temp['PROG_SEMANAL'].corr(test_data_temp['EJECUTADO'])
    corr_temp = test_data_temp['TEMPERATURA'].corr(test_data_temp['EJECUTADO'])
    
    print(f"   • PROG_DIARIA vs EJECUTADO: {corr_prog_diaria:.4f}")
    print(f"   • PROG_SEMANAL vs EJECUTADO: {corr_prog_semanal:.4f}")
    print(f"   • TEMPERATURA vs EJECUTADO: {corr_temp:.4f}")
    
    # Análisis de por qué el día 11 es tan predicho
    print(f"\n🤔 ¿POR QUÉ EL DÍA 11 ES TAN PREDICHO?")
    print("=" * 70)
    
    # Comparar características del día 11 vs día 25
    day_11_data = test_data_temp[test_data_temp['FECHA_DATE'] == datetime(2025, 7, 11).date()]
    day_25_data = test_data_temp[test_data_temp['FECHA_DATE'] == datetime(2025, 7, 25).date()]
    
    print(f"\n📅 COMPARACIÓN DÍA 11 vs DÍA 25:")
    print(f"   DÍA 11:")
    print(f"      • PROG_DIARIA promedio: {day_11_data['PROG_DIARIA'].mean():.2f} MW")
    print(f"      • PROG_SEMANAL promedio: {day_11_data['PROG_SEMANAL'].mean():.2f} MW")
    print(f"      • TEMPERATURA promedio: {day_11_data['TEMPERATURA'].mean():.1f}°C")
    print(f"      • EJECUTADO promedio: {day_11_data['EJECUTADO'].mean():.2f} MW")
    
    print(f"   DÍA 25:")
    print(f"      • PROG_DIARIA promedio: {day_25_data['PROG_DIARIA'].mean():.2f} MW")
    print(f"      • PROG_SEMANAL promedio: {day_25_data['PROG_SEMANAL'].mean():.2f} MW")
    print(f"      • TEMPERATURA promedio: {day_25_data['TEMPERATURA'].mean():.1f}°C")
    print(f"      • EJECUTADO promedio: {day_25_data['EJECUTADO'].mean():.2f} MW")
    
    # Diferencia en características
    diff_prog_diaria = day_11_data['PROG_DIARIA'].mean() - day_25_data['PROG_DIARIA'].mean()
    diff_prog_semanal = day_11_data['PROG_SEMANAL'].mean() - day_25_data['PROG_SEMANAL'].mean()
    diff_temp = day_11_data['TEMPERATURA'].mean() - day_25_data['TEMPERATURA'].mean()
    
    print(f"\n📊 DIFERENCIAS (DÍA 11 - DÍA 25):")
    print(f"   • PROG_DIARIA: {diff_prog_diaria:+.2f} MW")
    print(f"   • PROG_SEMANAL: {diff_prog_semanal:+.2f} MW")
    print(f"   • TEMPERATURA: {diff_temp:+.1f}°C")
    
    print(f"\n🎉 ANÁLISIS COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    analyze_model_features()


