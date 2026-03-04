import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from dynamic_dataset_pipeline import DynamicDatasetPipeline

def debug_end_of_month_prediction():
    """Debuggear por qué el modelo no sabe el máximo al final del mes"""
    print("🔍 DEBUG: ¿POR QUÉ NO SABE EL MÁXIMO AL FINAL DEL MES?")
    print("=" * 70)
    
    # Cargar datos
    pipeline = DynamicDatasetPipeline()
    
    # Variables
    base_features = [
        'HORA', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO',
        'PROG_DIARIA', 'PROG_SEMANAL'
    ]
    
    fourier_features = [
        'HORA_SIN', 'HORA_COS', 'HORA_SIN_2', 'HORA_COS_2',
        'DIA_SEMANA_SIN', 'DIA_SEMANA_COS',
        'DIA_NUM_SIN', 'DIA_NUM_COS'
    ]
    
    all_features = base_features + fourier_features
    
    # Crear características de Fourier
    def create_simple_fourier_features(df):
        df = df.copy()
        df['HORA_SIN'] = np.sin(2 * np.pi * df['HORA'] / 24)
        df['HORA_COS'] = np.cos(2 * np.pi * df['HORA'] / 24)
        df['DIA_SEMANA_SIN'] = np.sin(2 * np.pi * df['DIA_SEMANA'] / 7)
        df['DIA_SEMANA_COS'] = np.cos(2 * np.pi * df['DIA_SEMANA'] / 7)
        df['DIA_NUM_SIN'] = np.sin(2 * np.pi * df['DIA_NUM'] / 31)
        df['DIA_NUM_COS'] = np.cos(2 * np.pi * df['DIA_NUM'] / 31)
        df['HORA_SIN_2'] = np.sin(4 * np.pi * df['HORA'] / 24)
        df['HORA_COS_2'] = np.cos(4 * np.pi * df['HORA'] / 24)
        return df
    
    # Analizar día 31 (final del mes)
    current_date = datetime(2025, 7, 31).date()
    
    print(f"📅 ANALIZANDO DÍA 31 DE JULIO (FINAL DEL MES):")
    print(f"   Fecha actual: {current_date}")
    
    # Datos históricos para entrenamiento (hasta el día anterior)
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
    
    print(f"📊 Entrenamiento: {len(train_data)} registros")
    print(f"📊 Prueba: {len(test_data)} registros")
    
    # Verificar que tenemos datos del día 25
    day_25_data = test_data[test_data['FECHA_DATE'] == datetime(2025, 7, 25).date()]
    print(f"📊 Datos del día 25: {len(day_25_data)} registros")
    
    if len(day_25_data) > 0:
        print(f"   • EJECUTADO máximo del día 25: {day_25_data['EJECUTADO'].max():.2f} MW")
        print(f"   • PROG_DIARIA promedio del día 25: {day_25_data['PROG_DIARIA'].mean():.2f} MW")
        print(f"   • PROG_SEMANAL promedio del día 25: {day_25_data['PROG_SEMANAL'].mean():.2f} MW")
    
    # Verificar que tenemos datos del día 25 en entrenamiento
    day_25_train = train_data[train_data['FECHA_DATE'] == datetime(2025, 7, 25).date()]
    print(f"📊 Datos del día 25 en entrenamiento: {len(day_25_train)} registros")
    
    if len(day_25_train) > 0:
        print(f"   • EJECUTADO máximo del día 25 en entrenamiento: {day_25_train['EJECUTADO'].max():.2f} MW")
        print(f"   • PROG_DIARIA promedio del día 25 en entrenamiento: {day_25_train['PROG_DIARIA'].mean():.2f} MW")
        print(f"   • PROG_SEMANAL promedio del día 25 en entrenamiento: {day_25_train['PROG_SEMANAL'].mean():.2f} MW")
    
    # Crear características de Fourier
    train_data_fourier = create_simple_fourier_features(train_data)
    test_data_fourier = create_simple_fourier_features(test_data)
    
    # Preparar datos
    X_train = train_data_fourier[all_features].values
    y_train = train_data_fourier['EJECUTADO'].values
    X_test = test_data_fourier[all_features].values
    y_test = test_data_fourier['EJECUTADO'].values
    
    print(f"📊 Características: {X_train.shape}")
    
    # Normalizar características
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Entrenar Ridge Regression
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Predecir
    y_pred = model.predict(X_test_scaled)
    
    # Análisis por día
    test_data_fourier['PREDICTED'] = y_pred
    daily_maxes_real = test_data_fourier.groupby('FECHA_DATE')['EJECUTADO'].max()
    daily_maxes_pred = test_data_fourier.groupby('FECHA_DATE')['PREDICTED'].max()
    
    max_day_real = daily_maxes_real.idxmax()
    max_day_pred = daily_maxes_pred.idxmax()
    
    print(f"\n🎯 RESULTADOS:")
    print(f"   • Día máximo REAL: {max_day_real.day}")
    print(f"   • Día máximo PREDICHO: {max_day_pred.day}")
    print(f"   • Valor máximo REAL: {daily_maxes_real.max():.2f} MW")
    print(f"   • Valor máximo PREDICHO: {daily_maxes_pred.max():.2f} MW")
    
    # Análisis detallado del día 25
    day_25_pred_value = daily_maxes_pred.get(datetime(2025, 7, 25).date(), 0)
    print(f"   • Valor predicho del día 25: {day_25_pred_value:.2f} MW")
    
    # Top 10 días predichos
    daily_maxes_pred_sorted = daily_maxes_pred.sort_values(ascending=False)
    print(f"\n🔥 TOP 10 DÍAS PREDICHOS:")
    for i, (date, value) in enumerate(daily_maxes_pred_sorted.head(10).items(), 1):
        day_num = date.day
        print(f"   {i:2d}. Día {day_num:2d}: {value:.2f} MW")
    
    # Análisis de por qué el día 17 es tan predicho
    day_17_data = test_data_fourier[test_data_fourier['FECHA_DATE'] == datetime(2025, 7, 17).date()]
    if len(day_17_data) > 0:
        print(f"\n🔍 ANÁLISIS DEL DÍA 17 (más predicho):")
        print(f"   • EJECUTADO máximo: {day_17_data['EJECUTADO'].max():.2f} MW")
        print(f"   • PROG_DIARIA promedio: {day_17_data['PROG_DIARIA'].mean():.2f} MW")
        print(f"   • PROG_SEMANAL promedio: {day_17_data['PROG_SEMANAL'].mean():.2f} MW")
        print(f"   • Valor predicho: {daily_maxes_pred.get(datetime(2025, 7, 17).date(), 0):.2f} MW")
    
    # Comparar características del día 17 vs día 25
    print(f"\n🔍 COMPARACIÓN DÍA 17 vs DÍA 25:")
    print(f"   DÍA 17:")
    print(f"      • PROG_DIARIA promedio: {day_17_data['PROG_DIARIA'].mean():.2f} MW")
    print(f"      • PROG_SEMANAL promedio: {day_17_data['PROG_SEMANAL'].mean():.2f} MW")
    print(f"      • EJECUTADO máximo: {day_17_data['EJECUTADO'].max():.2f} MW")
    
    print(f"   DÍA 25:")
    print(f"      • PROG_DIARIA promedio: {day_25_data['PROG_DIARIA'].mean():.2f} MW")
    print(f"      • PROG_SEMANAL promedio: {day_25_data['PROG_SEMANAL'].mean():.2f} MW")
    print(f"      • EJECUTADO máximo: {day_25_data['EJECUTADO'].max():.2f} MW")
    
    # Diferencia en características
    diff_prog_diaria = day_17_data['PROG_DIARIA'].mean() - day_25_data['PROG_DIARIA'].mean()
    diff_prog_semanal = day_17_data['PROG_SEMANAL'].mean() - day_25_data['PROG_SEMANAL'].mean()
    diff_ejecutado = day_17_data['EJECUTADO'].max() - day_25_data['EJECUTADO'].max()
    
    print(f"\n📊 DIFERENCIAS (DÍA 17 - DÍA 25):")
    print(f"   • PROG_DIARIA: {diff_prog_diaria:+.2f} MW")
    print(f"   • PROG_SEMANAL: {diff_prog_semanal:+.2f} MW")
    print(f"   • EJECUTADO: {diff_ejecutado:+.2f} MW")
    
    # Análisis de coeficientes del modelo
    print(f"\n🔍 ANÁLISIS DE COEFICIENTES DEL MODELO:")
    feature_names = all_features
    coefficients = model.coef_
    
    print(f"   Coeficientes más importantes:")
    coef_sorted = sorted(zip(feature_names, coefficients), key=lambda x: abs(x[1]), reverse=True)
    
    for i, (name, coef) in enumerate(coef_sorted[:10], 1):
        print(f"   {i:2d}. {name:15s}: {coef:+.4f}")
    
    print(f"\n🎉 DEBUG COMPLETADO")
    print("=" * 70)

if __name__ == "__main__":
    debug_end_of_month_prediction()


