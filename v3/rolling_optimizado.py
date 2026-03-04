import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
import xgboost as xgb
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("=== ENTRENAMIENTO ROLLING WINDOW OPTIMIZADO ===")
print()

# Cargar datos
print("1. Cargando datos...")
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])

# Crear variables temporales
print("2. Creando variables temporales...")
df['ANO'] = df['FECHA'].dt.year
df['MES'] = df['FECHA'].dt.month
df['DIA'] = df['FECHA'].dt.day
df['DIA_ANO'] = df['FECHA'].dt.dayofyear
df['FIN_SEMANA'] = (df['DIA_NUM'] >= 6).astype(int)

# Variables ciclicas
df['HORA_SIN'] = np.sin(2 * np.pi * df['HORA'] / 24)
df['HORA_COS'] = np.cos(2 * np.pi * df['HORA'] / 24)
df['MES_SIN'] = np.sin(2 * np.pi * df['MES'] / 12)
df['MES_COS'] = np.cos(2 * np.pi * df['MES'] / 12)

# Variables de demanda historica
df = df.sort_values('FECHA')
df['DEMANDA_MA_7D'] = df['EJECUTADO'].rolling(window=336, min_periods=1).mean()
df['DEMANDA_LAG_24'] = df['EJECUTADO'].shift(48)

# Codificar variables categoricas
le = LabelEncoder()
df['DIA_SEMANA_ENCODED'] = le.fit_transform(df['DIA_SEMANA'])

# Filtrar horario vespertino
df['ES_VESPERTINO'] = ((df['HORA'] >= 18) & (df['HORA'] <= 23)).astype(int)

# Definir caracteristicas
feature_columns = [
    'HORA', 'DIA_NUM', 'ANO', 'MES', 'DIA', 'DIA_ANO', 'FIN_SEMANA',
    'DIA_SEMANA_ENCODED', 'HORA_SIN', 'HORA_COS', 'MES_SIN', 'MES_COS',
    'DEMANDA_MA_7D', 'DEMANDA_LAG_24', 'PROG_DIARIA', 'PROG_SEMANAL'
]

# Eliminar filas con valores nulos
df = df.dropna(subset=feature_columns + ['EJECUTADO'])

print(f"   Datos totales: {len(df)} registros")
print(f"   Rango fechas: {df['FECHA'].min()} a {df['FECHA'].max()}")

# Definir modelos (solo los mejores)
models = {
    'XGBoost': xgb.XGBRegressor(n_estimators=30, random_state=42, n_jobs=-1),
    'Random Forest': RandomForestRegressor(n_estimators=30, random_state=42, n_jobs=-1)
}

# Crear fechas de reentrenamiento (cada 7 dias para optimizar)
print("\n3. Configurando fechas de reentrenamiento...")
fechas_reentrenamiento = pd.date_range(start='2024-07-01', end='2025-06-30', freq='7D')
print(f"   Fechas de reentrenamiento: {len(fechas_reentrenamiento)} semanas")

# Almacenar resultados de rolling training
rolling_results = {
    'fecha_reentrenamiento': [],
    'modelo': [],
    'r2_score': [],
    'mae_score': [],
    'prediccion_max_julio_2025': [],
    'fecha_max_julio_2025': [],
    'hora_max_julio_2025': [],
    'datos_entrenamiento': []
}

print("\n4. Iniciando entrenamiento rolling...")

# Procesar cada fecha de reentrenamiento
for i, fecha_reentrenamiento in enumerate(fechas_reentrenamiento):
    print(f"   Procesando: {fecha_reentrenamiento.strftime('%Y-%m-%d')} ({i+1}/{len(fechas_reentrenamiento)})")
    
    # Filtrar datos hasta la fecha de reentrenamiento
    train_data = df[df['FECHA'] <= fecha_reentrenamiento].copy()
    
    if len(train_data) < 1000:  # Necesitamos suficientes datos para entrenar
        continue
    
    # Preparar datos de entrenamiento
    X = train_data[feature_columns]
    y = train_data['EJECUTADO']
    
    # Escalar caracteristicas
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Dividir datos (80% entrenamiento, 20% validacion)
    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # Entrenar cada modelo
    for model_name, model in models.items():
        # Crear nueva instancia del modelo
        if model_name == 'XGBoost':
            current_model = xgb.XGBRegressor(n_estimators=30, random_state=42, n_jobs=-1)
        else:  # Random Forest
            current_model = RandomForestRegressor(n_estimators=30, random_state=42, n_jobs=-1)
        
        # Entrenar modelo
        current_model.fit(X_train, y_train)
        
        # Evaluar modelo
        y_pred_val = current_model.predict(X_val)
        r2 = r2_score(y_val, y_pred_val)
        mae = mean_absolute_error(y_val, y_pred_val)
        
        # Crear datos para prediccion de julio 2025
        july_2025_dates = pd.date_range(start='2025-07-01', end='2025-07-31', freq='30min')
        
        july_2025_data = []
        for fecha in july_2025_dates:
            hora = fecha.hour + fecha.minute/60
            dia_semana = fecha.strftime('%A')
            dia_num = fecha.weekday()
            
            # Usar valores promedio historicos para variables de demanda
            historical_july = train_data[(train_data['MES'] == 7) & (train_data['HORA'] == int(hora))]
            avg_ejecutado = historical_july['EJECUTADO'].mean() if len(historical_july) > 0 else 7000
            avg_prog_diaria = historical_july['PROG_DIARIA'].mean() if len(historical_july) > 0 else 7000
            avg_prog_semanal = historical_july['PROG_SEMANAL'].mean() if len(historical_july) > 0 else 7000
            
            july_2025_data.append({
                'FECHA': fecha,
                'HORA': int(hora),
                'DIA_NUM': dia_num,
                'ANO': 2025,
                'MES': 7,
                'DIA': fecha.day,
                'DIA_ANO': fecha.timetuple().tm_yday,
                'FIN_SEMANA': 1 if dia_num >= 5 else 0,
                'DIA_SEMANA_ENCODED': le.transform([dia_semana])[0],
                'HORA_SIN': np.sin(2 * np.pi * hora / 24),
                'HORA_COS': np.cos(2 * np.pi * hora / 24),
                'MES_SIN': np.sin(2 * np.pi * 7 / 12),
                'MES_COS': np.cos(2 * np.pi * 7 / 12),
                'DEMANDA_MA_7D': avg_ejecutado,
                'DEMANDA_LAG_24': avg_ejecutado,
                'PROG_DIARIA': avg_prog_diaria,
                'PROG_SEMANAL': avg_prog_semanal,
                'ES_VESPERTINO': 1 if 18 <= hora <= 23 else 0
            })
        
        july_2025_df = pd.DataFrame(july_2025_data)
        
        # Hacer predicciones para julio 2025
        X_july = july_2025_df[feature_columns]
        X_july_scaled = scaler.transform(X_july)
        predictions = current_model.predict(X_july_scaled)
        july_2025_df['PREDICCION'] = predictions
        
        # Filtrar solo horario vespertino
        vespertino_july = july_2025_df[july_2025_df['ES_VESPERTINO'] == 1]
        
        # Encontrar maximo vespertino
        if len(vespertino_july) > 0:
            max_idx = vespertino_july['PREDICCION'].idxmax()
            max_prediction = vespertino_july.loc[max_idx]
            
            # Guardar resultados
            rolling_results['fecha_reentrenamiento'].append(fecha_reentrenamiento)
            rolling_results['modelo'].append(model_name)
            rolling_results['r2_score'].append(r2)
            rolling_results['mae_score'].append(mae)
            rolling_results['prediccion_max_julio_2025'].append(max_prediction['PREDICCION'])
            rolling_results['fecha_max_julio_2025'].append(max_prediction['FECHA'])
            rolling_results['hora_max_julio_2025'].append(max_prediction['HORA'])
            rolling_results['datos_entrenamiento'].append(len(train_data))

print("\n5. Analizando resultados...")

# Convertir resultados a DataFrame
results_df = pd.DataFrame(rolling_results)

# Analizar evolucion de predicciones
print("\n=== ANALISIS DE EVOLUCION DE PREDICCIONES ===")

# Para cada modelo, analizar como cambian las predicciones
for model_name in models.keys():
    model_results = results_df[results_df['modelo'] == model_name].copy()
    model_results = model_results.sort_values('fecha_reentrenamiento')
    
    print(f"\n--- {model_name} ---")
    print(f"Predicciones analizadas: {len(model_results)}")
    
    if len(model_results) > 0:
        # Estadisticas de evolucion
        pred_inicial = model_results['prediccion_max_julio_2025'].iloc[0]
        pred_final = model_results['prediccion_max_julio_2025'].iloc[-1]
        cambio_total = pred_final - pred_inicial
        
        print(f"Prediccion inicial: {pred_inicial:.2f} MW")
        print(f"Prediccion final: {pred_final:.2f} MW")
        print(f"Cambio total: {cambio_total:.2f} MW")
        print(f"Rango de predicciones: {model_results['prediccion_max_julio_2025'].min():.2f} - {model_results['prediccion_max_julio_2025'].max():.2f} MW")
        print(f"Desviacion estandar: {model_results['prediccion_max_julio_2025'].std():.2f} MW")
        
        # Evolucion de precision
        r2_inicial = model_results['r2_score'].iloc[0]
        r2_final = model_results['r2_score'].iloc[-1]
        print(f"R2 inicial: {r2_inicial:.4f}")
        print(f"R2 final: {r2_final:.4f}")
        print(f"Mejora R2: {r2_final - r2_inicial:.4f}")
        
        # Evolucion de datos de entrenamiento
        datos_inicial = model_results['datos_entrenamiento'].iloc[0]
        datos_final = model_results['datos_entrenamiento'].iloc[-1]
        print(f"Datos entrenamiento inicial: {datos_inicial:,}")
        print(f"Datos entrenamiento final: {datos_final:,}")
        print(f"Incremento datos: {datos_final - datos_inicial:,}")

# Encontrar predicciones finales (ultimo reentrenamiento)
print(f"\n=== PREDICCIONES FINALES (ULTIMO REENTRENAMIENTO) ===")
ultimo_reentrenamiento = results_df['fecha_reentrenamiento'].max()
predicciones_finales = results_df[results_df['fecha_reentrenamiento'] == ultimo_reentrenamiento]

print(f"Fecha ultimo reentrenamiento: {ultimo_reentrenamiento}")
print(f"Datos utilizados hasta: {ultimo_reentrenamiento}")

for _, row in predicciones_finales.iterrows():
    print(f"\n{row['modelo']}:")
    print(f"   Demanda maxima predicha: {row['prediccion_max_julio_2025']:.2f} MW")
    print(f"   Fecha del maximo: {row['fecha_max_julio_2025']}")
    print(f"   Hora del maximo: {row['hora_max_julio_2025']:02d}:00")
    print(f"   R2 score: {row['r2_score']:.4f}")
    print(f"   MAE: {row['mae_score']:.2f} MW")
    print(f"   Datos entrenamiento: {row['datos_entrenamiento']:,}")

# Analizar estabilidad de predicciones
print(f"\n=== ANALISIS DE ESTABILIDAD ===")
for model_name in models.keys():
    model_results = results_df[results_df['modelo'] == model_name].copy()
    model_results = model_results.sort_values('fecha_reentrenamiento')
    
    if len(model_results) > 1:
        # Calcular variabilidad
        predicciones = model_results['prediccion_max_julio_2025'].values
        variabilidad = np.std(predicciones)
        coeficiente_variacion = variabilidad / np.mean(predicciones) * 100
        
        print(f"\n{model_name}:")
        print(f"   Variabilidad: {variabilidad:.2f} MW")
        print(f"   Coeficiente de variacion: {coeficiente_variacion:.2f}%")
        
        # Tendencia
        if len(predicciones) >= 3:
            tendencia = np.polyfit(range(len(predicciones)), predicciones, 1)[0]
            print(f"   Tendencia: {tendencia:.2f} MW por semana")
            if tendencia > 0:
                print(f"   Tendencia: CRECIENTE")
            elif tendencia < 0:
                print(f"   Tendencia: DECRECIENTE")
            else:
                print(f"   Tendencia: ESTABLE")

# Guardar resultados completos
print(f"\n6. Guardando resultados...")

# Guardar DataFrame completo
results_df.to_csv('rolling_training_results.csv', index=False)

# Crear reporte de evolucion
with open('reporte_rolling_training.txt', 'w', encoding='utf-8') as f:
    f.write("REPORTE ENTRENAMIENTO ROLLING WINDOW OPTIMIZADO\n")
    f.write("=" * 60 + "\n\n")
    
    f.write(f"Configuracion:\n")
    f.write(f"- Fechas de reentrenamiento: {len(fechas_reentrenamiento)} semanas\n")
    f.write(f"- Periodo: {fechas_reentrenamiento[0]} a {fechas_reentrenamiento[-1]}\n")
    f.write(f"- Frecuencia: Cada 7 dias\n")
    f.write(f"- Modelos evaluados: {len(models)}\n\n")
    
    f.write("PREDICCIONES FINALES (ULTIMO REENTRENAMIENTO):\n")
    f.write("-" * 50 + "\n")
    for _, row in predicciones_finales.iterrows():
        f.write(f"{row['modelo']}:\n")
        f.write(f"  Demanda maxima: {row['prediccion_max_julio_2025']:.2f} MW\n")
        f.write(f"  Fecha maximo: {row['fecha_max_julio_2025']}\n")
        f.write(f"  Hora maximo: {row['hora_max_julio_2025']:02d}:00\n")
        f.write(f"  R2 score: {row['r2_score']:.4f}\n")
        f.write(f"  MAE: {row['mae_score']:.2f} MW\n")
        f.write(f"  Datos entrenamiento: {row['datos_entrenamiento']:,}\n\n")
    
    f.write("EVOLUCION DE PREDICCIONES POR MODELO:\n")
    f.write("-" * 40 + "\n")
    for model_name in models.keys():
        model_results = results_df[results_df['modelo'] == model_name].copy()
        model_results = model_results.sort_values('fecha_reentrenamiento')
        
        if len(model_results) > 0:
            f.write(f"{model_name}:\n")
            f.write(f"  Prediccion inicial: {model_results['prediccion_max_julio_2025'].iloc[0]:.2f} MW\n")
            f.write(f"  Prediccion final: {model_results['prediccion_max_julio_2025'].iloc[-1]:.2f} MW\n")
            f.write(f"  Cambio total: {model_results['prediccion_max_julio_2025'].iloc[-1] - model_results['prediccion_max_julio_2025'].iloc[0]:.2f} MW\n")
            f.write(f"  Rango: {model_results['prediccion_max_julio_2025'].min():.2f} - {model_results['prediccion_max_julio_2025'].max():.2f} MW\n")
            f.write(f"  Desviacion: {model_results['prediccion_max_julio_2025'].std():.2f} MW\n")
            f.write(f"  R2 inicial: {model_results['r2_score'].iloc[0]:.4f}\n")
            f.write(f"  R2 final: {model_results['r2_score'].iloc[-1]:.4f}\n")
            f.write(f"  Datos inicial: {model_results['datos_entrenamiento'].iloc[0]:,}\n")
            f.write(f"  Datos final: {model_results['datos_entrenamiento'].iloc[-1]:,}\n\n")

print("\nArchivos generados:")
print("   - rolling_training_results.csv")
print("   - reporte_rolling_training.txt")

print("\n=== ENTRENAMIENTO ROLLING COMPLETADO ===")
print("El modelo se ha reentrenado semanalmente simulando un escenario real")
print("donde se actualiza con nuevos datos cada semana")

