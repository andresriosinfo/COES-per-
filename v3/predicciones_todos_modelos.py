import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
import xgboost as xgb
from datetime import datetime

print("=== PREDICCIONES DE TODOS LOS MODELOS - JULIO 2025 ===")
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

# Preparar datos de entrenamiento
print("3. Preparando datos de entrenamiento...")
train_data = df[df['FECHA'] < '2025-07-01'].copy()

feature_columns = [
    'HORA', 'DIA_NUM', 'ANO', 'MES', 'DIA', 'DIA_ANO', 'FIN_SEMANA',
    'DIA_SEMANA_ENCODED', 'HORA_SIN', 'HORA_COS', 'MES_SIN', 'MES_COS',
    'DEMANDA_MA_7D', 'DEMANDA_LAG_24', 'PROG_DIARIA', 'PROG_SEMANAL'
]

# Eliminar filas con valores nulos
train_data = train_data.dropna(subset=feature_columns + ['EJECUTADO'])

X = train_data[feature_columns]
y = train_data['EJECUTADO']

# Escalar caracteristicas
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dividir datos
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Definir todos los modelos
print("4. Entrenando todos los modelos...")
models = {
    'Random Forest': RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBRegressor(n_estimators=50, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=50, random_state=42),
    'Ridge': Ridge(alpha=1.0)
}

# Entrenar todos los modelos
trained_models = {}
model_scores = {}

for name, model in models.items():
    print(f"   Entrenando {name}...")
    
    # Entrenar modelo
    model.fit(X_train, y_train)
    trained_models[name] = model
    
    # Evaluar modelo
    y_pred_val = model.predict(X_val)
    val_r2 = r2_score(y_val, y_pred_val)
    val_mae = mean_absolute_error(y_val, y_pred_val)
    
    model_scores[name] = {
        'val_r2': val_r2,
        'val_mae': val_mae
    }
    
    print(f"      R2 validacion: {val_r2:.4f}")
    print(f"      MAE: {val_mae:.2f} MW")

# Crear datos para julio 2025
print("\n5. Creando predicciones para julio 2025...")
july_2025_dates = pd.date_range(start='2025-07-01', end='2025-07-31', freq='30min')

july_2025_data = []
for fecha in july_2025_dates:
    hora = fecha.hour + fecha.minute/60
    dia_semana = fecha.strftime('%A')
    dia_num = fecha.weekday()
    
    # Valores promedio historicos
    historical_july = df[(df['MES'] == 7) & (df['HORA'] == int(hora))]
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

# Preparar caracteristicas para prediccion
X_july = july_2025_df[feature_columns]
X_july_scaled = scaler.transform(X_july)

# Hacer predicciones con todos los modelos
print("\n6. Generando predicciones con todos los modelos...")
predictions_all_models = {}

for name, model in trained_models.items():
    predictions = model.predict(X_july_scaled)
    predictions_all_models[name] = predictions
    july_2025_df[f'PREDICCION_{name.replace(" ", "_")}'] = predictions
    print(f"   Predicciones generadas para {name}")

# Filtrar solo horario vespertino
vespertino_july = july_2025_df[july_2025_df['ES_VESPERTINO'] == 1]

print("\n=== PREDICCIONES DE TODOS LOS MODELOS ===")
print("=" * 60)

# Encontrar maximos para cada modelo
maximos_por_modelo = {}
for name in models.keys():
    col_name = f'PREDICCION_{name.replace(" ", "_")}'
    max_idx = vespertino_july[col_name].idxmax()
    max_prediction = vespertino_july.loc[max_idx]
    maximos_por_modelo[name] = {
        'fecha': max_prediction['FECHA'],
        'hora': max_prediction['HORA'],
        'demanda': max_prediction[col_name],
        'dia': max_prediction['DIA']
    }

# Mostrar resultados por modelo
for name, max_data in maximos_por_modelo.items():
    print(f"\n🤖 MODELO: {name}")
    print(f"   📅 Fecha del maximo: {max_data['fecha']}")
    print(f"   ⏰ Hora: {max_data['hora']:02d}:00")
    print(f"   📊 Demanda maxima: {max_data['demanda']:.2f} MW")
    print(f"   📈 Dia del mes: {max_data['dia']}")
    print(f"   🎯 R2 validacion: {model_scores[name]['val_r2']:.4f}")
    print(f"   📏 MAE: {model_scores[name]['val_mae']:.2f} MW")

# Estadisticas por modelo
print(f"\n📊 ESTADISTICAS POR MODELO (HORARIO VESPERTINO JULIO 2025):")
print("=" * 70)

for name in models.keys():
    col_name = f'PREDICCION_{name.replace(" ", "_")}'
    stats = vespertino_july[col_name]
    print(f"\n🤖 {name}:")
    print(f"   📊 Promedio: {stats.mean():.2f} MW")
    print(f"   📉 Minimo: {stats.min():.2f} MW")
    print(f"   📈 Maximo: {stats.max():.2f} MW")
    print(f"   📏 Desviacion: {stats.std():.2f} MW")

# Comparacion de maximos
print(f"\n🏆 COMPARACION DE MAXIMOS:")
print("=" * 40)
maximos_ordenados = sorted(maximos_por_modelo.items(), key=lambda x: x[1]['demanda'], reverse=True)

for i, (name, max_data) in enumerate(maximos_ordenados, 1):
    print(f"{i}. {name}: {max_data['demanda']:.2f} MW ({max_data['fecha'].strftime('%d/%m')} {max_data['hora']:02d}:00)")

# Guardar resultados completos
print(f"\n7. Guardando resultados completos...")

# Crear DataFrame con todas las predicciones
resultados_completos = vespertino_july[['FECHA', 'HORA', 'DIA', 'DIA_SEMANA_ENCODED']].copy()
for name in models.keys():
    col_name = f'PREDICCION_{name.replace(" ", "_")}'
    resultados_completos[name] = vespertino_july[col_name]

# Guardar en CSV
resultados_completos.to_csv('predicciones_todos_modelos.csv', index=False)

# Crear reporte detallado
with open('reporte_todos_modelos.txt', 'w', encoding='utf-8') as f:
    f.write("PREDICCIONES DE TODOS LOS MODELOS - DEMANDA VESPERTINA JULIO 2025\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("RESUMEN DE MAXIMOS POR MODELO:\n")
    f.write("-" * 40 + "\n")
    for name, max_data in maximos_ordenados:
        f.write(f"{name}:\n")
        f.write(f"  Fecha: {max_data['fecha']}\n")
        f.write(f"  Hora: {max_data['hora']:02d}:00\n")
        f.write(f"  Demanda maxima: {max_data['demanda']:.2f} MW\n")
        f.write(f"  R2 validacion: {model_scores[name]['val_r2']:.4f}\n")
        f.write(f"  MAE: {model_scores[name]['val_mae']:.2f} MW\n\n")
    
    f.write("ESTADISTICAS POR MODELO:\n")
    f.write("-" * 30 + "\n")
    for name in models.keys():
        col_name = f'PREDICCION_{name.replace(" ", "_")}'
        stats = vespertino_july[col_name]
        f.write(f"{name}:\n")
        f.write(f"  Promedio: {stats.mean():.2f} MW\n")
        f.write(f"  Minimo: {stats.min():.2f} MW\n")
        f.write(f"  Maximo: {stats.max():.2f} MW\n")
        f.write(f"  Desviacion: {stats.std():.2f} MW\n\n")
    
    f.write("COMPARACION DE RENDIMIENTO:\n")
    f.write("-" * 30 + "\n")
    for name, scores in model_scores.items():
        f.write(f"{name}: R2 = {scores['val_r2']:.4f}, MAE = {scores['val_mae']:.2f} MW\n")

print("\n✅ Archivos generados:")
print("   - predicciones_todos_modelos.csv")
print("   - reporte_todos_modelos.txt")

print("\n=== PREDICCIONES COMPLETADAS ===")
print("Todos los modelos han generado sus predicciones para julio 2025")
print("Revisa los archivos generados para analisis detallado")

