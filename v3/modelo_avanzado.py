import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import lightgbm as lgb
from datetime import datetime

print("=== MODELO AVANZADO PREDICTIVO DEMANDA ELECTRICA VESPERTINA JULIO 2025 ===")
print()

# Cargar datos
print("1. Cargando datos...")
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])
print(f"   Datos cargados: {df.shape[0]} registros")
print(f"   Rango fechas: {df['FECHA'].min()} a {df['FECHA'].max()}")

# Crear variables temporales avanzadas
print("\n2. Creando variables temporales avanzadas...")
df['ANO'] = df['FECHA'].dt.year
df['MES'] = df['FECHA'].dt.month
df['DIA'] = df['FECHA'].dt.day
df['DIA_ANO'] = df['FECHA'].dt.dayofyear
df['SEMANA_ANO'] = df['FECHA'].dt.isocalendar().week
df['FIN_SEMANA'] = (df['DIA_NUM'] >= 6).astype(int)
df['FESTIVO'] = 0

# Variables ciclicas mejoradas
df['HORA_SIN'] = np.sin(2 * np.pi * df['HORA'] / 24)
df['HORA_COS'] = np.cos(2 * np.pi * df['HORA'] / 24)
df['MES_SIN'] = np.sin(2 * np.pi * df['MES'] / 12)
df['MES_COS'] = np.cos(2 * np.pi * df['MES'] / 12)
df['DIA_SIN'] = np.sin(2 * np.pi * df['DIA_ANO'] / 365)
df['DIA_COS'] = np.cos(2 * np.pi * df['DIA_ANO'] / 365)

# Variables de demanda historica mejoradas
df = df.sort_values('FECHA')
df['DEMANDA_MA_7D'] = df['EJECUTADO'].rolling(window=336, min_periods=1).mean()
df['DEMANDA_MA_30D'] = df['EJECUTADO'].rolling(window=1440, min_periods=1).mean()
df['DEMANDA_STD_7D'] = df['EJECUTADO'].rolling(window=336, min_periods=1).std()
df['DEMANDA_LAG_1'] = df['EJECUTADO'].shift(1)
df['DEMANDA_LAG_2'] = df['EJECUTADO'].shift(2)
df['DEMANDA_LAG_24'] = df['EJECUTADO'].shift(48)

# Codificar variables categoricas
le = LabelEncoder()
df['DIA_SEMANA_ENCODED'] = le.fit_transform(df['DIA_SEMANA'])

# Filtrar horario vespertino
df['ES_VESPERTINO'] = ((df['HORA'] >= 18) & (df['HORA'] <= 23)).astype(int)
vespertino_data = df[df['ES_VESPERTINO'] == 1]

print(f"   Registros horario vespertino: {len(vespertino_data)}")
print(f"   Demanda promedio vespertina: {vespertino_data['EJECUTADO'].mean():.2f} MW")
print(f"   Demanda maxima vespertina: {vespertino_data['EJECUTADO'].max():.2f} MW")

# Analisis julio historico
julio_data = df[df['MES'] == 7]
julio_vespertino = julio_data[julio_data['ES_VESPERTINO'] == 1]
print(f"\n   Datos julio historico:")
print(f"   Registros vespertinos julio: {len(julio_vespertino)}")
print(f"   Demanda promedio vespertina julio: {julio_vespertino['EJECUTADO'].mean():.2f} MW")
print(f"   Demanda maxima vespertina julio: {julio_vespertino['EJECUTADO'].max():.2f} MW")

# Preparar datos de entrenamiento
print("\n3. Preparando datos de entrenamiento...")
train_data = df[df['FECHA'] < '2025-07-01'].copy()

feature_columns = [
    'HORA', 'DIA_NUM', 'ANO', 'MES', 'DIA', 'DIA_ANO', 'SEMANA_ANO',
    'FIN_SEMANA', 'FESTIVO', 'DIA_SEMANA_ENCODED',
    'HORA_SIN', 'HORA_COS', 'MES_SIN', 'MES_COS', 'DIA_SIN', 'DIA_COS',
    'DEMANDA_MA_7D', 'DEMANDA_MA_30D', 'DEMANDA_STD_7D',
    'DEMANDA_LAG_1', 'DEMANDA_LAG_2', 'DEMANDA_LAG_24',
    'PROG_DIARIA', 'PROG_SEMANAL'
]

# Eliminar filas con valores nulos
train_data = train_data.dropna(subset=feature_columns + ['EJECUTADO'])
print(f"   Datos entrenamiento: {len(train_data)} registros")

X = train_data[feature_columns]
y = train_data['EJECUTADO']

# Escalar caracteristicas
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dividir datos
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Definir modelos para comparar
print("\n4. Evaluando multiples modelos...")
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'LightGBM': lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=0.1),
    'SVR': SVR(kernel='rbf', C=1.0),
    'Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), random_state=42, max_iter=500)
}

# Evaluar cada modelo
model_scores = {}
for name, model in models.items():
    print(f"   Entrenando {name}...")
    
    # Entrenar modelo
    model.fit(X_train, y_train)
    
    # Predicciones
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    
    # Metricas
    train_r2 = r2_score(y_train, y_pred_train)
    val_r2 = r2_score(y_val, y_pred_val)
    val_mae = mean_absolute_error(y_val, y_pred_val)
    val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')
    
    model_scores[name] = {
        'model': model,
        'train_r2': train_r2,
        'val_r2': val_r2,
        'val_mae': val_mae,
        'val_rmse': val_rmse,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    
    print(f"      R2 validacion: {val_r2:.4f}")
    print(f"      MAE: {val_mae:.2f} MW")
    print(f"      RMSE: {val_rmse:.2f} MW")
    print(f"      CV R2: {cv_scores.mean():.4f} (+/-{cv_scores.std():.4f})")

# Seleccionar mejor modelo
best_model_name = max(model_scores.keys(), key=lambda k: model_scores[k]['val_r2'])
best_model = model_scores[best_model_name]['model']

print(f"\n5. Mejor modelo seleccionado: {best_model_name}")
print(f"   R2 validacion: {model_scores[best_model_name]['val_r2']:.4f}")
print(f"   MAE: {model_scores[best_model_name]['val_mae']:.2f} MW")

# Crear datos para julio 2025
print("\n6. Creando predicciones para julio 2025...")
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
        'SEMANA_ANO': fecha.isocalendar()[1],
        'FIN_SEMANA': 1 if dia_num >= 5 else 0,
        'FESTIVO': 0,
        'DIA_SEMANA_ENCODED': le.transform([dia_semana])[0],
        'HORA_SIN': np.sin(2 * np.pi * hora / 24),
        'HORA_COS': np.cos(2 * np.pi * hora / 24),
        'MES_SIN': np.sin(2 * np.pi * 7 / 12),
        'MES_COS': np.cos(2 * np.pi * 7 / 12),
        'DIA_SIN': np.sin(2 * np.pi * fecha.timetuple().tm_yday / 365),
        'DIA_COS': np.cos(2 * np.pi * fecha.timetuple().tm_yday / 365),
        'DEMANDA_MA_7D': avg_ejecutado,
        'DEMANDA_MA_30D': avg_ejecutado,
        'DEMANDA_STD_7D': historical_july['EJECUTADO'].std() if len(historical_july) > 0 else 500,
        'DEMANDA_LAG_1': avg_ejecutado,
        'DEMANDA_LAG_2': avg_ejecutado,
        'DEMANDA_LAG_24': avg_ejecutado,
        'PROG_DIARIA': avg_prog_diaria,
        'PROG_SEMANAL': avg_prog_semanal,
        'ES_VESPERTINO': 1 if 18 <= hora <= 23 else 0
    })

july_2025_df = pd.DataFrame(july_2025_data)

# Hacer predicciones con el mejor modelo
X_july = july_2025_df[feature_columns]
X_july_scaled = scaler.transform(X_july)
predictions = best_model.predict(X_july_scaled)
july_2025_df['PREDICCION'] = predictions

# Filtrar horario vespertino
vespertino_july = july_2025_df[july_2025_df['ES_VESPERTINO'] == 1]

# Encontrar maximo
max_idx = vespertino_july['PREDICCION'].idxmax()
max_prediction = vespertino_july.loc[max_idx]

print("\n=== RESULTADO FINAL AVANZADO ===")
print(f"MODELO SELECCIONADO: {best_model_name}")
print(f"FECHA DEL MAXIMO: {max_prediction['FECHA']}")
print(f"HORA: {max_prediction['HORA']:02d}:00")
print(f"DEMANDA MAXIMA PREDICHA: {max_prediction['PREDICCION']:.2f} MW")

print(f"\nEstadisticas horario vespertino julio 2025:")
print(f"Promedio: {vespertino_july['PREDICCION'].mean():.2f} MW")
print(f"Minimo: {vespertino_july['PREDICCION'].min():.2f} MW")
print(f"Maximo: {vespertino_july['PREDICCION'].max():.2f} MW")
print(f"Desviacion estandar: {vespertino_july['PREDICCION'].std():.2f} MW")

print(f"\nComparacion de modelos:")
for name, scores in model_scores.items():
    print(f"{name}: R2 = {scores['val_r2']:.4f}, MAE = {scores['val_mae']:.2f}")

# Guardar resultados avanzados
with open('resultado_avanzado.txt', 'w', encoding='utf-8') as f:
    f.write(f"PREDICCION AVANZADA DEMANDA MAXIMA VESPERTINA JULIO 2025\n")
    f.write(f"======================================================\n\n")
    f.write(f"MODELO SELECCIONADO: {best_model_name}\n")
    f.write(f"R2 validacion: {model_scores[best_model_name]['val_r2']:.4f}\n")
    f.write(f"MAE: {model_scores[best_model_name]['val_mae']:.2f} MW\n")
    f.write(f"RMSE: {model_scores[best_model_name]['val_rmse']:.2f} MW\n\n")
    f.write(f"PREDICCION PRINCIPAL:\n")
    f.write(f"Fecha del maximo: {max_prediction['FECHA']}\n")
    f.write(f"Hora: {max_prediction['HORA']:02d}:00\n")
    f.write(f"Demanda maxima predicha: {max_prediction['PREDICCION']:.2f} MW\n\n")
    f.write(f"Estadisticas horario vespertino julio 2025:\n")
    f.write(f"Promedio: {vespertino_july['PREDICCION'].mean():.2f} MW\n")
    f.write(f"Minimo: {vespertino_july['PREDICCION'].min():.2f} MW\n")
    f.write(f"Maximo: {vespertino_july['PREDICCION'].max():.2f} MW\n")
    f.write(f"Desviacion estandar: {vespertino_july['PREDICCION'].std():.2f} MW\n\n")
    f.write(f"COMPARACION DE MODELOS:\n")
    for name, scores in model_scores.items():
        f.write(f"{name}: R2 = {scores['val_r2']:.4f}, MAE = {scores['val_mae']:.2f}, RMSE = {scores['val_rmse']:.2f}\n")
    f.write(f"\nDatos entrenamiento: {len(train_data)} registros\n")
    f.write(f"Periodo entrenamiento: {train_data['FECHA'].min()} a {train_data['FECHA'].max()}\n")
    f.write(f"Caracteristicas utilizadas: {len(feature_columns)}\n")

print("\nResultado avanzado guardado en 'resultado_avanzado.txt'")
print("=== ANALISIS AVANZADO COMPLETADO ===")

