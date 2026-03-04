#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelo Predictivo para Demanda Maxima Vespertina - Julio 2025
COES Peru - Sistema Electrico Nacional
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Modelos de Machine Learning
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb

# Configuracion de visualizacion
plt.style.use('default')
sns.set_palette("husl")

class DemandaPredictor:
    def __init__(self, csv_file):
        """Inicializar el predictor con el archivo CSV"""
        self.csv_file = csv_file
        self.df = None
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_and_preprocess_data(self):
        """Cargar y preprocesar los datos"""
        print("Cargando y preprocesando datos...")
        
        # Cargar datos
        self.df = pd.read_csv(self.csv_file)
        
        # Convertir FECHA a datetime
        self.df['FECHA'] = pd.to_datetime(self.df['FECHA'])
        
        # Crear variables temporales adicionales
        self.df['ANO'] = self.df['FECHA'].dt.year
        self.df['MES'] = self.df['FECHA'].dt.month
        self.df['DIA'] = self.df['FECHA'].dt.day
        self.df['DIA_ANO'] = self.df['FECHA'].dt.dayofyear
        self.df['SEMANA_ANO'] = self.df['FECHA'].dt.isocalendar().week
        self.df['FIN_SEMANA'] = (self.df['DIA_NUM'] >= 6).astype(int)
        self.df['FESTIVO'] = 0  # Asumimos no hay festivos por simplicidad
        
        # Variables ciclicas para capturar patrones temporales
        self.df['HORA_SIN'] = np.sin(2 * np.pi * self.df['HORA'] / 24)
        self.df['HORA_COS'] = np.cos(2 * np.pi * self.df['HORA'] / 24)
        self.df['MES_SIN'] = np.sin(2 * np.pi * self.df['MES'] / 12)
        self.df['MES_COS'] = np.cos(2 * np.pi * self.df['MES'] / 12)
        self.df['DIA_SIN'] = np.sin(2 * np.pi * self.df['DIA_ANO'] / 365)
        self.df['DIA_COS'] = np.cos(2 * np.pi * self.df['DIA_ANO'] / 365)
        
        # Variables de demanda historica (promedios moviles)
        self.df = self.df.sort_values('FECHA')
        self.df['DEMANDA_MA_7D'] = self.df['EJECUTADO'].rolling(window=336, min_periods=1).mean()  # 7 dias
        self.df['DEMANDA_MA_30D'] = self.df['EJECUTADO'].rolling(window=1440, min_periods=1).mean()  # 30 dias
        self.df['DEMANDA_STD_7D'] = self.df['EJECUTADO'].rolling(window=336, min_periods=1).std()
        
        # Variables de tendencia
        self.df['DEMANDA_LAG_1'] = self.df['EJECUTADO'].shift(1)
        self.df['DEMANDA_LAG_2'] = self.df['EJECUTADO'].shift(2)
        self.df['DEMANDA_LAG_24'] = self.df['EJECUTADO'].shift(48)  # Mismo horario dia anterior
        
        # Variables especificas para horario vespertino
        self.df['ES_VESPERTINO'] = ((self.df['HORA'] >= 18) & (self.df['HORA'] <= 23)).astype(int)
        
        # Codificar variables categoricas
        le_dia_semana = LabelEncoder()
        self.df['DIA_SEMANA_ENCODED'] = le_dia_semana.fit_transform(self.df['DIA_SEMANA'])
        self.label_encoders['DIA_SEMANA'] = le_dia_semana
        
        print(f"Datos cargados: {self.df.shape[0]} registros, {self.df.shape[1]} variables")
        print(f"Rango de fechas: {self.df['FECHA'].min()} a {self.df['FECHA'].max()}")
        
        return self.df
    
    def analyze_data(self):
        """Analisis exploratorio de datos"""
        print("\nAnalisis exploratorio de datos...")
        
        # Estadisticas basicas
        print("\nEstadisticas de demanda:")
        print(self.df['EJECUTADO'].describe())
        
        # Analisis por horario vespertino
        vespertino_data = self.df[self.df['ES_VESPERTINO'] == 1]
        print(f"\nDatos horario vespertino (18:00-23:00): {len(vespertino_data)} registros")
        print(f"Demanda promedio vespertina: {vespertino_data['EJECUTADO'].mean():.2f} MW")
        print(f"Demanda maxima vespertina: {vespertino_data['EJECUTADO'].max():.2f} MW")
        
        # Analisis por mes
        print("\nDemanda promedio por mes:")
        monthly_stats = self.df.groupby('MES')['EJECUTADO'].agg(['mean', 'max', 'min']).round(2)
        print(monthly_stats)
        
        # Analisis especifico de julio
        julio_data = self.df[self.df['MES'] == 7]
        julio_vespertino = julio_data[julio_data['ES_VESPERTINO'] == 1]
        print(f"\nDatos de julio:")
        print(f"Total registros julio: {len(julio_data)}")
        print(f"Registros vespertinos julio: {len(julio_vespertino)}")
        print(f"Demanda promedio vespertina julio: {julio_vespertino['EJECUTADO'].mean():.2f} MW")
        print(f"Demanda maxima vespertina julio: {julio_vespertino['EJECUTADO'].max():.2f} MW")
        
        return vespertino_data, julio_vespertino
    
    def create_features(self):
        """Crear caracteristicas para el modelo"""
        print("\nCreando caracteristicas del modelo...")
        
        # Variables predictoras
        feature_columns = [
            'HORA', 'DIA_NUM', 'ANO', 'MES', 'DIA', 'DIA_ANO', 'SEMANA_ANO',
            'FIN_SEMANA', 'FESTIVO', 'DIA_SEMANA_ENCODED',
            'HORA_SIN', 'HORA_COS', 'MES_SIN', 'MES_COS', 'DIA_SIN', 'DIA_COS',
            'DEMANDA_MA_7D', 'DEMANDA_MA_30D', 'DEMANDA_STD_7D',
            'DEMANDA_LAG_1', 'DEMANDA_LAG_2', 'DEMANDA_LAG_24',
            'PROG_DIARIA', 'PROG_SEMANAL'
        ]
        
        # Filtrar datos hasta antes de julio 2025
        train_data = self.df[self.df['FECHA'] < '2025-07-01'].copy()
        
        # Eliminar filas con valores nulos
        train_data = train_data.dropna(subset=feature_columns + ['EJECUTADO'])
        
        print(f"Datos de entrenamiento: {len(train_data)} registros")
        
        # Separar caracteristicas y variable objetivo
        X = train_data[feature_columns]
        y = train_data['EJECUTADO']
        
        # Escalar caracteristicas
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y, feature_columns, train_data
    
    def train_models(self, X, y):
        """Entrenar multiples modelos y evaluar su rendimiento"""
        print("\nEntrenando modelos de machine learning...")
        
        # Dividir datos en entrenamiento y validacion
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Definir modelos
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
        
        # Entrenar y evaluar modelos
        model_scores = {}
        
        for name, model in models.items():
            print(f"Entrenando {name}...")
            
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
            cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
            
            model_scores[name] = {
                'model': model,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'val_mae': val_mae,
                'val_rmse': val_rmse,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"   R2 entrenamiento: {train_r2:.4f}")
            print(f"   R2 validacion: {val_r2:.4f}")
            print(f"   MAE: {val_mae:.2f}")
            print(f"   RMSE: {val_rmse:.2f}")
            print(f"   CV R2: {cv_scores.mean():.4f} (+/-{cv_scores.std():.4f})")
        
        # Seleccionar mejor modelo
        best_model_name = max(model_scores.keys(), key=lambda k: model_scores[k]['val_r2'])
        best_model = model_scores[best_model_name]['model']
        
        print(f"\nMejor modelo: {best_model_name}")
        print(f"   R2 validacion: {model_scores[best_model_name]['val_r2']:.4f}")
        
        self.models = model_scores
        self.best_model = best_model
        self.best_model_name = best_model_name
        
        return model_scores, best_model
    
    def predict_july_2025_max(self):
        """Predecir el maximo vespertino de julio 2025"""
        print("\nPrediciendo maximo vespertino de julio 2025...")
        
        # Crear datos para julio 2025
        july_2025_dates = pd.date_range(start='2025-07-01', end='2025-07-31', freq='30min')
        
        # Crear DataFrame para julio 2025
        july_2025_data = []
        for fecha in july_2025_dates:
            hora = fecha.hour + fecha.minute/60
            dia_semana = fecha.strftime('%A')
            dia_num = fecha.weekday()
            
            # Usar valores promedio historicos para variables de demanda
            historical_july = self.df[(self.df['MES'] == 7) & (self.df['HORA'] == int(hora))]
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
                'DIA_SEMANA_ENCODED': self.label_encoders['DIA_SEMANA'].transform([dia_semana])[0],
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
        
        # Preparar caracteristicas para prediccion
        feature_columns = [
            'HORA', 'DIA_NUM', 'ANO', 'MES', 'DIA', 'DIA_ANO', 'SEMANA_ANO',
            'FIN_SEMANA', 'FESTIVO', 'DIA_SEMANA_ENCODED',
            'HORA_SIN', 'HORA_COS', 'MES_SIN', 'MES_COS', 'DIA_SIN', 'DIA_COS',
            'DEMANDA_MA_7D', 'DEMANDA_MA_30D', 'DEMANDA_STD_7D',
            'DEMANDA_LAG_1', 'DEMANDA_LAG_2', 'DEMANDA_LAG_24',
            'PROG_DIARIA', 'PROG_SEMANAL'
        ]
        
        X_july = july_2025_df[feature_columns]
        X_july_scaled = self.scaler.transform(X_july)
        
        # Hacer predicciones
        predictions = self.best_model.predict(X_july_scaled)
        july_2025_df['PREDICCION'] = predictions
        
        # Filtrar solo horario vespertino
        vespertino_july = july_2025_df[july_2025_df['ES_VESPERTINO'] == 1]
        
        # Encontrar el maximo vespertino
        max_prediction_idx = vespertino_july['PREDICCION'].idxmax()
        max_prediction = vespertino_july.loc[max_prediction_idx]
        
        print(f"\nPREDICCION FINAL:")
        print(f"   Fecha del maximo: {max_prediction['FECHA']}")
        print(f"   Hora: {max_prediction['HORA']:02d}:00")
        print(f"   Demanda maxima predicha: {max_prediction['PREDICCION']:.2f} MW")
        
        # Estadisticas del horario vespertino de julio 2025
        print(f"\nEstadisticas horario vespertino julio 2025:")
        print(f"   Promedio: {vespertino_july['PREDICCION'].mean():.2f} MW")
        print(f"   Minimo: {vespertino_july['PREDICCION'].min():.2f} MW")
        print(f"   Maximo: {vespertino_july['PREDICCION'].max():.2f} MW")
        print(f"   Desviacion estandar: {vespertino_july['PREDICCION'].std():.2f} MW")
        
        return max_prediction, vespertino_july, july_2025_df
    
    def generate_report(self, model_scores, max_prediction, vespertino_july):
        """Generar reporte final"""
        print("\nGenerando reporte final...")
        
        report = f"""
# REPORTE DE PREDICCION - DEMANDA ELECTRICA VESPERTINA JULIO 2025

## RESUMEN EJECUTIVO
Se desarrollo un modelo de machine learning para predecir el maximo de demanda electrica 
en el horario vespertino (18:00-23:00) de julio 2025 usando datos historicos del COES Peru.

## DATOS UTILIZADOS
- Periodo de entrenamiento: Febrero 2023 - Junio 2025
- Total de registros: {len(self.df):,}
- Frecuencia: Cada 30 minutos
- Variables utilizadas: {len([col for col in self.df.columns if col not in ['FECHA', 'EJECUTADO']])} caracteristicas

## MODELO SELECCIONADO
- Algoritmo: {self.best_model_name}
- R2 de validacion: {model_scores[self.best_model_name]['val_r2']:.4f}
- MAE: {model_scores[self.best_model_name]['val_mae']:.2f} MW
- RMSE: {model_scores[self.best_model_name]['val_rmse']:.2f} MW

## PREDICCION PRINCIPAL
MAXIMO VESPERTINO JULIO 2025:
- Fecha: {max_prediction['FECHA'].strftime('%d de %B de %Y')}
- Hora: {max_prediction['HORA']:02d}:00
- Demanda maxima predicha: {max_prediction['PREDICCION']:.2f} MW

## ESTADISTICAS HORARIO VESPERTINO JULIO 2025
- Promedio: {vespertino_july['PREDICCION'].mean():.2f} MW
- Minimo: {vespertino_july['PREDICCION'].min():.2f} MW
- Maximo: {vespertino_july['PREDICCION'].max():.2f} MW
- Desviacion estandar: {vespertino_july['PREDICCION'].std():.2f} MW

## COMPARACION DE MODELOS
"""
        
        for name, scores in model_scores.items():
            report += f"- {name}: R2 = {scores['val_r2']:.4f}, MAE = {scores['val_mae']:.2f}\n"
        
        report += f"""
## METODOLOGIA
1. Preprocesamiento de datos temporales
2. Creacion de caracteristicas ciclicas (hora, mes, dia del ano)
3. Variables de demanda historica (promedios moviles)
4. Variables de tendencia (lags temporales)
5. Entrenamiento de multiples algoritmos
6. Seleccion del mejor modelo por R2
7. Prediccion para julio 2025

## RECOMENDACIONES
- El modelo sugiere que el maximo vespertino de julio 2025 ocurrira alrededor de las {max_prediction['HORA']:02d}:00
- La demanda maxima predicha es de {max_prediction['PREDICCION']:.2f} MW
- Se recomienda monitorear especialmente los dias alrededor del {max_prediction['DIA']} de julio
- Considerar factores adicionales como temperatura, eventos especiales, etc.

---
Reporte generado el {datetime.now().strftime('%d de %B de %Y a las %H:%M')}
"""
        
        # Guardar reporte
        with open('reporte_prediccion_demanda.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("Reporte guardado como 'reporte_prediccion_demanda.txt'")
        print("\n" + "="*80)
        print(report)
        print("="*80)

def main():
    """Funcion principal"""
    print("INICIANDO ANALISIS DE DEMANDA ELECTRICA VESPERTINA")
    print("="*60)
    
    # Inicializar predictor
    predictor = DemandaPredictor('DemandaCOES_limpio.csv')
    
    # Cargar y preprocesar datos
    df = predictor.load_and_preprocess_data()
    
    # Analisis exploratorio
    vespertino_data, julio_vespertino = predictor.analyze_data()
    
    # Crear caracteristicas
    X, y, feature_columns, train_data = predictor.create_features()
    
    # Entrenar modelos
    model_scores, best_model = predictor.train_models(X, y)
    
    # Hacer prediccion
    max_prediction, vespertino_july, july_2025_df = predictor.predict_july_2025_max()
    
    # Generar reporte
    predictor.generate_report(model_scores, max_prediction, vespertino_july)
    
    print("\nANALISIS COMPLETADO EXITOSAMENTE!")
    print("Archivos generados:")
    print("   - reporte_prediccion_demanda.txt")

if __name__ == "__main__":
    main()

