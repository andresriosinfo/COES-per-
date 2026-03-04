#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelo XGBoost para Predicción de Demanda Máxima Vespertina - Julio 2025
COES Perú - Sistema Eléctrico Nacional

Este script implementa específicamente el modelo XGBoost para predecir
el máximo de demanda eléctrica en el horario vespertino (18:00-23:00)
de julio 2025 usando datos históricos hasta antes de julio 2025.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Modelos de Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# Configuración de visualización
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class XGBoostDemandaPredictor:
    def __init__(self, csv_file):
        """Inicializar el predictor XGBoost con el archivo CSV"""
        self.csv_file = csv_file
        self.df = None
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_and_preprocess_data(self):
        """Cargar y preprocesar los datos"""
        print("🔄 Cargando y preprocesando datos para XGBoost...")
        
        # Cargar datos
        self.df = pd.read_csv(self.csv_file)
        
        # Convertir FECHA a datetime
        self.df['FECHA'] = pd.to_datetime(self.df['FECHA'])
        
        # Crear variables temporales adicionales
        self.df['AÑO'] = self.df['FECHA'].dt.year
        self.df['MES'] = self.df['FECHA'].dt.month
        self.df['DIA'] = self.df['FECHA'].dt.day
        self.df['DIA_AÑO'] = self.df['FECHA'].dt.dayofyear
        self.df['SEMANA_AÑO'] = self.df['FECHA'].dt.isocalendar().week
        self.df['FIN_SEMANA'] = (self.df['DIA_NUM'] >= 6).astype(int)
        self.df['FESTIVO'] = 0  # Asumimos no hay festivos por simplicidad
        
        # Variables cíclicas para capturar patrones temporales
        self.df['HORA_SIN'] = np.sin(2 * np.pi * self.df['HORA'] / 24)
        self.df['HORA_COS'] = np.cos(2 * np.pi * self.df['HORA'] / 24)
        self.df['MES_SIN'] = np.sin(2 * np.pi * self.df['MES'] / 12)
        self.df['MES_COS'] = np.cos(2 * np.pi * self.df['MES'] / 12)
        self.df['DIA_SIN'] = np.sin(2 * np.pi * self.df['DIA_AÑO'] / 365)
        self.df['DIA_COS'] = np.cos(2 * np.pi * self.df['DIA_AÑO'] / 365)
        
        # Variables de demanda histórica (promedios móviles)
        self.df = self.df.sort_values('FECHA')
        self.df['DEMANDA_MA_7D'] = self.df['EJECUTADO'].rolling(window=336, min_periods=1).mean()  # 7 días
        self.df['DEMANDA_MA_30D'] = self.df['EJECUTADO'].rolling(window=1440, min_periods=1).mean()  # 30 días
        self.df['DEMANDA_STD_7D'] = self.df['EJECUTADO'].rolling(window=336, min_periods=1).std()
        
        # Variables de tendencia
        self.df['DEMANDA_LAG_1'] = self.df['EJECUTADO'].shift(1)
        self.df['DEMANDA_LAG_2'] = self.df['EJECUTADO'].shift(2)
        self.df['DEMANDA_LAG_24'] = self.df['EJECUTADO'].shift(48)  # Mismo horario día anterior
        
        # Variables específicas para horario vespertino
        self.df['ES_VESPERTINO'] = ((self.df['HORA'] >= 18) & (self.df['HORA'] <= 23)).astype(int)
        
        # Codificar variables categóricas
        le_dia_semana = LabelEncoder()
        self.df['DIA_SEMANA_ENCODED'] = le_dia_semana.fit_transform(self.df['DIA_SEMANA'])
        self.label_encoders['DIA_SEMANA'] = le_dia_semana
        
        print(f"✅ Datos cargados: {self.df.shape[0]} registros, {self.df.shape[1]} variables")
        print(f"📅 Rango de fechas: {self.df['FECHA'].min()} a {self.df['FECHA'].max()}")
        
        return self.df
    
    def analyze_data(self):
        """Análisis exploratorio de datos"""
        print("\n📊 Análisis exploratorio de datos...")
        
        # Estadísticas básicas
        print("\n📈 Estadísticas de demanda:")
        print(self.df['EJECUTADO'].describe())
        
        # Análisis por horario vespertino
        vespertino_data = self.df[self.df['ES_VESPERTINO'] == 1]
        print(f"\n🌅 Datos horario vespertino (18:00-23:00): {len(vespertino_data)} registros")
        print(f"Demanda promedio vespertina: {vespertino_data['EJECUTADO'].mean():.2f} MW")
        print(f"Demanda máxima vespertina: {vespertino_data['EJECUTADO'].max():.2f} MW")
        
        # Análisis específico de julio
        julio_data = self.df[self.df['MES'] == 7]
        julio_vespertino = julio_data[julio_data['ES_VESPERTINO'] == 1]
        print(f"\n☀️ Datos de julio:")
        print(f"Total registros julio: {len(julio_data)}")
        print(f"Registros vespertinos julio: {len(julio_vespertino)}")
        print(f"Demanda promedio vespertina julio: {julio_vespertino['EJECUTADO'].mean():.2f} MW")
        print(f"Demanda máxima vespertina julio: {julio_vespertino['EJECUTADO'].max():.2f} MW")
        
        return vespertino_data, julio_vespertino
    
    def create_features(self):
        """Crear características para el modelo XGBoost"""
        print("\n🔧 Creando características para XGBoost...")
        
        # Variables predictoras
        feature_columns = [
            'HORA', 'DIA_NUM', 'AÑO', 'MES', 'DIA', 'DIA_AÑO', 'SEMANA_AÑO',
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
        
        print(f"📊 Datos de entrenamiento: {len(train_data)} registros")
        
        # Separar características y variable objetivo
        X = train_data[feature_columns]
        y = train_data['EJECUTADO']
        
        # Escalar características
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y, feature_columns, train_data
    
    def train_xgboost_model(self, X, y):
        """Entrenar modelo XGBoost optimizado"""
        print("\n🚀 Entrenando modelo XGBoost...")
        
        # Dividir datos en entrenamiento y validación
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Configuración optimizada de XGBoost
        xgb_params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0
        }
        
        # Crear y entrenar modelo XGBoost
        self.model = xgb.XGBRegressor(**xgb_params)
        
        print("🔄 Entrenando XGBoost...")
        self.model.fit(X_train, y_train)
        
        # Predicciones
        y_pred_train = self.model.predict(X_train)
        y_pred_val = self.model.predict(X_val)
        
        # Métricas
        train_r2 = r2_score(y_train, y_pred_train)
        val_r2 = r2_score(y_val, y_pred_val)
        val_mae = mean_absolute_error(y_val, y_pred_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y, cv=5, scoring='r2')
        
        print(f"✅ XGBoost entrenado exitosamente")
        print(f"   R² entrenamiento: {train_r2:.4f}")
        print(f"   R² validación: {val_r2:.4f}")
        print(f"   MAE: {val_mae:.2f} MW")
        print(f"   RMSE: {val_rmse:.2f} MW")
        print(f"   CV R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        
        # Importancia de características
        feature_importance = self.model.feature_importances_
        feature_names = [
            'HORA', 'DIA_NUM', 'AÑO', 'MES', 'DIA', 'DIA_AÑO', 'SEMANA_AÑO',
            'FIN_SEMANA', 'FESTIVO', 'DIA_SEMANA_ENCODED',
            'HORA_SIN', 'HORA_COS', 'MES_SIN', 'MES_COS', 'DIA_SIN', 'DIA_COS',
            'DEMANDA_MA_7D', 'DEMANDA_MA_30D', 'DEMANDA_STD_7D',
            'DEMANDA_LAG_1', 'DEMANDA_LAG_2', 'DEMANDA_LAG_24',
            'PROG_DIARIA', 'PROG_SEMANAL'
        ]
        
        print(f"\n📊 Top 10 características más importantes:")
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        for i, row in importance_df.head(10).iterrows():
            print(f"   {row['feature']}: {row['importance']:.4f}")
        
        return {
            'train_r2': train_r2,
            'val_r2': val_r2,
            'val_mae': val_mae,
            'val_rmse': val_rmse,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'feature_importance': importance_df
        }
    
    def predict_july_2025_max(self):
        """Predecir el máximo vespertino de julio 2025 usando XGBoost"""
        print("\n🔮 Prediciendo máximo vespertino de julio 2025 con XGBoost...")
        
        # Crear datos para julio 2025
        july_2025_dates = pd.date_range(start='2025-07-01', end='2025-07-31', freq='30min')
        
        # Crear DataFrame para julio 2025
        july_2025_data = []
        for fecha in july_2025_dates:
            hora = fecha.hour + fecha.minute/60
            dia_semana = fecha.strftime('%A')
            dia_num = fecha.weekday()
            
            # Usar valores promedio históricos para variables de demanda
            historical_july = self.df[(self.df['MES'] == 7) & (self.df['HORA'] == int(hora))]
            avg_ejecutado = historical_july['EJECUTADO'].mean() if len(historical_july) > 0 else 7000
            avg_prog_diaria = historical_july['PROG_DIARIA'].mean() if len(historical_july) > 0 else 7000
            avg_prog_semanal = historical_july['PROG_SEMANAL'].mean() if len(historical_july) > 0 else 7000
            
            july_2025_data.append({
                'FECHA': fecha,
                'HORA': int(hora),
                'DIA_NUM': dia_num,
                'AÑO': 2025,
                'MES': 7,
                'DIA': fecha.day,
                'DIA_AÑO': fecha.timetuple().tm_yday,
                'SEMANA_AÑO': fecha.isocalendar()[1],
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
        
        # Preparar características para predicción
        feature_columns = [
            'HORA', 'DIA_NUM', 'AÑO', 'MES', 'DIA', 'DIA_AÑO', 'SEMANA_AÑO',
            'FIN_SEMANA', 'FESTIVO', 'DIA_SEMANA_ENCODED',
            'HORA_SIN', 'HORA_COS', 'MES_SIN', 'MES_COS', 'DIA_SIN', 'DIA_COS',
            'DEMANDA_MA_7D', 'DEMANDA_MA_30D', 'DEMANDA_STD_7D',
            'DEMANDA_LAG_1', 'DEMANDA_LAG_2', 'DEMANDA_LAG_24',
            'PROG_DIARIA', 'PROG_SEMANAL'
        ]
        
        X_july = july_2025_df[feature_columns]
        X_july_scaled = self.scaler.transform(X_july)
        
        # Hacer predicciones
        predictions = self.model.predict(X_july_scaled)
        july_2025_df['PREDICCION'] = predictions
        
        # Filtrar solo horario vespertino
        vespertino_july = july_2025_df[july_2025_df['ES_VESPERTINO'] == 1]
        
        # Encontrar el máximo vespertino
        max_prediction_idx = vespertino_july['PREDICCION'].idxmax()
        max_prediction = vespertino_july.loc[max_prediction_idx]
        
        print(f"\n🎯 PREDICCIÓN XGBOOST:")
        print(f"   📅 Fecha del máximo: {max_prediction['FECHA']}")
        print(f"   ⏰ Hora: {max_prediction['HORA']:02d}:00")
        print(f"   📊 Demanda máxima predicha: {max_prediction['PREDICCION']:.2f} MW")
        
        # Estadísticas del horario vespertino de julio 2025
        print(f"\n📈 Estadísticas horario vespertino julio 2025:")
        print(f"   Promedio: {vespertino_july['PREDICCION'].mean():.2f} MW")
        print(f"   Mínimo: {vespertino_july['PREDICCION'].min():.2f} MW")
        print(f"   Máximo: {vespertino_july['PREDICCION'].max():.2f} MW")
        print(f"   Desviación estándar: {vespertino_july['PREDICCION'].std():.2f} MW")
        
        return max_prediction, vespertino_july, july_2025_df
    
    def create_visualizations(self, vespertino_data, julio_vespertino, vespertino_july, feature_importance):
        """Crear visualizaciones específicas para XGBoost"""
        print("\n📊 Creando visualizaciones XGBoost...")
        
        # Configurar subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Modelo XGBoost - Análisis de Demanda Eléctrica Vespertina', fontsize=16, fontweight='bold')
        
        # 1. Importancia de características
        top_features = feature_importance.head(10)
        axes[0, 0].barh(range(len(top_features)), top_features['importance'], color='skyblue')
        axes[0, 0].set_yticks(range(len(top_features)))
        axes[0, 0].set_yticklabels(top_features['feature'])
        axes[0, 0].set_title('Top 10 Características Más Importantes', fontweight='bold')
        axes[0, 0].set_xlabel('Importancia')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Distribución de demanda vespertina histórica
        axes[0, 1].hist(vespertino_data['EJECUTADO'], bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[0, 1].set_title('Distribución Demanda Vespertina Histórica', fontweight='bold')
        axes[0, 1].set_xlabel('Demanda (MW)')
        axes[0, 1].set_ylabel('Frecuencia')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Comparación julio histórico vs predicción 2025
        julio_historical = julio_vespertino.groupby('HORA')['EJECUTADO'].mean()
        julio_predicted = vespertino_july.groupby('HORA')['PREDICCION'].mean()
        
        axes[1, 0].plot(julio_historical.index, julio_historical.values, 'o-', label='Julio Histórico', linewidth=2, markersize=6)
        axes[1, 0].plot(julio_predicted.index, julio_predicted.values, 's-', label='Julio 2025 Predicho (XGBoost)', linewidth=2, markersize=6)
        axes[1, 0].set_title('Comparación Demanda Vespertina: Histórico vs XGBoost', fontweight='bold')
        axes[1, 0].set_xlabel('Hora')
        axes[1, 0].set_ylabel('Demanda (MW)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Predicciones julio 2025 por día
        daily_max = vespertino_july.groupby('DIA')['PREDICCION'].max()
        axes[1, 1].plot(daily_max.index, daily_max.values, 'o-', color='green', linewidth=2, markersize=6)
        axes[1, 1].set_title('Máximo Vespertino Predicho por Día - Julio 2025', fontweight='bold')
        axes[1, 1].set_xlabel('Día del Mes')
        axes[1, 1].set_ylabel('Demanda Máxima (MW)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Modelo_XGBoost/analisis_xgboost_demanda.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualizaciones guardadas como 'analisis_xgboost_demanda.png'")
    
    def generate_report(self, model_scores, max_prediction, vespertino_july, feature_importance):
        """Generar reporte específico para XGBoost"""
        print("\n📋 Generando reporte XGBoost...")
        
        report = f"""
# REPORTE MODELO XGBOOST - DEMANDA ELÉCTRICA VESPERTINA JULIO 2025

## RESUMEN EJECUTIVO
Se desarrolló un modelo XGBoost optimizado para predecir el máximo de demanda eléctrica 
en el horario vespertino (18:00-23:00) de julio 2025 usando datos históricos del COES Perú.

## DATOS UTILIZADOS
- Período de entrenamiento: Febrero 2023 - Junio 2025
- Total de registros: {len(self.df):,}
- Frecuencia: Cada 30 minutos
- Variables utilizadas: {len([col for col in self.df.columns if col not in ['FECHA', 'EJECUTADO']])} características

## MODELO XGBOOST
- Algoritmo: XGBoost Regressor
- Parámetros optimizados:
  * n_estimators: 200
  * max_depth: 6
  * learning_rate: 0.1
  * subsample: 0.8
  * colsample_bytree: 0.8
- R² de validación: {model_scores['val_r2']:.4f}
- MAE: {model_scores['val_mae']:.2f} MW
- RMSE: {model_scores['val_rmse']:.2f} MW
- Cross-validation R²: {model_scores['cv_mean']:.4f} (±{model_scores['cv_std']:.4f})

## PREDICCIÓN PRINCIPAL
🎯 **MÁXIMO VESPERTINO JULIO 2025:**
- Fecha: {max_prediction['FECHA'].strftime('%d de %B de %Y')}
- Hora: {max_prediction['HORA']:02d}:00
- Demanda máxima predicha: **{max_prediction['PREDICCION']:.2f} MW**

## ESTADÍSTICAS HORARIO VESPERTINO JULIO 2025
- Promedio: {vespertino_july['PREDICCION'].mean():.2f} MW
- Mínimo: {vespertino_july['PREDICCION'].min():.2f} MW
- Máximo: {vespertino_july['PREDICCION'].max():.2f} MW
- Desviación estándar: {vespertino_july['PREDICCION'].std():.2f} MW

## CARACTERÍSTICAS MÁS IMPORTANTES
"""
        
        for i, row in feature_importance.head(10).iterrows():
            report += f"- {row['feature']}: {row['importance']:.4f}\n"
        
        report += f"""
## METODOLOGÍA XGBOOST
1. Preprocesamiento de datos temporales
2. Creación de características cíclicas (hora, mes, día del año)
3. Variables de demanda histórica (promedios móviles)
4. Variables de tendencia (lags temporales)
5. Entrenamiento XGBoost con parámetros optimizados
6. Validación cruzada para robustez
7. Predicción para julio 2025

## VENTAJAS DEL MODELO XGBOOST
- Manejo automático de características categóricas
- Resistente al overfitting con regularización
- Captura interacciones complejas entre variables
- Proporciona importancia de características
- Excelente rendimiento en datos tabulares

## RECOMENDACIONES
- El modelo sugiere que el máximo vespertino de julio 2025 ocurrirá alrededor de las {max_prediction['HORA']:02d}:00
- La demanda máxima predicha es de {max_prediction['PREDICCION']:.2f} MW
- Se recomienda monitorear especialmente los días alrededor del {max_prediction['DIA']} de julio
- Las características más importantes son: {', '.join(feature_importance.head(3)['feature'].tolist())}

---
Reporte generado el {datetime.now().strftime('%d de %B de %Y a las %H:%M')}
"""
        
        # Guardar reporte
        with open('Modelo_XGBoost/reporte_xgboost.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("✅ Reporte guardado como 'reporte_xgboost.txt'")
        print("\n" + "="*80)
        print(report)
        print("="*80)

def main():
    """Función principal para el modelo XGBoost"""
    print("🚀 INICIANDO MODELO XGBOOST - DEMANDA ELÉCTRICA VESPERTINA")
    print("="*60)
    
    # Inicializar predictor XGBoost
    predictor = XGBoostDemandaPredictor('DemandaCOES_limpio.csv')
    
    # Cargar y preprocesar datos
    df = predictor.load_and_preprocess_data()
    
    # Análisis exploratorio
    vespertino_data, julio_vespertino = predictor.analyze_data()
    
    # Crear características
    X, y, feature_columns, train_data = predictor.create_features()
    
    # Entrenar modelo XGBoost
    model_scores = predictor.train_xgboost_model(X, y)
    
    # Hacer predicción
    max_prediction, vespertino_july, july_2025_df = predictor.predict_july_2025_max()
    
    # Crear visualizaciones
    predictor.create_visualizations(vespertino_data, julio_vespertino, vespertino_july, model_scores['feature_importance'])
    
    # Generar reporte
    predictor.generate_report(model_scores, max_prediction, vespertino_july, model_scores['feature_importance'])
    
    print("\n🎉 MODELO XGBOOST COMPLETADO EXITOSAMENTE!")
    print("📁 Archivos generados:")
    print("   - analisis_xgboost_demanda.png")
    print("   - reporte_xgboost.txt")

if __name__ == "__main__":
    main()

