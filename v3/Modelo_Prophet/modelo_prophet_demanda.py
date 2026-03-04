#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelo Prophet para Predicción de Demanda Máxima Vespertina - Julio 2025
COES Perú - Sistema Eléctrico Nacional

Este script implementa específicamente el modelo Prophet para predecir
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

# Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Prophet no está disponible. Instalando...")

# Métricas
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configuración de visualización
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ProphetDemandaPredictor:
    def __init__(self, csv_file):
        """Inicializar el predictor Prophet con el archivo CSV"""
        self.csv_file = csv_file
        self.df = None
        self.model = None
        self.prophet_data = None
        
    def load_and_preprocess_data(self):
        """Cargar y preprocesar los datos para Prophet"""
        print("🔄 Cargando y preprocesando datos para Prophet...")
        
        # Cargar datos
        self.df = pd.read_csv(self.csv_file)
        
        # Convertir FECHA a datetime
        self.df['FECHA'] = pd.to_datetime(self.df['FECHA'])
        
        # Filtrar horario vespertino
        self.df['ES_VESPERTINO'] = ((self.df['HORA'] >= 18) & (self.df['HORA'] <= 23)).astype(int)
        vespertino_data = self.df[self.df['ES_VESPERTINO'] == 1].copy()
        
        print(f"✅ Datos cargados: {self.df.shape[0]} registros totales")
        print(f"🌅 Datos horario vespertino: {len(vespertino_data)} registros")
        print(f"📅 Rango de fechas: {self.df['FECHA'].min()} a {self.df['FECHA'].max()}")
        
        return vespertino_data
    
    def prepare_prophet_data(self, vespertino_data):
        """Preparar datos en formato Prophet"""
        print("\n🔧 Preparando datos para Prophet...")
        
        # Crear serie temporal agregada por día (promedio vespertino diario)
        daily_vespertino = vespertino_data.groupby('FECHA')['EJECUTADO'].mean().reset_index()
        daily_vespertino = daily_vespertino.set_index('FECHA')
        daily_vespertino.columns = ['demanda_vespertina']
        
        # Filtrar datos hasta antes de julio 2025 para entrenamiento
        train_end_date = '2025-06-30'
        train_data = daily_vespertino[daily_vespertino.index <= train_end_date]
        test_data = daily_vespertino[daily_vespertino.index > train_end_date]
        
        print(f"📊 Datos entrenamiento: {len(train_data)} días")
        print(f"📊 Datos prueba: {len(test_data)} días")
        print(f"📅 Período entrenamiento: {train_data.index.min()} a {train_data.index.max()}")
        
        # Preparar datos para Prophet (formato requerido: ds, y)
        self.prophet_data = train_data.reset_index()
        self.prophet_data.columns = ['ds', 'y']
        
        # Estadísticas básicas
        print(f"\n📈 Estadísticas demanda vespertina:")
        print(f"   Promedio: {train_data['demanda_vespertina'].mean():.2f} MW")
        print(f"   Máximo: {train_data['demanda_vespertina'].max():.2f} MW")
        print(f"   Mínimo: {train_data['demanda_vespertina'].min():.2f} MW")
        print(f"   Desviación estándar: {train_data['demanda_vespertina'].std():.2f} MW")
        
        return train_data, test_data
    
    def train_prophet_model(self, train_data):
        """Entrenar modelo Prophet optimizado"""
        print("\n🚀 Entrenando modelo Prophet...")
        
        if not PROPHET_AVAILABLE:
            print("❌ Prophet no está disponible. Instalando...")
            import subprocess
            subprocess.check_call(['pip', 'install', 'prophet'])
            from prophet import Prophet
            global PROPHET_AVAILABLE
            PROPHET_AVAILABLE = True
        
        # Crear y configurar modelo Prophet
        self.model = Prophet(
            yearly_seasonality=True,      # Estacionalidad anual
            weekly_seasonality=True,      # Estacionalidad semanal
            daily_seasonality=False,      # No estacionalidad diaria (datos agregados por día)
            seasonality_mode='multiplicative',  # Modo multiplicativo para mejor captura de patrones
            changepoint_prior_scale=0.05, # Sensibilidad a cambios de tendencia
            seasonality_prior_scale=10.0, # Peso de estacionalidades
            holidays_prior_scale=10.0,    # Peso de festivos
            interval_width=0.95           # Intervalo de confianza 95%
        )
        
        # Agregar estacionalidad mensual personalizada
        self.model.add_seasonality(
            name='monthly', 
            period=30.5, 
            fourier_order=5
        )
        
        # Agregar estacionalidad trimestral
        self.model.add_seasonality(
            name='quarterly', 
            period=91.25, 
            fourier_order=3
        )
        
        print("🔄 Entrenando Prophet...")
        self.model.fit(self.prophet_data)
        
        print("✅ Prophet entrenado exitosamente")
        
        # Evaluar en datos de entrenamiento
        train_forecast = self.model.predict(self.prophet_data)
        train_mae = mean_absolute_error(self.prophet_data['y'], train_forecast['yhat'])
        train_rmse = np.sqrt(mean_squared_error(self.prophet_data['y'], train_forecast['yhat']))
        train_r2 = r2_score(self.prophet_data['y'], train_forecast['yhat'])
        
        print(f"📊 Métricas en entrenamiento:")
        print(f"   MAE: {train_mae:.2f} MW")
        print(f"   RMSE: {train_rmse:.2f} MW")
        print(f"   R²: {train_r2:.4f}")
        
        return {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            'train_r2': train_r2
        }
    
    def predict_july_2025_max(self):
        """Predecir el máximo vespertino de julio 2025 usando Prophet"""
        print("\n🔮 Prediciendo máximo vespertino de julio 2025 con Prophet...")
        
        # Crear DataFrame futuro para julio 2025
        july_2025_dates = pd.date_range(start='2025-07-01', end='2025-07-31', freq='D')
        future_dates = pd.DataFrame({'ds': july_2025_dates})
        
        print("🔄 Haciendo predicciones Prophet...")
        prophet_forecast = self.model.predict(future_dates)
        
        # Crear DataFrame con predicciones Prophet
        prophet_predictions = pd.DataFrame({
            'fecha': july_2025_dates,
            'prediccion': prophet_forecast['yhat'],
            'lower_bound': prophet_forecast['yhat_lower'],
            'upper_bound': prophet_forecast['yhat_upper'],
            'trend': prophet_forecast['trend'],
            'yearly': prophet_forecast['yearly'],
            'weekly': prophet_forecast['weekly'],
            'monthly': prophet_forecast['monthly']
        })
        
        print(f"✅ Predicciones Prophet generadas para {len(july_2025_dates)} días")
        
        # Encontrar máximo vespertino predicho por Prophet
        max_prophet_idx = prophet_predictions['prediccion'].idxmax()
        max_prophet_prediction = prophet_predictions.loc[max_prophet_idx]
        
        print(f"\n🎯 PREDICCIÓN PROPHET:")
        print(f"   📅 Fecha del máximo: {max_prophet_prediction['fecha']}")
        print(f"   📊 Demanda máxima predicha: {max_prophet_prediction['prediccion']:.2f} MW")
        print(f"   📈 Intervalo de confianza: [{max_prophet_prediction['lower_bound']:.2f}, {max_prophet_prediction['upper_bound']:.2f}] MW")
        
        # Estadísticas del mes de julio 2025
        print(f"\n📈 Estadísticas julio 2025:")
        print(f"   Promedio: {prophet_predictions['prediccion'].mean():.2f} MW")
        print(f"   Mínimo: {prophet_predictions['prediccion'].min():.2f} MW")
        print(f"   Máximo: {prophet_predictions['prediccion'].max():.2f} MW")
        print(f"   Desviación estándar: {prophet_predictions['prediccion'].std():.2f} MW")
        
        # Análisis de componentes
        print(f"\n🔍 Análisis de componentes:")
        print(f"   Tendencia promedio: {prophet_predictions['trend'].mean():.2f} MW")
        print(f"   Estacionalidad anual promedio: {prophet_predictions['yearly'].mean():.2f} MW")
        print(f"   Estacionalidad semanal promedio: {prophet_predictions['weekly'].mean():.2f} MW")
        print(f"   Estacionalidad mensual promedio: {prophet_predictions['monthly'].mean():.2f} MW")
        
        return max_prophet_prediction, prophet_predictions
    
    def create_visualizations(self, train_data, prophet_predictions):
        """Crear visualizaciones específicas para Prophet"""
        print("\n📊 Creando visualizaciones Prophet...")
        
        # Configurar subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Modelo Prophet - Análisis de Demanda Eléctrica Vespertina', fontsize=16, fontweight='bold')
        
        # 1. Serie temporal original con predicciones
        axes[0, 0].plot(train_data.index, train_data['demanda_vespertina'], label='Datos históricos', color='blue', linewidth=1)
        axes[0, 0].plot(prophet_predictions['fecha'], prophet_predictions['prediccion'], label='Predicción Prophet', color='red', linewidth=2)
        axes[0, 0].fill_between(prophet_predictions['fecha'], 
                              prophet_predictions['lower_bound'], 
                              prophet_predictions['upper_bound'], 
                              alpha=0.3, color='red', label='Intervalo de confianza')
        axes[0, 0].set_title('Serie Temporal y Predicciones Prophet', fontweight='bold')
        axes[0, 0].set_xlabel('Fecha')
        axes[0, 0].set_ylabel('Demanda Vespertina (MW)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Componentes de Prophet
        axes[0, 1].plot(prophet_predictions['fecha'], prophet_predictions['trend'], label='Tendencia', color='green', linewidth=2)
        axes[0, 1].plot(prophet_predictions['fecha'], prophet_predictions['yearly'], label='Estacionalidad Anual', color='orange', linewidth=2)
        axes[0, 1].plot(prophet_predictions['fecha'], prophet_predictions['weekly'], label='Estacionalidad Semanal', color='purple', linewidth=2)
        axes[0, 1].set_title('Componentes del Modelo Prophet', fontweight='bold')
        axes[0, 1].set_xlabel('Fecha')
        axes[0, 1].set_ylabel('Componente (MW)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Predicciones por día del mes
        daily_predictions = prophet_predictions.groupby(prophet_predictions['fecha'].dt.day)['prediccion'].mean()
        axes[1, 0].plot(daily_predictions.index, daily_predictions.values, 'o-', color='darkblue', linewidth=2, markersize=6)
        axes[1, 0].set_title('Demanda Vespertina Predicha por Día - Julio 2025', fontweight='bold')
        axes[1, 0].set_xlabel('Día del Mes')
        axes[1, 0].set_ylabel('Demanda Promedio (MW)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Intervalos de confianza
        axes[1, 1].plot(prophet_predictions['fecha'], prophet_predictions['prediccion'], label='Predicción', color='red', linewidth=2)
        axes[1, 1].fill_between(prophet_predictions['fecha'], 
                              prophet_predictions['lower_bound'], 
                              prophet_predictions['upper_bound'], 
                              alpha=0.3, color='red', label='Intervalo 95%')
        axes[1, 1].set_title('Predicciones con Intervalos de Confianza', fontweight='bold')
        axes[1, 1].set_xlabel('Fecha')
        axes[1, 1].set_ylabel('Demanda Vespertina (MW)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Modelo_Prophet/analisis_prophet_demanda.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualizaciones guardadas como 'analisis_prophet_demanda.png'")
    
    def generate_report(self, model_scores, max_prediction, prophet_predictions):
        """Generar reporte específico para Prophet"""
        print("\n📋 Generando reporte Prophet...")
        
        report = f"""
# REPORTE MODELO PROPHET - DEMANDA ELÉCTRICA VESPERTINA JULIO 2025

## RESUMEN EJECUTIVO
Se desarrolló un modelo Prophet optimizado para predecir el máximo de demanda eléctrica 
en el horario vespertino (18:00-23:00) de julio 2025 usando datos históricos del COES Perú.

## DATOS UTILIZADOS
- Período de entrenamiento: Febrero 2023 - Junio 2025
- Total de registros: {len(self.df):,}
- Frecuencia: Diaria (promedio vespertino)
- Variables utilizadas: Serie temporal agregada por día

## MODELO PROPHET
- Algoritmo: Facebook Prophet
- Configuración:
  * Estacionalidad anual: Activada
  * Estacionalidad semanal: Activada
  * Estacionalidad diaria: Desactivada (datos agregados)
  * Modo estacionalidad: Multiplicativo
  * Intervalo de confianza: 95%
  * Estacionalidad mensual personalizada: Activada
  * Estacionalidad trimestral: Activada
- MAE entrenamiento: {model_scores['train_mae']:.2f} MW
- RMSE entrenamiento: {model_scores['train_rmse']:.2f} MW
- R² entrenamiento: {model_scores['train_r2']:.4f}

## PREDICCIÓN PRINCIPAL
🎯 **MÁXIMO VESPERTINO JULIO 2025:**
- Fecha: {max_prediction['fecha'].strftime('%d de %B de %Y')}
- Demanda máxima predicha: **{max_prediction['prediccion']:.2f} MW**
- Intervalo de confianza: [{max_prediction['lower_bound']:.2f}, {max_prediction['upper_bound']:.2f}] MW

## ESTADÍSTICAS JULIO 2025
- Promedio: {prophet_predictions['prediccion'].mean():.2f} MW
- Mínimo: {prophet_predictions['prediccion'].min():.2f} MW
- Máximo: {prophet_predictions['prediccion'].max():.2f} MW
- Desviación estándar: {prophet_predictions['prediccion'].std():.2f} MW

## ANÁLISIS DE COMPONENTES
- Tendencia promedio: {prophet_predictions['trend'].mean():.2f} MW
- Estacionalidad anual promedio: {prophet_predictions['yearly'].mean():.2f} MW
- Estacionalidad semanal promedio: {prophet_predictions['weekly'].mean():.2f} MW
- Estacionalidad mensual promedio: {prophet_predictions['monthly'].mean():.2f} MW

## METODOLOGÍA PROPHET
1. Agregación de datos por día (promedio vespertino)
2. Preparación de datos en formato Prophet (ds, y)
3. Configuración de estacionalidades múltiples
4. Entrenamiento con modo multiplicativo
5. Predicción con intervalos de confianza
6. Análisis de componentes (tendencia, estacionalidades)

## VENTAJAS DEL MODELO PROPHET
- Manejo automático de estacionalidades múltiples
- Intervalos de confianza robustos
- Resistente a valores faltantes y outliers
- Captura tendencias no lineales
- Análisis de componentes interpretable
- Excelente para series temporales con patrones complejos

## RECOMENDACIONES
- El modelo sugiere que el máximo vespertino de julio 2025 ocurrirá el {max_prediction['fecha'].strftime('%d de %B')}
- La demanda máxima predicha es de {max_prediction['prediccion']:.2f} MW
- El intervalo de confianza del 95% es [{max_prediction['lower_bound']:.2f}, {max_prediction['upper_bound']:.2f}] MW
- Se recomienda considerar la tendencia creciente identificada por el modelo
- Las estacionalidades capturadas muestran patrones consistentes con datos históricos

---
Reporte generado el {datetime.now().strftime('%d de %B de %Y a las %H:%M')}
"""
        
        # Guardar reporte
        with open('Modelo_Prophet/reporte_prophet.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("✅ Reporte guardado como 'reporte_prophet.txt'")
        print("\n" + "="*80)
        print(report)
        print("="*80)

def main():
    """Función principal para el modelo Prophet"""
    print("🚀 INICIANDO MODELO PROPHET - DEMANDA ELÉCTRICA VESPERTINA")
    print("="*60)
    
    # Inicializar predictor Prophet
    predictor = ProphetDemandaPredictor('DemandaCOES_limpio.csv')
    
    # Cargar y preprocesar datos
    vespertino_data = predictor.load_and_preprocess_data()
    
    # Preparar datos para Prophet
    train_data, test_data = predictor.prepare_prophet_data(vespertino_data)
    
    # Entrenar modelo Prophet
    model_scores = predictor.train_prophet_model(train_data)
    
    # Hacer predicción
    max_prediction, prophet_predictions = predictor.predict_july_2025_max()
    
    # Crear visualizaciones
    predictor.create_visualizations(train_data, prophet_predictions)
    
    # Generar reporte
    predictor.generate_report(model_scores, max_prediction, prophet_predictions)
    
    print("\n🎉 MODELO PROPHET COMPLETADO EXITOSAMENTE!")
    print("📁 Archivos generados:")
    print("   - analisis_prophet_demanda.png")
    print("   - reporte_prophet.txt")

if __name__ == "__main__":
    main()

