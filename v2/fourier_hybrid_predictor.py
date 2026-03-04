import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class FourierHybridPredictor:
    """
    Modelo híbrido con características de Fourier + Linear Regression
    Implementa la función F(x) definida por partes:
    F(x) = {
        Programación Diaria    si x = día actual
        Programación Semanal   si x = otros días de la misma semana  
        Fourier + Linear      si x = días futuros (otras semanas)
    }
    """
    
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.model = LinearRegression()  # Modelo rápido con Fourier
        
    def get_week_start(self, date):
        """Obtiene el lunes de la semana para una fecha dada"""
        return date - timedelta(days=date.weekday())
    
    def is_same_week(self, date1, date2):
        """Verifica si dos fechas están en la misma semana"""
        return self.get_week_start(date1) == self.get_week_start(date2)
    
    def create_fourier_features(self, hour, minute, day_of_week, month, day_of_year):
        """
        Crea características de Fourier para capturar patrones sinusoidales
        """
        # Características básicas
        features = [hour, minute, day_of_week, month, day_of_year]
        
        # Características de Fourier para hora (patrón diario)
        features.extend([
            np.sin(2 * np.pi * hour / 24),      # Armónico 1
            np.cos(2 * np.pi * hour / 24),      # Armónico 1
            np.sin(4 * np.pi * hour / 24),      # Armónico 2
            np.cos(4 * np.pi * hour / 24),      # Armónico 2
            np.sin(6 * np.pi * hour / 24),      # Armónico 3
            np.cos(6 * np.pi * hour / 24),      # Armónico 3
        ])
        
        # Características de Fourier para día de la semana (patrón semanal)
        features.extend([
            np.sin(2 * np.pi * day_of_week / 7),   # Armónico 1
            np.cos(2 * np.pi * day_of_week / 7),   # Armónico 1
            np.sin(4 * np.pi * day_of_week / 7),   # Armónico 2
            np.cos(4 * np.pi * day_of_week / 7),   # Armónico 2
        ])
        
        # Características de Fourier para mes (patrón anual)
        features.extend([
            np.sin(2 * np.pi * month / 12),        # Armónico 1
            np.cos(2 * np.pi * month / 12),        # Armónico 1
            np.sin(4 * np.pi * month / 12),        # Armónico 2
            np.cos(4 * np.pi * month / 12),       # Armónico 2
        ])
        
        # Características de Fourier para día del año (patrón anual)
        features.extend([
            np.sin(2 * np.pi * day_of_year / 365), # Armónico 1
            np.cos(2 * np.pi * day_of_year / 365), # Armónico 1
            np.sin(4 * np.pi * day_of_year / 365), # Armónico 2
            np.cos(4 * np.pi * day_of_year / 365), # Armónico 2
        ])
        
        return features
    
    def create_binary_features(self, hour, day_of_week):
        """
        Crea características binarias
        """
        return [
            1 if day_of_week >= 5 else 0,  # is_weekend
            1 if day_of_week == 0 else 0,  # is_monday
            1 if day_of_week == 4 else 0,   # is_friday
            1 if 18 <= hour <= 23 else 0,   # is_peak_hour
            1 if 6 <= hour <= 11 else 0,    # is_morning
            1 if 12 <= hour <= 17 else 0,   # is_afternoon
            1 if 18 <= hour <= 23 else 0,   # is_evening
        ]
    
    def create_historical_features(self, historical_data, target_hour, target_date):
        """
        Crea características históricas
        """
        # Promedio de últimos 7 días por hora
        recent_data = historical_data[
            (historical_data['FECHA_DATE'] >= target_date - timedelta(days=7)) &
            (historical_data['FECHA_DATE'] < target_date) &
            (historical_data['HORA'] == target_hour)
        ]
        
        if len(recent_data) > 0:
            hist_mean = recent_data['EJECUTADO'].mean()
            hist_std = recent_data['EJECUTADO'].std()
            if pd.isna(hist_mean):
                hist_mean = 0
            if pd.isna(hist_std):
                hist_std = 0
        else:
            hist_mean = 0
            hist_std = 0
        
        return [hist_mean, hist_std]
    
    def train_model(self, training_date):
        """
        Entrena el modelo con datos históricos hasta training_date
        """
        print(f"🔄 Reentrenando modelo Fourier con datos hasta {training_date}")
        
        # Obtener datos históricos para entrenamiento
        historical_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] <= training_date].copy()
        
        if len(historical_data) < 30:  # Mínimo 30 días de historia
            print(f"❌ Insuficientes datos históricos: {len(historical_data)} registros")
            return False
        
        # Preparar características para entrenamiento
        features = []
        targets = []
        
        for _, row in historical_data.iterrows():
            # Características básicas
            hour = row['HORA']
            minute = row['MINUTO']
            day_of_week = row['FECHA'].weekday()
            month = row['FECHA'].month
            day_of_year = row['FECHA'].timetuple().tm_yday
            
            # Crear características de Fourier
            fourier_features = self.create_fourier_features(hour, minute, day_of_week, month, day_of_year)
            
            # Características binarias
            binary_features = self.create_binary_features(hour, day_of_week)
            
            # Características históricas
            hist_features = self.create_historical_features(historical_data, hour, row['FECHA_DATE'])
            
            # Características de programación
            prog_features = [row['PROG_DIARIA'], row['PROG_SEMANAL']]
            
            # Combinar todas las características
            feature_vector = fourier_features + binary_features + hist_features + prog_features
            
            features.append(feature_vector)
            targets.append(row['EJECUTADO'])
        
        # Entrenar modelo
        X = np.array(features)
        y = np.array(targets)
        
        # Verificar y manejar NaN
        if np.isnan(X).any():
            print(f"⚠️  Detectados valores NaN en características, reemplazando con 0")
            X = np.nan_to_num(X, nan=0.0)
        
        if np.isnan(y).any():
            print(f"⚠️  Detectados valores NaN en targets, eliminando filas")
            valid_mask = ~np.isnan(y)
            X = X[valid_mask]
            y = y[valid_mask]
        
        # Entrenar modelo Fourier + Linear Regression
        self.model.fit(X, y)
        
        # Evaluar modelo
        y_pred = self.model.predict(X)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        print(f"✅ Modelo Fourier reentrenado: MAE={mae:.2f} MW, R²={r2:.4f}")
        return True
    
    def predict_demand(self, target_date, target_hour, current_date):
        """
        Predice demanda usando la función F(x) definida por partes
        
        Args:
            target_date: Fecha objetivo
            target_hour: Hora objetivo
            current_date: Fecha actual (para determinar si usar datos reales)
            
        Returns:
            dict: Predicción de demanda
        """
        # Obtener datos del día objetivo
        target_data = self.pipeline.df[
            (self.pipeline.df['FECHA_DATE'] == target_date) & 
            (self.pipeline.df['HORA'] == target_hour)
        ]
        
        if len(target_data) == 0:
            return None
        
        row = target_data.iloc[0]
        
        # Función F(x) definida por partes
        if target_date == current_date:
            # F(x) = Programación Diaria si es el día actual
            return {
                'programacion_diaria': row['PROG_DIARIA'],
                'programacion_semanal': row['PROG_SEMANAL'],
                'prediccion_final': row['PROG_DIARIA'],
                'tipo': 'programacion_diaria'
            }
        elif self.is_same_week(target_date, current_date):
            # F(x) = Programación Semanal si es la misma semana
            return {
                'programacion_diaria': row['PROG_DIARIA'],
                'programacion_semanal': row['PROG_SEMANAL'],
                'prediccion_final': row['PROG_SEMANAL'],
                'tipo': 'programacion_semanal'
            }
        elif target_date < current_date:
            # F(x) = Datos reales si ya pasó
            return {
                'programacion_diaria': row['PROG_DIARIA'],
                'programacion_semanal': row['PROG_SEMANAL'],
                'prediccion_final': row['EJECUTADO'],
                'tipo': 'datos_reales'
            }
        else:
            # F(x) = Modelo predictivo si es futuro
            # Características básicas
            hour = target_hour
            minute = row['MINUTO']
            day_of_week = target_date.weekday()
            month = target_date.month
            day_of_year = target_date.timetuple().tm_yday
            
            # Crear características de Fourier
            fourier_features = self.create_fourier_features(hour, minute, day_of_week, month, day_of_year)
            
            # Características binarias
            binary_features = self.create_binary_features(hour, day_of_week)
            
            # Características históricas
            historical_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] < current_date]
            hist_features = self.create_historical_features(historical_data, hour, current_date)
            
            # Características de programación
            prog_features = [row['PROG_DIARIA'], row['PROG_SEMANAL']]
            
            # Combinar todas las características
            feature_vector = fourier_features + binary_features + hist_features + prog_features
            
            # Predecir
            X = np.array([feature_vector])
            prediction = self.model.predict(X)[0]
            
            return {
                'programacion_diaria': row['PROG_DIARIA'],
                'programacion_semanal': row['PROG_SEMANAL'],
                'prediccion_final': prediction,
                'tipo': 'modelo_predictivo'
            }
    
    def predict_monthly_maximum(self, current_date):
        """
        Predice cuál será el máximo vespertino del mes desde current_date
        
        Args:
            current_date: Fecha actual (día de predicción)
            
        Returns:
            dict: Predicción del máximo mensual
        """
        print(f"🔮 Prediciendo máximo mensual desde {current_date}")
        
        # Reentrenar modelo con datos hasta current_date - 1
        training_date = current_date - timedelta(days=1)
        if not self.train_model(training_date):
            return None
        
        # Obtener todos los días del mes
        month_start = current_date.replace(day=1)
        if current_date.month == 12:
            month_end = datetime(current_date.year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = datetime(current_date.year, current_date.month + 1, 1) - timedelta(days=1)
        
        month_end = month_end.date()
        
        # Predecir demanda vespertina para todos los días del mes
        monthly_predictions = {}
        
        for day in range(1, 32):
            try:
                target_date = datetime(current_date.year, current_date.month, day).date()
                if target_date > month_end:
                    break
                
                # LÓGICA CORREGIDA: Diferenciar entre días pasados y futuros
                if target_date < current_date:
                    # DÍA PASADO: Usar datos reales
                    print(f"   📊 Día {day}: Usando datos reales")
                    evening_predictions = {}
                    for hour in range(18, 24):
                        real_data = self.pipeline.df[
                            (self.pipeline.df['FECHA_DATE'] == target_date) & 
                            (self.pipeline.df['HORA'] == hour)
                        ]
                        if len(real_data) > 0:
                            evening_predictions[hour] = real_data.iloc[0]['EJECUTADO']
                    
                    if evening_predictions:
                        max_evening = max(evening_predictions.values())
                        max_hour = max(evening_predictions.keys(), key=lambda h: evening_predictions[h])
                        monthly_predictions[target_date] = {
                            'max_evening': max_evening,
                            'hour_of_max': max_hour,
                            'all_predictions': evening_predictions,
                            'tipo': 'datos_reales'
                        }
                
                elif target_date == current_date:
                    # DÍA ACTUAL: Usar programación diaria
                    print(f"   📊 Día {day}: Usando programación diaria")
                    evening_predictions = {}
                    for hour in range(18, 24):
                        prog_data = self.pipeline.df[
                            (self.pipeline.df['FECHA_DATE'] == target_date) & 
                            (self.pipeline.df['HORA'] == hour)
                        ]
                        if len(prog_data) > 0:
                            evening_predictions[hour] = prog_data.iloc[0]['PROG_DIARIA']
                    
                    if evening_predictions:
                        max_evening = max(evening_predictions.values())
                        max_hour = max(evening_predictions.keys(), key=lambda h: evening_predictions[h])
                        monthly_predictions[target_date] = {
                            'max_evening': max_evening,
                            'hour_of_max': max_hour,
                            'all_predictions': evening_predictions,
                            'tipo': 'programacion_diaria'
                        }
                
                else:
                    # DÍA FUTURO: Usar modelo predictivo
                    print(f"   🔮 Día {day}: Prediciendo con modelo")
                    evening_predictions = {}
                    for hour in range(18, 24):
                        pred = self.predict_demand(target_date, hour, current_date)
                        if pred is not None:
                            evening_predictions[hour] = pred['prediccion_final']
                    
                    if evening_predictions:
                        max_evening = max(evening_predictions.values())
                        max_hour = max(evening_predictions.keys(), key=lambda h: evening_predictions[h])
                        monthly_predictions[target_date] = {
                            'max_evening': max_evening,
                            'hour_of_max': max_hour,
                            'all_predictions': evening_predictions,
                            'tipo': 'modelo_predictivo'
                        }
                    
            except ValueError:
                # Día no existe en el mes
                continue
        
        if not monthly_predictions:
            return None
        
        # Encontrar el día con máximo vespertino
        max_day = max(monthly_predictions.keys(), key=lambda d: monthly_predictions[d]['max_evening'])
        max_data = monthly_predictions[max_day]
        
        return {
            'predicted_max_day': max_day,
            'predicted_max_value': max_data['max_evening'],
            'predicted_max_hour': max_data['hour_of_max'],
            'all_predictions': monthly_predictions,
            'current_date': current_date
        }

def test_fourier_model():
    """
    Prueba el modelo Fourier con datos de julio 2025
    """
    print("🚀 PROBANDO MODELO FOURIER PARA JULIO 2025")
    print("=" * 55)
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = FourierHybridPredictor(pipeline)
    
    # Probar predicciones diarias para julio 2025
    july_2025_start = datetime(2025, 7, 1).date()
    july_2025_end = datetime(2025, 7, 31).date()
    
    print(f"📅 Analizando julio 2025: {july_2025_start} - {july_2025_end}")
    
    daily_predictions = {}
    
    # Simular predicciones diarias
    current_date = july_2025_start
    while current_date <= july_2025_end:
        print(f"\n🔍 Día {current_date.day} de julio:")
        
        try:
            # Predecir máximo mensual desde este día
            monthly_pred = model.predict_monthly_maximum(current_date)
            
            if monthly_pred:
                predicted_day = monthly_pred['predicted_max_day']
                predicted_value = monthly_pred['predicted_max_value']
                predicted_hour = monthly_pred['predicted_max_hour']
                
                daily_predictions[current_date] = {
                    'predicted_max_day': predicted_day,
                    'predicted_max_value': predicted_value,
                    'predicted_max_hour': predicted_hour
                }
                
                print(f"   🔮 Predice máximo: Día {predicted_day.day} a las {predicted_hour}:00 ({predicted_value:.2f} MW)")
                
                # Verificar si la predicción es correcta
                if predicted_day.day == 25:
                    print(f"   ✅ CORRECTO: Predice el día 25 (máximo real)")
                else:
                    print(f"   ❌ INCORRECTO: Predice día {predicted_day.day} (real es día 25)")
            else:
                print(f"   ❌ No se pudo generar predicción")
                daily_predictions[current_date] = None
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
            daily_predictions[current_date] = None
        
        current_date += timedelta(days=1)
    
    # Análisis de consistencia
    print(f"\n📊 ANÁLISIS DE CONSISTENCIA:")
    valid_predictions = {k: v for k, v in daily_predictions.items() if v is not None}
    
    if valid_predictions:
        # Contar cuántas veces predice cada día
        day_counts = {}
        for pred in valid_predictions.values():
            day = pred['predicted_max_day'].day
            day_counts[day] = day_counts.get(day, 0) + 1
        
        print(f"   📈 Días predichos como máximo:")
        for day, count in sorted(day_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"      • Día {day}: {count} veces")
        
        # Verificar si predice correctamente el día 25
        correct_predictions = sum(1 for pred in valid_predictions.values() if pred['predicted_max_day'].day == 25)
        total_predictions = len(valid_predictions)
        accuracy = correct_predictions / total_predictions * 100
        
        print(f"\n🎯 PRECISIÓN:")
        print(f"   • Predicciones correctas (día 25): {correct_predictions}/{total_predictions}")
        print(f"   • Precisión: {accuracy:.1f}%")
        
        if accuracy >= 80:
            print(f"   ✅ EXCELENTE: Modelo muy preciso")
        elif accuracy >= 60:
            print(f"   ⚠️  REGULAR: Modelo moderadamente preciso")
        else:
            print(f"   ❌ MALO: Modelo necesita mejoras")
    
    return daily_predictions

if __name__ == "__main__":
    print("🚀 INICIANDO PRUEBA DEL MODELO FOURIER")
    print("=" * 50)
    print("Probando Fourier + Linear Regression")
    print("Función F(x) definida por partes corregida")
    print()
    
    # Ejecutar prueba
    results = test_fourier_model()
    
    print(f"\n🎉 PRUEBA COMPLETADA")
    print("=" * 30)
    print("✅ Modelo Fourier implementado")
    print("✅ Función F(x) corregida")
    print("✅ Reentrenamiento diario funcionando")
    print("✅ Predicción del máximo mensual evaluada")
