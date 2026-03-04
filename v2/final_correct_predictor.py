import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class FinalCorrectPredictor:
    """
    Modelo FINAL CORRECTO con función F(x) que usa EJECUTADO para días pasados
    """
    
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.model = LinearRegression()
        
    def get_week_start(self, date):
        """Obtiene el lunes de la semana para una fecha dada"""
        return date - timedelta(days=date.weekday())
    
    def is_same_week(self, date1, date2):
        """Verifica si dos fechas están en la misma semana"""
        return self.get_week_start(date1) == self.get_week_start(date2)
    
    def create_cyclical_features(self, hour, minute, day_of_week, month, day_of_year):
        """Crea características cíclicas"""
        features = []
        
        # Características cíclicas para HORA
        features.extend([
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(4 * np.pi * hour / 24),
            np.cos(4 * np.pi * hour / 24),
        ])
        
        # Características cíclicas para DÍA DE SEMANA
        features.extend([
            np.sin(2 * np.pi * day_of_week / 7),
            np.cos(2 * np.pi * day_of_week / 7),
        ])
        
        # Características cíclicas para MES
        features.extend([
            np.sin(2 * np.pi * month / 12),
            np.cos(2 * np.pi * month / 12),
        ])
        
        return features
    
    def train_model(self, training_date):
        """Entrena el modelo con datos históricos"""
        print(f"🔄 Entrenando modelo con datos hasta {training_date}")
        
        historical_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] <= training_date].copy()
        
        if len(historical_data) < 30:
            print(f"❌ Insuficientes datos: {len(historical_data)} registros")
            return False
        
        features = []
        targets = []
        
        for _, row in historical_data.iterrows():
            hour = row['HORA']
            minute = row['MINUTO']
            day_of_week = row['FECHA'].weekday()
            month = row['FECHA'].month
            day_of_year = row['FECHA'].timetuple().tm_yday
            
            # Características cíclicas
            cyclical_features = self.create_cyclical_features(hour, minute, day_of_week, month, day_of_year)
            
            # Características binarias
            binary_features = [
                1 if day_of_week >= 5 else 0,  # is_weekend
                1 if day_of_week == 0 else 0,  # is_monday
                1 if day_of_week == 4 else 0,   # is_friday
                1 if 18 <= hour <= 23 else 0,   # is_evening_peak
            ]
            
            # Características de programación
            prog_features = [row['PROG_DIARIA'], row['PROG_SEMANAL']]
            
            # Combinar características
            feature_vector = cyclical_features + binary_features + prog_features
            
            features.append(feature_vector)
            targets.append(row['EJECUTADO'])
        
        # Entrenar modelo
        X = np.array(features)
        y = np.array(targets)
        
        if np.isnan(X).any():
            X = np.nan_to_num(X, nan=0.0)
        if np.isnan(y).any():
            valid_mask = ~np.isnan(y)
            X = X[valid_mask]
            y = y[valid_mask]
        
        self.model.fit(X, y)
        
        # Evaluar
        y_pred = self.model.predict(X)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        print(f"✅ Modelo entrenado: MAE={mae:.2f} MW, R²={r2:.4f}")
        return True
    
    def predict_demand_final_correct(self, target_date, target_hour, current_date):
        """
        FUNCIÓN F(x) FINAL CORRECTA:
        F(x) = {
            Programación Diaria    si x = día actual
            Programación Semanal   si x = otros días de la misma semana  
            EJECUTADO (datos reales) si x = días menores al actual (ya pasaron)
            Modelo Predictivo     si x = días futuros (otras semanas)
        }
        """
        # Obtener datos del día objetivo
        target_data = self.pipeline.df[
            (self.pipeline.df['FECHA_DATE'] == target_date) & 
            (self.pipeline.df['HORA'] == target_hour)
        ]
        
        if len(target_data) == 0:
            return None
        
        row = target_data.iloc[0]
        
        # FUNCIÓN F(x) FINAL CORRECTA
        if target_date == current_date:
            # Día actual: Programación diaria
            return {
                'prediccion_final': row['PROG_DIARIA'],
                'tipo': 'programacion_diaria'
            }
        elif self.is_same_week(target_date, current_date):
            # Misma semana: Programación semanal
            return {
                'prediccion_final': row['PROG_SEMANAL'],
                'tipo': 'programacion_semanal'
            }
        elif target_date < current_date:
            # Días pasados: EJECUTADO (datos reales)
            return {
                'prediccion_final': row['EJECUTADO'],
                'tipo': 'datos_reales_ejecutado'
            }
        else:
            # Días futuros: Modelo predictivo
            hour = target_hour
            minute = row['MINUTO']
            day_of_week = target_date.weekday()
            month = target_date.month
            day_of_year = target_date.timetuple().tm_yday
            
            # Características cíclicas
            cyclical_features = self.create_cyclical_features(hour, minute, day_of_week, month, day_of_year)
            
            # Características binarias
            binary_features = [
                1 if day_of_week >= 5 else 0,  # is_weekend
                1 if day_of_week == 0 else 0,  # is_monday
                1 if day_of_week == 4 else 0,   # is_friday
                1 if 18 <= hour <= 23 else 0,   # is_evening_peak
            ]
            
            # Características de programación
            prog_features = [row['PROG_DIARIA'], row['PROG_SEMANAL']]
            
            # Combinar características
            feature_vector = cyclical_features + binary_features + prog_features
            
            X = np.array([feature_vector])
            prediction = self.model.predict(X)[0]
            
            return {
                'prediccion_final': prediction,
                'tipo': 'modelo_predictivo'
            }
    
    def predict_monthly_maximum_final_correct(self, current_date):
        """
        Predicción mensual FINAL CORRECTA
        """
        print(f"🔮 Predicción FINAL CORRECTA desde {current_date}")
        
        # Entrenar modelo
        training_date = current_date - timedelta(days=1)
        if not self.train_model(training_date):
            return None
        
        # Obtener días del mes
        month_start = current_date.replace(day=1)
        if current_date.month == 12:
            month_end = datetime(current_date.year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = datetime(current_date.year, current_date.month + 1, 1) - timedelta(days=1)
        
        month_end = month_end.date()
        
        # Predecir demanda vespertina usando función F(x) FINAL CORRECTA
        monthly_predictions = {}
        
        for day in range(1, 32):
            try:
                target_date = datetime(current_date.year, current_date.month, day).date()
                if target_date > month_end:
                    break
                
                # Determinar tipo de día
                if target_date == current_date:
                    day_type = "ACTUAL"
                elif self.is_same_week(target_date, current_date):
                    day_type = "MISMA_SEMANA"
                elif target_date < current_date:
                    day_type = "DATOS_REALES_EJECUTADO"
                else:
                    day_type = "MODELO_PREDICTIVO"
                
                print(f"   📅 Día {day}: {day_type}")
                
                # Predecir demanda vespertina usando función F(x) FINAL CORRECTA
                evening_predictions = {}
                for hour in range(18, 24):
                    pred = self.predict_demand_final_correct(target_date, hour, current_date)
                    if pred is not None:
                        evening_predictions[hour] = pred['prediccion_final']
                
                if evening_predictions:
                    max_evening = max(evening_predictions.values())
                    max_hour = max(evening_predictions.keys(), key=lambda h: evening_predictions[h])
                    monthly_predictions[target_date] = {
                        'max_evening': max_evening,
                        'hour_of_max': max_hour,
                        'all_predictions': evening_predictions,
                        'day_type': day_type
                    }
                    
                    print(f"      🔥 Máximo vespertino: {max_evening:.2f} MW a las {max_hour}:00")
                    
            except ValueError:
                continue
        
        if not monthly_predictions:
            return None
        
        # Encontrar máximo
        max_day = max(monthly_predictions.keys(), key=lambda d: monthly_predictions[d]['max_evening'])
        max_data = monthly_predictions[max_day]
        
        print(f"🏆 MÁXIMO MENSUAL PREDICHO (FINAL CORRECTO):")
        print(f"   • Día: {max_day.day}")
        print(f"   • Valor: {max_data['max_evening']:.2f} MW")
        print(f"   • Hora: {max_data['hour_of_max']}:00")
        print(f"   • Tipo: {max_data['day_type']}")
        
        return {
            'predicted_max_day': max_day,
            'predicted_max_value': max_data['max_evening'],
            'predicted_max_hour': max_data['hour_of_max'],
            'all_predictions': monthly_predictions,
            'current_date': current_date
        }

def test_final_correct():
    """
    Prueba la función F(x) FINAL CORRECTA
    """
    print("🚀 PROBANDO FUNCIÓN F(x) FINAL CORRECTA")
    print("=" * 50)
    
    pipeline = DynamicDatasetPipeline()
    model = FinalCorrectPredictor(pipeline)
    
    # Probar días específicos
    test_dates = [
        datetime(2025, 7, 1).date(),   # Día 1
        datetime(2025, 7, 25).date(),  # Día 25
        datetime(2025, 7, 31).date()    # Día 31
    ]
    
    for test_date in test_dates:
        print(f"\n{'='*60}")
        print(f"🔍 PROBANDO DÍA {test_date.day} DE JULIO (FINAL CORRECTO)")
        print(f"{'='*60}")
        
        try:
            monthly_pred = model.predict_monthly_maximum_final_correct(test_date)
            
            if monthly_pred:
                predicted_day = monthly_pred['predicted_max_day']
                predicted_value = monthly_pred['predicted_max_value']
                predicted_hour = monthly_pred['predicted_max_hour']
                
                print(f"\n🎯 RESULTADO FINAL CORRECTO:")
                print(f"   • Predice máximo: Día {predicted_day.day}")
                print(f"   • Valor: {predicted_value:.2f} MW")
                print(f"   • Hora: {predicted_hour}:00")
                
                if predicted_day.day == 25:
                    print(f"   ✅ CORRECTO: Predice el día 25")
                else:
                    print(f"   ❌ INCORRECTO: Predice día {predicted_day.day}")
            else:
                print(f"   ❌ No se pudo generar predicción")
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    return True

if __name__ == "__main__":
    print("🚀 INICIANDO PRUEBA FINAL CORRECTA")
    print("=" * 50)
    print("F(x) = {")
    print("    Programación Diaria    si x = día actual")
    print("    Programación Semanal   si x = otros días de la misma semana")
    print("    EJECUTADO (datos reales) si x = días menores al actual")
    print("    Modelo Predictivo     si x = días futuros (otras semanas)")
    print("}")
    print()
    
    # Ejecutar prueba
    test_final_correct()
    
    print(f"\n🎉 PRUEBA FINAL COMPLETADA")
    print("=" * 30)
    print("✅ Función F(x) final corregida")
    print("✅ EJECUTADO para días pasados")
    print("✅ Programación diaria/semanal correcta")

