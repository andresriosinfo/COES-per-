import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class SimpleLinearPredictor:
    """
    Modelo SIMPLE con regresión lineal para debuggear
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
    
    def train_simple_model(self, training_date):
        """
        Entrena modelo SIMPLE con solo características básicas
        """
        print(f"🔄 Entrenando modelo SIMPLE con datos hasta {training_date}")
        
        # Obtener datos históricos
        historical_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] <= training_date].copy()
        
        if len(historical_data) < 30:
            print(f"❌ Insuficientes datos: {len(historical_data)} registros")
            return False
        
        # Características MUY SIMPLES
        features = []
        targets = []
        
        for _, row in historical_data.iterrows():
            # Solo características básicas
            hour = row['HORA']
            day_of_week = row['FECHA'].weekday()
            month = row['FECHA'].month
            
            # Características mínimas
            feature_vector = [
                hour,
                day_of_week,
                month,
                row['PROG_DIARIA'],
                row['PROG_SEMANAL']
            ]
            
            features.append(feature_vector)
            targets.append(row['EJECUTADO'])
        
        # Entrenar
        X = np.array(features)
        y = np.array(targets)
        
        # Manejar NaN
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
        
        print(f"✅ Modelo SIMPLE entrenado: MAE={mae:.2f} MW, R²={r2:.4f}")
        return True
    
    def predict_demand_simple(self, target_date, target_hour, current_date):
        """
        Predicción SIMPLE usando función F(x)
        """
        # Obtener datos del día objetivo
        target_data = self.pipeline.df[
            (self.pipeline.df['FECHA_DATE'] == target_date) & 
            (self.pipeline.df['HORA'] == target_hour)
        ]
        
        if len(target_data) == 0:
            return None
        
        row = target_data.iloc[0]
        
        # FUNCIÓN F(x) SIMPLE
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
        else:
            # Otra semana: Modelo predictivo
            hour = target_hour
            day_of_week = target_date.weekday()
            month = target_date.month
            
            # Características simples
            feature_vector = [
                hour,
                day_of_week,
                month,
                row['PROG_DIARIA'],
                row['PROG_SEMANAL']
            ]
            
            X = np.array([feature_vector])
            prediction = self.model.predict(X)[0]
            
            return {
                'prediccion_final': prediction,
                'tipo': 'modelo_predictivo'
            }
    
    def predict_monthly_maximum_simple(self, current_date):
        """
        Predicción mensual SIMPLE con debug
        """
        print(f"🔮 Predicción SIMPLE desde {current_date}")
        
        # Entrenar modelo
        training_date = current_date - timedelta(days=1)
        if not self.train_simple_model(training_date):
            return None
        
        # Obtener días del mes
        month_start = current_date.replace(day=1)
        if current_date.month == 12:
            month_end = datetime(current_date.year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = datetime(current_date.year, current_date.month + 1, 1) - timedelta(days=1)
        
        month_end = month_end.date()
        
        # DEBUG: Verificar qué está pasando
        print(f"🔍 DEBUG: Analizando días del mes")
        
        monthly_predictions = {}
        
        for day in range(1, 32):
            try:
                target_date = datetime(current_date.year, current_date.month, day).date()
                if target_date > month_end:
                    break
                
                # DEBUG: Verificar tipo de día
                if target_date == current_date:
                    day_type = "ACTUAL"
                elif self.is_same_week(target_date, current_date):
                    day_type = "MISMA_SEMANA"
                else:
                    day_type = "OTRA_SEMANA"
                
                print(f"   📅 Día {day}: {day_type}")
                
                # Predecir demanda vespertina
                evening_predictions = {}
                for hour in range(18, 24):
                    pred = self.predict_demand_simple(target_date, hour, current_date)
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
        
        print(f"🏆 MÁXIMO MENSUAL PREDICHO:")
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

def test_simple_model():
    """
    Prueba el modelo SIMPLE para debuggear
    """
    print("🚀 PROBANDO MODELO SIMPLE PARA DEBUG")
    print("=" * 50)
    
    pipeline = DynamicDatasetPipeline()
    model = SimpleLinearPredictor(pipeline)
    
    # Probar solo algunos días específicos
    test_dates = [
        datetime(2025, 7, 1).date(),   # Día 1
        datetime(2025, 7, 10).date(),  # Día 10
        datetime(2025, 7, 25).date(),  # Día 25
        datetime(2025, 7, 31).date()    # Día 31
    ]
    
    for test_date in test_dates:
        print(f"\n{'='*60}")
        print(f"🔍 PROBANDO DÍA {test_date.day} DE JULIO")
        print(f"{'='*60}")
        
        try:
            monthly_pred = model.predict_monthly_maximum_simple(test_date)
            
            if monthly_pred:
                predicted_day = monthly_pred['predicted_max_day']
                predicted_value = monthly_pred['predicted_max_value']
                predicted_hour = monthly_pred['predicted_max_hour']
                
                print(f"\n🎯 RESULTADO:")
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
    print("🚀 INICIANDO PRUEBA DEL MODELO SIMPLE")
    print("=" * 50)
    print("Regresión lineal simple para debuggear")
    print("Función F(x) con características mínimas")
    print()
    
    # Ejecutar prueba
    test_simple_model()
    
    print(f"\n🎉 PRUEBA SIMPLE COMPLETADA")
    print("=" * 30)
    print("✅ Modelo simple implementado")
    print("✅ Debug paso a paso completado")
