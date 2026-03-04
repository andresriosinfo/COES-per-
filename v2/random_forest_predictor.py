import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from dynamic_dataset_pipeline import DynamicDatasetPipeline

class RandomForestPredictor:
    def __init__(self):
        self.pipeline = DynamicDatasetPipeline()
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def train_model(self, current_date):
        """Entrenar el modelo con datos históricos hasta el día anterior"""
        print(f"🔧 Entrenando Random Forest hasta {current_date}")
        
        # Obtener datos históricos hasta el día anterior
        historical_data = self.pipeline.df[
            self.pipeline.df['FECHA_DATE'] < current_date
        ].copy()
        
        print(f"📊 Datos históricos: {len(historical_data)} registros")
        
        if len(historical_data) == 0:
            print("❌ No hay datos históricos para entrenar")
            return False
        
        # Preparar características y target
        X = []
        y = []
        
        # Usar características básicas + características cíclicas
        feature_columns = [
            'HORA', 'MINUTO', 'DIA_SEMANA', 'DIA_NUM', 'MES', 'AÑO',
            'ES_FIN_SEMANA', 'ES_LUNES', 'ES_VIERNES', 
            'ES_HORARIO_PICO', 'ES_MADRUGADA', 'ES_MANANA', 'ES_TARDE'
        ]
        
        for _, row in historical_data.iterrows():
            try:
                features = []
                for col in feature_columns:
                    if col in row and not pd.isna(row[col]):
                        features.append(row[col])
                    else:
                        features.append(0)
                
                # Agregar características cíclicas
                hora = row['HORA'] if not pd.isna(row['HORA']) else 0
                dia_semana = row['DIA_SEMANA'] if not pd.isna(row['DIA_SEMANA']) else 0
                dia_num = row['DIA_NUM'] if not pd.isna(row['DIA_NUM']) else 0
                
                # Características de Fourier
                features.extend([
                    np.sin(2 * np.pi * hora / 24),
                    np.cos(2 * np.pi * hora / 24),
                    np.sin(2 * np.pi * dia_semana / 7),
                    np.cos(2 * np.pi * dia_semana / 7),
                    np.sin(2 * np.pi * dia_num / 31),
                    np.cos(2 * np.pi * dia_num / 31)
                ])
                
                if len(features) == len(feature_columns) + 6 and not pd.isna(row['EJECUTADO']):
                    X.append(features)
                    y.append(row['EJECUTADO'])
            except Exception as e:
                continue
        
        if len(X) == 0:
            print("❌ No se pudieron crear características válidas")
            return False
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"📊 Características válidas: {len(X)} registros")
        print(f"📊 Dimensiones: X={X.shape}, y={y.shape}")
        
        # Escalar características
        X_scaled = self.scaler.fit_transform(X)
        
        # Entrenar modelo
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        print("✅ Random Forest entrenado exitosamente")
        return True
    
    def predict_demand(self, target_date, target_hour=19, target_minute=30):
        """Predecir demanda para una fecha y hora específica"""
        if not self.is_trained:
            print("❌ Modelo no entrenado")
            return None
        
        # Crear fila sintética para la predicción
        target_datetime = datetime.combine(target_date, datetime.min.time().replace(hour=target_hour, minute=target_minute))
        
        # Crear características básicas
        features = [
            target_hour,
            target_minute,
            target_datetime.weekday(),
            target_datetime.day,
            target_datetime.month,
            target_datetime.year,
            1 if target_datetime.weekday() >= 5 else 0,  # ES_FIN_SEMANA
            1 if target_datetime.weekday() == 0 else 0,  # ES_LUNES
            1 if target_datetime.weekday() == 4 else 0,  # ES_VIERNES
            1 if 18 <= target_hour <= 23 else 0,  # ES_HORARIO_PICO
            1 if 0 <= target_hour < 6 else 0,  # ES_MADRUGADA
            1 if 6 <= target_hour < 12 else 0,  # ES_MANANA
            1 if 12 <= target_hour < 18 else 0   # ES_TARDE
        ]
        
        # Agregar características cíclicas
        features.extend([
            np.sin(2 * np.pi * target_hour / 24),
            np.cos(2 * np.pi * target_hour / 24),
            np.sin(2 * np.pi * target_datetime.weekday() / 7),
            np.cos(2 * np.pi * target_datetime.weekday() / 7),
            np.sin(2 * np.pi * target_datetime.day / 31),
            np.cos(2 * np.pi * target_datetime.day / 31)
        ])
        
        # Escalar características
        features_scaled = self.scaler.transform([features])
        
        # Predecir
        prediction = self.model.predict(features_scaled)[0]
        
        return prediction
    
    def predict_monthly_maximum(self, current_date):
        """Predecir el máximo mensual desde una fecha específica"""
        print(f"\n🔮 PREDICCIÓN DESDE {current_date}")
        print("=" * 50)
        
        # Entrenar modelo
        if not self.train_model(current_date):
            return None
        
        # Obtener fechas del mes
        year = current_date.year
        month = current_date.month
        
        # Crear lista de fechas del mes
        if month == 7:  # Julio
            dates = [datetime(year, 7, day) for day in range(1, 32)]
        else:
            dates = [datetime(year, month, day) for day in range(1, 32)]
        
        # Filtrar solo fechas válidas
        valid_dates = [d for d in dates if d.month == month]
        
        print(f"📅 Analizando {len(valid_dates)} días del mes")
        
        # Predecir para cada día en horario vespertino
        predictions = []
        
        for target_date in valid_dates:
            if target_date.date() < current_date:
                # Día pasado - usar datos reales
                day_data = self.pipeline.df[
                    (self.pipeline.df['FECHA_DATE'] == target_date.date()) &
                    (self.pipeline.df['HORA'] >= 18) &
                    (self.pipeline.df['HORA'] <= 23)
                ]
                
                if len(day_data) > 0:
                    max_value = day_data['EJECUTADO'].max()
                    max_idx = day_data['EJECUTADO'].idxmax()
                    max_row = day_data.loc[max_idx]
                    
                    predictions.append({
                        'date': target_date.date(),
                        'value': max_value,
                        'hour': max_row['HORA'],
                        'minute': max_row['MINUTO'],
                        'type': 'DATOS_REALES'
                    })
            else:
                # Día futuro - usar modelo predictivo
                max_prediction = 0
                max_hour = 18
                max_minute = 0
                
                # Probar diferentes horas vespertinas
                for hour in range(18, 24):
                    for minute in [0, 30]:
                        prediction = self.predict_demand(target_date, hour, minute)
                        if prediction and prediction > max_prediction:
                            max_prediction = prediction
                            max_hour = hour
                            max_minute = minute
                
                if max_prediction > 0:
                    predictions.append({
                        'date': target_date.date(),
                        'value': max_prediction,
                        'hour': max_hour,
                        'minute': max_minute,
                        'type': 'MODELO_PREDICTIVO'
                    })
        
        if not predictions:
            print("❌ No se pudieron hacer predicciones")
            return None
        
        # Encontrar el máximo
        max_pred = max(predictions, key=lambda x: x['value'])
        
        print(f"\n🏆 MÁXIMO MENSUAL PREDICHO (RANDOM FOREST):")
        print(f"   • Día: {max_pred['date'].day}")
        print(f"   • Valor: {max_pred['value']:.2f} MW")
        print(f"   • Hora: {int(max_pred['hour']):02d}:{int(max_pred['minute']):02d}")
        print(f"   • Tipo: {max_pred['type']}")
        
        # Mostrar top 5 predicciones
        sorted_predictions = sorted(predictions, key=lambda x: x['value'], reverse=True)
        print(f"\n🔥 TOP 5 PREDICCIONES:")
        for i, pred in enumerate(sorted_predictions[:5], 1):
            print(f"   {i}. Día {pred['date'].day}: {pred['value']:.2f} MW a las {int(pred['hour']):02d}:{int(pred['minute']):02d} ({pred['type']})")
        
        return max_pred

def test_random_forest():
    """Probar el Random Forest desde el día 1 de julio"""
    print("🚀 PRUEBA CON RANDOM FOREST")
    print("=" * 40)
    
    predictor = RandomForestPredictor()
    
    # Probar desde el día 1 de julio
    current_date = datetime(2025, 7, 1).date()
    
    result = predictor.predict_monthly_maximum(current_date)
    
    if result:
        print(f"\n🎯 RESULTADO CON RANDOM FOREST:")
        print(f"   • Predice máximo: Día {result['date'].day}")
        print(f"   • Valor: {result['value']:.2f} MW")
        print(f"   • Hora: {int(result['hour']):02d}:{int(result['minute']):02d}")
        print(f"   • Tipo: {result['type']}")
        
        # Verificar si es correcto
        if result['date'].day == 25:
            print(f"   ✅ CORRECTO: Predice día 25")
        else:
            print(f"   ❌ INCORRECTO: Predice día {result['date'].day}")
    
    print(f"\n🎉 PRUEBA COMPLETADA")
    print("=" * 30)

if __name__ == "__main__":
    test_random_forest()


