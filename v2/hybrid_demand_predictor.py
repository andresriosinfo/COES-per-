import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class HybridDemandPredictor:
    """
    Modelo híbrido para predicción de demanda eléctrica que combina:
    1. Programación diaria (mejor estimador disponible)
    2. Programación semanal para días restantes del mes
    3. Algoritmo de corrección/predicción adicional
    """
    
    def __init__(self, pipeline):
        """
        Inicializa el predictor híbrido
        
        Args:
            pipeline: Instancia de DynamicDatasetPipeline
        """
        self.pipeline = pipeline
        self.correction_model = None
        self.monthly_stats = {}
        
    def get_daily_programming(self, target_date):
        """
        Obtiene la programación diaria para el día objetivo
        
        Args:
            target_date: Fecha objetivo
            
        Returns:
            dict: Programación diaria por hora
        """
        target_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] == target_date]
        
        if len(target_data) == 0:
            return None
        
        # Crear diccionario por hora
        daily_prog = {}
        for _, row in target_data.iterrows():
            hora = int(row['HORA'])
            daily_prog[hora] = row['PROG_DIARIA']
        
        return daily_prog
    
    def get_weekly_programming_for_month(self, target_date):
        """
        Obtiene la programación semanal para los días restantes del mes
        
        Args:
            target_date: Fecha objetivo
            
        Returns:
            dict: Programación semanal por día del mes restante
        """
        # Obtener el último día del mes
        if target_date.month == 12:
            last_day = datetime(target_date.year + 1, 1, 1) - timedelta(days=1)
        else:
            last_day = datetime(target_date.year, target_date.month + 1, 1) - timedelta(days=1)
        
        monthly_prog = {}
        
        # Para cada día restante del mes
        current_date = target_date + timedelta(days=1)
        while current_date <= last_day.date():
            day_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] == current_date]
            
            if len(day_data) > 0:
                # Promedio de programación semanal para ese día
                weekly_avg = day_data['PROG_SEMANAL'].mean()
                monthly_prog[current_date] = weekly_avg
            
            current_date += timedelta(days=1)
        
        return monthly_prog
    
    def create_correction_features(self, target_date, lookback_days=30):
        """
        Crea características para el modelo de corrección
        
        Args:
            target_date: Fecha objetivo
            lookback_days: Días de historia para características
            
        Returns:
            DataFrame: Características para el modelo de corrección
        """
        # Datos históricos
        cutoff_date = target_date - timedelta(days=1)
        historical_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] <= cutoff_date].copy()
        
        if len(historical_data) < lookback_days * 48:
            return None
        
        # Tomar últimos lookback_days días
        start_date = target_date - timedelta(days=lookback_days)
        historical_data = historical_data[historical_data['FECHA_DATE'] >= start_date].copy()
        
        # Crear características temporales
        historical_data = self.pipeline.extract_temporal_features(historical_data)
        
        # Crear características históricas
        historical_data = self.pipeline.create_historical_features(historical_data, target_date)
        
        # Calcular errores de programación históricos
        historical_data['ERROR_PROG_DIARIA'] = historical_data['EJECUTADO'] - historical_data['PROG_DIARIA']
        historical_data['ERROR_PROG_SEMANAL'] = historical_data['EJECUTADO'] - historical_data['PROG_SEMANAL']
        
        # Estadísticas de error por hora
        error_stats = historical_data.groupby('HORA').agg({
            'ERROR_PROG_DIARIA': ['mean', 'std', 'min', 'max'],
            'ERROR_PROG_SEMANAL': ['mean', 'std', 'min', 'max']
        }).round(4)
        
        # Aplanar nombres de columnas
        error_stats.columns = ['_'.join(col).strip() for col in error_stats.columns]
        
        # Merge con datos históricos
        historical_data = historical_data.merge(error_stats, left_on='HORA', right_index=True, how='left')
        
        return historical_data
    
    def train_correction_model(self, target_date, lookback_days=30):
        """
        Entrena el modelo de corrección usando datos históricos
        
        Args:
            target_date: Fecha objetivo
            lookback_days: Días de historia para entrenamiento
            
        Returns:
            bool: True si el entrenamiento fue exitoso
        """
        print(f"🔄 Entrenando modelo de corrección para {target_date}")
        
        # Crear características de corrección
        correction_data = self.create_correction_features(target_date, lookback_days)
        
        if correction_data is None:
            print(f"❌ No hay suficientes datos para entrenar el modelo de corrección")
            return False
        
        # Preparar datos de entrenamiento
        feature_columns = [
            'HORA', 'MINUTO', 'DIA_SEMANA', 'MES', 'AÑO', 'DIA_AÑO',
            'HORA_SIN', 'HORA_COS', 'DIA_SEMANA_SIN', 'DIA_SEMANA_COS',
            'MES_SIN', 'MES_COS', 'DIA_AÑO_SIN', 'DIA_AÑO_COS',
            'ES_FIN_SEMANA', 'ES_LUNES', 'ES_VIERNES',
            'ES_HORARIO_PICO', 'ES_MADRUGADA', 'ES_MANANA', 'ES_TARDE',
            'PROG_DIARIA', 'PROG_SEMANAL',
            'DEMANDA_HIST_mean', 'DEMANDA_HIST_std', 'DEMANDA_HIST_min', 'DEMANDA_HIST_max',
            'DEMANDA_WEEKDAY_mean', 'DEMANDA_WEEKDAY_std', 'DEMANDA_WEEKDAY_min', 'DEMANDA_WEEKDAY_max',
            'DEMANDA_MA7', 'DEMANDA_MA30', 'DEMANDA_VS_MA7', 'DEMANDA_VS_MA30',
            'ERROR_PROG_DIARIA_mean', 'ERROR_PROG_DIARIA_std', 'ERROR_PROG_DIARIA_min', 'ERROR_PROG_DIARIA_max',
            'ERROR_PROG_SEMANAL_mean', 'ERROR_PROG_SEMANAL_std', 'ERROR_PROG_SEMANAL_min', 'ERROR_PROG_SEMANAL_max'
        ]
        
        # Filtrar columnas que existen
        available_features = [col for col in feature_columns if col in correction_data.columns]
        
        X_train = correction_data[available_features].fillna(0)
        y_train = correction_data['ERROR_PROG_DIARIA']  # Predecir el error de la programación diaria
        
        # Entrenar modelo de corrección (usar Ridge para evitar sobreajuste)
        self.correction_model = Ridge(alpha=1.0, random_state=42)
        self.correction_model.fit(X_train, y_train)
        
        print(f"✅ Modelo de corrección entrenado con {len(X_train)} muestras")
        return True
    
    def predict_daily_demand(self, target_date):
        """
        Predice la demanda para el día objetivo usando el modelo híbrido
        
        Args:
            target_date: Fecha objetivo
            
        Returns:
            dict: Predicciones por hora del día
        """
        print(f"🔮 Prediciendo demanda para {target_date}")
        
        # 1. Obtener programación diaria (base principal)
        daily_prog = self.get_daily_programming(target_date)
        if daily_prog is None:
            print(f"❌ No hay programación diaria disponible para {target_date}")
            return None
        
        # 2. Crear características para el modelo de corrección
        target_features = self.pipeline.extract_temporal_features(
            self.pipeline.df[self.pipeline.df['FECHA_DATE'] == target_date]
        )
        target_features = self.pipeline.create_historical_features(target_features, target_date)
        
        # Calcular estadísticas de error históricas
        correction_data = self.create_correction_features(target_date, lookback_days=30)
        if correction_data is not None:
            error_stats = correction_data.groupby('HORA').agg({
                'ERROR_PROG_DIARIA': ['mean', 'std', 'min', 'max'],
                'ERROR_PROG_SEMANAL': ['mean', 'std', 'min', 'max']
            }).round(4)
            error_stats.columns = ['_'.join(col).strip() for col in error_stats.columns]
            target_features = target_features.merge(error_stats, left_on='HORA', right_index=True, how='left')
        
        # 3. Preparar características para el modelo de corrección
        feature_columns = [
            'HORA', 'MINUTO', 'DIA_SEMANA', 'MES', 'AÑO', 'DIA_AÑO',
            'HORA_SIN', 'HORA_COS', 'DIA_SEMANA_SIN', 'DIA_SEMANA_COS',
            'MES_SIN', 'MES_COS', 'DIA_AÑO_SIN', 'DIA_AÑO_COS',
            'ES_FIN_SEMANA', 'ES_LUNES', 'ES_VIERNES',
            'ES_HORARIO_PICO', 'ES_MADRUGADA', 'ES_MANANA', 'ES_TARDE',
            'PROG_DIARIA', 'PROG_SEMANAL',
            'DEMANDA_HIST_mean', 'DEMANDA_HIST_std', 'DEMANDA_HIST_min', 'DEMANDA_HIST_max',
            'DEMANDA_WEEKDAY_mean', 'DEMANDA_WEEKDAY_std', 'DEMANDA_WEEKDAY_min', 'DEMANDA_WEEKDAY_max',
            'DEMANDA_MA7', 'DEMANDA_MA30', 'DEMANDA_VS_MA7', 'DEMANDA_VS_MA30',
            'ERROR_PROG_DIARIA_mean', 'ERROR_PROG_DIARIA_std', 'ERROR_PROG_DIARIA_min', 'ERROR_PROG_DIARIA_max',
            'ERROR_PROG_SEMANAL_mean', 'ERROR_PROG_SEMANAL_std', 'ERROR_PROG_SEMANAL_min', 'ERROR_PROG_SEMANAL_max'
        ]
        
        available_features = [col for col in feature_columns if col in target_features.columns]
        X_target = target_features[available_features].fillna(0)
        
        # 4. Predecir correcciones usando el modelo entrenado
        corrections = np.zeros(24)
        if self.correction_model is not None:
            corrections = self.correction_model.predict(X_target)
        
        # 5. Combinar predicciones: Programación Diaria + Corrección
        predictions = {}
        for hora in range(24):
            if hora in daily_prog:
                base_prediction = daily_prog[hora]
                correction = corrections[hora] if hora < len(corrections) else 0
                final_prediction = base_prediction + correction
                predictions[hora] = {
                    'programacion_diaria': base_prediction,
                    'correccion': correction,
                    'prediccion_final': final_prediction
                }
        
        print(f"✅ Predicción completada para {target_date}")
        return predictions
    
    def predict_monthly_demand(self, target_date):
        """
        Predice la demanda para todo el mes usando el modelo híbrido
        
        Args:
            target_date: Fecha objetivo (primer día del mes)
            
        Returns:
            dict: Predicciones para todo el mes
        """
        print(f"📅 Prediciendo demanda para todo el mes de {target_date.strftime('%Y-%m')}")
        
        # Obtener el último día del mes
        if target_date.month == 12:
            last_day = datetime(target_date.year + 1, 1, 1) - timedelta(days=1)
        else:
            last_day = datetime(target_date.year, target_date.month + 1, 1) - timedelta(days=1)
        
        monthly_predictions = {}
        
        # Para cada día del mes
        current_date = target_date
        while current_date <= last_day.date():
            # Entrenar modelo de corrección para este día
            if self.train_correction_model(current_date):
                # Predecir demanda para este día
                daily_pred = self.predict_daily_demand(current_date)
                if daily_pred is not None:
                    monthly_predictions[current_date] = daily_pred
            
            current_date += timedelta(days=1)
        
        print(f"✅ Predicción mensual completada: {len(monthly_predictions)} días")
        return monthly_predictions
    
    def evaluate_prediction(self, target_date, predictions):
        """
        Evalúa la precisión de las predicciones comparando con valores reales
        
        Args:
            target_date: Fecha objetivo
            predictions: Predicciones del modelo
            
        Returns:
            dict: Métricas de evaluación
        """
        # Obtener valores reales
        real_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] == target_date]
        
        if len(real_data) == 0:
            return None
        
        # Comparar predicciones con valores reales
        real_values = []
        pred_values = []
        
        for _, row in real_data.iterrows():
            hora = int(row['HORA'])
            if hora in predictions:
                real_values.append(row['EJECUTADO'])
                pred_values.append(predictions[hora]['prediccion_final'])
        
        if len(real_values) == 0:
            return None
        
        # Calcular métricas
        mae = mean_absolute_error(real_values, pred_values)
        mse = mean_squared_error(real_values, pred_values)
        rmse = np.sqrt(mse)
        r2 = r2_score(real_values, pred_values)
        
        # Calcular métricas específicas para horario vespertino (18:00-23:00)
        evening_real = []
        evening_pred = []
        
        for _, row in real_data.iterrows():
            hora = int(row['HORA'])
            if 18 <= hora <= 23 and hora in predictions:
                evening_real.append(row['EJECUTADO'])
                evening_pred.append(predictions[hora]['prediccion_final'])
        
        evening_mae = mean_absolute_error(evening_real, evening_pred) if evening_real else None
        evening_max_real = max(evening_real) if evening_real else None
        evening_max_pred = max(evening_pred) if evening_pred else None
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'evening_mae': evening_mae,
            'evening_max_real': evening_max_real,
            'evening_max_pred': evening_max_pred,
            'evening_max_error': abs(evening_max_real - evening_max_pred) if evening_max_real and evening_max_pred else None
        }

def test_hybrid_model():
    """
    Prueba el modelo híbrido con datos históricos
    """
    print("🧪 PROBANDO MODELO HÍBRIDO DE PREDICCIÓN")
    print("=" * 50)
    
    # Crear pipeline y modelo híbrido
    pipeline = DynamicDatasetPipeline()
    hybrid_model = HybridDemandPredictor(pipeline)
    
    # Probar con algunas fechas específicas
    test_dates = [
        datetime(2023, 6, 15).date(),
        datetime(2023, 9, 15).date(),
        datetime(2023, 12, 15).date()
    ]
    
    results = []
    
    for test_date in test_dates:
        print(f"\n🔍 Probando fecha: {test_date}")
        
        # Entrenar modelo de corrección
        if hybrid_model.train_correction_model(test_date):
            # Predecir demanda
            predictions = hybrid_model.predict_daily_demand(test_date)
            
            if predictions is not None:
                # Evaluar predicción
                metrics = hybrid_model.evaluate_prediction(test_date, predictions)
                
                if metrics:
                    print(f"   📊 Métricas de evaluación:")
                    print(f"      • MAE: {metrics['mae']:.2f} MW")
                    print(f"      • RMSE: {metrics['rmse']:.2f} MW")
                    print(f"      • R²: {metrics['r2']:.4f}")
                    
                    if metrics['evening_max_error'] is not None:
                        print(f"      • Error máximo vespertino: {metrics['evening_max_error']:.2f} MW")
                        print(f"      • Máximo real: {metrics['evening_max_real']:.2f} MW")
                        print(f"      • Máximo predicho: {metrics['evening_max_pred']:.2f} MW")
                    
                    results.append({
                        'date': test_date,
                        'metrics': metrics,
                        'predictions': predictions
                    })
    
    # Resumen de resultados
    if results:
        print(f"\n📈 RESUMEN DE RESULTADOS:")
        avg_mae = np.mean([r['metrics']['mae'] for r in results])
        avg_rmse = np.mean([r['metrics']['rmse'] for r in results])
        avg_r2 = np.mean([r['metrics']['r2'] for r in results])
        
        print(f"   • MAE promedio: {avg_mae:.2f} MW")
        print(f"   • RMSE promedio: {avg_rmse:.2f} MW")
        print(f"   • R² promedio: {avg_r2:.4f}")
        
        evening_errors = [r['metrics']['evening_max_error'] for r in results if r['metrics']['evening_max_error'] is not None]
        if evening_errors:
            avg_evening_error = np.mean(evening_errors)
            print(f"   • Error máximo vespertino promedio: {avg_evening_error:.2f} MW")
    
    return results

if __name__ == "__main__":
    test_hybrid_model()
