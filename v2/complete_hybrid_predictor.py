import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class CompleteHybridPredictor:
    """
    Modelo híbrido completo que implementa la estrategia de tres niveles:
    1. Programación diaria del día (mejor estimador)
    2. Programación semanal para días restantes del mes
    3. Algoritmo de corrección/predicción adicional
    """
    
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.correction_models = {}  # Modelos de corrección por día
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
        
        daily_prog = {}
        for _, row in target_data.iterrows():
            hora = int(row['HORA'])
            daily_prog[hora] = row['PROG_DIARIA']
        
        return daily_prog
    
    def get_weekly_programming_for_remaining_days(self, target_date):
        """
        Obtiene la programación semanal para los días restantes del mes
        
        Args:
            target_date: Fecha objetivo
            
        Returns:
            dict: Programación semanal por día restante del mes
        """
        # Obtener el último día del mes
        if target_date.month == 12:
            last_day = datetime(target_date.year + 1, 1, 1) - timedelta(days=1)
        else:
            last_day = datetime(target_date.year, target_date.month + 1, 1) - timedelta(days=1)
        
        remaining_days_prog = {}
        
        # Para cada día restante del mes
        current_date = target_date + timedelta(days=1)
        while current_date <= last_day.date():
            day_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] == current_date]
            
            if len(day_data) > 0:
                # Promedio de programación semanal para ese día
                weekly_avg = day_data['PROG_SEMANAL'].mean()
                remaining_days_prog[current_date] = weekly_avg
            
            current_date += timedelta(days=1)
        
        return remaining_days_prog
    
    def train_correction_model(self, target_date, lookback_days=30):
        """
        Entrena un modelo de corrección específico para el día objetivo
        
        Args:
            target_date: Fecha objetivo
            lookback_days: Días de historia para entrenamiento
            
        Returns:
            bool: True si el entrenamiento fue exitoso
        """
        print(f"🔄 Entrenando modelo de corrección para {target_date}")
        
        # Datos históricos
        cutoff_date = target_date - timedelta(days=1)
        historical_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] <= cutoff_date].copy()
        
        if len(historical_data) < lookback_days * 48:
            print(f"❌ Datos insuficientes para entrenar modelo de corrección")
            return False
        
        # Tomar últimos lookback_days días
        start_date = target_date - timedelta(days=lookback_days)
        historical_data = historical_data[historical_data['FECHA_DATE'] >= start_date].copy()
        
        # Crear características temporales
        historical_data = self.pipeline.extract_temporal_features(historical_data)
        
        # Crear características históricas
        historical_data = self.pipeline.create_historical_features(historical_data, target_date)
        
        # Calcular errores de programación
        historical_data['ERROR_PROG_DIARIA'] = historical_data['EJECUTADO'] - historical_data['PROG_DIARIA']
        
        # Estadísticas de error por hora
        error_stats = historical_data.groupby('HORA')['ERROR_PROG_DIARIA'].agg([
            'mean', 'std', 'min', 'max'
        ]).round(4)
        
        error_stats.columns = ['ERROR_MEAN', 'ERROR_STD', 'ERROR_MIN', 'ERROR_MAX']
        
        # Merge con datos históricos
        historical_data = historical_data.merge(error_stats, left_on='HORA', right_index=True, how='left')
        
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
            'ERROR_MEAN', 'ERROR_STD', 'ERROR_MIN', 'ERROR_MAX'
        ]
        
        # Filtrar columnas que existen
        available_features = [col for col in feature_columns if col in historical_data.columns]
        
        X_train = historical_data[available_features].fillna(0)
        y_train = historical_data['ERROR_PROG_DIARIA']
        
        # Entrenar modelo de corrección (usar Ridge para evitar sobreajuste)
        correction_model = Ridge(alpha=1.0, random_state=42)
        correction_model.fit(X_train, y_train)
        
        # Guardar modelo
        self.correction_models[target_date] = correction_model
        
        print(f"✅ Modelo de corrección entrenado con {len(X_train)} muestras")
        return True
    
    def predict_daily_demand(self, target_date):
        """
        Predice la demanda para el día objetivo usando el modelo híbrido completo
        
        Args:
            target_date: Fecha objetivo
            
        Returns:
            dict: Predicciones por hora del día
        """
        print(f"🔮 Predicción híbrida completa para {target_date}")
        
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
        cutoff_date = target_date - timedelta(days=1)
        historical_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] <= cutoff_date].copy()
        
        if len(historical_data) >= 30 * 48:
            start_date = target_date - timedelta(days=30)
            historical_data = historical_data[historical_data['FECHA_DATE'] >= start_date].copy()
            
            historical_data['ERROR_PROG_DIARIA'] = historical_data['EJECUTADO'] - historical_data['PROG_DIARIA']
            
            error_stats = historical_data.groupby('HORA')['ERROR_PROG_DIARIA'].agg([
                'mean', 'std', 'min', 'max'
            ]).round(4)
            
            error_stats.columns = ['ERROR_MEAN', 'ERROR_STD', 'ERROR_MIN', 'ERROR_MAX']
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
            'ERROR_MEAN', 'ERROR_STD', 'ERROR_MIN', 'ERROR_MAX'
        ]
        
        available_features = [col for col in feature_columns if col in target_features.columns]
        X_target = target_features[available_features].fillna(0)
        
        # 4. Predecir correcciones usando el modelo entrenado
        corrections = np.zeros(24)
        if target_date in self.correction_models:
            corrections = self.correction_models[target_date].predict(X_target)
        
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
        
        print(f"✅ Predicción híbrida completada: {len(predictions)} horas")
        return predictions
    
    def predict_monthly_demand(self, target_date):
        """
        Predice la demanda para todo el mes usando el modelo híbrido completo
        
        Args:
            target_date: Primer día del mes
            
        Returns:
            dict: Predicciones para todo el mes
        """
        print(f"📅 Predicción mensual híbrida para {target_date.strftime('%Y-%m')}")
        
        # Obtener último día del mes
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
        
        print(f"✅ Predicción mensual híbrida completada: {len(monthly_predictions)} días")
        return monthly_predictions
    
    def get_remaining_days_predictions(self, target_date):
        """
        Obtiene predicciones para los días restantes del mes usando programación semanal
        
        Args:
            target_date: Fecha objetivo
            
        Returns:
            dict: Predicciones para días restantes del mes
        """
        print(f"📅 Predicciones para días restantes del mes desde {target_date}")
        
        remaining_days_prog = self.get_weekly_programming_for_remaining_days(target_date)
        
        remaining_predictions = {}
        for date, weekly_avg in remaining_days_prog.items():
            # Para cada día restante, usar la programación semanal como base
            # y aplicar correcciones históricas similares
            remaining_predictions[date] = {
                'programacion_semanal': weekly_avg,
                'prediccion_final': weekly_avg  # Por ahora, usar programación semanal directamente
            }
        
        print(f"✅ Predicciones para días restantes: {len(remaining_predictions)} días")
        return remaining_predictions
    
    def evaluate_prediction(self, target_date, predictions):
        """
        Evalúa la precisión de las predicciones
        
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
        prog_values = []
        
        for _, row in real_data.iterrows():
            hora = int(row['HORA'])
            if hora in predictions:
                real_values.append(row['EJECUTADO'])
                pred_values.append(predictions[hora]['prediccion_final'])
                prog_values.append(predictions[hora]['programacion_diaria'])
        
        if len(real_values) == 0:
            return None
        
        # Métricas generales
        mae_pred = mean_absolute_error(real_values, pred_values)
        mae_prog = mean_absolute_error(real_values, prog_values)
        
        rmse_pred = np.sqrt(mean_squared_error(real_values, pred_values))
        rmse_prog = np.sqrt(mean_squared_error(real_values, prog_values))
        
        r2_pred = r2_score(real_values, pred_values)
        r2_prog = r2_score(real_values, prog_values)
        
        # Métricas específicas para horario vespertino (18:00-23:00)
        evening_real = []
        evening_pred = []
        evening_prog = []
        
        for _, row in real_data.iterrows():
            hora = int(row['HORA'])
            if 18 <= hora <= 23 and hora in predictions:
                evening_real.append(row['EJECUTADO'])
                evening_pred.append(predictions[hora]['prediccion_final'])
                evening_prog.append(predictions[hora]['programacion_diaria'])
        
        evening_mae_pred = mean_absolute_error(evening_real, evening_pred) if evening_real else None
        evening_mae_prog = mean_absolute_error(evening_real, evening_prog) if evening_real else None
        
        evening_max_real = max(evening_real) if evening_real else None
        evening_max_pred = max(evening_pred) if evening_pred else None
        evening_max_prog = max(evening_prog) if evening_prog else None
        
        return {
            # Métricas generales
            'mae_pred': mae_pred,
            'mae_prog': mae_prog,
            'rmse_pred': rmse_pred,
            'rmse_prog': rmse_prog,
            'r2_pred': r2_pred,
            'r2_prog': r2_prog,
            'improvement_mae': mae_prog - mae_pred,
            'improvement_rmse': rmse_prog - rmse_pred,
            
            # Métricas vespertinas
            'evening_mae_pred': evening_mae_pred,
            'evening_mae_prog': evening_mae_prog,
            'evening_max_real': evening_max_real,
            'evening_max_pred': evening_max_pred,
            'evening_max_prog': evening_max_prog,
            'evening_max_error_pred': abs(evening_max_real - evening_max_pred) if evening_max_real and evening_max_pred else None,
            'evening_max_error_prog': abs(evening_max_real - evening_max_prog) if evening_max_real and evening_max_prog else None
        }

def test_complete_hybrid_model():
    """
    Prueba el modelo híbrido completo
    """
    print("🚀 PROBANDO MODELO HÍBRIDO COMPLETO")
    print("=" * 50)
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = CompleteHybridPredictor(pipeline)
    
    # Probar con algunas fechas específicas
    test_dates = [
        datetime(2023, 6, 15).date(),
        datetime(2023, 9, 15).date(),
        datetime(2023, 12, 15).date()
    ]
    
    results = []
    
    for test_date in test_dates:
        print(f"\n🔍 Probando fecha: {test_date}")
        
        # Predecir demanda
        predictions = model.predict_daily_demand(test_date)
        
        if predictions is not None:
            # Evaluar predicción
            metrics = model.evaluate_prediction(test_date, predictions)
            
            if metrics:
                print(f"   📊 Métricas de evaluación:")
                print(f"      • MAE Predicción: {metrics['mae_pred']:.2f} MW")
                print(f"      • MAE Programación: {metrics['mae_prog']:.2f} MW")
                print(f"      • Mejora MAE: {metrics['improvement_mae']:.2f} MW")
                print(f"      • R² Predicción: {metrics['r2_pred']:.4f}")
                print(f"      • R² Programación: {metrics['r2_prog']:.4f}")
                
                if metrics['evening_max_error_pred'] is not None:
                    print(f"      • Error máximo vespertino (Pred): {metrics['evening_max_error_pred']:.2f} MW")
                    print(f"      • Error máximo vespertino (Prog): {metrics['evening_max_error_prog']:.2f} MW")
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
        avg_mae_pred = np.mean([r['metrics']['mae_pred'] for r in results])
        avg_mae_prog = np.mean([r['metrics']['mae_prog'] for r in results])
        avg_improvement = np.mean([r['metrics']['improvement_mae'] for r in results])
        avg_r2_pred = np.mean([r['metrics']['r2_pred'] for r in results])
        
        print(f"   • MAE Predicción promedio: {avg_mae_pred:.2f} MW")
        print(f"   • MAE Programación promedio: {avg_mae_prog:.2f} MW")
        print(f"   • Mejora promedio: {avg_improvement:.2f} MW")
        print(f"   • R² promedio: {avg_r2_pred:.4f}")
        
        evening_errors_pred = [r['metrics']['evening_max_error_pred'] for r in results if r['metrics']['evening_max_error_pred'] is not None]
        evening_errors_prog = [r['metrics']['evening_max_error_prog'] for r in results if r['metrics']['evening_max_error_prog'] is not None]
        
        if evening_errors_pred and evening_errors_prog:
            avg_evening_error_pred = np.mean(evening_errors_pred)
            avg_evening_error_prog = np.mean(evening_errors_prog)
            print(f"   • Error máximo vespertino promedio (Pred): {avg_evening_error_pred:.2f} MW")
            print(f"   • Error máximo vespertino promedio (Prog): {avg_evening_error_prog:.2f} MW")
            print(f"   • Mejora en máximo vespertino: {avg_evening_error_prog - avg_evening_error_pred:.2f} MW")
    
    return results

def demonstrate_complete_strategy():
    """
    Demuestra la estrategia completa de predicción mensual
    """
    print(f"\n📅 DEMOSTRACIÓN DE ESTRATEGIA COMPLETA")
    print("=" * 40)
    
    pipeline = DynamicDatasetPipeline()
    model = CompleteHybridPredictor(pipeline)
    
    # Probar con un mes específico
    test_month = datetime(2023, 10, 1).date()
    
    print(f"🔮 Predicción completa para {test_month.strftime('%Y-%m')}")
    
    # 1. Predicción para el día objetivo usando modelo híbrido
    daily_pred = model.predict_daily_demand(test_month)
    
    if daily_pred:
        print(f"✅ Predicción diaria completada: {len(daily_pred)} horas")
        
        # Evaluar predicción diaria
        metrics = model.evaluate_prediction(test_month, daily_pred)
        if metrics:
            print(f"📊 Métricas del día objetivo:")
            print(f"   • MAE: {metrics['mae_pred']:.2f} MW")
            print(f"   • R²: {metrics['r2_pred']:.4f}")
            if metrics['evening_max_error_pred']:
                print(f"   • Error máximo vespertino: {metrics['evening_max_error_pred']:.2f} MW")
    
    # 2. Predicciones para días restantes del mes
    remaining_predictions = model.get_remaining_days_predictions(test_month)
    
    if remaining_predictions:
        print(f"✅ Predicciones para días restantes: {len(remaining_predictions)} días")
        
        # Resumen de predicciones restantes
        remaining_values = [pred['prediccion_final'] for pred in remaining_predictions.values()]
        print(f"📊 Resumen de días restantes:")
        print(f"   • Promedio: {np.mean(remaining_values):.2f} MW")
        print(f"   • Máximo: {np.max(remaining_values):.2f} MW")
        print(f"   • Mínimo: {np.min(remaining_values):.2f} MW")

if __name__ == "__main__":
    # Ejecutar pruebas
    results = test_complete_hybrid_model()
    demonstrate_complete_strategy()
    
    print(f"\n🎉 ESTRATEGIA COMPLETA IMPLEMENTADA")
    print("=" * 40)
    print("✅ Modelo híbrido completo implementado")
    print("✅ Programación diaria como base principal")
    print("✅ Programación semanal para días restantes")
    print("✅ Algoritmo de corrección adicional")
    print("✅ Predicción mensual completa")
    print("✅ Evaluación de métricas implementada")
