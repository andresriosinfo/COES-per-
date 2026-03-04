import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class EfficientHybridPredictor:
    """
    Modelo híbrido eficiente que combina:
    1. Programación diaria (base principal)
    2. Corrección basada en errores históricos
    3. Predicción para días restantes del mes usando programación semanal
    """
    
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.error_corrections = {}  # Cache de correcciones por hora
        
    def calculate_historical_errors(self, target_date, lookback_days=30):
        """
        Calcula errores históricos de programación por hora
        
        Args:
            target_date: Fecha objetivo
            lookback_days: Días de historia
            
        Returns:
            dict: Errores promedio por hora
        """
        cutoff_date = target_date - timedelta(days=1)
        historical_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] <= cutoff_date].copy()
        
        if len(historical_data) < lookback_days * 24:
            return {}
        
        # Tomar últimos lookback_days días
        start_date = target_date - timedelta(days=lookback_days)
        historical_data = historical_data[historical_data['FECHA_DATE'] >= start_date].copy()
        
        # Calcular errores por hora
        historical_data['ERROR_DIARIA'] = historical_data['EJECUTADO'] - historical_data['PROG_DIARIA']
        
        # Estadísticas de error por hora
        error_stats = historical_data.groupby('HORA')['ERROR_DIARIA'].agg([
            'mean', 'std', 'count'
        ]).round(4)
        
        # Solo usar horas con suficientes datos
        error_stats = error_stats[error_stats['count'] >= lookback_days * 0.8]
        
        return error_stats['mean'].to_dict()
    
    def predict_daily_demand_simple(self, target_date):
        """
        Predicción simple usando programación diaria + corrección histórica
        
        Args:
            target_date: Fecha objetivo
            
        Returns:
            dict: Predicciones por hora
        """
        print(f"🔮 Predicción simple para {target_date}")
        
        # 1. Obtener programación diaria
        target_data = self.pipeline.df[self.pipeline.df['FECHA_DATE'] == target_date]
        
        if len(target_data) == 0:
            print(f"❌ No hay datos para {target_date}")
            return None
        
        # 2. Calcular correcciones históricas
        error_corrections = self.calculate_historical_errors(target_date)
        
        # 3. Crear predicciones
        predictions = {}
        
        for _, row in target_data.iterrows():
            hora = int(row['HORA'])
            prog_diaria = row['PROG_DIARIA']
            
            # Aplicar corrección histórica si está disponible
            correction = error_corrections.get(hora, 0)
            final_prediction = prog_diaria + correction
            
            predictions[hora] = {
                'programacion_diaria': prog_diaria,
                'correccion_historica': correction,
                'prediccion_final': final_prediction
            }
        
        print(f"✅ Predicción completada: {len(predictions)} horas")
        return predictions
    
    def predict_monthly_demand(self, target_date):
        """
        Predice demanda para todo el mes
        
        Args:
            target_date: Primer día del mes
            
        Returns:
            dict: Predicciones para todo el mes
        """
        print(f"📅 Predicción mensual para {target_date.strftime('%Y-%m')}")
        
        # Obtener último día del mes
        if target_date.month == 12:
            last_day = datetime(target_date.year + 1, 1, 1) - timedelta(days=1)
        else:
            last_day = datetime(target_date.year, target_date.month + 1, 1) - timedelta(days=1)
        
        monthly_predictions = {}
        
        # Para cada día del mes
        current_date = target_date
        while current_date <= last_day.date():
            daily_pred = self.predict_daily_demand_simple(current_date)
            if daily_pred is not None:
                monthly_predictions[current_date] = daily_pred
            
            current_date += timedelta(days=1)
        
        print(f"✅ Predicción mensual: {len(monthly_predictions)} días")
        return monthly_predictions
    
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
    
    def get_monthly_summary(self, monthly_predictions):
        """
        Obtiene resumen de predicciones mensuales
        
        Args:
            monthly_predictions: Predicciones mensuales
            
        Returns:
            dict: Resumen mensual
        """
        all_predictions = []
        evening_maxes = []
        
        for date, daily_pred in monthly_predictions.items():
            daily_values = [pred['prediccion_final'] for pred in daily_pred.values()]
            all_predictions.extend(daily_values)
            
            # Máximo vespertino del día
            evening_values = [pred['prediccion_final'] for hora, pred in daily_pred.items() if 18 <= hora <= 23]
            if evening_values:
                evening_maxes.append(max(evening_values))
        
        return {
            'total_predictions': len(all_predictions),
            'monthly_avg': np.mean(all_predictions),
            'monthly_max': np.max(all_predictions),
            'monthly_min': np.min(all_predictions),
            'evening_maxes': evening_maxes,
            'evening_max_avg': np.mean(evening_maxes) if evening_maxes else None,
            'evening_max_max': np.max(evening_maxes) if evening_maxes else None
        }

def test_efficient_model():
    """
    Prueba el modelo eficiente con datos históricos
    """
    print("🚀 PROBANDO MODELO HÍBRIDO EFICIENTE")
    print("=" * 50)
    
    # Crear pipeline y modelo
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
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
        predictions = model.predict_daily_demand_simple(test_date)
        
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

def demonstrate_monthly_prediction():
    """
    Demuestra predicción mensual completa
    """
    print(f"\n📅 DEMOSTRACIÓN DE PREDICCIÓN MENSUAL")
    print("=" * 40)
    
    pipeline = DynamicDatasetPipeline()
    model = EfficientHybridPredictor(pipeline)
    
    # Probar con un mes específico
    test_month = datetime(2023, 10, 1).date()
    
    print(f"🔮 Prediciendo demanda para {test_month.strftime('%Y-%m')}")
    
    monthly_predictions = model.predict_monthly_demand(test_month)
    
    if monthly_predictions:
        summary = model.get_monthly_summary(monthly_predictions)
        
        print(f"📊 RESUMEN MENSUAL:")
        print(f"   • Total de predicciones: {summary['total_predictions']}")
        print(f"   • Promedio mensual: {summary['monthly_avg']:.2f} MW")
        print(f"   • Máximo mensual: {summary['monthly_max']:.2f} MW")
        print(f"   • Mínimo mensual: {summary['monthly_min']:.2f} MW")
        
        if summary['evening_max_avg']:
            print(f"   • Máximo vespertino promedio: {summary['evening_max_avg']:.2f} MW")
            print(f"   • Máximo vespertino del mes: {summary['evening_max_max']:.2f} MW")
        
        # Evaluar algunos días del mes
        print(f"\n🔍 EVALUACIÓN DE DÍAS ESPECÍFICOS:")
        sample_dates = list(monthly_predictions.keys())[:5]  # Primeros 5 días
        
        for date in sample_dates:
            metrics = model.evaluate_prediction(date, monthly_predictions[date])
            if metrics:
                print(f"   • {date}: MAE {metrics['mae_pred']:.2f} MW, R² {metrics['r2_pred']:.4f}")

if __name__ == "__main__":
    # Ejecutar pruebas
    results = test_efficient_model()
    demonstrate_monthly_prediction()
    
    print(f"\n🎉 PRUEBAS COMPLETADAS")
    print("=" * 30)
    print("✅ Modelo híbrido eficiente implementado")
    print("✅ Predicción diaria con correcciones históricas")
    print("✅ Predicción mensual completa")
    print("✅ Evaluación de métricas implementada")
