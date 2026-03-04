import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dynamic_dataset_pipeline import DynamicDatasetPipeline
import matplotlib.pyplot as plt
import seaborn as sns

def demonstrate_pipeline_usage():
    """
    Demuestra cómo usar el pipeline para generar datasets dinámicos
    y simular el escenario real de predicción diaria
    """
    print("🚀 DEMOSTRACIÓN DEL PIPELINE DE DATASETS DINÁMICOS")
    print("=" * 60)
    
    # Crear instancia del pipeline
    pipeline = DynamicDatasetPipeline()
    
    # Definir período de prueba (últimos 3 meses de 2023)
    start_date = datetime(2023, 10, 1).date()
    end_date = datetime(2023, 12, 31).date()
    
    print(f"📅 Generando datasets desde {start_date} hasta {end_date}")
    print(f"🎯 Objetivo: Predecir máximo de demanda en horario 18:00-23:00")
    
    # Generar datasets para múltiples fechas
    datasets = pipeline.generate_multiple_datasets(
        start_date=start_date,
        end_date=end_date,
        lookback_days=90
    )
    
    print(f"\n📊 RESUMEN DE DATASETS GENERADOS:")
    print(f"   • Total de datasets: {len(datasets)}")
    print(f"   • Período: {len(datasets)} días")
    
    if len(datasets) > 0:
        # Analizar estructura de los datasets
        sample_dataset = datasets[0]
        print(f"   • Muestras de entrenamiento por día: {sample_dataset['X_train'].shape[0]}")
        print(f"   • Muestras objetivo por día: {sample_dataset['X_target'].shape[0]}")
        print(f"   • Número de características: {sample_dataset['X_train'].shape[1]}")
        
        # Mostrar características disponibles
        print(f"\n🔍 CARACTERÍSTICAS DISPONIBLES:")
        feature_names = sample_dataset['X_train'].columns.tolist()
        for i, feature in enumerate(feature_names, 1):
            print(f"   {i:2d}. {feature}")
        
        # Analizar programaciones disponibles
        print(f"\n📈 ANÁLISIS DE PROGRAMACIONES:")
        prog_diaria_values = []
        prog_semanal_values = []
        
        for dataset in datasets[:10]:  # Analizar primeros 10 datasets
            prog_diaria_values.extend(dataset['programming']['PROG_DIARIA'])
            prog_semanal_values.extend(dataset['programming']['PROG_SEMANAL'])
        
        print(f"   • Programación Diaria promedio: {np.mean(prog_diaria_values):.2f} MW")
        print(f"   • Programación Semanal promedio: {np.mean(prog_semanal_values):.2f} MW")
        print(f"   • Diferencia promedio: {np.mean(prog_diaria_values) - np.mean(prog_semanal_values):.2f} MW")
        
        # Crear visualización de ejemplo
        create_sample_visualization(datasets[:5])
        
        # Demostrar uso para entrenamiento de modelo
        demonstrate_model_training(datasets[:3])
    
    return datasets

def create_sample_visualization(datasets):
    """
    Crea visualizaciones de ejemplo con los datasets generados
    """
    print(f"\n📊 CREANDO VISUALIZACIONES DE EJEMPLO...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Análisis de Datasets Dinámicos - Demanda COES', fontsize=16, fontweight='bold')
    
    # 1. Distribución de características temporales
    ax1 = axes[0, 0]
    sample_data = datasets[0]['X_train']
    ax1.hist(sample_data['HORA'], bins=24, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.set_title('Distribución por Hora del Día')
    ax1.set_xlabel('Hora')
    ax1.set_ylabel('Frecuencia')
    ax1.grid(True, alpha=0.3)
    
    # 2. Programaciones diarias vs semanales
    ax2 = axes[0, 1]
    prog_diaria = []
    prog_semanal = []
    fechas = []
    
    for i, dataset in enumerate(datasets):
        prog_diaria.extend(dataset['programming']['PROG_DIARIA'])
        prog_semanal.extend(dataset['programming']['PROG_SEMANAL'])
        fechas.extend([dataset['date']] * len(dataset['programming']['PROG_DIARIA']))
    
    ax2.scatter(prog_semanal, prog_diaria, alpha=0.6, s=20)
    ax2.plot([5000, 8000], [5000, 8000], 'r--', alpha=0.7, label='Línea perfecta')
    ax2.set_title('Programación Diaria vs Semanal')
    ax2.set_xlabel('Programación Semanal (MW)')
    ax2.set_ylabel('Programación Diaria (MW)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Características cíclicas
    ax3 = axes[1, 0]
    horas = sample_data['HORA'].values
    hora_sin = sample_data['HORA_SIN'].values
    hora_cos = sample_data['HORA_COS'].values
    
    ax3.scatter(hora_sin, hora_cos, c=horas, cmap='viridis', alpha=0.6)
    ax3.set_title('Codificación Cíclica de Horas')
    ax3.set_xlabel('sin(2π * hora / 24)')
    ax3.set_ylabel('cos(2π * hora / 24)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Estadísticas históricas
    ax4 = axes[1, 1]
    hist_mean = sample_data['DEMANDA_HIST_mean'].values
    hist_std = sample_data['DEMANDA_HIST_std'].values
    
    ax4.scatter(hist_mean, hist_std, alpha=0.6, s=20)
    ax4.set_title('Estadísticas Históricas por Hora')
    ax4.set_xlabel('Demanda Histórica Promedio (MW)')
    ax4.set_ylabel('Desviación Estándar Histórica (MW)')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('Analisis_Datasets_Dinamicos.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Visualización guardada en: Analisis_Datasets_Dinamicos.png")

def demonstrate_model_training(datasets):
    """
    Demuestra cómo usar los datasets para entrenar un modelo simple
    """
    print(f"\n🤖 DEMOSTRACIÓN DE ENTRENAMIENTO DE MODELO:")
    
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    # Combinar datos de entrenamiento de múltiples días
    X_combined = []
    y_combined = []
    
    for dataset in datasets:
        X_combined.append(dataset['X_train'])
        y_combined.append(dataset['y_train'])
    
    X_train = pd.concat(X_combined, ignore_index=True)
    y_train = pd.concat(y_combined, ignore_index=True)
    
    print(f"   📊 Datos de entrenamiento combinados:")
    print(f"      • Muestras: {len(X_train)}")
    print(f"      • Características: {X_train.shape[1]}")
    print(f"      • Variable objetivo: {len(y_train)}")
    
    # Entrenar modelo simple
    print(f"   🔄 Entrenando modelo Random Forest...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Evaluar en datos de prueba (último dataset)
    test_dataset = datasets[-1]
    X_test = test_dataset['X_target']
    
    # Para la evaluación, necesitamos el valor real del máximo vespertino
    # Simularemos obteniendo el máximo real del día objetivo
    target_date = test_dataset['date']
    target_day_data = pipeline.df[pipeline.df['FECHA_DATE'] == target_date]
    evening_data = target_day_data[(target_day_data['HORA'] >= 18) & (target_day_data['HORA'] <= 23)]
    y_true = evening_data['EJECUTADO'].max()
    
    # Predecir usando las características del día objetivo
    y_pred = model.predict(X_test)
    
    # Para la predicción del máximo vespertino, tomamos el máximo de las predicciones
    # en el horario objetivo (18:00-23:00)
    evening_predictions = []
    for i, hora in enumerate(X_test['HORA']):
        if 18 <= hora <= 23:
            evening_predictions.append(y_pred[i])
    
    if evening_predictions:
        max_prediction = max(evening_predictions)
        
        print(f"   📈 RESULTADOS DE PREDICCIÓN:")
        print(f"      • Fecha objetivo: {target_date}")
        print(f"      • Máximo real vespertino: {y_true:.2f} MW")
        print(f"      • Máximo predicho vespertino: {max_prediction:.2f} MW")
        print(f"      • Error absoluto: {abs(y_true - max_prediction):.2f} MW")
        print(f"      • Error relativo: {abs(y_true - max_prediction)/y_true*100:.2f}%")
        
        # Calcular métricas generales
        mae = mean_absolute_error([y_true], [max_prediction])
        mse = mean_squared_error([y_true], [max_prediction])
        r2 = r2_score([y_true], [max_prediction])
        
        print(f"   📊 MÉTRICAS:")
        print(f"      • MAE: {mae:.2f} MW")
        print(f"      • MSE: {mse:.2f} MW²")
        print(f"      • R²: {r2:.4f}")
        
        # Mostrar importancia de características
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"   🎯 TOP 10 CARACTERÍSTICAS MÁS IMPORTANTES:")
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
            print(f"      {i:2d}. {row['feature']}: {row['importance']:.4f}")
    
    return model

def create_usage_example():
    """
    Crea un ejemplo de uso completo del pipeline
    """
    print(f"\n📝 EJEMPLO DE USO COMPLETO:")
    print("=" * 40)
    
    example_code = '''
# Ejemplo de uso del pipeline para predicción diaria

from dynamic_dataset_pipeline import DynamicDatasetPipeline
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor

# 1. Crear instancia del pipeline
pipeline = DynamicDatasetPipeline("DemandaCOES_limpio.csv")

# 2. Definir fecha objetivo para predicción
target_date = datetime(2023, 12, 15).date()

# 3. Crear dataset para esa fecha
X_train, y_train, X_target, programming = pipeline.create_daily_dataset(
    target_date=target_date,
    lookback_days=90
)

# 4. Entrenar modelo
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Predecir máximo vespertino
predictions = model.predict(X_target)
evening_predictions = []

for i, hora in enumerate(X_target['HORA']):
    if 18 <= hora <= 23:  # Horario objetivo
        evening_predictions.append(predictions[i])

max_evening_prediction = max(evening_predictions)

# 6. Información disponible para la predicción
print(f"Programación diaria disponible: {programming['PROG_DIARIA']}")
print(f"Programación semanal disponible: {programming['PROG_SEMANAL']}")
print(f"Máximo vespertino predicho: {max_evening_prediction:.2f} MW")

# 7. Generar múltiples datasets para validación cruzada temporal
start_date = datetime(2023, 10, 1).date()
end_date = datetime(2023, 12, 31).date()

datasets = pipeline.generate_multiple_datasets(
    start_date=start_date,
    end_date=end_date,
    lookback_days=90
)

print(f"Generados {len(datasets)} datasets para validación")
'''
    
    print(example_code)
    
    # Guardar ejemplo en archivo
    with open('ejemplo_uso_pipeline.py', 'w', encoding='utf-8') as f:
        f.write(example_code)
    
    print("✅ Ejemplo guardado en: ejemplo_uso_pipeline.py")

if __name__ == "__main__":
    # Ejecutar demostración completa
    datasets = demonstrate_pipeline_usage()
    create_usage_example()
    
    print(f"\n🎉 DEMOSTRACIÓN COMPLETADA")
    print("=" * 40)
    print("✅ Pipeline de datasets dinámicos funcionando correctamente")
    print("✅ Datasets generados con características temporales y programaciones")
    print("✅ Ejemplo de entrenamiento de modelo implementado")
    print("✅ Visualizaciones creadas")
    print("✅ Archivo de ejemplo generado")
