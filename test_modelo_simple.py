import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

def test_modelo_simple():
    """
    Versión simplificada del modelo para probar
    """
    print("🧪 PROBANDO MODELO SIMPLIFICADO")
    print("=" * 40)
    
    try:
        # Cargar datos procesados
        print("📂 Cargando datos procesados...")
        df = pd.read_csv('datos_procesados.csv')
        print(f"✅ Datos cargados: {len(df)} registros")
        
        # Crear características simples
        print("🔧 Creando características...")
        df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
        df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)
        df['año_normalizado'] = (df['año'] - df['año'].min()) / (df['año'].max() - df['año'].min())
        
        # Preparar datos de entrenamiento (usar solo hasta 2024)
        train_data = df[df['año'] < 2025].copy()
        
        if len(train_data) < 10:
            print("❌ Datos insuficientes para entrenar")
            return
        
        # Características para el modelo
        features = ['mes_sin', 'mes_cos', 'año_normalizado']
        X = train_data[features]
        y = train_data['demanda_max']
        
        print(f"📊 Datos de entrenamiento: {len(X)} registros")
        
        # Entrenar modelo simple
        print("🤖 Entrenando modelo...")
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X, y)
        
        # Predecir julio 2025
        print("🔮 Prediciendo julio 2025...")
        julio_2025_features = pd.DataFrame({
            'mes_sin': [np.sin(2 * np.pi * 7 / 12)],  # Julio = mes 7
            'mes_cos': [np.cos(2 * np.pi * 7 / 12)],
            'año_normalizado': [1.0]  # 2025 normalizado
        })
        
        prediccion = model.predict(julio_2025_features)[0]
        
        print(f"✅ Predicción máxima julio 2025: {prediccion:.2f} MW")
        
        # Mostrar estadísticas de julio histórico
        julio_historico = df[df['mes'] == 7]
        print(f"\n📈 Estadísticas julio histórico:")
        print(f"   Promedio: {julio_historico['demanda_max'].mean():.2f} MW")
        print(f"   Máximo: {julio_historico['demanda_max'].max():.2f} MW")
        print(f"   Mínimo: {julio_historico['demanda_max'].min():.2f} MW")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    test_modelo_simple() 