import subprocess
import sys
import importlib

def instalar_prophet():
    """
    Instala Prophet y verifica la instalación
    """
    print("🚀 INSTALANDO PROPHET Y DEPENDENCIAS")
    print("=" * 50)
    
    # Lista de paquetes a instalar
    paquetes = [
        'pandas',
        'numpy', 
        'matplotlib',
        'scikit-learn',
        'prophet'
    ]
    
    for paquete in paquetes:
        print(f"📦 Instalando {paquete}...")
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', paquete])
            print(f"   ✅ {paquete} instalado correctamente")
        except subprocess.CalledProcessError as e:
            print(f"   ❌ Error instalando {paquete}: {e}")
            return False
    
    print("\n🔍 Verificando instalación...")
    
    # Verificar que todos los paquetes estén disponibles
    for paquete in paquetes:
        try:
            importlib.import_module(paquete)
            print(f"   ✅ {paquete} importado correctamente")
        except ImportError as e:
            print(f"   ❌ Error importando {paquete}: {e}")
            return False
    
    print("\n✅ TODAS LAS DEPENDENCIAS INSTALADAS CORRECTAMENTE")
    print("🎯 Puedes ejecutar el modelo Prophet con: python modelo_prophet.py")
    
    return True

def verificar_prophet():
    """
    Verifica que Prophet esté funcionando correctamente
    """
    print("\n🧪 VERIFICANDO FUNCIONAMIENTO DE PROPHET")
    print("=" * 50)
    
    try:
        from prophet import Prophet
        print("✅ Prophet importado correctamente")
        
        # Crear un modelo simple de prueba
        model = Prophet()
        print("✅ Modelo Prophet creado correctamente")
        
        # Crear datos de prueba
        import pandas as pd
        import numpy as np
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        df_test = pd.DataFrame({
            'ds': dates,
            'y': [100 + i + np.random.normal(0, 10) for i in range(100)]
        })
        
        # Entrenar modelo
        model.fit(df_test)
        print("✅ Modelo Prophet entrenado correctamente")
        
        # Hacer predicción
        future = pd.DataFrame({'ds': pd.date_range('2020-04-01', periods=30, freq='D')})
        forecast = model.predict(future)
        print("✅ Predicción Prophet funcionando correctamente")
        
        print("\n🎉 PROPHET ESTÁ FUNCIONANDO PERFECTAMENTE")
        return True
        
    except Exception as e:
        print(f"❌ Error verificando Prophet: {e}")
        return False

if __name__ == "__main__":
    print("🚀 SCRIPT DE INSTALACIÓN Y VERIFICACIÓN DE PROPHET")
    print("=" * 60)
    
    # Instalar dependencias
    if instalar_prophet():
        # Verificar funcionamiento
        verificar_prophet()
    else:
        print("❌ Error en la instalación. Revisa los mensajes anteriores.")
