import pandas as pd
import numpy as np
print("✅ Python y librerías funcionando correctamente")

# Verificar archivos en el directorio
import os
print(f"📁 Directorio actual: {os.getcwd()}")
print(f"📋 Archivos en el directorio:")
for file in os.listdir('.'):
    print(f"   - {file}")

# Intentar cargar datos
try:
    print("\n🔄 Intentando cargar datos...")
    df_raw = pd.read_excel('DemandaCOES.xlsx.xls', engine='openpyxl', header=None)
    print(f"✅ Datos cargados: {df_raw.shape}")
    print(f"📊 Primeras filas:")
    print(df_raw.head())
except Exception as e:
    print(f"❌ Error al cargar datos: {e}")

print("\n✅ Test completado") 