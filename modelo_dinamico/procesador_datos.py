import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def procesar_datos_coes():
    """
    Procesa los datos del COES para el modelo dinámico
    """
    print("🔄 Procesando datos del COES...")
    
    try:
        # Leer el archivo Excel
        df_raw = pd.read_excel('DemandaCOES.xlsx.xls', engine='openpyxl', header=None)
        
        # Buscar la fila con los encabezados reales
        header_row = None
        for i in range(min(10, len(df_raw))):
            row_values = df_raw.iloc[i].astype(str)
            if 'FECHA' in row_values.values and 'EJECUTADO' in row_values.values:
                header_row = i
                break
        
        if header_row is None:
            print("❌ No se encontraron encabezados válidos")
            return None
        
        # Leer con los encabezados correctos
        df = pd.read_excel('DemandaCOES.xlsx.xls', engine='openpyxl', header=header_row)
        df.columns = df.columns.str.strip()
        
        print(f"📊 Datos cargados: {len(df)} registros")
        print(f"📋 Columnas: {list(df.columns)}")
        
        # Convertir fecha (formato dd/mm/yyyy)
        df['fecha'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
        
        # Convertir columnas numéricas
        df['ejecutado'] = pd.to_numeric(df['EJECUTADO'], errors='coerce')
        df['prog_diaria'] = pd.to_numeric(df['PROG. DIARIA'], errors='coerce')
        df['prog_semanal'] = pd.to_numeric(df['PROG. SEMANAL'], errors='coerce')
        
        # Limpiar datos
        df = df.dropna(subset=['fecha', 'ejecutado', 'prog_diaria', 'prog_semanal'])
        
        # Extraer componentes de fecha
        df['año'] = df['fecha'].dt.year
        df['mes'] = df['fecha'].dt.month
        df['dia'] = df['fecha'].dt.day
        df['hora'] = df['fecha'].dt.hour
        df['minuto'] = df['fecha'].dt.minute
        df['dia_semana'] = df['fecha'].dt.dayofweek
        
        print(f"✅ Datos procesados: {len(df)} registros")
        print(f"📅 Período: {df['fecha'].min()} a {df['fecha'].max()}")
        
        # Guardar datos procesados
        df.to_csv('datos_procesados.csv', index=False)
        print("💾 Datos guardados en: datos_procesados.csv")
        
        return df
        
    except Exception as e:
        print(f"❌ Error al procesar datos: {e}")
        return None

if __name__ == "__main__":
    procesar_datos_coes() 