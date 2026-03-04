import pandas as pd
import os
import sys

def convert_excel_to_csv(excel_file):
    """
    Convierte un archivo Excel a CSV y analiza su contenido
    """
    try:
        print(f"Leyendo archivo: {excel_file}")
        
        # Intentar leer el archivo Excel
        # Primero intentamos con xlrd para archivos .xls
        try:
            df = pd.read_excel(excel_file, engine='xlrd')
            print("✓ Archivo leído exitosamente con engine xlrd")
        except:
            # Si falla, intentamos con openpyxl para archivos .xlsx
            try:
                df = pd.read_excel(excel_file, engine='openpyxl')
                print("✓ Archivo leído exitosamente con engine openpyxl")
            except Exception as e:
                print(f"✗ Error al leer el archivo: {e}")
                return None
        
        # Información básica del DataFrame
        print(f"\n=== INFORMACIÓN DEL ARCHIVO ===")
        print(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
        print(f"Tamaño en memoria: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
        
        # Mostrar las primeras filas
        print(f"\n=== PRIMERAS 5 FILAS ===")
        print(df.head())
        
        # Información de columnas
        print(f"\n=== INFORMACIÓN DE COLUMNAS ===")
        for i, col in enumerate(df.columns):
            print(f"{i+1}. {col} ({df[col].dtype})")
        
        # Estadísticas básicas
        print(f"\n=== ESTADÍSTICAS BÁSICAS ===")
        print(df.describe())
        
        # Guardar como CSV
        csv_filename = excel_file.replace('.xlsx.xls', '.csv').replace('.xls', '.csv').replace('.xlsx', '.csv')
        df.to_csv(csv_filename, index=False, encoding='utf-8')
        print(f"\n✓ Archivo convertido a: {csv_filename}")
        
        return df, csv_filename
        
    except Exception as e:
        print(f"✗ Error general: {e}")
        return None, None

if __name__ == "__main__":
    excel_file = "DemandaCOES.xlsx.xls"
    
    if not os.path.exists(excel_file):
        print(f"✗ El archivo {excel_file} no existe")
        sys.exit(1)
    
    df, csv_file = convert_excel_to_csv(excel_file)
    
    if df is not None:
        print(f"\n=== CONVERSIÓN COMPLETADA ===")
        print(f"Archivo CSV creado: {csv_file}")
        print(f"Total de registros: {len(df)}")
    else:
        print("\n✗ La conversión falló")
