import pandas as pd

# Cargar datos
df = pd.read_csv('DemandaCOES.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)

print('📊 ANÁLISIS DE FECHAS EN LOS DATOS')
print('=' * 40)
print(f'Inicio: {df["FECHA"].min()}')
print(f'Fin: {df["FECHA"].max()}')
print(f'Año máximo: {df["FECHA"].dt.year.max()}')
print(f'Año mínimo: {df["FECHA"].dt.year.min()}')

# Verificar si hay datos de 2025
datos_2025 = df[df['FECHA'].dt.year == 2025]
print(f'\n¿Hay datos de 2025?: {len(datos_2025) > 0}')
if len(datos_2025) > 0:
    print(f'Registros de 2025: {len(datos_2025)}')
    print(f'Rango 2025: {datos_2025["FECHA"].min()} a {datos_2025["FECHA"].max()}')
    
    # Verificar julio 2025
    julio_2025 = datos_2025[datos_2025['FECHA'].dt.month == 7]
    print(f'\n¿Hay datos de julio 2025?: {len(julio_2025) > 0}')
    if len(julio_2025) > 0:
        print(f'Registros julio 2025: {len(julio_2025)}')
        print(f'Rango julio 2025: {julio_2025["FECHA"].min()} a {julio_2025["FECHA"].max()}')
        
        # Verificar si hay pico el 25 de julio
        pico_25_julio = julio_2025[julio_2025['FECHA'].dt.day == 25]
        print(f'\n¿Hay datos del 25 de julio 2025?: {len(pico_25_julio) > 0}')
        if len(pico_25_julio) > 0:
            print(f'Registros del 25 julio: {len(pico_25_julio)}')
            max_25 = pico_25_julio['EJECUTADO'].max()
            print(f'Máximo del 25 julio: {max_25:.2f} MW')
else:
    print('❌ NO HAY DATOS DE 2025 EN EL ARCHIVO')

# Mostrar distribución por años
print(f'\n📈 DISTRIBUCIÓN POR AÑOS:')
for año in sorted(df['FECHA'].dt.year.unique()):
    registros = len(df[df['FECHA'].dt.year == año])
    print(f'  {año}: {registros} registros') 