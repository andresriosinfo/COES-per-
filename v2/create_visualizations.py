import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np

def create_visualizations():
    """
    Crea visualizaciones de los datos de demanda eléctrica
    """
    # Leer datos limpios
    df = pd.read_csv("DemandaCOES_limpio.csv")
    df['FECHA'] = pd.to_datetime(df['FECHA'])
    
    # Configurar estilo
    plt.style.use('seaborn-v0_8')
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Serie temporal de demanda ejecutada
    plt.subplot(3, 2, 1)
    plt.plot(df['FECHA'], df['EJECUTADO'], linewidth=0.8, alpha=0.7)
    plt.title('Demanda Eléctrica Ejecutada - Sistema COES Perú', fontsize=14, fontweight='bold')
    plt.xlabel('Fecha')
    plt.ylabel('Demanda (MW)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # 2. Distribución de demanda por hora
    plt.subplot(3, 2, 2)
    df['HORA'] = df['FECHA'].dt.hour
    hourly_avg = df.groupby('HORA')['EJECUTADO'].mean()
    plt.bar(hourly_avg.index, hourly_avg.values, color='skyblue', alpha=0.7)
    plt.title('Demanda Promedio por Hora del Día', fontsize=14, fontweight='bold')
    plt.xlabel('Hora del Día')
    plt.ylabel('Demanda Promedio (MW)')
    plt.grid(True, alpha=0.3)
    
    # 3. Comparación de programaciones
    plt.subplot(3, 2, 3)
    sample_data = df.sample(n=min(1000, len(df)))  # Muestra para mejor visualización
    plt.scatter(sample_data['PROG_DIARIA'], sample_data['EJECUTADO'], alpha=0.5, s=10)
    plt.plot([5000, 8500], [5000, 8500], 'r--', alpha=0.7, label='Línea perfecta')
    plt.title('Demanda Ejecutada vs Programación Diaria', fontsize=14, fontweight='bold')
    plt.xlabel('Programación Diaria (MW)')
    plt.ylabel('Demanda Ejecutada (MW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Demanda por día de la semana
    plt.subplot(3, 2, 4)
    df['DIA_SEMANA'] = df['FECHA'].dt.day_name()
    df['DIA_NUM'] = df['FECHA'].dt.dayofweek
    daily_avg = df.groupby(['DIA_NUM', 'DIA_SEMANA'])['EJECUTADO'].mean()
    dias = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
    valores = [daily_avg.loc[i].iloc[0] for i in range(7) if i in daily_avg.index.get_level_values(0)]
    plt.bar(dias, valores, color='lightcoral', alpha=0.7)
    plt.title('Demanda Promedio por Día de la Semana', fontsize=14, fontweight='bold')
    plt.xlabel('Día de la Semana')
    plt.ylabel('Demanda Promedio (MW)')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 5. Histograma de demanda
    plt.subplot(3, 2, 5)
    plt.hist(df['EJECUTADO'], bins=50, color='lightgreen', alpha=0.7, edgecolor='black')
    plt.axvline(df['EJECUTADO'].mean(), color='red', linestyle='--', linewidth=2, label=f'Promedio: {df["EJECUTADO"].mean():.0f} MW')
    plt.axvline(df['EJECUTADO'].median(), color='orange', linestyle='--', linewidth=2, label=f'Mediana: {df["EJECUTADO"].median():.0f} MW')
    plt.title('Distribución de la Demanda Eléctrica', fontsize=14, fontweight='bold')
    plt.xlabel('Demanda (MW)')
    plt.ylabel('Frecuencia')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Evolución mensual
    plt.subplot(3, 2, 6)
    df['MES'] = df['FECHA'].dt.to_period('M')
    monthly_avg = df.groupby('MES')['EJECUTADO'].mean()
    plt.plot(range(len(monthly_avg)), monthly_avg.values, marker='o', linewidth=2, markersize=4)
    plt.title('Evolución Mensual de la Demanda', fontsize=14, fontweight='bold')
    plt.xlabel('Mes')
    plt.ylabel('Demanda Promedio (MW)')
    plt.grid(True, alpha=0.3)
    plt.xticks(range(0, len(monthly_avg), 6), [str(monthly_avg.index[i]) for i in range(0, len(monthly_avg), 6)], rotation=45)
    
    plt.tight_layout()
    plt.savefig('Analisis_Demanda_COES.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Visualizaciones guardadas en: Analisis_Demanda_COES.png")

if __name__ == "__main__":
    create_visualizations()
