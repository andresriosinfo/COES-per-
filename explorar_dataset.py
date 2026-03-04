import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def cargar_datos():
    """
    Carga y procesa los datos del archivo CSV de COES
    """
    print("🔄 Cargando datos del archivo CSV...")
    
    try:
        df = pd.read_csv('DemandaCOES.csv')
        print(f"📊 Datos cargados: {len(df)} registros")
        
        df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
        df['EJECUTADO'] = pd.to_numeric(df['EJECUTADO'], errors='coerce')
        df['PROG. DIARIA'] = pd.to_numeric(df['PROG. DIARIA'], errors='coerce')
        df['PROG. SEMANAL'] = pd.to_numeric(df['PROG. SEMANAL'], errors='coerce')
        
        df = df.dropna(subset=['FECHA', 'EJECUTADO', 'PROG. DIARIA', 'PROG. SEMANAL'])
        df = df.set_index('FECHA')
        
        print(f"✅ Datos procesados: {len(df)} registros válidos")
        return df
        
    except Exception as e:
        print(f"❌ Error al cargar datos: {e}")
        return None

def explorar_estructura_datos(df):
    """
    Explora la estructura básica de los datos
    """
    print("\n📋 ESTRUCTURA DEL DATASET")
    print("=" * 50)
    
    print(f"📅 Rango de fechas: {df.index.min()} a {df.index.max()}")
    print(f"⏰ Frecuencia: {df.index.freq if df.index.freq else 'Irregular'}")
    print(f"📊 Columnas: {list(df.columns)}")
    
    # Verificar si hay datos duplicados
    duplicados = df.index.duplicated().sum()
    print(f"🔄 Registros duplicados: {duplicados}")
    
    # Estadísticas básicas
    print(f"\n📈 Estadísticas básicas:")
    print(df.describe())
    
    # Verificar valores faltantes
    print(f"\n❓ Valores faltantes por columna:")
    print(df.isnull().sum())

def analizar_programacion_vs_ejecutado(df):
    """
    Analiza la relación entre programación diaria y ejecutado
    """
    print("\n🔍 ANÁLISIS: PROGRAMACIÓN DIARIA vs EJECUTADO")
    print("=" * 60)
    
    # Crear características temporales
    df_analisis = df.copy()
    df_analisis['hora'] = df_analisis.index.hour
    df_analisis['dia_semana'] = df_analisis.index.dayofweek
    df_analisis['mes'] = df_analisis.index.month
    df_analisis['fecha'] = df_analisis.index.date
    
    # Calcular diferencias y ratios
    df_analisis['diferencia_prog_ejec'] = df_analisis['PROG. DIARIA'] - df_analisis['EJECUTADO']
    df_analisis['ratio_prog_ejec'] = df_analisis['PROG. DIARIA'] / df_analisis['EJECUTADO']
    df_analisis['error_porcentual'] = ((df_analisis['PROG. DIARIA'] - df_analisis['EJECUTADO']) / df_analisis['EJECUTADO']) * 100
    
    # Estadísticas de diferencias
    print(f"📊 Estadísticas de diferencias (PROG. DIARIA - EJECUTADO):")
    print(f"   Media: {df_analisis['diferencia_prog_ejec'].mean():.2f} MW")
    print(f"   Mediana: {df_analisis['diferencia_prog_ejec'].median():.2f} MW")
    print(f"   Desv. Est.: {df_analisis['diferencia_prog_ejec'].std():.2f} MW")
    print(f"   Mínimo: {df_analisis['diferencia_prog_ejec'].min():.2f} MW")
    print(f"   Máximo: {df_analisis['diferencia_prog_ejec'].max():.2f} MW")
    
    print(f"\n📊 Estadísticas de ratios (PROG. DIARIA / EJECUTADO):")
    print(f"   Media: {df_analisis['ratio_prog_ejec'].mean():.4f}")
    print(f"   Mediana: {df_analisis['ratio_prog_ejec'].median():.4f}")
    print(f"   Desv. Est.: {df_analisis['ratio_prog_ejec'].std():.4f}")
    
    print(f"\n📊 Error porcentual promedio: {df_analisis['error_porcentual'].mean():.2f}%")
    
    return df_analisis

def analizar_patrones_horarios(df_analisis):
    """
    Analiza patrones horarios de programación vs ejecutado
    """
    print("\n⏰ ANÁLISIS DE PATRONES HORARIOS")
    print("=" * 50)
    
    # Agrupar por hora del día
    patrones_hora = df_analisis.groupby('hora').agg({
        'EJECUTADO': ['mean', 'std', 'min', 'max'],
        'PROG. DIARIA': ['mean', 'std', 'min', 'max'],
        'PROG. SEMANAL': ['mean', 'std', 'min', 'max'],
        'diferencia_prog_ejec': ['mean', 'std'],
        'error_porcentual': ['mean', 'std']
    }).round(2)
    
    print("📊 Patrones por hora del día:")
    print(patrones_hora)
    
    # Identificar horas pico y valle
    horas_pico = df_analisis[df_analisis['hora'].isin([18, 19, 20, 21, 22, 23])]
    horas_valle = df_analisis[df_analisis['hora'].isin([2, 3, 4, 5, 6])]
    
    print(f"\n🔴 Horas Pico (18:00-23:00):")
    print(f"   EJECUTADO promedio: {horas_pico['EJECUTADO'].mean():.2f} MW")
    print(f"   PROG. DIARIA promedio: {horas_pico['PROG. DIARIA'].mean():.2f} MW")
    print(f"   Diferencia promedio: {horas_pico['diferencia_prog_ejec'].mean():.2f} MW")
    print(f"   Error porcentual promedio: {horas_pico['error_porcentual'].mean():.2f}%")
    
    print(f"\n🟢 Horas Valle (2:00-6:00):")
    print(f"   EJECUTADO promedio: {horas_valle['EJECUTADO'].mean():.2f} MW")
    print(f"   PROG. DIARIA promedio: {horas_valle['PROG. DIARIA'].mean():.2f} MW")
    print(f"   Diferencia promedio: {horas_valle['diferencia_prog_ejec'].mean():.2f} MW")
    print(f"   Error porcentual promedio: {horas_valle['error_porcentual'].mean():.2f}%")

def analizar_patrones_semanales(df_analisis):
    """
    Analiza patrones semanales de programación vs ejecutado
    """
    print("\n📅 ANÁLISIS DE PATRONES SEMANALES")
    print("=" * 50)
    
    # Agrupar por día de la semana
    patrones_semana = df_analisis.groupby('dia_semana').agg({
        'EJECUTADO': ['mean', 'std', 'min', 'max'],
        'PROG. DIARIA': ['mean', 'std', 'min', 'max'],
        'PROG. SEMANAL': ['mean', 'std', 'min', 'max'],
        'diferencia_prog_ejec': ['mean', 'std'],
        'error_porcentual': ['mean', 'std']
    }).round(2)
    
    # Mapear días de la semana
    dias = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
    patrones_semana.index = dias
    
    print("📊 Patrones por día de la semana:")
    print(patrones_semana)
    
    # Comparar días laborables vs fin de semana
    dias_laborables = df_analisis[df_analisis['dia_semana'].isin([0, 1, 2, 3, 4])]  # Lunes a Viernes
    fin_semana = df_analisis[df_analisis['dia_semana'].isin([5, 6])]  # Sábado y Domingo
    
    print(f"\n💼 Días Laborables (Lunes-Viernes):")
    print(f"   EJECUTADO promedio: {dias_laborables['EJECUTADO'].mean():.2f} MW")
    print(f"   PROG. DIARIA promedio: {dias_laborables['PROG. DIARIA'].mean():.2f} MW")
    print(f"   Diferencia promedio: {dias_laborables['diferencia_prog_ejec'].mean():.2f} MW")
    
    print(f"\n🏖️  Fin de Semana (Sábado-Domingo):")
    print(f"   EJECUTADO promedio: {fin_semana['EJECUTADO'].mean():.2f} MW")
    print(f"   PROG. DIARIA promedio: {fin_semana['PROG. DIARIA'].mean():.2f} MW")
    print(f"   Diferencia promedio: {fin_semana['diferencia_prog_ejec'].mean():.2f} MW")

def analizar_programacion_semanal(df_analisis):
    """
    Analiza la relación entre programación semanal y ejecutado
    """
    print("\n📊 ANÁLISIS: PROGRAMACIÓN SEMANAL vs EJECUTADO")
    print("=" * 60)
    
    # Calcular diferencias entre programación semanal y ejecutado
    df_analisis['diferencia_semanal_ejec'] = df_analisis['PROG. SEMANAL'] - df_analisis['EJECUTADO']
    df_analisis['ratio_semanal_ejec'] = df_analisis['PROG. SEMANAL'] / df_analisis['EJECUTADO']
    
    print(f"📊 Estadísticas de diferencias (PROG. SEMANAL - EJECUTADO):")
    print(f"   Media: {df_analisis['diferencia_semanal_ejec'].mean():.2f} MW")
    print(f"   Mediana: {df_analisis['diferencia_semanal_ejec'].median():.2f} MW")
    print(f"   Desv. Est.: {df_analisis['diferencia_semanal_ejec'].std():.2f} MW")
    
    print(f"\n📊 Estadísticas de ratios (PROG. SEMANAL / EJECUTADO):")
    print(f"   Media: {df_analisis['ratio_semanal_ejec'].mean():.4f}")
    print(f"   Mediana: {df_analisis['ratio_semanal_ejec'].median():.4f}")
    
    # Comparar precisión de programación diaria vs semanal
    print(f"\n🎯 COMPARACIÓN DE PRECISIÓN:")
    print(f"   Error absoluto PROG. DIARIA: {abs(df_analisis['diferencia_prog_ejec']).mean():.2f} MW")
    print(f"   Error absoluto PROG. SEMANAL: {abs(df_analisis['diferencia_semanal_ejec']).mean():.2f} MW")
    
    if abs(df_analisis['diferencia_prog_ejec']).mean() < abs(df_analisis['diferencia_semanal_ejec']).mean():
        print(f"   ✅ PROG. DIARIA es más precisa que PROG. SEMANAL")
    else:
        print(f"   ⚠️  PROG. SEMANAL es más precisa que PROG. DIARIA")

def crear_graficos_exploratorios(df_analisis):
    """
    Crea gráficos para visualizar los patrones
    """
    print("\n📈 Generando gráficos exploratorios...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Patrones horarios de demanda
    patrones_hora = df_analisis.groupby('hora')['EJECUTADO'].mean()
    axes[0, 0].plot(patrones_hora.index, patrones_hora.values, marker='o', linewidth=2, color='#2E86AB')
    axes[0, 0].set_title('Demanda Promedio por Hora del Día', fontweight='bold')
    axes[0, 0].set_xlabel('Hora del Día')
    axes[0, 0].set_ylabel('Demanda (MW)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Comparación PROG. DIARIA vs EJECUTADO por hora
    prog_hora = df_analisis.groupby('hora')['PROG. DIARIA'].mean()
    ejec_hora = df_analisis.groupby('hora')['EJECUTADO'].mean()
    x = range(24)
    width = 0.35
    axes[0, 1].bar([i - width/2 for i in x], prog_hora.values, width, label='PROG. DIARIA', alpha=0.8)
    axes[0, 1].bar([i + width/2 for i in x], ejec_hora.values, width, label='EJECUTADO', alpha=0.8)
    axes[0, 1].set_title('PROG. DIARIA vs EJECUTADO por Hora', fontweight='bold')
    axes[0, 1].set_xlabel('Hora del Día')
    axes[0, 1].set_ylabel('Demanda (MW)')
    axes[0, 1].legend()
    axes[0, 1].set_xticks(x)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Patrones semanales
    patrones_semana = df_analisis.groupby('dia_semana')['EJECUTADO'].mean()
    dias = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
    axes[0, 2].plot(range(7), patrones_semana.values, marker='o', linewidth=2, color='#A23B72')
    axes[0, 2].set_title('Demanda Promedio por Día de la Semana', fontweight='bold')
    axes[0, 2].set_xlabel('Día de la Semana')
    axes[0, 2].set_ylabel('Demanda (MW)')
    axes[0, 2].set_xticks(range(7))
    axes[0, 2].set_xticklabels(dias)
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Distribución de diferencias
    axes[1, 0].hist(df_analisis['diferencia_prog_ejec'], bins=50, alpha=0.7, color='#F18F01', edgecolor='black')
    axes[1, 0].axvline(df_analisis['diferencia_prog_ejec'].mean(), color='red', linestyle='--', linewidth=2,
                      label=f'Media: {df_analisis["diferencia_prog_ejec"].mean():.0f} MW')
    axes[1, 0].set_title('Distribución de Diferencias\n(PROG. DIARIA - EJECUTADO)', fontweight='bold')
    axes[1, 0].set_xlabel('Diferencia (MW)')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].legend()
    
    # 5. Error porcentual por hora
    error_hora = df_analisis.groupby('hora')['error_porcentual'].mean()
    axes[1, 1].bar(error_hora.index, error_hora.values, alpha=0.7, color='#F18F01')
    axes[1, 1].set_title('Error Porcentual Promedio por Hora', fontweight='bold')
    axes[1, 1].set_xlabel('Hora del Día')
    axes[1, 1].set_ylabel('Error Porcentual (%)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Comparación PROG. DIARIA vs PROG. SEMANAL
    prog_diaria_hora = df_analisis.groupby('hora')['PROG. DIARIA'].mean()
    prog_semanal_hora = df_analisis.groupby('hora')['PROG. SEMANAL'].mean()
    axes[1, 2].plot(prog_diaria_hora.index, prog_diaria_hora.values, marker='o', linewidth=2, 
                   label='PROG. DIARIA', color='#2E86AB')
    axes[1, 2].plot(prog_semanal_hora.index, prog_semanal_hora.values, marker='s', linewidth=2, 
                   label='PROG. SEMANAL', color='#A23B72')
    axes[1, 2].set_title('PROG. DIARIA vs PROG. SEMANAL por Hora', fontweight='bold')
    axes[1, 2].set_xlabel('Hora del Día')
    axes[1, 2].set_ylabel('Demanda (MW)')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('exploracion_dataset_demanda.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: exploracion_dataset_demanda.png")

def main():
    """
    Función principal
    """
    print("🔍 EXPLORACIÓN DEL DATASET DE DEMANDA COES")
    print("=" * 60)
    print("🎯 Objetivo: Analizar relación entre programación y ejecutado")
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Explorar estructura
    explorar_estructura_datos(df)
    
    # Analizar programación vs ejecutado
    df_analisis = analizar_programacion_vs_ejecutado(df)
    
    # Analizar patrones horarios
    analizar_patrones_horarios(df_analisis)
    
    # Analizar patrones semanales
    analizar_patrones_semanales(df_analisis)
    
    # Analizar programación semanal
    analizar_programacion_semanal(df_analisis)
    
    # Crear gráficos
    crear_graficos_exploratorios(df_analisis)
    
    print("\n✅ EXPLORACIÓN COMPLETADA")
    print("📁 Archivos generados:")
    print("  - exploracion_dataset_demanda.png: Gráficos exploratorios")

if __name__ == "__main__":
    main()
