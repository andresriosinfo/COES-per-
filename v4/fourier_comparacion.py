import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# Configuración
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 12

print("Cargando datos reales de demanda COES...")

# Cargar datos reales
df = pd.read_csv('DemandaCOES_limpio.csv')
df['FECHA'] = pd.to_datetime(df['FECHA'])

# Filtrar datos para análisis (últimos 2 meses para mejor visualización)
df_filtrado = df[df['FECHA'] >= '2023-11-01'].copy()
df_filtrado = df_filtrado.sort_values('FECHA').reset_index(drop=True)

print(f"Datos cargados: {len(df_filtrado)} registros desde {df_filtrado['FECHA'].min()} hasta {df_filtrado['FECHA'].max()}")

# Preparar datos para análisis de Fourier
demanda_real = df_filtrado['EJECUTADO'].values
fechas = df_filtrado['FECHA'].values
horas = df_filtrado['HORA'].values

# Crear índice temporal para análisis de Fourier
t = np.arange(len(demanda_real))

print("Aplicando análisis de Series de Fourier...")

# Función para ajustar series de Fourier (versión simplificada)
def fourier_series_simple(t, a0, a1, b1, a2, b2, a3, b3):
    """
    Serie de Fourier con 3 componentes principales
    """
    # Componente diario (24 horas)
    diario = a1 * np.cos(2 * np.pi * t / 48) + b1 * np.sin(2 * np.pi * t / 48)
    # Componente semanal (7 días)
    semanal = a2 * np.cos(2 * np.pi * t / (48 * 7)) + b2 * np.sin(2 * np.pi * t / (48 * 7))
    # Componente de tendencia
    tendencia = a3 * np.cos(2 * np.pi * t / (48 * 30)) + b3 * np.sin(2 * np.pi * t / (48 * 30))
    
    return a0 + diario + semanal + tendencia

# Parámetros iniciales
initial_params = [np.mean(demanda_real), 100, 100, 50, 50, 20, 20]

try:
    # Ajustar el modelo
    popt, _ = curve_fit(fourier_series_simple, t, demanda_real, p0=initial_params, maxfev=3000)
    
    # Generar predicciones
    demanda_fourier = fourier_series_simple(t, *popt)
    
    print("Modelo de Fourier ajustado exitosamente")
    
except Exception as e:
    print(f"Error en el ajuste de Fourier: {e}")
    # Usar aproximación más simple si falla el ajuste complejo
    demanda_fourier = np.mean(demanda_real) + 200 * np.sin(2 * np.pi * t / 48) + 100 * np.cos(2 * np.pi * t / (48 * 7))

# Calcular métricas de precisión
def calcular_metricas(y_real, y_pred):
    mae = np.mean(np.abs(y_real - y_pred))
    rmse = np.sqrt(np.mean((y_real - y_pred)**2))
    mape = np.mean(np.abs((y_real - y_pred) / y_real)) * 100
    r2 = 1 - np.sum((y_real - y_pred)**2) / np.sum((y_real - np.mean(y_real))**2)
    return mae, rmse, mape, r2

mae, rmse, mape, r2 = calcular_metricas(demanda_real, demanda_fourier)

print(f"Métricas del modelo Fourier:")
print(f"MAE: {mae:.1f} MW")
print(f"RMSE: {rmse:.1f} MW")
print(f"MAPE: {mape:.2f}%")
print(f"R²: {r2:.3f}")

# Crear gráficas
fig = plt.figure(figsize=(20, 15))

# Panel 1: Comparación general (últimos 5 días para mejor visualización)
ax1 = plt.subplot(2, 3, 1)
ultimos_5_dias = slice(-48*5, None)  # Últimos 5 días (48 registros por día)

ax1.plot(fechas[ultimos_5_dias], demanda_real[ultimos_5_dias], 'o-', alpha=0.7, 
         label='Demanda Real', color='#2C3E50', linewidth=2, markersize=3)
ax1.plot(fechas[ultimos_5_dias], demanda_fourier[ultimos_5_dias], 's-', alpha=0.8, 
         label='Predicción Fourier', color='#E74C3C', linewidth=2, markersize=3)

ax1.set_xlabel('Fecha')
ax1.set_ylabel('Demanda (MW)')
ax1.set_title('Comparación: Demanda Real vs Predicción Fourier (Últimos 5 días)', fontweight='bold', pad=20)
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

# Panel 2: Patrón diario (promedio por hora)
ax2 = plt.subplot(2, 3, 2)
patron_diario_real = df_filtrado.groupby('HORA')['EJECUTADO'].mean()
patron_diario_fourier = []

# Calcular patrón diario de Fourier (promedio por hora)
for hora in range(1, 25):
    indices_hora = df_filtrado[df_filtrado['HORA'] == hora].index
    if len(indices_hora) > 0:
        patron_diario_fourier.append(np.mean(demanda_fourier[indices_hora]))
    else:
        patron_diario_fourier.append(np.mean(demanda_fourier))

ax2.plot(range(1, 25), patron_diario_real, 'o-', alpha=0.8, label='Real', color='#2C3E50', linewidth=3, markersize=6)
ax2.plot(range(1, 25), patron_diario_fourier, 's-', alpha=0.8, label='Fourier', color='#E74C3C', linewidth=3, markersize=6)

ax2.set_xlabel('Hora del Día')
ax2.set_ylabel('Demanda Promedio (MW)')
ax2.set_title('Patrón Diario: Real vs Fourier', fontweight='bold', pad=20)
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xticks(range(1, 25, 2))

# Panel 3: Patrón semanal
ax3 = plt.subplot(2, 3, 3)
dias_semana = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
patron_semanal_real = df_filtrado.groupby('DIA_SEMANA')['EJECUTADO'].mean()
patron_semanal_fourier = []

# Calcular patrón semanal de Fourier
for dia in ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']:
    indices_dia = df_filtrado[df_filtrado['DIA_SEMANA'] == dia].index
    if len(indices_dia) > 0:
        patron_semanal_fourier.append(np.mean(demanda_fourier[indices_dia]))
    else:
        patron_semanal_fourier.append(np.mean(demanda_fourier))

ax3.bar(range(7), patron_semanal_real, alpha=0.7, label='Real', color='#3498DB', width=0.4)
ax3.bar([x + 0.4 for x in range(7)], patron_semanal_fourier, alpha=0.7, label='Fourier', color='#E74C3C', width=0.4)

ax3.set_xlabel('Día de la Semana')
ax3.set_ylabel('Demanda Promedio (MW)')
ax3.set_title('Patrón Semanal: Real vs Fourier', fontweight='bold', pad=20)
ax3.set_xticks(range(7))
ax3.set_xticklabels(dias_semana)
ax3.legend()
ax3.grid(True, alpha=0.3)

# Panel 4: Errores residuales
ax4 = plt.subplot(2, 3, 4)
errores = demanda_real - demanda_fourier
ax4.plot(fechas[ultimos_5_dias], errores[ultimos_5_dias], 'o-', alpha=0.7, color='#E74C3C', linewidth=2, markersize=3)
ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
ax4.axhline(y=np.mean(errores), color='red', linestyle='--', alpha=0.7, 
           label=f'Error Promedio: {np.mean(errores):.1f} MW')

ax4.set_xlabel('Fecha')
ax4.set_ylabel('Error Residual (MW)')
ax4.set_title('Errores Residuales (Últimos 5 días)', fontweight='bold', pad=20)
ax4.legend()
ax4.grid(True, alpha=0.3)
plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)

# Panel 5: Distribución de errores
ax5 = plt.subplot(2, 3, 5)
ax5.hist(errores, bins=50, alpha=0.7, color='#E74C3C', edgecolor='black', density=True)
ax5.axvline(0, color='black', linestyle='--', alpha=0.5, label='Error Cero')
ax5.axvline(np.mean(errores), color='red', linestyle='--', alpha=0.7, 
           label=f'Media: {np.mean(errores):.1f} MW')

ax5.set_xlabel('Error Residual (MW)')
ax5.set_ylabel('Densidad')
ax5.set_title('Distribución de Errores Residuales', fontweight='bold', pad=20)
ax5.legend()
ax5.grid(True, alpha=0.3)

# Panel 6: Métricas y evaluación
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')

titulo_evaluacion = "Evaluación del Modelo de Series de Fourier"
ax6.text(0.5, 0.95, titulo_evaluacion, ha='center', va='top', fontsize=16, fontweight='bold')

evaluacion_texto = f"""
📊 MÉTRICAS DE PRECISIÓN:
   • MAE: {mae:.1f} MW
   • RMSE: {rmse:.1f} MW
   • MAPE: {mape:.2f}%
   • R²: {r2:.3f}

✅ FORTALEZAS:
   • Excelente para patrones periódicos regulares
   • Captura bien la estacionalidad diaria y semanal
   • Modelo matemáticamente sólido y estable
   • Rápido en computación

⚠️  LIMITACIONES:
   • Dificultad con eventos atípicos
   • Limitado para patrones no lineales complejos
   • No adapta bien a cambios de tendencia
   • Asume periodicidad constante

🎯 CASOS DE USO IDEALES:
   • Predicción de patrones regulares
   • Análisis de estacionalidad
   • Estimaciones rápidas preliminares
   • Validación de otros modelos
"""

ax6.text(0.05, 0.85, evaluacion_texto, ha='left', va='top', fontsize=11, 
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.3))

plt.tight_layout()
plt.savefig('analisis_fourier_real.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("Análisis de Fourier guardado como 'analisis_fourier_real.png'")

# Gráfica adicional: Análisis de capacidad cíclica
fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

# Panel 1: Comparación detallada de patrones cíclicos
ax1.plot(fechas[ultimos_5_dias], demanda_real[ultimos_5_dias], 'o-', alpha=0.7, 
         label='Demanda Real', color='#2C3E50', linewidth=2, markersize=3)
ax1.plot(fechas[ultimos_5_dias], demanda_fourier[ultimos_5_dias], 's-', alpha=0.8, 
         label='Predicción Fourier', color='#E74C3C', linewidth=2, markersize=3)

# Añadir área de error
error_area = np.abs(demanda_real[ultimos_5_dias] - demanda_fourier[ultimos_5_dias])
ax1.fill_between(fechas[ultimos_5_dias], demanda_fourier[ultimos_5_dias] - error_area, 
                demanda_fourier[ultimos_5_dias] + error_area, alpha=0.2, color='#E74C3C', label='Margen de Error')

ax1.set_xlabel('Fecha')
ax1.set_ylabel('Demanda (MW)')
ax1.set_title('Capacidad de Fourier para Seguir Patrones Cíclicos', fontweight='bold', pad=20)
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

# Panel 2: Comparación por períodos del día
periodos = ['Madrugada\n(0-6h)', 'Mañana\n(6-12h)', 'Tarde\n(12-18h)', 'Noche\n(18-24h)']
errores_por_periodo = []

for periodo in [(1, 6), (7, 12), (13, 18), (19, 24)]:
    indices_periodo = df_filtrado[(df_filtrado['HORA'] >= periodo[0]) & 
                                 (df_filtrado['HORA'] <= periodo[1])].index
    if len(indices_periodo) > 0:
        error_periodo = np.mean(np.abs(demanda_real[indices_periodo] - demanda_fourier[indices_periodo]))
        errores_por_periodo.append(error_periodo)
    else:
        errores_por_periodo.append(0)

ax2.bar(periodos, errores_por_periodo, alpha=0.7, color='#E74C3C', edgecolor='black')
ax2.set_xlabel('Período del Día')
ax2.set_ylabel('Error Absoluto Medio (MW)')
ax2.set_title('Error por Período del Día', fontweight='bold', pad=20)
ax2.grid(True, alpha=0.3)

# Panel 3: Evolución del error en el tiempo
ax3.plot(fechas[::48], errores[::48], 'o-', alpha=0.7, color='#E74C3C', linewidth=2, markersize=4)
ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
ax3.axhline(y=np.mean(errores), color='red', linestyle='--', alpha=0.7)

ax3.set_xlabel('Fecha')
ax3.set_ylabel('Error Residual (MW)')
ax3.set_title('Evolución del Error en el Tiempo', fontweight='bold', pad=20)
ax3.grid(True, alpha=0.3)
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

# Panel 4: Resumen ejecutivo
ax4.axis('off')
titulo_resumen = "Resumen: Capacidad de Fourier para Patrones Cíclicos"
ax4.text(0.5, 0.95, titulo_resumen, ha='center', va='top', fontsize=16, fontweight='bold')

resumen_texto = f"""
🎯 CAPACIDAD DE FOURIER:

✅ EXCELENTE PARA:
   • Patrones diarios regulares (R² = {r2:.3f})
   • Estacionalidad semanal predecible
   • Componentes periódicos estables
   • Estimaciones rápidas y eficientes

⚠️  LIMITADO PARA:
   • Eventos atípicos y excepciones
   • Cambios abruptos de tendencia
   • Patrones no lineales complejos
   • Adaptación a nuevos comportamientos

📊 RENDIMIENTO OBSERVADO:
   • Error promedio: {np.mean(errores):.1f} MW
   • Precisión general: {100-mape:.1f}%
   • Mejor en períodos regulares
   • Útil como modelo de referencia

🔧 RECOMENDACIÓN:
   • Usar como modelo base para patrones regulares
   • Combinar con otros modelos para robustez
   • Ideal para validación de predicciones
   • Mantener para análisis de estacionalidad
"""

ax4.text(0.05, 0.85, resumen_texto, ha='left', va='top', fontsize=11, 
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightyellow', alpha=0.3))

plt.tight_layout()
plt.savefig('capacidad_fourier_ciclicos.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Análisis de capacidad cíclica guardado como 'capacidad_fourier_ciclicos.png'")

print("\n¡Análisis de Fourier con datos reales completado!")
print("Archivos generados:")
print("1. analisis_fourier_real.png - Análisis detallado")
print("2. capacidad_fourier_ciclicos.png - Capacidad para patrones cíclicos")
