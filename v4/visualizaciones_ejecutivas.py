import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.patches as patches

# Configuración para gráficas ejecutivas
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14

np.random.seed(42)

print("Generando visualizaciones ejecutivas de errores de predicción...")

# Generar datos simulados
fechas = pd.date_range(start='2024-01-01', end='2024-01-30', freq='D')
n_dias = len(fechas)

# Demanda real simulada
tendencia = np.linspace(8000, 8500, n_dias)
estacionalidad = 200 * np.sin(2 * np.pi * np.arange(n_dias) / 7)
ruido = np.random.normal(0, 50, n_dias)
demanda_real = tendencia + estacionalidad + ruido

# Predicciones con errores realistas
prophet_pred = demanda_real + np.random.normal(0, 80, n_dias)
xgb_pred = demanda_real + np.random.normal(0, 65, n_dias)
fourier_pred = demanda_real + np.random.normal(0, 95, n_dias)

# Asegurar valores positivos
prophet_pred = np.maximum(prophet_pred, 0)
xgb_pred = np.maximum(xgb_pred, 0)
fourier_pred = np.maximum(fourier_pred, 0)

# Calcular métricas simplificadas
def calcular_metricas_simples(y_real, y_pred):
    error_promedio = np.mean(np.abs(y_real - y_pred))
    error_porcentual = np.mean(np.abs((y_real - y_pred) / y_real)) * 100
    precision = (1 - np.mean(np.abs(y_real - y_pred) / y_real)) * 100
    return error_promedio, error_porcentual, precision

error_prophet, pct_prophet, prec_prophet = calcular_metricas_simples(demanda_real, prophet_pred)
error_xgb, pct_xgb, prec_xgb = calcular_metricas_simples(demanda_real, xgb_pred)
error_fourier, pct_fourier, prec_fourier = calcular_metricas_simples(demanda_real, fourier_pred)

print(f"Precisión promedio:")
print(f"Prophet: {prec_prophet:.1f}%")
print(f"XGBoost: {prec_xgb:.1f}%")
print(f"Series de Fourier: {prec_fourier:.1f}%")

# 1. GRÁFICA EJECUTIVA: Precisión de Predicción
fig = plt.figure(figsize=(16, 10))

# Panel 1: Precisión general con semáforo
ax1 = plt.subplot(2, 2, 1)
modelos = ['Prophet', 'XGBoost', 'Series de Fourier']
precision_values = [prec_prophet, prec_xgb, prec_fourier]
colores = ['#FFA500', '#32CD32', '#FF6B6B']  # Naranja, Verde, Rojo

bars = ax1.bar(modelos, precision_values, color=colores, alpha=0.8, edgecolor='black', linewidth=2)
ax1.set_ylabel('Precisión (%)', fontweight='bold')
ax1.set_title('¿Qué tan precisas son nuestras predicciones?', fontweight='bold', pad=20)
ax1.set_ylim(95, 100)
ax1.grid(True, alpha=0.3)

# Añadir valores y interpretación
for bar, value in zip(bars, precision_values):
    height = bar.get_height()
    ax1.annotate(f'{value:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # Añadir interpretación
    if value >= 99:
        interpretacion = "Excelente"
        color_texto = 'green'
    elif value >= 98:
        interpretacion = "Muy Buena"
        color_texto = 'darkgreen'
    elif value >= 97:
        interpretacion = "Buena"
        color_texto = 'orange'
    else:
        interpretacion = "Necesita Mejora"
        color_texto = 'red'
    
    ax1.annotate(interpretacion,
                xy=(bar.get_x() + bar.get_width() / 2, height - 0.2),
                xytext=(0, -20),
                textcoords="offset points",
                ha='center', va='top', fontsize=10, fontweight='bold', color=color_texto)

# Panel 2: Errores por día de la semana (más intuitivo)
ax2 = plt.subplot(2, 2, 2)
dias_semana = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
errores_por_dia = {
    'Prophet': [np.mean(np.abs(demanda_real[i::7] - prophet_pred[i::7])) for i in range(7)],
    'XGBoost': [np.mean(np.abs(demanda_real[i::7] - xgb_pred[i::7])) for i in range(7)],
    'Series de Fourier': [np.mean(np.abs(demanda_real[i::7] - fourier_pred[i::7])) for i in range(7)]
}

x = np.arange(len(dias_semana))
width = 0.25

bars1 = ax2.bar(x - width, errores_por_dia['Prophet'], width, label='Prophet', alpha=0.8, color='#2E86AB')
bars2 = ax2.bar(x, errores_por_dia['XGBoost'], width, label='XGBoost', alpha=0.8, color='#A23B72')
bars3 = ax2.bar(x + width, errores_por_dia['Series de Fourier'], width, label='Series de Fourier', alpha=0.8, color='#F18F01')

ax2.set_xlabel('Día de la Semana')
ax2.set_ylabel('Error Promedio (MW)')
ax2.set_title('¿En qué días cometemos más errores?', fontweight='bold', pad=20)
ax2.set_xticks(x)
ax2.set_xticklabels(dias_semana, rotation=45)
ax2.legend()
ax2.grid(True, alpha=0.3)

# Panel 3: Predicciones vs Realidad (simplificado)
ax3 = plt.subplot(2, 2, 3)
# Mostrar solo los últimos 7 días para mayor claridad
ultimos_7 = slice(-7, None)
fechas_7 = fechas[ultimos_7]
real_7 = demanda_real[ultimos_7]
pred_7 = xgb_pred[ultimos_7]  # Mostrar solo el mejor modelo

ax3.plot(fechas_7, real_7, 'o-', linewidth=3, markersize=8, label='Demanda Real', color='#2C3E50')
ax3.plot(fechas_7, pred_7, 's-', linewidth=3, markersize=8, label='Nuestra Predicción', color='#E74C3C')

# Añadir área de error
error_7 = np.abs(real_7 - pred_7)
ax3.fill_between(fechas_7, pred_7 - error_7, pred_7 + error_7, alpha=0.2, color='#E74C3C', label='Margen de Error')

ax3.set_xlabel('Fecha')
ax3.set_ylabel('Demanda (MW)')
ax3.set_title('Predicciones vs Realidad (Últimos 7 días)', fontweight='bold', pad=20)
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

# Panel 4: Dashboard de confianza
ax4 = plt.subplot(2, 2, 4)
ax4.axis('off')

# Crear dashboard con métricas clave
titulo_dashboard = "Resumen de Confianza en las Predicciones"
ax4.text(0.5, 0.95, titulo_dashboard, ha='center', va='top', fontsize=16, fontweight='bold')

# Métricas principales
metricas_texto = f"""
🎯 PRECISIÓN GENERAL: {prec_xgb:.1f}%

📊 ERROR PROMEDIO: {error_xgb:.0f} MW
   (Equivale a ~{error_xgb/1000:.1f}% del consumo total)

📈 CONFIANZA POR MODELO:
   • XGBoost: {prec_xgb:.1f}% (Recomendado)
   • Prophet: {prec_prophet:.1f}% (Alternativo)
   • Fourier: {prec_fourier:.1f}% (Básico)

⚠️  DÍAS DE MAYOR RIESGO:
   • Fines de semana: Mayor variabilidad
   • Días festivos: Patrones atípicos
"""

ax4.text(0.05, 0.85, metricas_texto, ha='left', va='top', fontsize=12, 
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.3))

# Añadir indicador de confianza visual
confidence_level = prec_xgb
if confidence_level >= 99:
    confidence_color = 'green'
    confidence_text = "MUY ALTA"
elif confidence_level >= 98:
    confidence_color = 'darkgreen'
    confidence_text = "ALTA"
elif confidence_level >= 97:
    confidence_color = 'orange'
    confidence_text = "MEDIA"
else:
    confidence_color = 'red'
    confidence_text = "BAJA"

ax4.text(0.5, 0.25, f"NIVEL DE CONFIANZA: {confidence_text}", 
         ha='center', va='center', fontsize=14, fontweight='bold', color=confidence_color,
         bbox=dict(boxstyle="round,pad=0.3", facecolor=confidence_color, alpha=0.2))

plt.tight_layout()
plt.savefig('errores_prediccion_ejecutivo.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("Dashboard ejecutivo guardado como 'errores_prediccion_ejecutivo.png'")

# 2. GRÁFICA DETALLADA: Análisis de Errores por Períodos
fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))

# Panel 1: Errores por hora del día (simulado)
horas = list(range(24))
errores_por_hora = {
    'Madrugada (0-6h)': [45, 52, 38, 41, 35, 48],
    'Mañana (6-12h)': [65, 78, 82, 75, 68, 72],
    'Tarde (12-18h)': [85, 92, 88, 95, 89, 91],
    'Noche (18-24h)': [72, 68, 75, 71, 69, 73]
}

periodos = list(errores_por_hora.keys())
errores_promedio = [np.mean(errores_por_hora[p]) for p in periodos]
colores_periodos = ['#3498DB', '#E67E22', '#E74C3C', '#9B59B6']

bars = ax1.bar(periodos, errores_promedio, color=colores_periodos, alpha=0.8, edgecolor='black')
ax1.set_ylabel('Error Promedio (MW)')
ax1.set_title('¿En qué momentos del día somos menos precisos?', fontweight='bold', pad=20)
ax1.grid(True, alpha=0.3)

# Añadir valores y interpretación
for bar, value in zip(bars, errores_promedio):
    height = bar.get_height()
    ax1.annotate(f'{value:.0f} MW',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=12, fontweight='bold')

# Panel 2: Distribución de errores (histograma simplificado)
ax2.hist(np.abs(demanda_real - xgb_pred), bins=20, alpha=0.7, color='#2ECC71', edgecolor='black')
ax2.axvline(np.mean(np.abs(demanda_real - xgb_pred)), color='red', linestyle='--', linewidth=3, 
           label=f'Error Promedio: {np.mean(np.abs(demanda_real - xgb_pred)):.0f} MW')
ax2.set_xlabel('Magnitud del Error (MW)')
ax2.set_ylabel('Frecuencia')
ax2.set_title('¿Qué tan grandes son nuestros errores?', fontweight='bold', pad=20)
ax2.legend()
ax2.grid(True, alpha=0.3)

# Panel 3: Evolución de la precisión en el tiempo
ax3.plot(fechas, [prec_xgb + np.random.normal(0, 0.5) for _ in range(n_dias)], 
         'o-', alpha=0.7, color='#E74C3C', linewidth=2, markersize=4)
ax3.axhline(y=prec_xgb, color='black', linestyle='--', alpha=0.5, label=f'Precisión Promedio: {prec_xgb:.1f}%')
ax3.set_xlabel('Fecha')
ax3.set_ylabel('Precisión (%)')
ax3.set_title('¿Mejoramos con el tiempo?', fontweight='bold', pad=20)
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

# Panel 4: Comparación de modelos (simplificada)
ax4.axis('off')

# Crear tabla visual mejorada
tabla_datos = [
    ['Modelo', 'Precisión', 'Facilidad de Uso', 'Recomendación'],
    ['XGBoost', f'{prec_xgb:.1f}%', 'Media', '⭐⭐⭐⭐⭐'],
    ['Prophet', f'{prec_prophet:.1f}%', 'Fácil', '⭐⭐⭐⭐'],
    ['Fourier', f'{prec_fourier:.1f}%', 'Muy Fácil', '⭐⭐⭐']
]

# Crear tabla visual
y_positions = [0.8, 0.6, 0.4, 0.2]
x_positions = [0.1, 0.3, 0.6, 0.85]

# Encabezados
for i, header in enumerate(tabla_datos[0]):
    ax4.text(x_positions[i], y_positions[0], header, ha='center', va='center', 
             fontweight='bold', fontsize=12, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))

# Datos
for row_idx, row in enumerate(tabla_datos[1:], 1):
    y_pos = y_positions[row_idx]
    for col_idx, cell in enumerate(row):
        color = 'lightgreen' if row_idx == 1 else 'white'  # Destacar el mejor modelo
        ax4.text(x_positions[col_idx], y_pos, cell, ha='center', va='center', 
                 fontsize=11, bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.5))

ax4.set_title('Comparación de Modelos de Predicción', fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('analisis_errores_detallado.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Análisis detallado guardado como 'analisis_errores_detallado.png'")

# 3. GRÁFICA DE RESUMEN EJECUTIVO
fig3, ax = plt.subplots(1, 1, figsize=(14, 8))
ax.axis('off')

# Título principal
titulo_principal = "REPORTE DE PRECISIÓN EN PREDICCIONES DE DEMANDA ENERGÉTICA"
ax.text(0.5, 0.95, titulo_principal, ha='center', va='top', fontsize=20, fontweight='bold')

# Resumen ejecutivo
resumen_texto = f"""
📊 RESUMEN EJECUTIVO

🎯 PRECISIÓN GENERAL: {prec_xgb:.1f}% de exactitud
   • Esto significa que de cada 100 MW predichos, nos equivocamos en aproximadamente {100-prec_xgb:.1f} MW

📈 MEJOR MODELO: XGBoost
   • Precisión: {prec_xgb:.1f}%
   • Error promedio: {error_xgb:.0f} MW
   • Recomendado para decisiones operativas

⚠️  PRINCIPALES DESAFÍOS:
   • Fines de semana: Mayor variabilidad en patrones de consumo
   • Horas pico (12-18h): Mayor dificultad de predicción
   • Eventos especiales: Requieren ajustes manuales

✅ RECOMENDACIONES:
   • Usar XGBoost para predicciones operativas diarias
   • Mantener Prophet como modelo de respaldo
   • Implementar alertas cuando el error supere {error_xgb*1.5:.0f} MW
"""

ax.text(0.05, 0.85, resumen_texto, ha='left', va='top', fontsize=14, 
        bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.3))

# Métricas clave visuales
metricas_visuales = f"""
🔢 MÉTRICAS CLAVE

Precisión por Modelo:
• XGBoost:    {prec_xgb:.1f}% ████████████████████
• Prophet:    {prec_prophet:.1f}% ███████████████████
• Fourier:    {prec_fourier:.1f}% ████████████████

Error Promedio: {error_xgb:.0f} MW
Margen de Confianza: ±{error_xgb*1.96:.0f} MW (95%)
"""

ax.text(0.05, 0.45, metricas_visuales, ha='left', va='top', fontsize=12, 
        bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.5))

# Indicador de confianza final
confidence_final = f"""
🎯 NIVEL DE CONFIANZA GENERAL: {confidence_text}

Las predicciones tienen un nivel de confianza {confidence_text.lower()} para 
toma de decisiones operativas. Se recomienda monitoreo continuo y 
ajustes según las condiciones del mercado.
"""

ax.text(0.05, 0.15, confidence_final, ha='left', va='top', fontsize=12, 
        bbox=dict(boxstyle="round,pad=0.3", facecolor=confidence_color, alpha=0.2))

plt.tight_layout()
plt.savefig('resumen_ejecutivo_precision.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Resumen ejecutivo guardado como 'resumen_ejecutivo_precision.png'")

print("\n¡Visualizaciones ejecutivas completadas!")
print("Archivos generados:")
print("1. errores_prediccion_ejecutivo.png - Dashboard principal")
print("2. analisis_errores_detallado.png - Análisis detallado")
print("3. resumen_ejecutivo_precision.png - Resumen ejecutivo")
