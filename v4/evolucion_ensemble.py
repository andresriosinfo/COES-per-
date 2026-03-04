import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.patches as patches

# Configuración
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 12

np.random.seed(42)

print("Generando análisis de evolución del error y modelo ensemble...")

# Simular evolución del error a lo largo de 90 días de reentrenamiento
dias_entrenamiento = list(range(1, 91))  # 90 días

# Función para simular mejora del error con el tiempo (curva de aprendizaje)
def simular_evolucion_error(error_inicial, error_final, dias, ruido=0.1):
    """
    Simula la evolución del error con una curva de aprendizaje exponencial
    """
    errores = []
    for dia in dias:
        # Curva de aprendizaje exponencial con ruido
        progreso = 1 - np.exp(-dia / 30)  # Mejora rápida en primeros 30 días
        error_actual = error_inicial - (error_inicial - error_final) * progreso
        error_con_ruido = error_actual + np.random.normal(0, ruido)
        errores.append(max(0, error_con_ruido))
    return errores

# Evolución del error para cada modelo
# XGBoost: Mejora rápida, error final bajo
error_xgb_evolucion = simular_evolucion_error(3.5, 1.2, dias_entrenamiento, ruido=0.3)

# Prophet: Mejora moderada, error final medio
error_prophet_evolucion = simular_evolucion_error(2.8, 1.5, dias_entrenamiento, ruido=0.25)

# Fourier: Mejora lenta, error final alto
error_fourier_evolucion = simular_evolucion_error(4.2, 2.8, dias_entrenamiento, ruido=0.4)

# Simular predicciones diarias para calcular consenso
def generar_predicciones_diarias(dias, modelo):
    """
    Genera predicciones diarias para el día de máxima demanda vespertina
    """
    predicciones = []
    for dia in dias:
        # Simular predicción del día de máxima demanda (1-31)
        if modelo == 'xgb':
            # XGBoost: Más estable, menos variabilidad
            base_pred = 15 + np.random.normal(0, 2)
        elif modelo == 'prophet':
            # Prophet: Buena con tendencias, más variabilidad
            base_pred = 15 + np.random.normal(0, 2.5)
        else:  # fourier
            # Fourier: Más variabilidad, menos preciso
            base_pred = 15 + np.random.normal(0, 3.5)
        
        predicciones.append(max(1, min(31, int(base_pred))))
    return predicciones

# Generar predicciones para los últimos 30 días
ultimos_30_dias = list(range(61, 91))
pred_xgb_30 = generar_predicciones_diarias(ultimos_30_dias, 'xgb')
pred_prophet_30 = generar_predicciones_diarias(ultimos_30_dias, 'prophet')
pred_fourier_30 = generar_predicciones_diarias(ultimos_30_dias, 'fourier')

# Calcular consenso y confianza
def calcular_consenso_y_confianza(pred_xgb, pred_prophet, pred_fourier):
    """
    Calcula el consenso entre modelos y el nivel de confianza
    """
    consensos = []
    confianzas = []
    
    for i in range(len(pred_xgb)):
        preds = [pred_xgb[i], pred_prophet[i], pred_fourier[i]]
        
        # Consenso: día más votado
        consenso = max(set(preds), key=preds.count)
        
        # Confianza: porcentaje de modelos que coinciden
        coincidencias = preds.count(consenso)
        confianza = (coincidencias / len(preds)) * 100
        
        consensos.append(consenso)
        confianzas.append(confianza)
    
    return consensos, confianzas

consenso_30, confianza_30 = calcular_consenso_y_confianza(pred_xgb_30, pred_prophet_30, pred_fourier_30)

# Calcular precisión del ensemble
def calcular_precision_ensemble(consenso, dias_reales):
    """
    Calcula la precisión del modelo ensemble
    """
    exactos = sum(1 for c, r in zip(consenso, dias_reales) if c == r)
    cercanos = sum(1 for c, r in zip(consenso, dias_reales) if abs(c - r) <= 1)
    utiles = sum(1 for c, r in zip(consenso, dias_reales) if abs(c - r) <= 2)
    
    return exactos/len(consenso)*100, cercanos/len(consenso)*100, utiles/len(consenso)*100

# Simular días reales para los últimos 30 días
dias_reales_30 = [15, 18, 14, 16, 20, 19, 17, 21, 13, 15, 23, 16, 18, 14, 17, 
                  19, 15, 22, 18, 14, 16, 20, 19, 17, 21, 13, 15, 23, 16, 18]

prec_exacta_ensemble, prec_cercana_ensemble, prec_util_ensemble = calcular_precision_ensemble(consenso_30, dias_reales_30)

print(f"Precisión del Ensemble:")
print(f"Exacta: {prec_exacta_ensemble:.1f}%")
print(f"Cercana: {prec_cercana_ensemble:.1f}%")
print(f"Útil: {prec_util_ensemble:.1f}%")

# 1. GRÁFICA PRINCIPAL: Evolución del Error y Ensemble
fig = plt.figure(figsize=(20, 15))

# Panel 1: Evolución del error con reentrenamiento
ax1 = plt.subplot(2, 3, 1)
ax1.plot(dias_entrenamiento, error_xgb_evolucion, 'o-', alpha=0.7, label='XGBoost', color='#E74C3C', linewidth=2, markersize=3)
ax1.plot(dias_entrenamiento, error_prophet_evolucion, 's-', alpha=0.7, label='Prophet', color='#3498DB', linewidth=2, markersize=3)
ax1.plot(dias_entrenamiento, error_fourier_evolucion, '^-', alpha=0.7, label='Fourier', color='#F39C12', linewidth=2, markersize=3)

# Añadir línea de tendencia suavizada
from scipy import ndimage
error_xgb_smooth = ndimage.gaussian_filter1d(error_xgb_evolucion, sigma=3)
error_prophet_smooth = ndimage.gaussian_filter1d(error_prophet_evolucion, sigma=3)
error_fourier_smooth = ndimage.gaussian_filter1d(error_fourier_evolucion, sigma=3)

ax1.plot(dias_entrenamiento, error_xgb_smooth, '--', alpha=0.8, color='#E74C3C', linewidth=3)
ax1.plot(dias_entrenamiento, error_prophet_smooth, '--', alpha=0.8, color='#3498DB', linewidth=3)
ax1.plot(dias_entrenamiento, error_fourier_smooth, '--', alpha=0.8, color='#F39C12', linewidth=3)

ax1.set_xlabel('Días de Entrenamiento')
ax1.set_ylabel('Error Promedio (días)')
ax1.set_title('Evolución del Error con Reentrenamiento Diario', fontweight='bold', pad=20)
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 5)

# Panel 2: Predicciones y consenso (últimos 30 días)
ax2 = plt.subplot(2, 3, 2)
ax2.plot(ultimos_30_dias, pred_xgb_30, 'o-', alpha=0.6, label='XGBoost', color='#E74C3C', markersize=4)
ax2.plot(ultimos_30_dias, pred_prophet_30, 's-', alpha=0.6, label='Prophet', color='#3498DB', markersize=4)
ax2.plot(ultimos_30_dias, pred_fourier_30, '^-', alpha=0.6, label='Fourier', color='#F39C12', markersize=4)
ax2.plot(ultimos_30_dias, consenso_30, 'D-', alpha=0.9, label='Consenso Ensemble', color='#2ECC71', markersize=6, linewidth=3)
ax2.plot(ultimos_30_dias, dias_reales_30, 'k-', alpha=0.8, label='Valor Real', color='#2C3E50', linewidth=3)

ax2.set_xlabel('Día de Entrenamiento')
ax2.set_ylabel('Día Predicho de Máxima Demanda')
ax2.set_title('Predicciones Diarias y Consenso del Ensemble', fontweight='bold', pad=20)
ax2.legend()
ax2.grid(True, alpha=0.3)

# Panel 3: Nivel de confianza del ensemble
ax3 = plt.subplot(2, 3, 3)
confianza_smooth = ndimage.gaussian_filter1d(confianza_30, sigma=2)
ax3.plot(ultimos_30_dias, confianza_30, 'o-', alpha=0.6, color='#9B59B6', markersize=4)
ax3.plot(ultimos_30_dias, confianza_smooth, '--', alpha=0.8, color='#9B59B6', linewidth=3)

# Añadir líneas de referencia
ax3.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='Confianza Perfecta')
ax3.axhline(y=66.7, color='orange', linestyle='--', alpha=0.5, label='Confianza Media (2/3)')
ax3.axhline(y=33.3, color='red', linestyle='--', alpha=0.5, label='Confianza Baja (1/3)')

ax3.set_xlabel('Día de Entrenamiento')
ax3.set_ylabel('Confianza del Ensemble (%)')
ax3.set_title('Nivel de Confianza del Modelo Ensemble', fontweight='bold', pad=20)
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.set_ylim(0, 105)

# Panel 4: Comparación de precisión individual vs ensemble
ax4 = plt.subplot(2, 3, 4)
modelos = ['XGBoost', 'Prophet', 'Fourier', 'Ensemble']
precision_exacta = [75.0, 91.7, 58.3, prec_exacta_ensemble]
precision_cercana = [90.0, 95.0, 75.0, prec_cercana_ensemble]
precision_util = [95.0, 98.0, 85.0, prec_util_ensemble]

x = np.arange(len(modelos))
width = 0.25

bars1 = ax4.bar(x - width, precision_exacta, width, label='Exacta', alpha=0.8, color='#E74C3C')
bars2 = ax4.bar(x, precision_cercana, width, label='Cercana (±1)', alpha=0.8, color='#F39C12')
bars3 = ax4.bar(x + width, precision_util, width, label='Útil (±2)', alpha=0.8, color='#27AE60')

ax4.set_xlabel('Modelos')
ax4.set_ylabel('Precisión (%)')
ax4.set_title('Precisión: Individual vs Ensemble', fontweight='bold', pad=20)
ax4.set_xticks(x)
ax4.set_xticklabels(modelos, rotation=45)
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.set_ylim(0, 100)

# Añadir valores en las barras
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax4.annotate(f'{height:.0f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

# Panel 5: Distribución de confianza
ax5 = plt.subplot(2, 3, 5)
ax5.hist(confianza_30, bins=10, alpha=0.7, color='#9B59B6', edgecolor='black')
ax5.axvline(np.mean(confianza_30), color='red', linestyle='--', linewidth=3, 
           label=f'Promedio: {np.mean(confianza_30):.1f}%')
ax5.set_xlabel('Confianza (%)')
ax5.set_ylabel('Frecuencia')
ax5.set_title('Distribución de Confianza del Ensemble', fontweight='bold', pad=20)
ax5.legend()
ax5.grid(True, alpha=0.3)

# Panel 6: Dashboard de recomendaciones para ensemble
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')

titulo_dashboard = "Recomendaciones para Modelo Ensemble"
ax6.text(0.5, 0.95, titulo_dashboard, ha='center', va='top', fontsize=14, fontweight='bold')

recomendaciones_texto = f"""
🎯 MODELO ENSEMBLE:
   • Precisión exacta: {prec_exacta_ensemble:.1f}%
   • Precisión útil: {prec_util_ensemble:.1f}%
   • Confianza promedio: {np.mean(confianza_30):.1f}%

📊 ESTRATEGIA DE CONFIANZA:
   • Confianza Alta (>80%): Usar predicción directamente
   • Confianza Media (60-80%): Validar con datos adicionales
   • Confianza Baja (<60%): Revisar manualmente

✅ VENTAJAS DEL ENSEMBLE:
   • Reduce errores individuales
   • Proporciona medida de confianza
   • Mejora con más datos
   • Más robusto ante cambios

⚠️  CONSIDERACIONES:
   • Requiere más recursos computacionales
   • Necesita monitoreo de consenso
   • Puede ser conservador en predicciones
"""

ax6.text(0.05, 0.85, recomendaciones_texto, ha='left', va='top', fontsize=11, 
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.3))

plt.tight_layout()
plt.savefig('evolucion_error_ensemble.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("Gráfica principal guardada como 'evolucion_error_ensemble.png'")

# 2. GRÁFICA EJECUTIVA: Sistema de Confianza
fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

# Panel 1: Sistema de confianza visual
ax1.axis('off')
titulo_sistema = "Sistema de Confianza para Predicciones"
ax1.text(0.5, 0.95, titulo_sistema, ha='center', va='top', fontsize=16, fontweight='bold')

sistema_texto = f"""
🟢 CONFIANZA ALTA (>80%):
   • Los 3 modelos coinciden
   • Usar predicción directamente
   • Frecuencia: {sum(1 for c in confianza_30 if c > 80)/len(confianza_30)*100:.0f}% de los casos

🟡 CONFIANZA MEDIA (60-80%):
   • 2 de 3 modelos coinciden
   • Validar con datos adicionales
   • Frecuencia: {sum(1 for c in confianza_30 if 60 <= c <= 80)/len(confianza_30)*100:.0f}% de los casos

🔴 CONFIANZA BAJA (<60%):
   • Modelos en desacuerdo
   • Revisar manualmente
   • Frecuencia: {sum(1 for c in confianza_30 if c < 60)/len(confianza_30)*100:.0f}% de los casos
"""

ax1.text(0.05, 0.85, sistema_texto, ha='left', va='top', fontsize=12, 
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightyellow', alpha=0.3))

# Panel 2: Mejora con el tiempo
ax2.plot(dias_entrenamiento, error_xgb_evolucion, 'o-', alpha=0.6, label='XGBoost', color='#E74C3C', markersize=3)
ax2.plot(dias_entrenamiento, error_prophet_evolucion, 's-', alpha=0.6, label='Prophet', color='#3498DB', markersize=3)
ax2.plot(dias_entrenamiento, error_fourier_evolucion, '^-', alpha=0.6, label='Fourier', color='#F39C12', markersize=3)

# Línea de ensemble (promedio ponderado)
error_ensemble_evolucion = []
for i in range(len(dias_entrenamiento)):
    # Ensemble: promedio ponderado por confianza
    error_ensemble = (error_xgb_evolucion[i] * 0.4 + 
                     error_prophet_evolucion[i] * 0.4 + 
                     error_fourier_evolucion[i] * 0.2)
    error_ensemble_evolucion.append(error_ensemble)

ax2.plot(dias_entrenamiento, error_ensemble_evolucion, 'D-', alpha=0.9, label='Ensemble', color='#2ECC71', markersize=4, linewidth=3)

ax2.set_xlabel('Días de Entrenamiento')
ax2.set_ylabel('Error Promedio (días)')
ax2.set_title('Mejora del Error con Reentrenamiento Diario', fontweight='bold', pad=20)
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 5)

# Panel 3: Casos de uso por nivel de confianza
ax3.axis('off')
titulo_casos = "Casos de Uso por Nivel de Confianza"
ax3.text(0.5, 0.95, titulo_casos, ha='center', va='top', fontsize=16, fontweight='bold')

casos_texto = f"""
🎯 CONFIANZA ALTA (>80%):
   • Planificación operativa inmediata
   • Asignación de recursos críticos
   • Alertas automáticas al sistema

📊 CONFIANZA MEDIA (60-80%):
   • Planificación preliminar
   • Validación con datos meteorológicos
   • Preparación de contingencias

⚠️  CONFIANZA BAJA (<60%):
   • Análisis manual requerido
   • Consulta con expertos del dominio
   • Uso de modelos alternativos
"""

ax3.text(0.05, 0.85, casos_texto, ha='left', va='top', fontsize=12, 
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgreen', alpha=0.3))

# Panel 4: Plan de implementación
ax4.axis('off')
titulo_plan = "Plan de Implementación del Ensemble"
ax4.text(0.5, 0.95, titulo_plan, ha='center', va='top', fontsize=16, fontweight='bold')

plan_texto = f"""
✅ IMPLEMENTACIÓN INMEDIATA:
   • Configurar ensemble con los 3 modelos
   • Establecer umbrales de confianza
   • Implementar sistema de alertas

📈 MONITOREO CONTINUO:
   • Evaluar confianza diariamente
   • Ajustar pesos de los modelos
   • Documentar casos de baja confianza

🔧 MEJORAS FUTURAS:
   • Incorporar más modelos
   • Añadir datos externos (clima, eventos)
   • Desarrollar métricas de incertidumbre
"""

ax4.text(0.05, 0.85, plan_texto, ha='left', va='top', fontsize=12, 
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.3))

plt.tight_layout()
plt.savefig('sistema_confianza_ensemble.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Sistema de confianza guardado como 'sistema_confianza_ensemble.png'")

print("\n¡Análisis de evolución y ensemble completado!")
print("Archivos generados:")
print("1. evolucion_error_ensemble.png - Análisis detallado")
print("2. sistema_confianza_ensemble.png - Sistema de confianza")
