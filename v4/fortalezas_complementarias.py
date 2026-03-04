import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
import matplotlib.patches as mpatches

# Configuración
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 12

print("Creando imagen de fortalezas complementarias de los tres modelos...")

# Crear figura principal
fig = plt.figure(figsize=(20, 12))

# Panel principal: Diagrama de fortalezas complementarias
ax = plt.subplot(1, 1, 1)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Título principal
titulo_principal = "Fortalezas Complementarias de los Tres Modelos de Predicción"
ax.text(5, 9.5, titulo_principal, ha='center', va='center', fontsize=20, fontweight='bold')

# Subtítulo
subtitulo = "Integración de Prophet, XGBoost y Series de Fourier para Predicción de Días de Máxima Demanda Vespertina"
ax.text(5, 9, subtitulo, ha='center', va='center', fontsize=14, style='italic', alpha=0.8)

# Crear círculos para cada modelo
# Prophet
prophet_circle = Circle((2, 6), 1.2, facecolor='#3498DB', alpha=0.3, edgecolor='#2980B9', linewidth=3)
ax.add_patch(prophet_circle)
ax.text(2, 6, 'PROPHET', ha='center', va='center', fontsize=14, fontweight='bold', color='#2980B9')

# XGBoost
xgb_circle = Circle((5, 6), 1.2, facecolor='#E74C3C', alpha=0.3, edgecolor='#C0392B', linewidth=3)
ax.add_patch(xgb_circle)
ax.text(5, 6, 'XGBOOST', ha='center', va='center', fontsize=14, fontweight='bold', color='#C0392B')

# Fourier
fourier_circle = Circle((8, 6), 1.2, facecolor='#F39C12', alpha=0.3, edgecolor='#E67E22', linewidth=3)
ax.add_patch(fourier_circle)
ax.text(8, 6, 'FOURIER', ha='center', va='center', fontsize=14, fontweight='bold', color='#E67E22')

# Fortalezas de cada modelo
# Prophet
prophet_fortalezas = [
    "✓ Estacionalidad semanal",
    "✓ Patrones regulares",
    "✓ Adaptación temporal",
    "✓ Tendencias a largo plazo"
]
for i, fortaleza in enumerate(prophet_fortalezas):
    ax.text(2, 4.5 - i*0.3, fortaleza, ha='center', va='center', fontsize=10, color='#2980B9')

# XGBoost
xgb_fortalezas = [
    "✓ Relaciones no lineales",
    "✓ Efectos combinados",
    "✓ Sensibilidad a anomalías",
    "✓ Cambios abruptos"
]
for i, fortaleza in enumerate(xgb_fortalezas):
    ax.text(5, 4.5 - i*0.3, fortaleza, ha='center', va='center', fontsize=10, color='#C0392B')

# Fourier
fourier_fortalezas = [
    "✓ Periodicidad explícita",
    "✓ Componentes armónicas",
    "✓ Ciclos intrínsecos",
    "✓ Modelado matemático"
]
for i, fortaleza in enumerate(fourier_fortalezas):
    ax.text(8, 4.5 - i*0.3, fortaleza, ha='center', va='center', fontsize=10, color='#E67E22')

# Flechas hacia el centro (ensemble)
# Flecha desde Prophet
arrow1 = patches.FancyArrowPatch((3.2, 6), (4.3, 6.5), 
                               arrowstyle='->', mutation_scale=20, 
                               color='#2980B9', linewidth=2)
ax.add_patch(arrow1)

# Flecha desde XGBoost
arrow2 = patches.FancyArrowPatch((5, 4.8), (5, 5.5), 
                               arrowstyle='->', mutation_scale=20, 
                               color='#C0392B', linewidth=2)
ax.add_patch(arrow2)

# Flecha desde Fourier
arrow3 = patches.FancyArrowPatch((6.8, 6), (5.7, 6.5), 
                               arrowstyle='->', mutation_scale=20, 
                               color='#F39C12', linewidth=2)
ax.add_patch(arrow3)

# Círculo central del ensemble
ensemble_circle = Circle((5, 7), 0.8, facecolor='#2ECC71', alpha=0.4, edgecolor='#27AE60', linewidth=4)
ax.add_patch(ensemble_circle)
ax.text(5, 7, 'ENSEMBLE', ha='center', va='center', fontsize=12, fontweight='bold', color='#27AE60')

# Beneficios del ensemble
beneficios = [
    "🎯 Mayor Confianza Global",
    "📊 Reducción de Errores Individuales",
    "🔄 Robustez ante Cambios",
    "⚖️ Balance de Fortalezas"
]

for i, beneficio in enumerate(beneficios):
    ax.text(5, 2.5 - i*0.4, beneficio, ha='center', va='center', fontsize=11, 
            bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.3))

# Texto explicativo
explicacion = "Integración de Predicciones mediante Consenso Mayoritario\nSistema de Confianza: Alta (>80%) | Media (60-80%) | Baja (<60%)"
ax.text(5, 1.2, explicacion, ha='center', va='center', fontsize=12, 
        bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.3))

plt.tight_layout()
plt.savefig('fortalezas_complementarias_modelos.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("Imagen de fortalezas complementarias guardada como 'fortalezas_complementarias_modelos.png'")

# Crear segunda imagen: Diagrama de flujo del proceso
fig2 = plt.figure(figsize=(16, 10))
ax2 = plt.subplot(1, 1, 1)
ax2.set_xlim(0, 12)
ax2.set_ylim(0, 8)
ax2.axis('off')

# Título
titulo_proceso = "Proceso de Integración de Modelos para Predicción de Días Críticos"
ax2.text(6, 7.5, titulo_proceso, ha='center', va='center', fontsize=18, fontweight='bold')

# Proceso paso a paso
pasos = [
    (2, 6, "Datos\nHistóricos", "#E8F4FD"),
    (4, 6, "Prophet\n(Estacionalidad)", "#3498DB"),
    (6, 6, "XGBoost\n(No Lineal)", "#E74C3C"),
    (8, 6, "Fourier\n(Periódico)", "#F39C12"),
    (10, 6, "Ensemble\n(Consenso)", "#2ECC71"),
    (6, 4, "Evaluación\nConfianza", "#9B59B6"),
    (3, 2, "Confianza Alta\n(>80%)", "#27AE60"),
    (6, 2, "Confianza Media\n(60-80%)", "#F39C12"),
    (9, 2, "Confianza Baja\n(<60%)", "#E74C3C"),
    (3, 0.5, "Usar\nDirectamente", "#27AE60"),
    (6, 0.5, "Validar\nAdicional", "#F39C12"),
    (9, 0.5, "Revisar\nManual", "#E74C3C")
]

# Crear rectángulos para cada paso
for x, y, texto, color in pasos:
    if "Confianza" in texto:
        # Rectángulos más pequeños para niveles de confianza
        rect = FancyBboxPatch((x-0.8, y-0.3), 1.6, 0.6, 
                             boxstyle="round,pad=0.1", 
                             facecolor=color, alpha=0.3, 
                             edgecolor=color, linewidth=2)
    else:
        # Rectángulos normales
        rect = FancyBboxPatch((x-0.8, y-0.4), 1.6, 0.8, 
                             boxstyle="round,pad=0.1", 
                             facecolor=color, alpha=0.3, 
                             edgecolor=color, linewidth=2)
    
    ax2.add_patch(rect)
    ax2.text(x, y, texto, ha='center', va='center', fontsize=10, fontweight='bold')

# Flechas del proceso
flechas_proceso = [
    ((2.8, 6), (3.2, 6)),  # Datos -> Prophet
    ((4.8, 6), (5.2, 6)),  # Prophet -> XGBoost
    ((6.8, 6), (7.2, 6)),  # XGBoost -> Fourier
    ((8.8, 6), (9.2, 6)),  # Fourier -> Ensemble
    ((10, 5.6), (6, 4.4)),  # Ensemble -> Evaluación
    ((6, 3.6), (3, 2.4)),  # Evaluación -> Alta
    ((6, 3.6), (6, 2.4)),  # Evaluación -> Media
    ((6, 3.6), (9, 2.4)),  # Evaluación -> Baja
    ((3, 1.7), (3, 0.8)),  # Alta -> Usar
    ((6, 1.7), (6, 0.8)),  # Media -> Validar
    ((9, 1.7), (9, 0.8))   # Baja -> Revisar
]

for inicio, fin in flechas_proceso:
    arrow = patches.FancyArrowPatch(inicio, fin, 
                                   arrowstyle='->', mutation_scale=15, 
                                   color='#2C3E50', linewidth=1.5)
    ax2.add_patch(arrow)

# Leyenda de colores removida

plt.tight_layout()
plt.savefig('proceso_integracion_modelos.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Diagrama de proceso guardado como 'proceso_integracion_modelos.png'")

print("\n¡Imágenes de fortalezas complementarias completadas!")
print("Archivos generados:")
print("1. fortalezas_complementarias_modelos.png - Diagrama de fortalezas")
print("2. proceso_integracion_modelos.png - Diagrama de proceso")
