# 📊 Análisis de Datos de Demanda Eléctrica - COES Perú

## 📋 Resumen Ejecutivo

Este documento presenta el análisis completo de los datos de demanda eléctrica del **Comité de Operación Económica del Sistema (COES)** de Perú, correspondientes al período del **1 de febrero de 2023 al 1 de agosto de 2025**.

### 🎯 Objetivo
Analizar los patrones de consumo eléctrico del sistema peruano para identificar tendencias, picos de demanda, y comparar la demanda ejecutada con las programaciones diarias y semanales.

---

## 📈 Datos Generales

| **Métrica** | **Valor** |
|-------------|-----------|
| **Total de registros** | 43,774 mediciones |
| **Período analizado** | 911 días |
| **Frecuencia de medición** | Cada 30 minutos |
| **Rango de demanda** | 4,953.46 - 8,424.28 MW |
| **Demanda promedio** | 6,897.06 MW |
| **Factor de carga** | 81.87% |

---

## ⚡ Estadísticas de Demanda Ejecutada

### 📊 Medidas Centrales
- **Promedio**: 6,897.06 MW
- **Mediana**: 6,987.25 MW
- **Desviación estándar**: 586.74 MW

### 🔝 Valores Extremos
- **Pico máximo**: 8,424.28 MW (28/03/2025 12:00)
- **Valle mínimo**: 4,953.46 MW (30/04/2023 09:00)
- **Diferencia**: 3,470.82 MW (70% de variación)

---

## 🕐 Patrones Temporales

### Por Hora del Día
Los datos muestran un patrón típico de demanda eléctrica:

- **Horas valle** (2:00-5:00): ~6,100-6,200 MW
- **Inicio de subida** (6:00-8:00): 6,300-6,800 MW
- **Pico matutino** (9:00-12:00): ~7,100-7,500 MW
- **Pico vespertino** (18:00-21:00): ~7,200-7,400 MW

### Por Día de la Semana
| **Día** | **Demanda Promedio (MW)** |
|---------|---------------------------|
| Lunes | 6,975.45 |
| Martes | 7,016.92 |
| Miércoles | 6,996.28 |
| Jueves | 7,009.26 |
| Viernes | 7,017.70 |
| Sábado | 6,886.96 |
| Domingo | 6,475.27 |

**Observaciones**:
- Los días laborables tienen mayor demanda (~7,000 MW)
- Los fines de semana muestran menor consumo
- El domingo presenta la menor demanda (6,475 MW)

---

## 📊 Comparación con Programaciones

### Exactitud de las Programaciones
| **Tipo de Programación** | **Promedio (MW)** | **Diferencia vs Ejecutado** |
|---------------------------|-------------------|----------------------------|
| **Ejecutado** | 6,897.06 | - |
| **Programación Diaria** | 6,925.65 | -28.60 MW (-0.41%) |
| **Programación Semanal** | 6,962.71 | -65.65 MW (-0.94%) |

### Análisis de Precisión
- ✅ **Excelente precisión**: Las programaciones están muy cerca de la demanda real
- ✅ **Programación diaria**: Más precisa que la semanal
- ✅ **Subestimación consistente**: Las programaciones tienden a ser ligeramente superiores

---

## 🔍 Hallazgos Clave

### 1. **Patrón Estacional**
- La demanda muestra variaciones estacionales claras
- Los meses de mayor consumo coinciden con períodos de mayor actividad económica

### 2. **Eficiencia del Sistema**
- Factor de carga del 81.87% indica un sistema bien balanceado
- La diferencia entre pico y valle es manejable para el sistema

### 3. **Precisión de Programaciones**
- Las programaciones del COES son altamente precisas
- Error promedio menor al 1% en ambos tipos de programación

### 4. **Patrones de Consumo**
- Consumo industrial/comercial dominante en días laborables
- Reducción significativa en fines de semana
- Patrones horarios típicos de sistemas eléctricos modernos

---

## 📁 Archivos Generados

1. **`DemandaCOES.csv`** - Datos originales convertidos
2. **`DemandaCOES_limpio.csv`** - Datos procesados y limpios
3. **`Analisis_Demanda_COES.png`** - Visualizaciones del análisis
4. **`convert_excel.py`** - Script de conversión
5. **`analyze_demanda.py`** - Script de análisis
6. **`create_visualizations.py`** - Script de visualizaciones

---

## 🎯 Conclusiones

El análisis de los datos de demanda eléctrica del COES Perú revela un sistema eléctrico:

- **Bien gestionado** con programaciones altamente precisas
- **Estable** con patrones de consumo predecibles
- **Eficiente** con un buen factor de carga
- **Robusto** capaz de manejar variaciones significativas

Los datos proporcionan una base sólida para:
- Planificación de la capacidad del sistema
- Optimización de la operación
- Análisis de tendencias de crecimiento
- Desarrollo de políticas energéticas

---

*Análisis realizado el: {datetime.now().strftime('%d/%m/%Y %H:%M')}*
