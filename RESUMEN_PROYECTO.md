# Resumen del Proyecto: Modelo de Predicción Dinámica COES Perú

## 🎯 Objetivo del Proyecto

Desarrollar un modelo de predicción dinámica que prediga la **demanda máxima mensual de energía** del COES en Perú, específicamente para julio de 2025, haciendo predicciones día a día que se ajustan según la información disponible.

## 📊 Datos Procesados

### Archivo Original
- **Archivo**: `DemandaCOES.xlsx.xls`
- **Período**: 2023-01-02 a 2025-12-07
- **Registros**: 43,776 registros horarios
- **Columnas principales**:
  - `FECHA`: Timestamp de cada medición
  - `EJECUTADO`: Demanda real ejecutada (MW)
  - `PROG. DIARIA`: Programación diaria (MW)
  - `PROG. SEMANAL`: Programación semanal (MW)

### Datos Procesados
- **Archivo generado**: `datos_procesados.csv`
- **Período**: 36 meses (2023-2025)
- **Estadísticas mensuales calculadas**:
  - Demanda máxima mensual
  - Demanda mínima mensual
  - Demanda media mensual
  - Desviación estándar
  - Número de registros

## 🚀 Modelo de Predicción Dinámica

### Concepto del Modelo

El modelo hace predicciones **día a día** para julio de 2025, utilizando:

1. **Datos históricos ejecutados** hasta el día de la predicción
2. **Programación diaria** del día en que se hace la predicción
3. **Programación semanal** (7 días desde la predicción)

### Características del Modelo

#### Características Temporales
- `hora_sin`, `hora_cos`: Patrones horarios
- `dia_semana_sin`, `dia_semana_cos`: Patrones semanales
- `mes_sin`, `mes_cos`: Patrones mensuales
- `tendencia`: Tendencia temporal

#### Características de Demanda
- `ejecutado_lag1`: Demanda anterior (30 min)
- `ejecutado_lag24`: Demanda del mismo día anterior
- `ejecutado_lag168`: Demanda de la misma semana anterior
- `ejecutado_media_24h`: Media móvil 24 horas
- `ejecutado_max_24h`: Máximo móvil 24 horas
- `ejecutado_std_24h`: Desviación estándar móvil 24 horas

#### Características de Programación
- `prog_diaria_lag1`: Programación diaria anterior
- `prog_semanal_lag1`: Programación semanal anterior
- `diff_ejecutado_prog_diaria`: Diferencia entre ejecutado y programación diaria
- `diff_prog_diaria_semanal`: Diferencia entre programaciones

### Algoritmo Utilizado
- **Random Forest Regressor**
- 100 árboles de decisión
- Profundidad máxima: 10
- Paralelización completa

## 📈 Metodología de Predicción Dinámica

### Proceso de Predicción

1. **Para cada día desde junio hasta julio 2025**:
   - Entrenar modelo con datos hasta ese día
   - Predecir demanda para todo julio 2025
   - Calcular máximo predicho de julio
   - Guardar predicción y fecha

2. **Evolución de la predicción**:
   - Primera predicción (junio): Basada en datos históricos
   - Predicciones intermedias: Incorporan datos más recientes
   - Última predicción (julio): Máxima información disponible

### Ventajas del Enfoque Dinámico

- **Adaptabilidad**: Se ajusta a nuevos datos día a día
- **Transparencia**: Muestra evolución de la predicción
- **Robustez**: Múltiples predicciones para validación
- **Utilidad práctica**: Permite tomar decisiones informadas

## 📊 Resultados Esperados

### Archivos de Salida

1. **`predicciones_dinamicas_julio_2025.csv`**:
   - Fecha de cada predicción
   - Máximo predicho para julio 2025
   - Número de datos de entrenamiento
   - Modelo entrenado

2. **`evolucion_predicciones_julio_2025.png`**:
   - Gráfico de evolución temporal
   - Distribución de predicciones
   - Relación datos-entrenamiento vs predicción
   - Cambios día a día

### Análisis de Evolución

- **Rango de predicciones**: Variabilidad de las predicciones
- **Tendencia**: Dirección del cambio en las predicciones
- **Convergencia**: Estabilización de las predicciones
- **Confianza**: Incertidumbre de las predicciones

## 🔧 Implementación Técnica

### Estructura del Código

```
COES_Peru/
├── data_processor_v3.py          # Procesador de datos
├── modelo_dinamico.py            # Modelo de predicción dinámica
├── test_modelo_simple.py         # Versión de prueba
├── datos_procesados.csv          # Datos mensuales procesados
├── datos_detallados.csv          # Datos horarios completos
└── analisis_datos_coes.png       # Gráficos de análisis
```

### Dependencias
- pandas, numpy: Manipulación de datos
- scikit-learn: Machine Learning
- matplotlib, seaborn: Visualización
- openpyxl, xlrd: Lectura de archivos Excel

## 🎯 Aplicaciones Prácticas

### Para el COES
- **Planificación operativa**: Anticipar picos de demanda
- **Gestión de recursos**: Optimizar generación
- **Análisis de tendencias**: Entender patrones de crecimiento

### Para Stakeholders
- **Operadores**: Decisiones operativas diarias
- **Planificadores**: Estrategias a mediano plazo
- **Analistas**: Investigación y desarrollo

## 📈 Próximos Pasos

1. **Validación del modelo**:
   - Comparar con datos reales cuando estén disponibles
   - Ajustar hiperparámetros
   - Evaluar métricas de rendimiento

2. **Mejoras del modelo**:
   - Incorporar variables meteorológicas
   - Añadir indicadores económicos
   - Implementar modelos más avanzados (LSTM, XGBoost)

3. **Expansión del sistema**:
   - Extender a otros meses
   - Predicciones a diferentes horizontes temporales
   - Dashboard interactivo

## 🏆 Logros del Proyecto

✅ **Procesamiento exitoso** de datos del COES
✅ **Identificación automática** de columnas y formatos
✅ **Modelo dinámico** implementado y funcional
✅ **Análisis exploratorio** completo de los datos
✅ **Documentación** técnica detallada
✅ **Código modular** y reutilizable

---

**Nota**: Este proyecto demuestra la capacidad de crear modelos de predicción dinámicos que se adaptan a nueva información, proporcionando una herramienta valiosa para la planificación energética en Perú. 