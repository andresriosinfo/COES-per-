# Modelo Prophet - Predicción de Demanda Eléctrica Vespertina

## Descripción
Este modelo utiliza Facebook Prophet para predecir la demanda máxima de energía eléctrica en el horario vespertino (18:00-23:00) de julio 2025, utilizando datos históricos del COES Perú. Prophet está especialmente diseñado para series temporales con patrones estacionales complejos.

## Características del Modelo
- **Algoritmo**: Facebook Prophet
- **Configuración**:
  - Estacionalidad anual: Activada
  - Estacionalidad semanal: Activada
  - Estacionalidad diaria: Desactivada (datos agregados por día)
  - Modo estacionalidad: Multiplicativo
  - Intervalo de confianza: 95%
  - Estacionalidad mensual personalizada: Activada
  - Estacionalidad trimestral: Activada

## Archivos Incluidos
- `modelo_prophet_demanda.py` - Script principal del modelo
- `README.md` - Este archivo de documentación

## Requisitos
```bash
pip install pandas numpy matplotlib seaborn prophet
```

## Uso
1. Asegúrate de tener el archivo `DemandaCOES_limpio.csv` en el directorio padre
2. Ejecuta el modelo:
```bash
python modelo_prophet_demanda.py
```

## Salidas del Modelo
- **Predicción principal**: Demanda máxima vespertina de julio 2025 con intervalo de confianza
- **Visualizaciones**: 
  - Serie temporal con predicciones e intervalos de confianza
  - Componentes del modelo (tendencia, estacionalidades)
  - Predicciones por día del mes
  - Intervalos de confianza detallados
- **Reporte**: `reporte_prophet.txt` con análisis detallado

## Ventajas del Prophet
- Manejo automático de estacionalidades múltiples
- Intervalos de confianza robustos
- Resistente a valores faltantes y outliers
- Captura tendencias no lineales
- Análisis de componentes interpretable
- Excelente para series temporales con patrones complejos
- Manejo automático de festivos y eventos especiales

## Preparación de Datos
El modelo Prophet requiere datos en formato específico:
- **ds**: Fecha (datetime)
- **y**: Variable objetivo (demanda vespertina)

Los datos se agregan por día calculando el promedio de demanda en el horario vespertino (18:00-23:00).

## Componentes del Modelo
Prophet descompone la serie temporal en:
- **Tendencia**: Patrón de crecimiento/decrecimiento a largo plazo
- **Estacionalidad anual**: Patrones que se repiten cada año
- **Estacionalidad semanal**: Patrones que se repiten cada semana
- **Estacionalidad mensual**: Patrones que se repiten cada mes
- **Estacionalidad trimestral**: Patrones que se repiten cada trimestre

## Interpretación de Resultados
El modelo proporciona:
- Predicción puntual de la demanda máxima
- Intervalo de confianza del 95%
- Descomposición en componentes (tendencia, estacionalidades)
- Métricas de rendimiento (MAE, RMSE, R²)
- Análisis de incertidumbre

## Casos de Uso Ideales
Prophet es especialmente útil cuando:
- La serie temporal tiene múltiples estacionalidades
- Hay patrones de crecimiento/decrecimiento no lineales
- Se requieren intervalos de confianza robustos
- Los datos tienen valores faltantes o outliers
- Se necesita interpretabilidad de los componentes

## Limitaciones
- Requiere datos agregados por día (no funciona bien con datos de alta frecuencia)
- Puede ser computacionalmente intensivo con datasets muy grandes
- Menos flexible que modelos de machine learning para características adicionales

## Contacto
Para consultas sobre este modelo, contactar al equipo de análisis de datos del COES Perú.

