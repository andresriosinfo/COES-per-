# Modelos de Predicción de Demanda Eléctrica Vespertina - COES Perú

## Descripción General
Este proyecto contiene dos modelos independientes para predecir la demanda máxima de energía eléctrica en el horario vespertino (18:00-23:00) de julio 2025, utilizando datos históricos del COES Perú.

## Modelos Disponibles

### 1. Modelo XGBoost (`Modelo_XGBoost/`)
- **Algoritmo**: XGBoost (eXtreme Gradient Boosting)
- **Enfoque**: Machine Learning con características ingenieriles
- **Ventajas**: 
  - Manejo automático de características categóricas
  - Resistente al overfitting
  - Proporciona importancia de características
  - Excelente rendimiento en datos tabulares

### 2. Modelo Prophet (`Modelo_Prophet/`)
- **Algoritmo**: Facebook Prophet
- **Enfoque**: Series temporales con estacionalidades múltiples
- **Ventajas**:
  - Manejo automático de estacionalidades
  - Intervalos de confianza robustos
  - Resistente a valores faltantes y outliers
  - Análisis de componentes interpretable

## Estructura del Proyecto
```
├── Modelo_XGBoost/
│   ├── modelo_xgboost_demanda.py
│   ├── DemandaCOES_limpio.csv
│   ├── requirements.txt
│   ├── README.md
│   └── INSTRUCCIONES.md
├── Modelo_Prophet/
│   ├── modelo_prophet_demanda.py
│   ├── DemandaCOES_limpio.csv
│   ├── requirements.txt
│   ├── README.md
│   └── INSTRUCCIONES.md
└── README.md (este archivo)
```

## Instalación Rápida

### Para XGBoost:
```bash
cd Modelo_XGBoost
pip install -r requirements.txt
python modelo_xgboost_demanda.py
```

### Para Prophet:
```bash
cd Modelo_Prophet
pip install -r requirements.txt
python modelo_prophet_demanda.py
```

## Comparación de Modelos

| Característica | XGBoost | Prophet |
|----------------|---------|---------|
| **Tipo de datos** | Tabulares con características | Series temporales |
| **Frecuencia** | Cada 30 minutos | Agregado diario |
| **Características** | 24 características ingenieriles | Serie temporal pura |
| **Interpretabilidad** | Importancia de características | Componentes temporales |
| **Intervalos de confianza** | No incluidos | Sí (95%) |
| **Tiempo de entrenamiento** | ~3-4 minutos | ~2-3 minutos |
| **Robustez a outliers** | Media | Alta |
| **Manejo de valores faltantes** | Requiere preprocesamiento | Automático |

## Datos Utilizados
- **Período**: Febrero 2023 - Junio 2025
- **Frecuencia**: Cada 30 minutos
- **Variables principales**: Demanda ejecutada, hora, fecha, variables programadas
- **Horario objetivo**: Vespertino (18:00-23:00)

## Resultados Esperados
Ambos modelos proporcionan:
- Predicción de demanda máxima vespertina para julio 2025
- Métricas de rendimiento
- Visualizaciones del análisis
- Reportes detallados

## Recomendaciones de Uso

### Usar XGBoost cuando:
- Necesitas interpretar la importancia de características específicas
- Tienes datos tabulares con múltiples variables
- Quieres capturar interacciones complejas entre variables
- Necesitas un modelo robusto para datos estructurados

### Usar Prophet cuando:
- Trabajas principalmente con patrones temporales
- Necesitas intervalos de confianza robustos
- Los datos tienen valores faltantes o outliers
- Quieres entender componentes temporales (tendencia, estacionalidades)
- Necesitas un modelo que maneje automáticamente múltiples estacionalidades

## Contacto
Para consultas sobre estos modelos, contactar al equipo de análisis de datos del COES Perú.

## Licencia
Este proyecto está desarrollado para uso interno del COES Perú.

