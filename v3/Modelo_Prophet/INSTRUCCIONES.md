# Instrucciones de Instalación y Ejecución - Modelo Prophet

## Instalación de Dependencias

### Opción 1: Usando pip
```bash
pip install -r requirements.txt
```

### Opción 2: Instalación individual
```bash
pip install pandas numpy matplotlib seaborn prophet scikit-learn
```

### Nota importante sobre Prophet
Prophet puede requerir instalación adicional de dependencias del sistema en algunos casos:
```bash
# En Windows (si hay problemas)
pip install --upgrade pip
pip install prophet

# En Linux/Mac (si hay problemas)
sudo apt-get install python3-dev
pip install prophet
```

## Ejecución del Modelo

1. **Navegar a la carpeta del modelo**:
```bash
cd Modelo_Prophet
```

2. **Ejecutar el modelo**:
```bash
python modelo_prophet_demanda.py
```

## Archivos Requeridos
- `DemandaCOES_limpio.csv` - Archivo de datos (ya incluido)
- `modelo_prophet_demanda.py` - Script principal
- `requirements.txt` - Dependencias

## Archivos Generados
Después de la ejecución se generarán:
- `analisis_prophet_demanda.png` - Visualizaciones del modelo
- `reporte_prophet.txt` - Reporte detallado con resultados

## Tiempo de Ejecución Estimado
- Preparación de datos: ~30 segundos
- Entrenamiento Prophet: ~1-2 minutos
- Predicciones: ~10 segundos
- Visualizaciones: ~30 segundos
- **Total**: ~2-3 minutos

## Solución de Problemas

### Error de instalación de Prophet
Si hay problemas instalando Prophet:
```bash
# Opción 1: Instalar desde conda
conda install -c conda-forge prophet

# Opción 2: Instalar dependencias manualmente
pip install cmdstanpy
pip install prophet
```

### Error de memoria
Si tienes problemas de memoria, puedes reducir la complejidad del modelo en `modelo_prophet_demanda.py`:
```python
self.model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode='additive',  # Cambiar de 'multiplicative' a 'additive'
    changepoint_prior_scale=0.01,  # Reducir de 0.05 a 0.01
    seasonality_prior_scale=5.0,   # Reducir de 10.0 a 5.0
)
```

### Error de dependencias
Si hay problemas con las dependencias:
```bash
pip install --upgrade pip
pip install --upgrade pandas numpy matplotlib seaborn prophet scikit-learn
```

## Resultados Esperados
El modelo debería mostrar:
- Métricas de rendimiento (MAE, RMSE, R²)
- Predicción de demanda máxima para julio 2025 con intervalo de confianza
- Análisis de componentes (tendencia, estacionalidades)
- Visualizaciones del análisis

## Características Especiales de Prophet
- Manejo automático de valores faltantes
- Intervalos de confianza robustos
- Descomposición en componentes interpretables
- Resistente a outliers

