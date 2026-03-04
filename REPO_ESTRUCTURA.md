# Contenido del repositorio – solo lo útil

## Dónde está el modelo

### Modelo principal (predicción dinámica julio 2025)

| Archivo | Descripción |
|--------|-------------|
| **`modelo_maximos_correcto.py`** | Modelo dinámico: cada día arma dataset (EJECUTADO hasta ese día + PROG. DIARIA del día + PROG. SEMANAL 7 días), entrena XGBoost sobre máximos diarios 18:00–23:00 y predice el máximo y la fecha del máximo en julio 2025. |
| **`generar_datasets_csv.py`** | Genera los datasets dinámicos por fecha: histórico + prog. diaria + prog. semanal y guarda CSV en `datos_dinamicos_julio/` (o `datasets_dinamicos/`). Salida: 2 columnas (fecha, ejecutado extendido). |
| **`explorar_dataset.py`** | Análisis exploratorio: comparación PROG. DIARIA vs EJECUTADO y PROG. SEMANAL vs EJECUTADO, patrones horarios y semanales. |

### Datos necesarios

- **`DemandaCOES.csv`** (en la raíz): columnas `FECHA`, `EJECUTADO`, `PROG. DIARIA`, `PROG. SEMANAL`. Sin este archivo el modelo no corre.

### Versiones empaquetadas (opcional)

- **`v3/Modelo_XGBoost/`**: `modelo_xgboost_demanda.py`, `requirements.txt`, `README.md` – XGBoost para demanda vespertina.
- **`v3/Modelo_Prophet/`**: `modelo_prophet_demanda.py`, `requirements.txt`, `README.md` – Prophet para demanda.
- **`v3/README.md`**: comparación de ambos.

---

## Qué INCLUIR en el repo

- **Raíz**
  - `modelo_maximos_correcto.py`
  - `generar_datasets_csv.py`
  - `explorar_dataset.py`
  - `DemandaCOES.csv` (o instrucciones para obtenerlo)
  - `RESUMEN_PROYECTO.md`
  - `requirements.txt` (si existe en raíz; si no, el de v3/Modelo_XGBoost)
- **Opcional**
  - `v3/` completo (modelos XGBoost y Prophet empaquetados)
  - Carpeta `datasets_dinamicos/` solo si quieres versionar ejemplos de CSVs generados (suelen ser muchos y pesados; mejor no subirlos y generarlos con el script).

---

## Qué EXCLUIR (mockups y cosas que no son el modelo)

- **Carpeta** `Mockup/` – mockups e imágenes de informe.
- **Scripts de mockups**
  - `generar_mockup_predicciones.py` (gráficas y tabla de evolución de precisión para el informe).
  - `v4/generar_mockups.py`.
- **Carpeta** `v4/` – dashboards, visualizaciones ejecutivas, análisis para presentaciones (a menos que quieras conservar algo concreto).
- **Imágenes de reportes**
  - `reportes/evolucion_precision_grafico.png`
  - `reportes/evolucion_precision_tabla.png`
  - `precision_modelos_mockup.png` (en v4 o raíz).
- **Carpeta** `reportes/` si solo tiene gráficos mockup.
- **v2/** – muchos scripts de prueba/debug/experimentos; se puede excluir todo o dejar solo 1–2 scripts representativos.
- **Version series de Fourier** – experimentos alternativos; excluir si solo quieres el modelo dinámico de máximos.

El archivo **`.gitignore`** en la raíz ya está pensado para ignorar estas rutas y archivos.

---

## Cómo ejecutar solo el modelo útil

1. Tener `DemandaCOES.csv` en la raíz.
2. Instalar dependencias (por ejemplo desde v3):  
   `pip install -r v3/Modelo_XGBoost/requirements.txt`  
   (pandas, numpy, xgboost, scikit-learn, matplotlib).
3. Generar datasets dinámicos (opcional):  
   `python generar_datasets_csv.py`
4. Ejecutar el modelo de máximos:  
   `python modelo_maximos_correcto.py`

Si quieres un único `requirements.txt` en la raíz, se puede crear uno mínimo con pandas, numpy, xgboost, scikit-learn y matplotlib.
