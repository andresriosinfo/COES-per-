import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class ModeloPrediccionDinamicaV2:
    def __init__(self, file_path):
        """
        Inicializa el modelo de predicción dinámica para COES (versión mejorada)
        
        Args:
            file_path (str): Ruta al archivo Excel con datos de demanda
        """
        self.file_path = file_path
        self.data = None
        self.processed_data = None
        self.predictions = []
        
    def load_and_process_data(self):
        """
        Carga y procesa los datos del archivo COES con mejor manejo de errores
        """
        print("🔄 Cargando y procesando datos...")
        
        try:
            # Leer el archivo con openpyxl
            df_raw = pd.read_excel(self.file_path, engine='openpyxl', header=None)
            
            # Buscar la fila que contiene los encabezados reales
            header_row = None
            for i in range(min(10, len(df_raw))):
                row_values = df_raw.iloc[i].astype(str)
                if 'FECHA' in row_values.values and 'EJECUTADO' in row_values.values:
                    header_row = i
                    break
            
            if header_row is not None:
                # Leer el archivo con los encabezados correctos
                self.data = pd.read_excel(self.file_path, engine='openpyxl', header=header_row)
                self.data.columns = self.data.columns.str.strip()
                
                print(f"📊 Datos cargados: {len(self.data)} registros")
                print(f"📋 Columnas: {list(self.data.columns)}")
                
                # Mostrar algunas fechas para debug
                print(f"🔍 Ejemplos de fechas:")
                print(self.data['FECHA'].head())
                
                # Convertir fecha con múltiples intentos
                try:
                    # Intentar formato dd/mm/yyyy
                    self.data['fecha'] = pd.to_datetime(self.data['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
                    print("✅ Fechas convertidas con formato dd/mm/yyyy")
                except:
                    try:
                        # Intentar formato mm/dd/yyyy
                        self.data['fecha'] = pd.to_datetime(self.data['FECHA'], format='%m/%d/%Y %H:%M')
                        print("✅ Fechas convertidas con formato mm/dd/yyyy")
                    except:
                        try:
                            # Intentar formato mixto
                            self.data['fecha'] = pd.to_datetime(self.data['FECHA'], dayfirst=True)
                            print("✅ Fechas convertidas con formato mixto")
                        except Exception as e:
                            print(f"❌ Error al convertir fechas: {e}")
                            return False
                
                # Convertir columnas numéricas
                self.data['ejecutado'] = pd.to_numeric(self.data['EJECUTADO'], errors='coerce')
                self.data['prog_diaria'] = pd.to_numeric(self.data['PROG. DIARIA'], errors='coerce')
                self.data['prog_semanal'] = pd.to_numeric(self.data['PROG. SEMANAL'], errors='coerce')
                
                # Limpiar datos
                self.data = self.data.dropna(subset=['fecha', 'ejecutado', 'prog_diaria', 'prog_semanal'])
                
                # Extraer componentes de fecha
                self.data['año'] = self.data['fecha'].dt.year
                self.data['mes'] = self.data['fecha'].dt.month
                self.data['dia'] = self.data['fecha'].dt.day
                self.data['hora'] = self.data['fecha'].dt.hour
                self.data['dia_semana'] = self.data['fecha'].dt.dayofweek
                
                print(f"✅ Datos procesados: {len(self.data)} registros")
                print(f"📅 Período: {self.data['fecha'].min()} a {self.data['fecha'].max()}")
                
                return True
            else:
                print("❌ No se encontraron encabezados válidos")
                return False
                
        except Exception as e:
            print(f"❌ Error al cargar datos: {e}")
            return False
    
    def create_features(self, df):
        """
        Crea características para el modelo de predicción
        """
        # Características temporales
        df['hora_sin'] = np.sin(2 * np.pi * df['hora'] / 24)
        df['hora_cos'] = np.cos(2 * np.pi * df['hora'] / 24)
        df['dia_semana_sin'] = np.sin(2 * np.pi * df['dia_semana'] / 7)
        df['dia_semana_cos'] = np.cos(2 * np.pi * df['dia_semana'] / 7)
        df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
        df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)
        
        # Características de tendencia
        df['tendencia'] = range(len(df))
        
        # Características de demanda
        df['ejecutado_lag1'] = df['ejecutado'].shift(1)
        df['ejecutado_lag24'] = df['ejecutado'].shift(24)  # Mismo día anterior
        df['ejecutado_lag168'] = df['ejecutado'].shift(168)  # Misma semana anterior
        
        # Características de programación
        df['prog_diaria_lag1'] = df['prog_diaria'].shift(1)
        df['prog_semanal_lag1'] = df['prog_semanal'].shift(1)
        
        # Diferencias
        df['diff_ejecutado_prog_diaria'] = df['ejecutado'] - df['prog_diaria']
        df['diff_prog_diaria_semanal'] = df['prog_diaria'] - df['prog_semanal']
        
        # Estadísticas móviles
        df['ejecutado_media_24h'] = df['ejecutado'].rolling(window=24).mean()
        df['ejecutado_max_24h'] = df['ejecutado'].rolling(window=24).max()
        df['ejecutado_std_24h'] = df['ejecutado'].rolling(window=24).std()
        
        return df
    
    def prepare_training_data(self, fecha_prediccion):
        """
        Prepara los datos de entrenamiento hasta la fecha de predicción
        """
        # Filtrar datos hasta la fecha de predicción
        datos_entrenamiento = self.data[self.data['fecha'] < fecha_prediccion].copy()
        
        if len(datos_entrenamiento) == 0:
            return None, None
        
        # Crear características
        datos_entrenamiento = self.create_features(datos_entrenamiento)
        
        # Eliminar filas con valores nulos
        datos_entrenamiento = datos_entrenamiento.dropna()
        
        # Definir características para el modelo
        features = [
            'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
            'mes_sin', 'mes_cos', 'tendencia', 'ejecutado_lag1', 'ejecutado_lag24',
            'ejecutado_lag168', 'prog_diaria_lag1', 'prog_semanal_lag1',
            'diff_ejecutado_prog_diaria', 'diff_prog_diaria_semanal',
            'ejecutado_media_24h', 'ejecutado_max_24h', 'ejecutado_std_24h',
            'prog_diaria', 'prog_semanal'
        ]
        
        X = datos_entrenamiento[features]
        y = datos_entrenamiento['ejecutado']
        
        return X, y
    
    def train_model(self, X, y):
        """
        Entrena el modelo Random Forest
        """
        model = RandomForestRegressor(
            n_estimators=50,  # Reducido para mayor velocidad
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X, y)
        return model
    
    def predict_july_2025_max(self, fecha_prediccion, model):
        """
        Predice el máximo de julio 2025 usando el modelo entrenado
        """
        # Crear datos de julio 2025 para predicción
        julio_2025 = pd.date_range(
            start='2025-07-01 00:30:00',
            end='2025-07-31 23:30:00',
            freq='30min'
        )
        
        # Crear DataFrame para julio 2025
        df_julio = pd.DataFrame({'fecha': julio_2025})
        df_julio['año'] = df_julio['fecha'].dt.year
        df_julio['mes'] = df_julio['fecha'].dt.month
        df_julio['dia'] = df_julio['fecha'].dt.day
        df_julio['hora'] = df_julio['fecha'].dt.hour
        df_julio['dia_semana'] = df_julio['fecha'].dt.dayofweek
        
        # Obtener programación disponible para julio 2025
        # Usar datos históricos de julio de años anteriores como proxy
        julio_historico = self.data[
            (self.data['mes'] == 7) & 
            (self.data['año'] < 2025)
        ].copy()
        
        if len(julio_historico) == 0:
            # Si no hay datos históricos de julio, usar todos los datos
            julio_historico = self.data.copy()
        
        # Calcular promedios de programación por hora del día
        prog_diaria_promedio = julio_historico.groupby('hora')['prog_diaria'].mean()
        prog_semanal_promedio = julio_historico.groupby('hora')['prog_semanal'].mean()
        
        # Asignar programación promedio a julio 2025
        df_julio['prog_diaria'] = df_julio['hora'].map(prog_diaria_promedio)
        df_julio['prog_semanal'] = df_julio['hora'].map(prog_semanal_promedio)
        
        # Crear características para predicción
        df_julio = self.create_features(df_julio)
        
        # Obtener características del modelo
        features = [
            'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
            'mes_sin', 'mes_cos', 'tendencia', 'ejecutado_lag1', 'ejecutado_lag24',
            'ejecutado_lag168', 'prog_diaria_lag1', 'prog_semanal_lag1',
            'diff_ejecutado_prog_diaria', 'diff_prog_diaria_semanal',
            'ejecutado_media_24h', 'ejecutado_max_24h', 'ejecutado_std_24h',
            'prog_diaria', 'prog_semanal'
        ]
        
        # Para las características que requieren datos históricos, usar valores promedio
        df_julio['ejecutado_lag1'] = df_julio['ejecutado_lag1'].fillna(df_julio['prog_diaria'])
        df_julio['ejecutado_lag24'] = df_julio['ejecutado_lag24'].fillna(df_julio['prog_diaria'])
        df_julio['ejecutado_lag168'] = df_julio['ejecutado_lag168'].fillna(df_julio['prog_diaria'])
        df_julio['prog_diaria_lag1'] = df_julio['prog_diaria_lag1'].fillna(df_julio['prog_diaria'])
        df_julio['prog_semanal_lag1'] = df_julio['prog_semanal_lag1'].fillna(df_julio['prog_semanal'])
        df_julio['ejecutado_media_24h'] = df_julio['ejecutado_media_24h'].fillna(df_julio['prog_diaria'])
        df_julio['ejecutado_max_24h'] = df_julio['ejecutado_max_24h'].fillna(df_julio['prog_diaria'])
        df_julio['ejecutado_std_24h'] = df_julio['ejecutado_std_24h'].fillna(0)
        
        X_pred = df_julio[features].fillna(0)
        
        # Hacer predicciones
        predicciones = model.predict(X_pred)
        df_julio['prediccion'] = predicciones
        
        # Calcular máximo de julio
        max_julio = df_julio['prediccion'].max()
        
        return max_julio, df_julio
    
    def run_dynamic_predictions(self):
        """
        Ejecuta predicciones dinámicas para julio 2025 (versión simplificada)
        """
        print("\n🚀 INICIANDO PREDICCIONES DINÁMICAS PARA JULIO 2025")
        print("=" * 60)
        
        # Definir fechas de predicción (cada 3 días para mayor velocidad)
        fechas_prediccion = pd.date_range(
            start='2025-06-01',
            end='2025-07-31',
            freq='3D'  # Cada 3 días en lugar de cada día
        )
        
        self.predictions = []
        
        for i, fecha_pred in enumerate(fechas_prediccion):
            print(f"\n📅 Predicción {i+1}/{len(fechas_prediccion)} - {fecha_pred.strftime('%Y-%m-%d')}")
            
            # Preparar datos de entrenamiento
            X, y = self.prepare_training_data(fecha_pred)
            
            if X is None or len(X) < 500:  # Reducido el mínimo de datos
                print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(X) if X is not None else 0} registros)")
                continue
            
            try:
                # Entrenar modelo
                model = self.train_model(X, y)
                
                # Predecir máximo de julio
                max_julio, df_julio = self.predict_july_2025_max(fecha_pred, model)
                
                # Guardar predicción
                self.predictions.append({
                    'fecha_prediccion': fecha_pred,
                    'max_julio_predicho': max_julio,
                    'datos_entrenamiento': len(X)
                })
                
                print(f"   ✅ Máximo julio 2025 predicho: {max_julio:.2f} MW")
                print(f"   📊 Datos de entrenamiento: {len(X)} registros")
                
            except Exception as e:
                print(f"   ❌ Error en predicción: {e}")
                continue
        
        print(f"\n✅ Predicciones completadas: {len(self.predictions)} predicciones exitosas")
    
    def analyze_predictions(self):
        """
        Analiza la evolución de las predicciones
        """
        if not self.predictions:
            print("❌ No hay predicciones para analizar")
            return None
        
        print("\n📊 ANÁLISIS DE EVOLUCIÓN DE PREDICCIONES")
        print("=" * 50)
        
        # Crear DataFrame de predicciones
        df_pred = pd.DataFrame(self.predictions)
        
        # Estadísticas básicas
        print(f"📈 Rango de predicciones: {df_pred['max_julio_predicho'].min():.2f} - {df_pred['max_julio_predicho'].max():.2f} MW")
        print(f"📊 Promedio de predicciones: {df_pred['max_julio_predicho'].mean():.2f} MW")
        print(f"📏 Desviación estándar: {df_pred['max_julio_predicho'].std():.2f} MW")
        
        # Evolución temporal
        print(f"\n🔄 Evolución temporal:")
        print(f"   Primera predicción ({df_pred['fecha_prediccion'].min().strftime('%Y-%m-%d')}): {df_pred.iloc[0]['max_julio_predicho']:.2f} MW")
        print(f"   Última predicción ({df_pred['fecha_prediccion'].max().strftime('%Y-%m-%d')}): {df_pred.iloc[-1]['max_julio_predicho']:.2f} MW")
        print(f"   Diferencia: {df_pred.iloc[-1]['max_julio_predicho'] - df_pred.iloc[0]['max_julio_predicho']:.2f} MW")
        
        # Guardar predicciones
        df_pred.to_csv('predicciones_dinamicas_julio_2025.csv', index=False)
        print(f"\n💾 Predicciones guardadas en: predicciones_dinamicas_julio_2025.csv")
        
        return df_pred
    
    def plot_predictions_evolution(self):
        """
        Genera gráficos de la evolución de las predicciones
        """
        if not self.predictions:
            print("❌ No hay predicciones para graficar")
            return
        
        df_pred = pd.DataFrame(self.predictions)
        
        # Configurar el estilo
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Evolución de predicciones
        axes[0, 0].plot(df_pred['fecha_prediccion'], df_pred['max_julio_predicho'], 
                       marker='o', linewidth=2, markersize=4, color='#2E86AB')
        axes[0, 0].set_title('Evolución de Predicciones - Máximo Julio 2025', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Fecha de Predicción')
        axes[0, 0].set_ylabel('Máximo Predicho (MW)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Distribución de predicciones
        axes[0, 1].hist(df_pred['max_julio_predicho'], bins=10, alpha=0.7, color='#A23B72')
        axes[0, 1].axvline(df_pred['max_julio_predicho'].mean(), color='red', linestyle='--', 
                          label=f'Promedio: {df_pred["max_julio_predicho"].mean():.0f} MW')
        axes[0, 1].set_title('Distribución de Predicciones', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Máximo Predicho (MW)')
        axes[0, 1].set_ylabel('Frecuencia')
        axes[0, 1].legend()
        
        # 3. Datos de entrenamiento vs predicción
        axes[1, 0].scatter(df_pred['datos_entrenamiento'], df_pred['max_julio_predicho'], 
                          alpha=0.6, color='#F18F01')
        axes[1, 0].set_title('Datos de Entrenamiento vs Predicción', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Registros de Entrenamiento')
        axes[1, 0].set_ylabel('Máximo Predicho (MW)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Cambio en predicciones
        df_pred['cambio_prediccion'] = df_pred['max_julio_predicho'].diff()
        axes[1, 1].plot(df_pred['fecha_prediccion'][1:], df_pred['cambio_prediccion'][1:], 
                       marker='o', linewidth=2, markersize=4, color='#C73E1D')
        axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[1, 1].set_title('Cambio en Predicciones', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Fecha de Predicción')
        axes[1, 1].set_ylabel('Cambio en Predicción (MW)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('evolucion_predicciones_julio_2025.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Gráficos guardados en: evolucion_predicciones_julio_2025.png")

def main():
    """
    Función principal para ejecutar el modelo dinámico
    """
    print("🚀 MODELO DE PREDICCIÓN DINÁMICA V2 - COES PERÚ")
    print("=" * 60)
    
    # Inicializar modelo
    modelo = ModeloPrediccionDinamicaV2('DemandaCOES.xlsx.xls')
    
    # Cargar datos
    if not modelo.load_and_process_data():
        print("❌ No se pudieron cargar los datos")
        return
    
    # Ejecutar predicciones dinámicas
    modelo.run_dynamic_predictions()
    
    # Analizar resultados
    df_pred = modelo.analyze_predictions()
    
    if df_pred is not None:
        # Generar gráficos
        modelo.plot_predictions_evolution()
        
        print("\n✅ ANÁLISIS COMPLETADO")
        print("📁 Archivos generados:")
        print("  - predicciones_dinamicas_julio_2025.csv: Predicciones día a día")
        print("  - evolucion_predicciones_julio_2025.png: Gráficos de evolución")
    else:
        print("\n❌ No se pudieron generar predicciones")

if __name__ == "__main__":
    main() 