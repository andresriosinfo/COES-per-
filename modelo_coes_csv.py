import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class ModeloCOES:
    def __init__(self):
        self.data = None
        self.scaler = StandardScaler()
        self.model = None
        
    def cargar_datos_csv(self):
        """
        Carga y procesa los datos del archivo CSV de COES
        """
        print("🔄 Cargando datos del archivo CSV...")
        
        try:
            # Leer el archivo CSV
            self.data = pd.read_csv('DemandaCOES.csv')
            print(f"📊 Datos cargados: {len(self.data)} registros")
            print(f"📋 Columnas disponibles: {list(self.data.columns)}")
            
            # Mostrar las primeras filas para entender la estructura
            print("\n📋 Primeras filas del dataset:")
            print(self.data.head())
            
            # Verificar columnas requeridas
            columnas_requeridas = ['FECHA', 'EJECUTADO', 'PROG. DIARIA', 'PROG. SEMANAL']
            columnas_faltantes = [col for col in columnas_requeridas if col not in self.data.columns]
            
            if columnas_faltantes:
                print(f"❌ Columnas faltantes: {columnas_faltantes}")
                return False
            
            # Convertir fecha (formato dd/mm/yyyy HH:MM)
            self.data['FECHA'] = pd.to_datetime(self.data['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
            
            # Convertir columnas numéricas
            self.data['EJECUTADO'] = pd.to_numeric(self.data['EJECUTADO'], errors='coerce')
            self.data['PROG. DIARIA'] = pd.to_numeric(self.data['PROG. DIARIA'], errors='coerce')
            self.data['PROG. SEMANAL'] = pd.to_numeric(self.data['PROG. SEMANAL'], errors='coerce')
            
            # Limpiar datos nulos
            self.data = self.data.dropna(subset=['FECHA', 'EJECUTADO', 'PROG. DIARIA', 'PROG. SEMANAL'])
            
            # Establecer FECHA como índice
            self.data = self.data.set_index('FECHA')
            
            print(f"✅ Datos procesados: {len(self.data)} registros válidos")
            print(f"📅 Rango de fechas: {self.data.index.min()} a {self.data.index.max()}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error al cargar datos: {e}")
            return False
    
    def crear_caracteristicas_avanzadas(self, df):
        """
        Crea características avanzadas para el modelo
        """
        # Características temporales cíclicas
        df['hora_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
        df['hora_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
        df['dia_semana_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        df['dia_semana_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        df['mes_sin'] = np.sin(2 * np.pi * df.index.month / 12)
        df['mes_cos'] = np.cos(2 * np.pi * df.index.month / 12)
        
        # Características de tendencia
        df['tendencia'] = range(len(df))
        df['tendencia_cuadratica'] = df['tendencia'] ** 2
        
        # Características de demanda con diferentes lags
        for lag in [1, 2, 3, 6, 12, 24, 48, 168]:  # 1h, 2h, 3h, 6h, 12h, 1d, 2d, 1sem
            df[f'ejecutado_lag{lag}'] = df['EJECUTADO'].shift(lag)
            df[f'prog_diaria_lag{lag}'] = df['PROG. DIARIA'].shift(lag)
            df[f'prog_semanal_lag{lag}'] = df['PROG. SEMANAL'].shift(lag)
        
        # Diferencias entre valores
        df['diff_ejecutado_prog_diaria'] = df['EJECUTADO'] - df['PROG. DIARIA']
        df['diff_prog_diaria_semanal'] = df['PROG. DIARIA'] - df['PROG. SEMANAL']
        df['diff_ejecutado_prog_semanal'] = df['EJECUTADO'] - df['PROG. SEMANAL']
        
        # Ratios
        df['ratio_ejecutado_prog_diaria'] = df['EJECUTADO'] / df['PROG. DIARIA']
        df['ratio_prog_diaria_semanal'] = df['PROG. DIARIA'] / df['PROG. SEMANAL']
        
        # Estadísticas móviles
        for window in [6, 12, 24, 48, 168]:  # 6h, 12h, 1d, 2d, 1sem
            df[f'ejecutado_media_{window}h'] = df['EJECUTADO'].rolling(window=window).mean()
            df[f'ejecutado_max_{window}h'] = df['EJECUTADO'].rolling(window=window).max()
            df[f'ejecutado_min_{window}h'] = df['EJECUTADO'].rolling(window=window).min()
            df[f'ejecutado_std_{window}h'] = df['EJECUTADO'].rolling(window=window).std()
            df[f'prog_diaria_media_{window}h'] = df['PROG. DIARIA'].rolling(window=window).mean()
            df[f'prog_semanal_media_{window}h'] = df['PROG. SEMANAL'].rolling(window=window).mean()
        
        # Características de volatilidad
        df['volatilidad_ejecutado'] = df['EJECUTADO'].rolling(window=24).std() / df['EJECUTADO'].rolling(window=24).mean()
        df['volatilidad_prog_diaria'] = df['PROG. DIARIA'].rolling(window=24).std() / df['PROG. DIARIA'].rolling(window=24).mean()
        
        # Características de estacionalidad
        df['es_fin_semana'] = (df.index.dayofweek >= 5).astype(int)
        df['es_hora_pico'] = ((df.index.hour >= 18) & (df.index.hour <= 22)).astype(int)
        df['es_hora_valle'] = ((df.index.hour >= 2) & (df.index.hour <= 6)).astype(int)
        
        return df
    
    def preparar_datos_entrenamiento(self, fecha_prediccion):
        """
        Prepara los datos de entrenamiento hasta la fecha de predicción
        """
        # Filtrar datos hasta la fecha de predicción
        datos_entrenamiento = self.data[self.data.index < fecha_prediccion].copy()
        
        if len(datos_entrenamiento) < 1000:
            print(f"   ⚠️  Datos insuficientes para entrenar (solo {len(datos_entrenamiento)} registros)")
            return None, None
        
        # Crear características
        datos_entrenamiento = self.crear_caracteristicas_avanzadas(datos_entrenamiento)
        
        # Eliminar filas con valores nulos
        datos_entrenamiento = datos_entrenamiento.dropna()
        
        if len(datos_entrenamiento) < 500:
            print(f"   ⚠️  Datos insuficientes después de crear características (solo {len(datos_entrenamiento)} registros)")
            return None, None
        
        # Definir características para el modelo
        features = [
            'hora_sin', 'hora_cos', 'dia_semana_sin', 'dia_semana_cos',
            'mes_sin', 'mes_cos', 'tendencia', 'tendencia_cuadratica',
            'ejecutado_lag1', 'ejecutado_lag2', 'ejecutado_lag3', 'ejecutado_lag6',
            'ejecutado_lag12', 'ejecutado_lag24', 'ejecutado_lag48', 'ejecutado_lag168',
            'prog_diaria_lag1', 'prog_diaria_lag2', 'prog_diaria_lag3', 'prog_diaria_lag6',
            'prog_diaria_lag12', 'prog_diaria_lag24', 'prog_diaria_lag48', 'prog_diaria_lag168',
            'prog_semanal_lag1', 'prog_semanal_lag2', 'prog_semanal_lag3', 'prog_semanal_lag6',
            'prog_semanal_lag12', 'prog_semanal_lag24', 'prog_semanal_lag48', 'prog_semanal_lag168',
            'diff_ejecutado_prog_diaria', 'diff_prog_diaria_semanal', 'diff_ejecutado_prog_semanal',
            'ratio_ejecutado_prog_diaria', 'ratio_prog_diaria_semanal',
            'ejecutado_media_6h', 'ejecutado_media_12h', 'ejecutado_media_24h', 'ejecutado_media_48h', 'ejecutado_media_168h',
            'ejecutado_max_6h', 'ejecutado_max_12h', 'ejecutado_max_24h', 'ejecutado_max_48h', 'ejecutado_max_168h',
            'ejecutado_min_6h', 'ejecutado_min_12h', 'ejecutado_min_24h', 'ejecutado_min_48h', 'ejecutado_min_168h',
            'ejecutado_std_6h', 'ejecutado_std_12h', 'ejecutado_std_24h', 'ejecutado_std_48h', 'ejecutado_std_168h',
            'prog_diaria_media_6h', 'prog_diaria_media_12h', 'prog_diaria_media_24h', 'prog_diaria_media_48h', 'prog_diaria_media_168h',
            'prog_semanal_media_6h', 'prog_semanal_media_12h', 'prog_semanal_media_24h', 'prog_semanal_media_48h', 'prog_semanal_media_168h',
            'volatilidad_ejecutado', 'volatilidad_prog_diaria',
            'es_fin_semana', 'es_hora_pico', 'es_hora_valle',
            'PROG. DIARIA', 'PROG. SEMANAL'
        ]
        
        # Verificar características disponibles
        features_disponibles = [f for f in features if f in datos_entrenamiento.columns]
        print(f"   🔧 Características disponibles: {len(features_disponibles)} de {len(features)}")
        
        X = datos_entrenamiento[features_disponibles]
        y = datos_entrenamiento['EJECUTADO']
        
        return X, y, features_disponibles
    
    def entrenar_modelo(self, X, y):
        """
        Entrena el modelo Random Forest
        """
        # Configuración optimizada del modelo
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X, y)
        print(f"   ✅ Modelo entrenado con {len(X)} registros")
        
        return self.model
    
    def predecir_julio_2025(self, fecha_prediccion, features_disponibles):
        """
        Predice cuándo se alcanzará el máximo de julio 2025 usando el modelo entrenado
        """
        # Crear DataFrame para julio 2025 (intervalos de 30 minutos)
        julio_2025 = pd.date_range(
            start='2025-07-01 00:00:00',
            end='2025-07-31 23:30:00',
            freq='30min'
        )
        
        df_julio = pd.DataFrame(index=julio_2025)
        
        # Obtener programación promedio histórica para julio
        julio_historico = self.data[self.data.index.month == 7].copy()
        if len(julio_historico) == 0:
            julio_historico = self.data.copy()
        
        # Calcular promedios por hora
        prog_diaria_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. DIARIA'].mean()
        prog_semanal_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. SEMANAL'].mean()
        
        # Asignar programación a julio 2025
        df_julio['PROG. DIARIA'] = df_julio.index.hour.map(prog_diaria_promedio)
        df_julio['PROG. SEMANAL'] = df_julio.index.hour.map(prog_semanal_promedio)
        
        # Agregar columna EJECUTADO con valores temporales (será reemplazada por predicciones)
        df_julio['EJECUTADO'] = df_julio['PROG. DIARIA']
        
        # Crear características para predicción
        df_julio = self.crear_caracteristicas_avanzadas(df_julio)
        
        # Rellenar valores nulos con promedios
        for col in df_julio.columns:
            if col.startswith('ejecutado_') or col.startswith('prog_diaria_') or col.startswith('prog_semanal_'):
                if 'lag' in col:
                    df_julio[col] = df_julio[col].fillna(df_julio['PROG. DIARIA'])
                elif 'media' in col or 'max' in col or 'min' in col:
                    df_julio[col] = df_julio[col].fillna(df_julio['PROG. DIARIA'])
                elif 'std' in col:
                    df_julio[col] = df_julio[col].fillna(0)
        
        # Usar solo las características disponibles
        X_pred = df_julio[features_disponibles].fillna(0)
        
        # Hacer predicciones
        predicciones_julio = self.model.predict(X_pred)
        
        # Encontrar el máximo y su fecha/hora
        max_valor = np.max(predicciones_julio)
        idx_max = np.argmax(predicciones_julio)
        fecha_max = df_julio.index[idx_max]
        
        return max_valor, fecha_max, df_julio
    
    def ejecutar_predicciones_dinamicas(self):
        """
        Ejecuta predicciones dinámicas para julio 2025
        """
        print("\n🚀 INICIANDO PREDICCIONES DINÁMICAS PARA JULIO 2025")
        print("=" * 60)
        
        # Definir fechas de predicción (cada día desde junio hasta julio)
        fechas_prediccion = pd.date_range(
            start='2025-06-01',
            end='2025-07-31',
            freq='D'
        )
        
        predicciones = []
        
        for i, fecha_pred in enumerate(fechas_prediccion):
            print(f"\n📅 Predicción {i+1}/{len(fechas_prediccion)} - {fecha_pred.strftime('%Y-%m-%d')}")
            
            # Preparar datos de entrenamiento
            X, y, features_disponibles = self.preparar_datos_entrenamiento(fecha_pred)
            
            if X is None:
                print(f"   ⚠️  Saltando predicción - datos insuficientes")
                continue
            
            try:
                # Entrenar modelo
                model = self.entrenar_modelo(X, y)
                
                # Predecir máximo de julio
                max_julio, fecha_max, df_julio = self.predecir_julio_2025(fecha_pred, features_disponibles)
                
                # Guardar predicción
                predicciones.append({
                    'fecha_prediccion': fecha_pred,
                    'max_julio_predicho': max_julio,
                    'fecha_max_julio_predicha': fecha_max,
                    'datos_entrenamiento': len(X),
                    'caracteristicas': len(features_disponibles)
                })
                
                print(f"   ✅ Máximo julio 2025 predicho: {max_julio:.2f} MW")
                print(f"   📅 Fecha del máximo: {fecha_max.strftime('%Y-%m-%d %H:%M')}")
                print(f"   📊 Datos de entrenamiento: {len(X)} registros")
                
            except Exception as e:
                print(f"   ❌ Error en predicción: {e}")
                continue
        
        print(f"\n✅ Predicciones completadas: {len(predicciones)} predicciones exitosas")
        return predicciones
    
    def analizar_predicciones(self, predicciones):
        """
        Analiza y guarda las predicciones
        """
        if not predicciones:
            print("❌ No hay predicciones para analizar")
            return
        
        print("\n📊 ANÁLISIS DE EVOLUCIÓN DE PREDICCIONES")
        print("=" * 50)
        
        df_pred = pd.DataFrame(predicciones)
        
        # Estadísticas básicas del valor máximo
        print(f"📈 Rango de valores máximos: {df_pred['max_julio_predicho'].min():.2f} - {df_pred['max_julio_predicho'].max():.2f} MW")
        print(f"📊 Promedio de valores máximos: {df_pred['max_julio_predicho'].mean():.2f} MW")
        print(f"📏 Desviación estándar: {df_pred['max_julio_predicho'].std():.2f} MW")
        
        # Análisis de fechas del máximo
        print(f"\n📅 Análisis de fechas del máximo:")
        print(f"   Fecha más temprana predicha: {df_pred['fecha_max_julio_predicha'].min().strftime('%Y-%m-%d %H:%M')}")
        print(f"   Fecha más tardía predicha: {df_pred['fecha_max_julio_predicha'].max().strftime('%Y-%m-%d %H:%M')}")
        
        # Frecuencia de días predichos
        df_pred['dia_max'] = df_pred['fecha_max_julio_predicha'].dt.day
        dia_mas_frecuente = df_pred['dia_max'].mode().iloc[0] if len(df_pred['dia_max'].mode()) > 0 else df_pred['dia_max'].median()
        print(f"   Día más frecuente predicho: {int(dia_mas_frecuente)} de julio")
        
        # Frecuencia de horas predichas
        df_pred['hora_max'] = df_pred['fecha_max_julio_predicha'].dt.hour
        hora_mas_frecuente = df_pred['hora_max'].mode().iloc[0] if len(df_pred['hora_max'].mode()) > 0 else df_pred['hora_max'].median()
        print(f"   Hora más frecuente predicha: {int(hora_mas_frecuente)}:00")
        
        # Evolución temporal
        print(f"\n🔄 Evolución temporal:")
        print(f"   Primera predicción ({df_pred['fecha_prediccion'].min().strftime('%Y-%m-%d')}):")
        print(f"     - Valor máximo: {df_pred.iloc[0]['max_julio_predicho']:.2f} MW")
        print(f"     - Fecha del máximo: {df_pred.iloc[0]['fecha_max_julio_predicha'].strftime('%Y-%m-%d %H:%M')}")
        print(f"   Última predicción ({df_pred['fecha_prediccion'].max().strftime('%Y-%m-%d')}):")
        print(f"     - Valor máximo: {df_pred.iloc[-1]['max_julio_predicho']:.2f} MW")
        print(f"     - Fecha del máximo: {df_pred.iloc[-1]['fecha_max_julio_predicha'].strftime('%Y-%m-%d %H:%M')}")
        
        # Guardar predicciones
        df_pred.to_csv('predicciones_dinamicas_julio_2025.csv', index=False)
        print(f"\n💾 Predicciones guardadas en: predicciones_dinamicas_julio_2025.csv")
        
        return df_pred
    
    def graficar_evolucion(self, df_pred):
        """
        Genera gráficos de evolución de predicciones
        """
        print("\n📈 Generando gráficos...")
        
        # Configurar estilo
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Evolución de valores máximos predichos
        axes[0, 0].plot(df_pred['fecha_prediccion'], df_pred['max_julio_predicho'], 
                       marker='o', linewidth=2, markersize=4, color='#2E86AB')
        axes[0, 0].set_title('Evolución de Valores Máximos Predichos - Julio 2025', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Fecha de Predicción')
        axes[0, 0].set_ylabel('Valor Máximo Predicho (MW)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Evolución de fechas del máximo predicho
        axes[0, 1].plot(df_pred['fecha_prediccion'], df_pred['fecha_max_julio_predicha'], 
                       marker='o', linewidth=2, markersize=4, color='#A23B72')
        axes[0, 1].set_title('Evolución de Fechas del Máximo Predicho - Julio 2025', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Fecha de Predicción')
        axes[0, 1].set_ylabel('Fecha del Máximo Predicho')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Distribución de días del máximo
        df_pred['dia_max'] = df_pred['fecha_max_julio_predicha'].dt.day
        axes[1, 0].hist(df_pred['dia_max'], bins=range(1, 32, 2), alpha=0.7, color='#F18F01', edgecolor='black')
        axes[1, 0].axvline(df_pred['dia_max'].median(), color='red', linestyle='--', linewidth=2,
                          label=f'Mediana: día {int(df_pred["dia_max"].median())}')
        axes[1, 0].set_title('Distribución de Días del Máximo Predicho', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Día de Julio')
        axes[1, 0].set_ylabel('Frecuencia')
        axes[1, 0].legend()
        
        # 4. Distribución de horas del máximo
        df_pred['hora_max'] = df_pred['fecha_max_julio_predicha'].dt.hour
        axes[1, 1].hist(df_pred['hora_max'], bins=range(0, 25, 2), alpha=0.7, color='#C73E1D', edgecolor='black')
        axes[1, 1].axvline(df_pred['hora_max'].median(), color='red', linestyle='--', linewidth=2,
                          label=f'Mediana: {int(df_pred["hora_max"].median())}:00')
        axes[1, 1].set_title('Distribución de Horas del Máximo Predicho', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Hora del Día')
        axes[1, 1].set_ylabel('Frecuencia')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('evolucion_predicciones_julio_2025.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Gráficos guardados en: evolucion_predicciones_julio_2025.png")

def main():
    """
    Función principal
    """
    print("🚀 MODELO DE PREDICCIÓN DINÁMICA COES - CSV")
    print("=" * 60)
    
    # Crear instancia del modelo
    modelo = ModeloCOES()
    
    # Cargar datos
    if not modelo.cargar_datos_csv():
        return
    
    # Ejecutar predicciones dinámicas
    predicciones = modelo.ejecutar_predicciones_dinamicas()
    
    # Analizar predicciones
    df_pred = modelo.analizar_predicciones(predicciones)
    
    # Generar gráficos
    modelo.graficar_evolucion(df_pred)
    
    print("\n✅ ANÁLISIS COMPLETADO")
    print("📁 Archivos generados:")
    print("  - predicciones_dinamicas_julio_2025.csv: Predicciones día a día")
    print("  - evolucion_predicciones_julio_2025.png: Gráficos de evolución")

if __name__ == "__main__":
    main() 