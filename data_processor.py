import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class COESDataProcessor:
    def __init__(self, file_path):
        """
        Inicializa el procesador de datos del COES
        
        Args:
            file_path (str): Ruta al archivo Excel con datos de demanda
        """
        self.file_path = file_path
        self.data = None
        self.processed_data = None
        
    def read_data(self):
        """
        Lee el archivo Excel y muestra información básica sobre los datos
        """
        try:
            # Intentar leer con openpyxl primero
            self.data = pd.read_excel(self.file_path, engine='openpyxl')
        except:
            try:
                # Si falla, intentar con xlrd
                self.data = pd.read_excel(self.file_path, engine='xlrd')
            except Exception as e:
                print(f"Error al leer el archivo: {e}")
                return False
        
        print("=== INFORMACIÓN DEL ARCHIVO ===")
        print(f"Dimensiones del dataset: {self.data.shape}")
        print(f"\nColumnas disponibles:")
        for i, col in enumerate(self.data.columns):
            print(f"{i+1}. {col}")
        
        print(f"\nPrimeras 5 filas:")
        print(self.data.head())
        
        print(f"\nTipos de datos:")
        print(self.data.dtypes)
        
        print(f"\nInformación general:")
        print(self.data.info())
        
        return True
    
    def explore_data(self):
        """
        Explora los datos para entender su estructura
        """
        print("\n=== EXPLORACIÓN DE DATOS ===")
        
        # Verificar valores nulos
        print("\nValores nulos por columna:")
        print(self.data.isnull().sum())
        
        # Estadísticas descriptivas
        print("\nEstadísticas descriptivas:")
        print(self.data.describe())
        
        # Buscar columnas que puedan contener fechas
        date_columns = []
        for col in self.data.columns:
            if any(keyword in col.lower() for keyword in ['fecha', 'date', 'hora', 'time', 'dia', 'day']):
                date_columns.append(col)
        
        if date_columns:
            print(f"\nPosibles columnas de fecha encontradas: {date_columns}")
        
        # Buscar columnas que puedan contener demanda
        demand_columns = []
        for col in self.data.columns:
            if any(keyword in col.lower() for keyword in ['demanda', 'demand', 'energia', 'energy', 'mw', 'potencia']):
                demand_columns.append(col)
        
        if demand_columns:
            print(f"Posibles columnas de demanda encontradas: {demand_columns}")
    
    def format_data(self):
        """
        Formatea los datos para el análisis de demanda mensual
        """
        print("\n=== FORMATEO DE DATOS ===")
        
        # Crear una copia para trabajar
        df = self.data.copy()
        
        # Buscar columnas de fecha y demanda
        date_col = None
        demand_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in ['fecha', 'date', 'hora', 'time']):
                date_col = col
            elif any(keyword in col_lower for keyword in ['demanda', 'demand', 'energia', 'energy', 'mw']):
                demand_col = col
        
        if not date_col:
            print("⚠️  No se encontró columna de fecha. Revisando todas las columnas...")
            # Intentar convertir la primera columna que parezca fecha
            for col in df.columns:
                try:
                    pd.to_datetime(df[col].iloc[0])
                    date_col = col
                    print(f"Columna de fecha identificada: {col}")
                    break
                except:
                    continue
        
        if not demand_col:
            print("⚠️  No se encontró columna de demanda. Revisando columnas numéricas...")
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                demand_col = numeric_cols[0]
                print(f"Columna de demanda identificada: {demand_col}")
        
        if not date_col or not demand_col:
            print("❌ No se pudieron identificar las columnas necesarias")
            return False
        
        # Convertir fecha
        try:
            df['fecha'] = pd.to_datetime(df[date_col])
        except Exception as e:
            print(f"Error al convertir fecha: {e}")
            return False
        
        # Limpiar datos de demanda
        try:
            df['demanda_mw'] = pd.to_numeric(df[demand_col], errors='coerce')
        except Exception as e:
            print(f"Error al convertir demanda: {e}")
            return False
        
        # Eliminar filas con valores nulos
        df_clean = df.dropna(subset=['fecha', 'demanda_mw'])
        
        # Extraer componentes de fecha
        df_clean['año'] = df_clean['fecha'].dt.year
        df_clean['mes'] = df_clean['fecha'].dt.month
        df_clean['dia'] = df_clean['fecha'].dt.day
        df_clean['hora'] = df_clean['fecha'].dt.hour
        df_clean['dia_semana'] = df_clean['fecha'].dt.dayofweek
        
        # Calcular demanda máxima mensual
        demanda_mensual = df_clean.groupby(['año', 'mes']).agg({
            'demanda_mw': ['max', 'min', 'mean', 'std'],
            'fecha': 'count'
        }).reset_index()
        
        demanda_mensual.columns = ['año', 'mes', 'demanda_max', 'demanda_min', 'demanda_media', 'demanda_std', 'registros']
        
        # Crear fecha de referencia (primer día del mes)
        demanda_mensual['fecha_referencia'] = pd.to_datetime(demanda_mensual[['año', 'mes']].assign(day=1))
        
        # Ordenar por fecha
        demanda_mensual = demanda_mensual.sort_values('fecha_referencia')
        
        self.processed_data = {
            'raw_data': df_clean,
            'monthly_data': demanda_mensual
        }
        
        print("✅ Datos formateados exitosamente")
        print(f"Período de datos: {demanda_mensual['fecha_referencia'].min()} a {demanda_mensual['fecha_referencia'].max()}")
        print(f"Total de meses: {len(demanda_mensual)}")
        
        return True
    
    def save_processed_data(self, output_path='datos_procesados.csv'):
        """
        Guarda los datos procesados en formato CSV
        """
        if self.processed_data is not None:
            self.processed_data['monthly_data'].to_csv(output_path, index=False)
            print(f"✅ Datos guardados en: {output_path}")
        else:
            print("❌ No hay datos procesados para guardar")
    
    def plot_data(self):
        """
        Genera gráficos exploratorios de los datos
        """
        if self.processed_data is None:
            print("❌ No hay datos procesados para graficar")
            return
        
        monthly_data = self.processed_data['monthly_data']
        
        # Configurar el estilo de los gráficos
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Evolución temporal de la demanda máxima mensual
        axes[0, 0].plot(monthly_data['fecha_referencia'], monthly_data['demanda_max'], 
                       marker='o', linewidth=2, markersize=4)
        axes[0, 0].set_title('Evolución de la Demanda Máxima Mensual', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Fecha')
        axes[0, 0].set_ylabel('Demanda Máxima (MW)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Boxplot por mes
        monthly_data['mes_nombre'] = monthly_data['mes'].map({
            1: 'Ene', 2: 'Feb', 3: 'Mar', 4: 'Abr', 5: 'May', 6: 'Jun',
            7: 'Jul', 8: 'Ago', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dic'
        })
        
        sns.boxplot(data=monthly_data, x='mes_nombre', y='demanda_max', ax=axes[0, 1])
        axes[0, 1].set_title('Distribución de Demanda Máxima por Mes', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Mes')
        axes[0, 1].set_ylabel('Demanda Máxima (MW)')
        
        # 3. Estadísticas por mes
        stats_by_month = monthly_data.groupby('mes_nombre').agg({
            'demanda_max': ['mean', 'std', 'min', 'max']
        }).round(2)
        
        axes[1, 0].text(0.1, 0.9, 'Estadísticas por Mes:', fontsize=12, fontweight='bold', 
                       transform=axes[1, 0].transAxes)
        y_pos = 0.8
        for mes in ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']:
            if mes in stats_by_month.index:
                stats = stats_by_month.loc[mes]
                text = f"{mes}: Max={stats[('demanda_max', 'max')]:.0f}, " \
                       f"Prom={stats[('demanda_max', 'mean')]:.0f}, " \
                       f"Min={stats[('demanda_max', 'min')]:.0f}"
                axes[1, 0].text(0.1, y_pos, text, fontsize=10, transform=axes[1, 0].transAxes)
                y_pos -= 0.05
        
        axes[1, 0].set_xlim(0, 1)
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].axis('off')
        
        # 4. Tendencias anuales
        yearly_stats = monthly_data.groupby('año')['demanda_max'].agg(['mean', 'max', 'min']).reset_index()
        axes[1, 1].plot(yearly_stats['año'], yearly_stats['mean'], marker='o', 
                       label='Promedio', linewidth=2)
        axes[1, 1].plot(yearly_stats['año'], yearly_stats['max'], marker='s', 
                       label='Máximo', linewidth=2)
        axes[1, 1].set_title('Tendencias Anuales', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Año')
        axes[1, 1].set_ylabel('Demanda (MW)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('analisis_datos_coes.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Gráficos guardados en: analisis_datos_coes.png")

def main():
    """
    Función principal para procesar los datos del COES
    """
    print("🚀 PROCESADOR DE DATOS COES - DEMANDA MÁXIMA MENSUAL")
    print("=" * 60)
    
    # Inicializar procesador
    processor = COESDataProcessor('DemandaCOES.xlsx.xls')
    
    # Leer datos
    if not processor.read_data():
        print("❌ No se pudieron leer los datos")
        return
    
    # Explorar datos
    processor.explore_data()
    
    # Formatear datos
    if not processor.format_data():
        print("❌ No se pudieron formatear los datos")
        return
    
    # Guardar datos procesados
    processor.save_processed_data()
    
    # Generar gráficos
    processor.plot_data()
    
    print("\n✅ PROCESAMIENTO COMPLETADO")
    print("Los datos están listos para el desarrollo del modelo de predicción")

if __name__ == "__main__":
    main() 