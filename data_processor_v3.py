import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class COESDataProcessorV3:
    def __init__(self, file_path):
        """
        Inicializa el procesador de datos del COES (versión final)
        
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
            # Intentar diferentes métodos de lectura
            engines_to_try = ['openpyxl', 'xlrd']
            
            for engine in engines_to_try:
                try:
                    print(f"Intentando leer con engine: {engine}")
                    
                    # Leer el archivo sin encabezados primero para ver la estructura
                    df_raw = pd.read_excel(self.file_path, engine=engine, header=None)
                    
                    print("=== ESTRUCTURA DEL ARCHIVO ===")
                    print(f"Dimensiones del dataset: {df_raw.shape}")
                    print(f"\nPrimeras 10 filas:")
                    print(df_raw.head(10))
                    
                    # Buscar la fila que contiene los encabezados reales
                    header_row = None
                    for i in range(min(10, len(df_raw))):
                        row_values = df_raw.iloc[i].astype(str)
                        if 'FECHA' in row_values.values and 'EJECUTADO' in row_values.values:
                            header_row = i
                            break
                    
                    if header_row is not None:
                        print(f"\nEncabezados encontrados en la fila {header_row + 1}")
                        print(f"Encabezados: {df_raw.iloc[header_row].tolist()}")
                        
                        # Leer el archivo con los encabezados correctos
                        self.data = pd.read_excel(self.file_path, engine=engine, header=header_row)
                        
                        # Limpiar nombres de columnas
                        self.data.columns = self.data.columns.str.strip()
                        
                        print(f"\n=== DATOS PROCESADOS ===")
                        print(f"Dimensiones finales: {self.data.shape}")
                        print(f"Columnas: {list(self.data.columns)}")
                        print(f"\nPrimeras 5 filas:")
                        print(self.data.head())
                        
                        return True
                    else:
                        print(f"No se encontraron encabezados válidos con {engine}")
                        continue
                        
                except Exception as e:
                    print(f"Error con engine {engine}: {e}")
                    continue
            
            print("❌ No se pudo leer el archivo con ningún engine")
            return False
                
        except Exception as e:
            print(f"Error general al leer el archivo: {e}")
            return False
    
    def explore_data(self):
        """
        Explora los datos para entender su estructura
        """
        if self.data is None:
            print("❌ No hay datos para explorar")
            return
            
        print("\n=== EXPLORACIÓN DE DATOS ===")
        
        # Verificar valores nulos
        print("\nValores nulos por columna:")
        print(self.data.isnull().sum())
        
        # Mostrar tipos de datos
        print(f"\nTipos de datos:")
        print(self.data.dtypes)
        
        # Estadísticas descriptivas
        print(f"\nEstadísticas descriptivas:")
        print(self.data.describe())
        
        # Buscar columnas que puedan contener fechas
        date_columns = []
        for col in self.data.columns:
            if any(keyword in col.lower() for keyword in ['fecha', 'date', 'hora', 'time', 'dia', 'day']):
                date_columns.append(col)
        
        if date_columns:
            print(f"\nColumnas de fecha encontradas: {date_columns}")
        
        # Buscar columnas que puedan contener demanda
        demand_columns = []
        for col in self.data.columns:
            if any(keyword in col.lower() for keyword in ['ejecutado', 'demanda', 'demand', 'energia', 'energy', 'mw', 'potencia']):
                demand_columns.append(col)
        
        if demand_columns:
            print(f"Columnas de demanda encontradas: {demand_columns}")
    
    def format_data(self):
        """
        Formatea los datos para el análisis de demanda mensual
        """
        if self.data is None:
            print("❌ No hay datos para formatear")
            return False
            
        print("\n=== FORMATEO DE DATOS ===")
        
        # Crear una copia para trabajar
        df = self.data.copy()
        
        # Identificar columnas de fecha y demanda
        date_col = None
        demand_col = None
        
        # Buscar columna de fecha
        for col in df.columns:
            if 'fecha' in col.lower():
                date_col = col
                break
        
        # Buscar columna de demanda (EJECUTADO)
        for col in df.columns:
            if 'ejecutado' in col.lower():
                demand_col = col
                break
        
        if not date_col:
            print("❌ No se encontró columna de fecha")
            return False
        
        if not demand_col:
            print("❌ No se encontró columna de demanda")
            return False
        
        print(f"Columna de fecha: {date_col}")
        print(f"Columna de demanda: {demand_col}")
        
        # Convertir fecha
        try:
            df['fecha'] = pd.to_datetime(df[date_col], errors='coerce')
            print(f"Fechas convertidas. Rango: {df['fecha'].min()} a {df['fecha'].max()}")
        except Exception as e:
            print(f"Error al convertir fecha: {e}")
            return False
        
        # Limpiar datos de demanda
        try:
            df['demanda_mw'] = pd.to_numeric(df[demand_col], errors='coerce')
            print(f"Demanda convertida. Rango: {df['demanda_mw'].min():.2f} a {df['demanda_mw'].max():.2f} MW")
        except Exception as e:
            print(f"Error al convertir demanda: {e}")
            return False
        
        # Eliminar filas con valores nulos
        df_clean = df.dropna(subset=['fecha', 'demanda_mw'])
        print(f"Datos limpios: {len(df_clean)} registros de {len(df)} originales")
        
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
        demanda_mensual['fecha_referencia'] = pd.to_datetime(demanda_mensual['año'].astype(str) + '-' + 
                                                            demanda_mensual['mes'].astype(str).str.zfill(2) + '-01')
        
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
            
            # También guardar datos detallados
            detailed_path = 'datos_detallados.csv'
            self.processed_data['raw_data'][['fecha', 'demanda_mw', 'año', 'mes', 'dia', 'hora']].to_csv(detailed_path, index=False)
            print(f"✅ Datos detallados guardados en: {detailed_path}")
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
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Evolución temporal de la demanda máxima mensual
        axes[0, 0].plot(monthly_data['fecha_referencia'], monthly_data['demanda_max'], 
                       marker='o', linewidth=2, markersize=4, color='#2E86AB')
        axes[0, 0].set_title('Evolución de la Demanda Máxima Mensual', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Fecha')
        axes[0, 0].set_ylabel('Demanda Máxima (MW)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Boxplot por mes
        monthly_data['mes_nombre'] = monthly_data['mes'].map({
            1: 'Ene', 2: 'Feb', 3: 'Mar', 4: 'Abr', 5: 'May', 6: 'Jun',
            7: 'Jul', 8: 'Ago', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dic'
        })
        
        sns.boxplot(data=monthly_data, x='mes_nombre', y='demanda_max', ax=axes[0, 1], color='#A23B72')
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
                       label='Promedio', linewidth=2, color='#F18F01')
        axes[1, 1].plot(yearly_stats['año'], yearly_stats['max'], marker='s', 
                       label='Máximo', linewidth=2, color='#C73E1D')
        axes[1, 1].set_title('Tendencias Anuales', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Año')
        axes[1, 1].set_ylabel('Demanda (MW)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('analisis_datos_coes.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Gráficos guardados en: analisis_datos_coes.png")
    
    def show_summary(self):
        """
        Muestra un resumen de los datos procesados
        """
        if self.processed_data is None:
            print("❌ No hay datos procesados para mostrar")
            return
        
        monthly_data = self.processed_data['monthly_data']
        
        print("\n=== RESUMEN DE DATOS PROCESADOS ===")
        print(f"📊 Total de meses analizados: {len(monthly_data)}")
        print(f"📅 Período: {monthly_data['fecha_referencia'].min().strftime('%B %Y')} a {monthly_data['fecha_referencia'].max().strftime('%B %Y')}")
        print(f"⚡ Demanda máxima histórica: {monthly_data['demanda_max'].max():.2f} MW")
        print(f"⚡ Demanda mínima histórica: {monthly_data['demanda_max'].min():.2f} MW")
        print(f"⚡ Demanda promedio: {monthly_data['demanda_max'].mean():.2f} MW")
        
        # Mostrar los meses con mayor y menor demanda
        max_month = monthly_data.loc[monthly_data['demanda_max'].idxmax()]
        min_month = monthly_data.loc[monthly_data['demanda_max'].idxmin()]
        
        print(f"\n🔥 Mes con mayor demanda: {max_month['mes']}/{max_month['año']} ({max_month['demanda_max']:.2f} MW)")
        print(f"❄️  Mes con menor demanda: {min_month['mes']}/{min_month['año']} ({min_month['demanda_max']:.2f} MW)")
        
        # Estadísticas por mes
        print(f"\n📈 Estadísticas por mes:")
        stats_by_month = monthly_data.groupby('mes').agg({
            'demanda_max': ['mean', 'std', 'min', 'max']
        }).round(2)
        
        for mes in range(1, 13):
            if mes in stats_by_month.index:
                stats = stats_by_month.loc[mes]
                mes_nombre = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                             'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic'][mes-1]
                print(f"  {mes_nombre}: Prom={stats[('demanda_max', 'mean')]:.0f} ± {stats[('demanda_max', 'std')]:.0f} MW")

def main():
    """
    Función principal para procesar los datos del COES
    """
    print("🚀 PROCESADOR DE DATOS COES V3 - DEMANDA MÁXIMA MENSUAL")
    print("=" * 60)
    
    # Inicializar procesador
    processor = COESDataProcessorV3('DemandaCOES.xlsx.xls')
    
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
    
    # Mostrar resumen
    processor.show_summary()
    
    # Guardar datos procesados
    processor.save_processed_data()
    
    # Generar gráficos
    processor.plot_data()
    
    print("\n✅ PROCESAMIENTO COMPLETADO")
    print("Los datos están listos para el desarrollo del modelo de predicción")
    print("\n📁 Archivos generados:")
    print("  - datos_procesados.csv: Estadísticas mensuales")
    print("  - datos_detallados.csv: Datos horarios completos")
    print("  - analisis_datos_coes.png: Gráficos de análisis")

if __name__ == "__main__":
    main() 