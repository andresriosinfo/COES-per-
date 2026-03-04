import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DynamicDatasetPipeline:
    """
    Pipeline para crear datasets dinámicos día por día para predicción de demanda máxima
    en el horario 18:00-23:00, simulando el escenario real de operación.
    """
    
    def __init__(self, data_path="DemandaCOES_limpio.csv"):
        """
        Inicializa el pipeline con los datos históricos
        
        Args:
            data_path: Ruta al archivo CSV con los datos limpios
        """
        self.data_path = data_path
        self.df = None
        self.load_data()
        
    def load_data(self):
        """Carga y prepara los datos base"""
        print("📊 Cargando datos históricos...")
        self.df = pd.read_csv(self.data_path)
        self.df['FECHA'] = pd.to_datetime(self.df['FECHA'])
        
        # Crear características temporales
        self.df['FECHA_DATE'] = self.df['FECHA'].dt.date
        self.df['HORA'] = self.df['FECHA'].dt.hour
        self.df['MINUTO'] = self.df['FECHA'].dt.minute
        self.df['DIA_SEMANA'] = self.df['FECHA'].dt.dayofweek
        self.df['MES'] = self.df['FECHA'].dt.month
        self.df['AÑO'] = self.df['FECHA'].dt.year
        self.df['DIA_AÑO'] = self.df['FECHA'].dt.dayofyear
        
        print(f"✅ Datos cargados: {len(self.df)} registros desde {self.df['FECHA'].min()} hasta {self.df['FECHA'].max()}")
        
    def extract_temporal_features(self, df_subset):
        """
        Extrae características temporales avanzadas
        
        Args:
            df_subset: Subset de datos para extraer características
            
        Returns:
            DataFrame con características temporales adicionales
        """
        df_features = df_subset.copy()
        
        # Características cíclicas (importantes para patrones estacionales)
        df_features['HORA_SIN'] = np.sin(2 * np.pi * df_features['HORA'] / 24)
        df_features['HORA_COS'] = np.cos(2 * np.pi * df_features['HORA'] / 24)
        df_features['DIA_SEMANA_SIN'] = np.sin(2 * np.pi * df_features['DIA_SEMANA'] / 7)
        df_features['DIA_SEMANA_COS'] = np.cos(2 * np.pi * df_features['DIA_SEMANA'] / 7)
        df_features['MES_SIN'] = np.sin(2 * np.pi * df_features['MES'] / 12)
        df_features['MES_COS'] = np.cos(2 * np.pi * df_features['MES'] / 12)
        df_features['DIA_AÑO_SIN'] = np.sin(2 * np.pi * df_features['DIA_AÑO'] / 365)
        df_features['DIA_AÑO_COS'] = np.cos(2 * np.pi * df_features['DIA_AÑO'] / 365)
        
        # Indicadores de tipo de día
        df_features['ES_FIN_SEMANA'] = (df_features['DIA_SEMANA'] >= 5).astype(int)
        df_features['ES_LUNES'] = (df_features['DIA_SEMANA'] == 0).astype(int)
        df_features['ES_VIERNES'] = (df_features['DIA_SEMANA'] == 4).astype(int)
        
        # Indicadores de horario
        df_features['ES_HORARIO_PICO'] = ((df_features['HORA'] >= 18) & (df_features['HORA'] <= 23)).astype(int)
        df_features['ES_MADRUGADA'] = ((df_features['HORA'] >= 0) & (df_features['HORA'] <= 6)).astype(int)
        df_features['ES_MANANA'] = ((df_features['HORA'] >= 7) & (df_features['HORA'] <= 12)).astype(int)
        df_features['ES_TARDE'] = ((df_features['HORA'] >= 13) & (df_features['HORA'] <= 17)).astype(int)
        
        return df_features
    
    def create_historical_features(self, df_subset, target_date):
        """
        Crea características históricas basadas en datos anteriores al target_date
        
        Args:
            df_subset: Datos históricos hasta target_date
            target_date: Fecha objetivo para la predicción
            
        Returns:
            DataFrame con características históricas
        """
        df_features = df_subset.copy()
        
        # Estadísticas de demanda por hora (últimos 30 días)
        if isinstance(target_date, datetime):
            target_date_obj = target_date.date()
        else:
            target_date_obj = target_date
            
        last_30_days = df_subset[df_subset['FECHA_DATE'] >= (target_date_obj - timedelta(days=30))]
        
        hourly_stats = last_30_days.groupby('HORA')['EJECUTADO'].agg([
            'mean', 'std', 'min', 'max', 'median'
        ]).add_prefix('DEMANDA_HIST_')
        
        df_features = df_features.merge(hourly_stats, left_on='HORA', right_index=True, how='left')
        
        # Estadísticas por día de la semana (últimos 60 días)
        last_60_days = df_subset[df_subset['FECHA_DATE'] >= (target_date_obj - timedelta(days=60))]
        
        weekday_stats = last_60_days.groupby('DIA_SEMANA')['EJECUTADO'].agg([
            'mean', 'std', 'min', 'max'
        ]).add_prefix('DEMANDA_WEEKDAY_')
        
        df_features = df_features.merge(weekday_stats, left_on='DIA_SEMANA', right_index=True, how='left')
        
        # Tendencia de demanda (promedio móvil de 7 días)
        df_subset_sorted = df_subset.sort_values('FECHA')
        df_subset_sorted['DEMANDA_MA7'] = df_subset_sorted['EJECUTADO'].rolling(window=7*48, min_periods=1).mean()  # 7 días * 48 medias horas
        df_subset_sorted['DEMANDA_MA30'] = df_subset_sorted['EJECUTADO'].rolling(window=30*48, min_periods=1).mean()
        
        # Merge de las medias móviles
        ma_features = df_subset_sorted[['FECHA', 'DEMANDA_MA7', 'DEMANDA_MA30']]
        df_features = df_features.merge(ma_features, on='FECHA', how='left')
        
        # Diferencias con medias móviles
        df_features['DEMANDA_VS_MA7'] = df_features['EJECUTADO'] - df_features['DEMANDA_MA7']
        df_features['DEMANDA_VS_MA30'] = df_features['EJECUTADO'] - df_features['DEMANDA_MA30']
        
        return df_features
    
    def extract_future_programming(self, target_date):
        """
        Extrae las programaciones futuras disponibles para el día target_date
        
        Args:
            target_date: Fecha objetivo
            
        Returns:
            dict con programaciones diaria y semanal del día objetivo
        """
        target_data = self.df[self.df['FECHA_DATE'] == target_date]
        
        if len(target_data) == 0:
            print(f"⚠️ No hay datos para la fecha {target_date}")
            return None
        
        # Programación diaria del día objetivo (disponible en la mañana del mismo día)
        prog_diaria = target_data['PROG_DIARIA'].values
        
        # Programación semanal del día objetivo (disponible desde la semana anterior)
        prog_semanal = target_data['PROG_SEMANAL'].values
        
        return {
            'PROG_DIARIA': prog_diaria,
            'PROG_SEMANAL': prog_semanal,
            'FECHAS': target_data['FECHA'].values
        }
    
    def create_target_variable(self, df_subset, target_date):
        """
        Crea la variable objetivo: máximo de demanda en horario 18:00-23:00
        
        Args:
            df_subset: Datos del día objetivo
            target_date: Fecha objetivo
            
        Returns:
            float: Máximo de demanda en el horario objetivo
        """
        if isinstance(target_date, datetime):
            target_date_obj = target_date.date()
        else:
            target_date_obj = target_date
            
        target_day_data = df_subset[df_subset['FECHA_DATE'] == target_date_obj]
        evening_data = target_day_data[(target_day_data['HORA'] >= 18) & (target_day_data['HORA'] <= 23)]
        
        if len(evening_data) == 0:
            return None
        
        return evening_data['EJECUTADO'].max()
    
    def create_daily_dataset(self, target_date, lookback_days=90):
        """
        Crea un dataset para entrenar el modelo en una fecha específica
        
        Args:
            target_date: Fecha objetivo para la predicción
            lookback_days: Días de historia a incluir
            
        Returns:
            tuple: (X_train, y_train, X_target, programming_info)
        """
        print(f"\n📅 Creando dataset para fecha: {target_date}")
        
        # 1. Datos históricos para entrenamiento (hasta target_date - 1 día)
        if isinstance(target_date, datetime):
            target_date_obj = target_date.date()
        else:
            target_date_obj = target_date
            
        cutoff_date = target_date_obj - timedelta(days=1)
        historical_data = self.df[self.df['FECHA_DATE'] <= cutoff_date].copy()
        
        if len(historical_data) < lookback_days * 48:  # Mínimo de datos necesarios
            print(f"⚠️ Datos insuficientes para {target_date}. Disponibles: {len(historical_data)} registros")
            return None, None, None, None
        
        # 2. Tomar solo los últimos lookback_days días
        start_date = target_date_obj - timedelta(days=lookback_days)
        historical_data = historical_data[historical_data['FECHA_DATE'] >= start_date].copy()
        
        print(f"   📊 Datos históricos: {len(historical_data)} registros desde {historical_data['FECHA_DATE'].min()}")
        
        # 3. Crear características temporales
        historical_features = self.extract_temporal_features(historical_data)
        
        # 4. Crear características históricas
        historical_features = self.create_historical_features(historical_features, target_date)
        
        # 5. Crear variable objetivo para cada día histórico
        historical_features['TARGET_MAX_EVENING'] = 0.0
        
        unique_dates = historical_features['FECHA_DATE'].unique()
        for date in unique_dates:
            max_evening = self.create_target_variable(historical_features, date)
            if max_evening is not None:
                historical_features.loc[historical_features['FECHA_DATE'] == date, 'TARGET_MAX_EVENING'] = max_evening
        
        # 6. Preparar datos de entrenamiento (X, y)
        feature_columns = [
            'HORA', 'MINUTO', 'DIA_SEMANA', 'MES', 'AÑO', 'DIA_AÑO',
            'HORA_SIN', 'HORA_COS', 'DIA_SEMANA_SIN', 'DIA_SEMANA_COS',
            'MES_SIN', 'MES_COS', 'DIA_AÑO_SIN', 'DIA_AÑO_COS',
            'ES_FIN_SEMANA', 'ES_LUNES', 'ES_VIERNES',
            'ES_HORARIO_PICO', 'ES_MADRUGADA', 'ES_MANANA', 'ES_TARDE',
            'PROG_DIARIA', 'PROG_SEMANAL',
            'DEMANDA_HIST_mean', 'DEMANDA_HIST_std', 'DEMANDA_HIST_min', 'DEMANDA_HIST_max', 'DEMANDA_HIST_median',
            'DEMANDA_WEEKDAY_mean', 'DEMANDA_WEEKDAY_std', 'DEMANDA_WEEKDAY_min', 'DEMANDA_WEEKDAY_max',
            'DEMANDA_MA7', 'DEMANDA_MA30', 'DEMANDA_VS_MA7', 'DEMANDA_VS_MA30'
        ]
        
        # Filtrar columnas que existen
        available_features = [col for col in feature_columns if col in historical_features.columns]
        
        X_train = historical_features[available_features].fillna(0)
        y_train = historical_features['TARGET_MAX_EVENING']
        
        # 7. Preparar datos del día objetivo
        target_programming = self.extract_future_programming(target_date)
        
        if target_programming is None:
            print(f"❌ No se pueden obtener programaciones para {target_date}")
            return None, None, None, None
        
        # Crear características para el día objetivo
        target_features = self.extract_temporal_features(
            self.df[self.df['FECHA_DATE'] == target_date]
        )
        target_features = self.create_historical_features(target_features, target_date)
        
        X_target = target_features[available_features].fillna(0)
        
        print(f"   ✅ Dataset creado: {X_train.shape[0]} muestras de entrenamiento, {X_target.shape[0]} muestras objetivo")
        print(f"   📈 Características: {len(available_features)}")
        
        return X_train, y_train, X_target, target_programming
    
    def generate_multiple_datasets(self, start_date, end_date, lookback_days=90):
        """
        Genera múltiples datasets para diferentes fechas
        
        Args:
            start_date: Fecha de inicio
            end_date: Fecha de fin
            lookback_days: Días de historia a incluir
            
        Returns:
            list: Lista de datasets para cada fecha
        """
        datasets = []
        current_date = start_date
        
        while current_date <= end_date:
            dataset = self.create_daily_dataset(current_date, lookback_days)
            if dataset[0] is not None:  # Si el dataset se creó exitosamente
                datasets.append({
                    'date': current_date,
                    'X_train': dataset[0],
                    'y_train': dataset[1],
                    'X_target': dataset[2],
                    'programming': dataset[3]
                })
            
            current_date += timedelta(days=1)
        
        print(f"\n✅ Generados {len(datasets)} datasets desde {start_date} hasta {end_date}")
        return datasets

def test_pipeline():
    """Función de prueba del pipeline"""
    print("🧪 PROBANDO PIPELINE DE DATASETS DINÁMICOS")
    print("=" * 50)
    
    # Crear instancia del pipeline
    pipeline = DynamicDatasetPipeline()
    
    # Probar con algunas fechas específicas
    test_dates = [
        datetime(2023, 3, 15).date(),
        datetime(2023, 6, 15).date(),
        datetime(2023, 9, 15).date(),
        datetime(2023, 12, 15).date()
    ]
    
    for test_date in test_dates:
        print(f"\n🔍 Probando fecha: {test_date}")
        dataset = pipeline.create_daily_dataset(test_date, lookback_days=60)
        
        if dataset[0] is not None:
            X_train, y_train, X_target, programming = dataset
            print(f"   ✅ Éxito: {X_train.shape[0]} muestras de entrenamiento")
            print(f"   📊 Target shape: {X_target.shape}")
            print(f"   🎯 Programación diaria disponible: {len(programming['PROG_DIARIA'])} valores")
            print(f"   📅 Programación semanal disponible: {len(programming['PROG_SEMANAL'])} valores")
        else:
            print(f"   ❌ Falló la creación del dataset")

if __name__ == "__main__":
    test_pipeline()
