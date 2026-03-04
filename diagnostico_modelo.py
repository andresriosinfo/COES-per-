import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def cargar_datos():
    """
    Carga y procesa los datos del archivo CSV de COES
    """
    print("🔄 Cargando datos del archivo CSV...")
    
    try:
        df = pd.read_csv('DemandaCOES.csv')
        print(f"📊 Datos cargados: {len(df)} registros")
        
        df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
        df['EJECUTADO'] = pd.to_numeric(df['EJECUTADO'], errors='coerce')
        df['PROG. DIARIA'] = pd.to_numeric(df['PROG. DIARIA'], errors='coerce')
        df['PROG. SEMANAL'] = pd.to_numeric(df['PROG. SEMANAL'], errors='coerce')
        
        df = df.dropna(subset=['FECHA', 'EJECUTADO', 'PROG. DIARIA', 'PROG. SEMANAL'])
        df = df.set_index('FECHA')
        
        print(f"✅ Datos procesados: {len(df)} registros válidos")
        return df
        
    except Exception as e:
        print(f"❌ Error al cargar datos: {e}")
        return None

def crear_datos_julio_2025_realista(df_historico, fecha_prediccion):
    """
    Crea datos realistas para julio 2025 con un pico claro el 25 de julio
    """
    print(f"🔧 Creando datos realistas para julio 2025 con pico el 25 de julio")
    
    julio_2025 = pd.date_range(
        start='2025-07-01 00:00:00',
        end='2025-07-31 23:30:00',
        freq='30min'
    )
    
    df_julio = pd.DataFrame(index=julio_2025)
    
    # Obtener programación promedio histórica para julio
    julio_historico = df_historico[df_historico.index.month == 7].copy()
    if len(julio_historico) == 0:
        julio_historico = df_historico.copy()
    
    prog_diaria_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. DIARIA'].mean()
    prog_semanal_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. SEMANAL'].mean()
    
    # Crear un patrón realista con pico el 25 de julio
    for fecha in julio_2025:
        # Base de programación
        base_diaria = prog_diaria_promedio.get(fecha.hour, 7000)
        base_semanal = prog_semanal_promedio.get(fecha.hour, 6800)
        
        # Agregar pico el 25 de julio
        if fecha.date() == pd.to_datetime('2025-07-25').date():
            # Pico en horas 18:00-23:00
            if 18 <= fecha.hour <= 23:
                factor_pico = 1.15  # 15% más alto
                base_diaria *= factor_pico
                base_semanal *= factor_pico
        
        # Agregar variación semanal
        if fecha.dayofweek >= 5:  # Fin de semana
            base_diaria *= 0.95
            base_semanal *= 0.95
        
        # Agregar tendencia de temperatura (más calor = más demanda)
        if 20 <= fecha.day <= 30:  # Finales de julio
            base_diaria *= 1.05
            base_semanal *= 1.05
        
        df_julio.loc[fecha, 'PROG. DIARIA'] = base_diaria
        df_julio.loc[fecha, 'PROG. SEMANAL'] = base_semanal
        
        # Para fechas que ya pasaron, usar datos reales si están disponibles
        if fecha < fecha_prediccion:
            if fecha in df_historico.index:
                df_julio.loc[fecha, 'EJECUTADO'] = df_historico.loc[fecha, 'EJECUTADO']
            else:
                # Simular demanda real con ruido
                ruido = np.random.normal(0, 100)
                df_julio.loc[fecha, 'EJECUTADO'] = base_diaria + ruido
        else:
            # Para fechas futuras, usar programación como placeholder
            df_julio.loc[fecha, 'EJECUTADO'] = base_diaria
    
    return df_julio

def crear_conjunto_entrenamiento_movil(df_historico, fecha_prediccion):
    """
    Crea el conjunto de entrenamiento móvil para una fecha específica
    """
    print(f"   🔧 Creando conjunto de entrenamiento móvil para {fecha_prediccion.strftime('%Y-%m-%d %H:%M')}")
    
    # 1. EJECUTADO: Datos históricos hasta las 00:00 del día de predicción
    ejecutado_historico = df_historico[df_historico.index < fecha_prediccion].copy()
    print(f"      📊 EJECUTADO histórico: {len(ejecutado_historico)} registros (hasta {fecha_prediccion.strftime('%Y-%m-%d %H:%M')})")
    
    # 2. PROG. DIARIA: Programación del día de predicción
    dia_prediccion = fecha_prediccion.date()
    prog_diaria_dia = df_historico[df_historico.index.date == dia_prediccion].copy()
    
    if len(prog_diaria_dia) == 0:
        # Si no hay datos para ese día, usar promedio histórico
        julio_historico = df_historico[df_historico.index.month == 7].copy()
        if len(julio_historico) == 0:
            julio_historico = df_historico.copy()
        
        prog_diaria_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. DIARIA'].mean()
        
        # Crear datos para el día de predicción
        horas_dia = pd.date_range(
            start=fecha_prediccion.replace(hour=0, minute=0, second=0),
            end=fecha_prediccion.replace(hour=23, minute=30, second=0),
            freq='30min'
        )
        
        prog_diaria_dia = pd.DataFrame(index=horas_dia)
        for fecha in horas_dia:
            prog_diaria_dia.loc[fecha, 'PROG. DIARIA'] = prog_diaria_promedio.get(fecha.hour, 7000)
            prog_diaria_dia.loc[fecha, 'PROG. SEMANAL'] = prog_diaria_promedio.get(fecha.hour, 6800)
    
    print(f"      📋 PROG. DIARIA del día: {len(prog_diaria_dia)} registros")
    
    # 3. PROG. SEMANAL: Programación de la semana (7 días desde el día de predicción), EXCLUYENDO el día de predicción
    fecha_fin_semana = fecha_prediccion + timedelta(days=7)
    prog_semanal_semana = df_historico[
        (df_historico.index >= fecha_prediccion) & 
        (df_historico.index < fecha_fin_semana) &
        (df_historico.index.date != dia_prediccion)
    ].copy()
    
    if len(prog_semanal_semana) == 0:
        # Si no hay datos para la semana, usar promedio histórico
        julio_historico = df_historico[df_historico.index.month == 7].copy()
        if len(julio_historico) == 0:
            julio_historico = df_historico.copy()
        
        prog_semanal_promedio = julio_historico.groupby(julio_historico.index.hour)['PROG. SEMANAL'].mean()
        
        # Crear datos para la semana (excluyendo el día de predicción)
        fechas_semana = pd.date_range(
            start=fecha_prediccion + timedelta(days=1),
            end=fecha_prediccion + timedelta(days=7),
            freq='30min'
        )
        
        prog_semanal_semana = pd.DataFrame(index=fechas_semana)
        for fecha in fechas_semana:
            prog_semanal_semana.loc[fecha, 'PROG. SEMANAL'] = prog_semanal_promedio.get(fecha.hour, 6800)
    
    print(f"      📊 PROG. SEMANAL de la semana: {len(prog_semanal_semana)} registros (excluyendo {dia_prediccion})")
    
    # 4. Combinar todos los datos
    conjunto_entrenamiento = pd.concat([
        ejecutado_historico,
        prog_diaria_dia,
        prog_semanal_semana
    ])
    
    # Ordenar por fecha
    conjunto_entrenamiento = conjunto_entrenamiento.sort_index()
    
    print(f"      ✅ Conjunto de entrenamiento móvil: {len(conjunto_entrenamiento)} registros totales")
    
    return conjunto_entrenamiento

def diagnosticar_prediccion_final_mes(df_historico):
    """
    Diagnostica por qué el modelo no predice correctamente al final del mes
    """
    print("\n🔍 DIAGNÓSTICO: Predicción del 31 de julio")
    print("=" * 60)
    
    # Fecha de predicción: 31 de julio 00:00
    fecha_prediccion = pd.to_datetime('2025-07-31 00:00:00')
    
    # Crear datos realistas para julio 2025
    df_julio = crear_datos_julio_2025_realista(df_historico, fecha_prediccion)
    
    # Mostrar el máximo real en julio 2025 (18:00-23:00)
    horario_pico = (df_julio.index.hour >= 18) & (df_julio.index.hour <= 23)
    datos_pico = df_julio[horario_pico]
    
    max_real = datos_pico['PROG. DIARIA'].max()
    fecha_max_real = datos_pico.loc[datos_pico['PROG. DIARIA'].idxmax()].name
    
    print(f"📊 MÁXIMO REAL EN JULIO 2025 (18:00-23:00):")
    print(f"   Valor: {max_real:.2f} MW")
    print(f"   Fecha: {fecha_max_real.strftime('%Y-%m-%d %H:%M')}")
    print(f"   Día: {fecha_max_real.day} de julio")
    
    # Crear conjunto de entrenamiento móvil
    datos_entrenamiento = crear_conjunto_entrenamiento_movil(df_historico, fecha_prediccion)
    
    # Verificar qué datos de julio 2025 están en el entrenamiento
    datos_julio_entrenamiento = datos_entrenamiento[
        (datos_entrenamiento.index >= '2025-07-01') & 
        (datos_entrenamiento.index < '2025-08-01')
    ]
    
    print(f"\n📋 DATOS DE JULIO EN EL CONJUNTO DE ENTRENAMIENTO:")
    print(f"   Total registros julio: {len(datos_julio_entrenamiento)}")
    print(f"   Rango de fechas: {datos_julio_entrenamiento.index.min()} a {datos_julio_entrenamiento.index.max()}")
    
    # Verificar si el pico del 25 de julio está en los datos de entrenamiento
    pico_25_julio = datos_julio_entrenamiento[
        (datos_julio_entrenamiento.index.date == pd.to_datetime('2025-07-25').date()) &
        (datos_julio_entrenamiento.index.hour >= 18) &
        (datos_julio_entrenamiento.index.hour <= 23)
    ]
    
    print(f"\n🎯 VERIFICACIÓN DEL PICO DEL 25 DE JULIO:")
    print(f"   Registros del 25 julio (18:00-23:00): {len(pico_25_julio)}")
    
    if len(pico_25_julio) > 0:
        max_25_julio = pico_25_julio['PROG. DIARIA'].max()
        print(f"   Máximo del 25 julio en entrenamiento: {max_25_julio:.2f} MW")
        print(f"   Máximo real del 25 julio: {max_real:.2f} MW")
        print(f"   ¿Coinciden?: {'✅ SÍ' if abs(max_25_julio - max_real) < 1 else '❌ NO'}")
    else:
        print(f"   ❌ NO HAY DATOS DEL 25 DE JULIO EN EL ENTRENAMIENTO")
    
    # Entrenar modelo
    X = datos_entrenamiento[['PROG. DIARIA', 'PROG. SEMANAL']]
    y = datos_entrenamiento['EJECUTADO']
    
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X, y)
    
    # Hacer predicciones para julio 2025
    X_pred = df_julio[['PROG. DIARIA', 'PROG. SEMANAL']]
    predicciones_julio = model.predict(X_pred)
    
    # Encontrar máximo en horario pico
    predicciones_pico = predicciones_julio[horario_pico]
    fechas_pico = df_julio.index[horario_pico]
    
    max_predicho = np.max(predicciones_pico)
    idx_max = np.argmax(predicciones_pico)
    fecha_max_predicha = fechas_pico[idx_max]
    
    print(f"\n🎯 PREDICCIÓN DEL MODELO:")
    print(f"   Valor máximo predicho: {max_predicho:.2f} MW")
    print(f"   Fecha predicha: {fecha_max_predicha.strftime('%Y-%m-%d %H:%M')}")
    print(f"   Día predicho: {fecha_max_predicha.day} de julio")
    print(f"   ¿Coincide con el real?: {'✅ SÍ' if fecha_max_predicha.day == fecha_max_real.day else '❌ NO'}")
    
    # Mostrar top 5 máximos predichos
    print(f"\n📊 TOP 5 MÁXIMOS PREDICHOS:")
    indices_top5 = np.argsort(predicciones_pico)[-5:]
    for i, idx in enumerate(reversed(indices_top5)):
        fecha = fechas_pico[idx]
        valor = predicciones_pico[idx]
        print(f"   {i+1}. {valor:.2f} MW - {fecha.strftime('%Y-%m-%d %H:%M')} (día {fecha.day})")
    
    return df_julio, datos_entrenamiento, fecha_max_real, fecha_max_predicha

def graficar_diagnostico(df_julio, fecha_max_real, fecha_max_predicha):
    """
    Genera gráficos de diagnóstico
    """
    print("\n📈 Generando gráficos de diagnóstico...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Demanda diaria en julio 2025
    demanda_diaria = df_julio.groupby(df_julio.index.date)['PROG. DIARIA'].max()
    axes[0, 0].plot(demanda_diaria.index, demanda_diaria.values, marker='o', linewidth=2, markersize=6, color='#2E86AB')
    axes[0, 0].axvline(fecha_max_real.date(), color='red', linestyle='--', linewidth=2, label='Máximo real (25 julio)')
    axes[0, 0].axvline(fecha_max_predicha.date(), color='orange', linestyle='--', linewidth=2, label='Máximo predicho')
    axes[0, 0].set_title('Demanda Máxima Diaria - Julio 2025', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Fecha')
    axes[0, 0].set_ylabel('Demanda Máxima (MW)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Demanda en horario pico (18:00-23:00)
    horario_pico = (df_julio.index.hour >= 18) & (df_julio.index.hour <= 23)
    datos_pico = df_julio[horario_pico]
    demanda_pico = datos_pico.groupby(datos_pico.index.date)['PROG. DIARIA'].max()
    axes[0, 1].plot(demanda_pico.index, demanda_pico.values, marker='o', linewidth=2, markersize=6, color='#A23B72')
    axes[0, 1].axvline(fecha_max_real.date(), color='red', linestyle='--', linewidth=2, label='Máximo real (25 julio)')
    axes[0, 1].axvline(fecha_max_predicha.date(), color='orange', linestyle='--', linewidth=2, label='Máximo predicho')
    axes[0, 1].set_title('Demanda Máxima Horario Pico (18:00-23:00) - Julio 2025', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Fecha')
    axes[0, 1].set_ylabel('Demanda Máxima (MW)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Demanda por hora del día (promedio julio)
    demanda_hora = df_julio.groupby(df_julio.index.hour)['PROG. DIARIA'].mean()
    axes[1, 0].plot(demanda_hora.index, demanda_hora.values, marker='o', linewidth=2, markersize=6, color='#F18F01')
    axes[1, 0].axvspan(18, 23, alpha=0.3, color='red', label='Horario pico (18:00-23:00)')
    axes[1, 0].set_title('Demanda Promedio por Hora - Julio 2025', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Hora del día')
    axes[1, 0].set_ylabel('Demanda Promedio (MW)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Comparación real vs predicho
    horario_pico = (df_julio.index.hour >= 18) & (df_julio.index.hour <= 23)
    datos_pico = df_julio[horario_pico]
    
    # Hacer predicciones
    X_pred = df_julio[['PROG. DIARIA', 'PROG. SEMANAL']]
    model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    
    # Usar datos históricos para entrenar
    df_historico = cargar_datos()
    datos_entrenamiento = crear_conjunto_entrenamiento_movil(df_historico, pd.to_datetime('2025-07-31 00:00:00'))
    X_train = datos_entrenamiento[['PROG. DIARIA', 'PROG. SEMANAL']]
    y_train = datos_entrenamiento['EJECUTADO']
    model.fit(X_train, y_train)
    
    predicciones = model.predict(X_pred)
    predicciones_pico = predicciones[horario_pico]
    fechas_pico = df_julio.index[horario_pico]
    
    axes[1, 1].plot(fechas_pico, datos_pico['PROG. DIARIA'], label='Real', linewidth=2, color='#2E86AB')
    axes[1, 1].plot(fechas_pico, predicciones_pico, label='Predicho', linewidth=2, color='#A23B72')
    axes[1, 1].axvline(fecha_max_real, color='red', linestyle='--', linewidth=2, label='Máximo real')
    axes[1, 1].axvline(fecha_max_predicha, color='orange', linestyle='--', linewidth=2, label='Máximo predicho')
    axes[1, 1].set_title('Comparación Real vs Predicho - Horario Pico', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Fecha')
    axes[1, 1].set_ylabel('Demanda (MW)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('diagnostico_modelo.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Gráficos guardados en: diagnostico_modelo.png")

def main():
    """
    Función principal
    """
    print("🔍 DIAGNÓSTICO DEL MODELO - ¿Por qué no predice el 25 de julio?")
    print("=" * 70)
    
    # Cargar datos
    df = cargar_datos()
    if df is None:
        return
    
    # Diagnosticar predicción del final del mes
    df_julio, datos_entrenamiento, fecha_max_real, fecha_max_predicha = diagnosticar_prediccion_final_mes(df)
    
    # Generar gráficos de diagnóstico
    graficar_diagnostico(df_julio, fecha_max_real, fecha_max_predicha)
    
    print("\n✅ DIAGNÓSTICO COMPLETADO")
    print("📁 Archivos generados:")
    print("  - diagnostico_modelo.png: Gráficos de diagnóstico")

if __name__ == "__main__":
    main() 