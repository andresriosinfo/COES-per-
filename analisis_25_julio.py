import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def analizar_25_julio():
    """
    Analiza qué hace especial al 25 de julio
    """
    print('🔍 ANÁLISIS DETALLADO DEL 25 DE JULIO - ¿QUÉ LO HACE ESPECIAL?')
    print('=' * 80)
    
    # Cargar datos
    print('🔄 Cargando datos...')
    df = pd.read_csv('DemandaCOES.csv')
    df['FECHA'] = pd.to_datetime(df['FECHA'], format='%d/%m/%Y %H:%M', dayfirst=True)
    df.set_index('FECHA', inplace=True)
    df = df.dropna()
    
    print(f'📊 Datos cargados: {len(df)} registros')
    
    # 1. ANÁLISIS DEL 25 DE JULIO ESPECÍFICAMENTE
    print(f'\n📅 ANÁLISIS DEL 25 DE JULIO 2025:')
    print('=' * 50)
    
    # Filtrar solo julio 2025
    julio_2025 = df[df.index.year == 2025][df.index.month == 7].copy()
    
    # Encontrar el máximo del 25 de julio
    julio_25 = julio_2025[julio_2025.index.day == 25]
    julio_25_18_23 = julio_25[(julio_25.index.hour >= 18) & (julio_25.index.hour <= 23)]
    
    if len(julio_25_18_23) > 0:
        max_25_julio = julio_25_18_23['EJECUTADO'].max()
        hora_max_25 = julio_25_18_23.loc[julio_25_18_23['EJECUTADO'].idxmax()].name
        
        print(f'   📊 Máximo del 25 de julio (18:00-23:00): {max_25_julio:.2f} MW')
        print(f'   🕐 Hora del máximo: {hora_max_25.strftime("%H:%M")}')
        print(f'   📅 Día de la semana: {hora_max_25.strftime("%A")} (día {hora_max_25.weekday()})')
        
        # 2. COMPARACIÓN CON OTROS DÍAS DE JULIO
        print(f'\n📊 COMPARACIÓN CON OTROS DÍAS DE JULIO 2025:')
        print('=' * 50)
        
        # Calcular máximos diarios para julio 2025 (18:00-23:00)
        maximos_diarios = []
        for dia in range(1, 32):
            dia_data = julio_2025[julio_2025.index.day == dia]
            dia_18_23 = dia_data[(dia_data.index.hour >= 18) & (dia_data.index.hour <= 23)]
            if len(dia_18_23) > 0:
                max_dia = dia_18_23['EJECUTADO'].max()
                hora_max_dia = dia_18_23.loc[dia_18_23['EJECUTADO'].idxmax()].name
                maximos_diarios.append({
                    'dia': dia,
                    'maximo': max_dia,
                    'hora_max': hora_max_dia,
                    'dia_semana': hora_max_dia.weekday(),
                    'es_25': dia == 25
                })
        
        df_maximos = pd.DataFrame(maximos_diarios)
        
        print(f'   📈 Máximo absoluto de julio: {df_maximos["maximo"].max():.2f} MW')
        print(f'   📉 Mínimo de julio: {df_maximos["maximo"].min():.2f} MW')
        print(f'   📊 Promedio de máximos: {df_maximos["maximo"].mean():.2f} MW')
        print(f'   📏 Desviación estándar: {df_maximos["maximo"].std():.2f} MW')
        
        # Posición del 25 de julio
        posicion_25 = df_maximos[df_maximos['es_25'] == True]
        if len(posicion_25) > 0:
            max_25 = posicion_25.iloc[0]['maximo']
            ranking = (df_maximos['maximo'] > max_25).sum() + 1
            print(f'   🏆 El 25 de julio ocupa el puesto #{ranking} de 31 días')
            print(f'   📊 Su valor ({max_25:.2f} MW) está {(max_25 - df_maximos["maximo"].mean()):.2f} MW por encima del promedio')
        
        # 3. ANÁLISIS POR DÍA DE LA SEMANA
        print(f'\n📅 ANÁLISIS POR DÍA DE LA SEMANA:')
        print('=' * 50)
        
        dias_semana = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
        for i, dia in enumerate(dias_semana):
            dias_dia = df_maximos[df_maximos['dia_semana'] == i]
            if len(dias_dia) > 0:
                print(f'   {dia}: {dias_dia["maximo"].mean():.2f} MW promedio ({len(dias_dia)} días)')
        
        # 4. ANÁLISIS TEMPORAL DEL 25 DE JULIO
        print(f'\n⏰ ANÁLISIS TEMPORAL DEL 25 DE JULIO:')
        print('=' * 50)
        
        # Mostrar datos hora por hora del 25 de julio
        print(f'   📊 Datos del 25 de julio (18:00-23:00):')
        for hora in range(18, 24):
            for minuto in [0, 30]:
                timestamp = pd.Timestamp('2025-07-25') + timedelta(hours=hora, minutes=minuto)
                if timestamp in julio_25.index:
                    valor = julio_25.loc[timestamp, 'EJECUTADO']
                    prog_diaria = julio_25.loc[timestamp, 'PROG. DIARIA']
                    prog_semanal = julio_25.loc[timestamp, 'PROG. SEMANAL']
                    print(f'      {timestamp.strftime("%H:%M")}: {valor:.2f} MW (Prog. Diaria: {prog_diaria:.2f}, Prog. Semanal: {prog_semanal:.2f})')
        
        # 5. COMPARACIÓN CON DÍAS SIMILARES
        print(f'\n🔄 COMPARACIÓN CON DÍAS SIMILARES:')
        print('=' * 50)
        
        # Buscar otros viernes en julio
        otros_viernes = df_maximos[df_maximos['dia_semana'] == 4]  # Viernes = 4
        otros_viernes = otros_viernes[otros_viernes['es_25'] == False]
        
        if len(otros_viernes) > 0:
            print(f'   📊 Otros viernes de julio:')
            for _, row in otros_viernes.iterrows():
                print(f'      Día {row["dia"]}: {row["maximo"]:.2f} MW')
            print(f'   📈 Promedio otros viernes: {otros_viernes["maximo"].mean():.2f} MW')
            print(f'   📊 Diferencia 25 vs otros viernes: {max_25 - otros_viernes["maximo"].mean():.2f} MW')
        
        # 6. ANÁLISIS DE TENDENCIAS
        print(f'\n📈 ANÁLISIS DE TENDENCIAS:')
        print('=' * 50)
        
        # Tendencia de la semana del 25 de julio
        semana_25 = df_maximos[(df_maximos['dia'] >= 21) & (df_maximos['dia'] <= 28)]
        print(f'   📊 Semana del 25 de julio (días 21-28):')
        for _, row in semana_25.iterrows():
            marca = " 🏆" if row['es_25'] else ""
            print(f'      Día {row["dia"]}: {row["maximo"]:.2f} MW{marca}')
        
        # 7. ANÁLISIS DE PROGRAMACIÓN
        print(f'\n⚡ ANÁLISIS DE PROGRAMACIÓN:')
        print('=' * 50)
        
        # Comparar programación del 25 vs otros días
        julio_25_completo = julio_2025[julio_2025.index.day == 25]
        otros_dias = julio_2025[julio_2025.index.day != 25]
        
        print(f'   📊 Programación Diaria promedio:')
        print(f'      25 de julio: {julio_25_completo["PROG. DIARIA"].mean():.2f} MW')
        print(f'      Otros días: {otros_dias["PROG. DIARIA"].mean():.2f} MW')
        print(f'      Diferencia: {julio_25_completo["PROG. DIARIA"].mean() - otros_dias["PROG. DIARIA"].mean():.2f} MW')
        
        print(f'   📊 Programación Semanal promedio:')
        print(f'      25 de julio: {julio_25_completo["PROG. SEMANAL"].mean():.2f} MW')
        print(f'      Otros días: {otros_dias["PROG. SEMANAL"].mean():.2f} MW')
        print(f'      Diferencia: {julio_25_completo["PROG. SEMANAL"].mean() - otros_dias["PROG. SEMANAL"].mean():.2f} MW')
        
        # 8. GENERAR GRÁFICOS
        print(f'\n📈 Generando gráficos de análisis...')
        
        plt.figure(figsize=(15, 12))
        
        # Gráfico 1: Máximos diarios de julio
        plt.subplot(2, 3, 1)
        plt.plot(df_maximos['dia'], df_maximos['maximo'], 'b-o', linewidth=2, markersize=4)
        plt.axvline(x=25, color='red', linestyle='--', linewidth=2, label='25 de Julio')
        plt.title('Máximos Diarios Julio 2025 (18:00-23:00)', fontweight='bold')
        plt.xlabel('Día de Julio')
        plt.ylabel('Máximo (MW)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Gráfico 2: Distribución por día de la semana
        plt.subplot(2, 3, 2)
        dias_semana_data = df_maximos.groupby('dia_semana')['maximo'].mean()
        plt.bar(dias_semana_data.index, dias_semana_data.values, color='skyblue', alpha=0.7)
        plt.title('Promedio por Día de la Semana', fontweight='bold')
        plt.xlabel('Día de la Semana')
        plt.ylabel('Promedio Máximo (MW)')
        plt.xticks(range(7), ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom'])
        plt.grid(True, alpha=0.3)
        
        # Gráfico 3: Comparación 25 vs otros viernes
        plt.subplot(2, 3, 3)
        if len(otros_viernes) > 0:
            otros_viernes_max = otros_viernes['maximo'].values
            plt.bar(['Otros Viernes', '25 de Julio'], 
                   [otros_viernes_max.mean(), max_25], 
                   color=['lightblue', 'red'], alpha=0.7)
            plt.title('25 de Julio vs Otros Viernes', fontweight='bold')
            plt.ylabel('Máximo (MW)')
            plt.grid(True, alpha=0.3)
        
        # Gráfico 4: Evolución de la semana del 25
        plt.subplot(2, 3, 4)
        semana_25_plot = semana_25.sort_values('dia')
        plt.plot(semana_25_plot['dia'], semana_25_plot['maximo'], 'g-o', linewidth=2, markersize=6)
        plt.axvline(x=25, color='red', linestyle='--', linewidth=2, label='25 de Julio')
        plt.title('Evolución Semana del 25 de Julio', fontweight='bold')
        plt.xlabel('Día')
        plt.ylabel('Máximo (MW)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Gráfico 5: Programación vs Ejecutado
        plt.subplot(2, 3, 5)
        julio_25_18_23_plot = julio_25_18_23.sort_index()
        plt.plot(julio_25_18_23_plot.index.hour + julio_25_18_23_plot.index.minute/60, 
                julio_25_18_23_plot['EJECUTADO'], 'b-o', label='Ejecutado', linewidth=2)
        plt.plot(julio_25_18_23_plot.index.hour + julio_25_18_23_plot.index.minute/60, 
                julio_25_18_23_plot['PROG. DIARIA'], 'r--o', label='Prog. Diaria', linewidth=2)
        plt.plot(julio_25_18_23_plot.index.hour + julio_25_18_23_plot.index.minute/60, 
                julio_25_18_23_plot['PROG. SEMANAL'], 'g--o', label='Prog. Semanal', linewidth=2)
        plt.title('25 de Julio: Ejecutado vs Programación', fontweight='bold')
        plt.xlabel('Hora')
        plt.ylabel('Demanda (MW)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Gráfico 6: Ranking de días
        plt.subplot(2, 3, 6)
        df_ranking = df_maximos.sort_values('maximo', ascending=True)
        plt.barh(range(len(df_ranking)), df_ranking['maximo'], 
                color=['red' if x == 25 else 'lightblue' for x in df_ranking['dia']], alpha=0.7)
        plt.title('Ranking de Máximos Julio 2025', fontweight='bold')
        plt.xlabel('Máximo (MW)')
        plt.ylabel('Día de Julio')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('analisis_25_julio_detallado.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f'📊 Gráficos guardados en: analisis_25_julio_detallado.png')
        
        # 9. CONCLUSIONES
        print(f'\n🎯 CONCLUSIONES SOBRE EL 25 DE JULIO:')
        print('=' * 80)
        
        print(f'   🔍 CARACTERÍSTICAS ESPECIALES IDENTIFICADAS:')
        
        # Verificar si es viernes
        if hora_max_25.weekday() == 4:
            print(f'   ✅ Es VIERNES (día {hora_max_25.weekday()})')
        else:
            print(f'   ❌ NO es viernes (día {hora_max_25.weekday()})')
        
        # Verificar si es fin de mes
        if hora_max_25.day >= 25:
            print(f'   ✅ Es FIN DE MES (día {hora_max_25.day})')
        else:
            print(f'   ❌ NO es fin de mes (día {hora_max_25.day})')
        
        # Verificar si la programación es alta
        prog_diaria_25 = julio_25_completo['PROG. DIARIA'].mean()
        prog_diaria_otros = otros_dias['PROG. DIARIA'].mean()
        if prog_diaria_25 > prog_diaria_otros:
            print(f'   ✅ Programación Diaria ALTA: {prog_diaria_25:.2f} vs {prog_diaria_otros:.2f} MW')
        else:
            print(f'   ❌ Programación Diaria NORMAL: {prog_diaria_25:.2f} vs {prog_diaria_otros:.2f} MW')
        
        # Verificar si la programación semanal es alta
        prog_semanal_25 = julio_25_completo['PROG. SEMANAL'].mean()
        prog_semanal_otros = otros_dias['PROG. SEMANAL'].mean()
        if prog_semanal_25 > prog_semanal_otros:
            print(f'   ✅ Programación Semanal ALTA: {prog_semanal_25:.2f} vs {prog_semanal_otros:.2f} MW')
        else:
            print(f'   ❌ Programación Semanal NORMAL: {prog_semanal_25:.2f} vs {prog_semanal_otros:.2f} MW')
        
        # Verificar si es un outlier
        q75 = df_maximos['maximo'].quantile(0.75)
        if max_25 > q75:
            print(f'   ✅ Es un OUTLIER (percentil 75: {q75:.2f} MW)')
        else:
            print(f'   ❌ NO es un outlier (percentil 75: {q75:.2f} MW)')
        
        print(f'\n   💡 CARACTERÍSTICAS PARA EL MODELO:')
        print(f'      - Día de la semana específico')
        print(f'      - Posición en el mes (fin de mes)')
        print(f'      - Programación elevada')
        print(f'      - Patrones de la semana')
        print(f'      - Comparación con días similares')
        
    else:
        print('❌ No se encontraron datos del 25 de julio')

if __name__ == "__main__":
    analizar_25_julio() 