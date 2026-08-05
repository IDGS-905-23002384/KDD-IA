import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
import cohere

st.set_page_config(page_title="Analytics KDD & IA", layout="wide")

# API Key COHERE
COHERE_API_KEY = "Efy5OhvPFeKSXQRSFBOtRGG8MmkGMYYVLQuphDfS"

# IA
try:
    co = cohere.Client(COHERE_API_KEY)
except Exception as e:
    st.error(f"Error al inicializar Cohere: {e}")

@st.cache_data
def obtener_datos_kdd():
    try:
        usuario, password, host, database = "root", "2390L", "localhost", "seguridad_kdd_limpia"
        engine = create_engine(f"mysql+mysqlconnector://{usuario}:{password}@{host}/{database}")
        
        df_anual = pd.read_sql("SELECT * FROM resumen_municipios_anio;", engine)
        df_delitos = pd.read_sql("SELECT * FROM resumen_tipos_delito;", engine)
        df_raw = pd.read_sql("SELECT municipio, anio, enero, febrero, marzo, abril, mayo, junio, julio, agosto, septiembre, octubre, noviembre, diciembre FROM seguridad_guanajuato_produccion.incidencia_delictiva_raw;", engine)
        
        return df_anual, df_delitos, df_raw
    except Exception as e:
        st.error(f"Error crítico al conectar al repositorio KDD: {e}")
        return None, None, None

df_anual, df_delitos, df_raw = obtener_datos_kdd()

if df_anual is not None:
    sns.set_theme(style="darkgrid")
    
    st.title("Seguridad Pública Guanajuato")
    st.markdown("Proceso de Extracción, Control de Objetivos y Consultas Estratégicas asistidas por Inteligencia Artificial.")
    st.markdown("---")

    # PANEL LATERAL 
    st.sidebar.header("Filtros Globales del KDD")
    municipio_sel = st.sidebar.selectbox("Selecciona Municipio:", sorted(df_anual['municipio'].unique()), index=sorted(df_anual['municipio'].unique()).index("León") if "León" in df_anual['municipio'].unique() else 0)
    anio_sel = st.sidebar.slider("Año de Evaluación:", int(df_anual['anio'].min()), int(df_anual['anio'].max()), 2024)

    data_muni_anio = df_anual[(df_anual['municipio'] == municipio_sel) & (df_anual['anio'] == anio_sel)]

    st.header("Evaluación de Objetivos Estatales e Indicadores de Control")
    
    if not data_muni_anio.empty:
        total_delitos = data_muni_anio['total_delitos'].values[0]
        meta_limite = data_muni_anio['meta_limite_delitos'].values[0]
        estatus = data_muni_anio['estatus_meta'].values[0]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(label=f"Total Incidentes en {municipio_sel} ({anio_sel})", value=f"{total_delitos:,} delitos")
        with col2:
            st.metric(label="Objetivo Límite Permitido (Meta)", value=f"{meta_limite:,} delitos")
        with col3:
            if "CONTROL" in estatus:
                st.success(f"🟢 {estatus}")
            else:
                st.error(f"🔴 {estatus}")
                
        st.markdown("---")
   
        st.subheader("Consultoría Estratégica con Inteligencia Artificial")
        
        if "CRÍTICO" in estatus:
            st.warning(f"⚠️ El municipio de **{municipio_sel}** ha superado el límite de seguridad establecido por la organización. Solicitando plan de contención obligatorio a la IA...")
            
            prompt_ia = (
                f"Actúa como un experto en seguridad pública y analista de datos criminológicos. "
                f"El municipio de {municipio_sel}, Guanajuato, en el año {anio_sel} registró un total de {total_delitos} delitos, "
                f"lo cual supera la meta objetivo de control de la organización ({meta_limite} delitos). "
                f"Dame 3 estrategias clave de seguridad pública, prevención comunitaria y optimización policial para mitigar esta situación de forma urgente."
            )
            
            if st.button("Generar Estrategias de Mitigación Automáticas"):
                with st.spinner("Analizando indicadores con Cohere..."):
                    try:
                        response = co.chat(
                            model="command-r-08-2024",
                            message=prompt_ia
                        )
                        respuesta_ia = response.text
                        st.chat_message("assistant").write(respuesta_ia)
                    except Exception as e:
                        st.error(f"Error de comunicación con la API de Cohere: {e}")
        else:
            st.info(f"**Felicidades al equipo de seguridad de {municipio_sel}**. Los índices delictivos se mantienen dentro del umbral objetivo anual.")
    
    st.markdown("---")

    st.header("Centro de Visualización de Datos")
    
    tab1, tab2, tab3 = st.tabs(["📉 Tendencias Temporales", "🗺️ Distribución Geográfica", "📂 Tipos de Delito Críticos"])
    
    with tab1:
        st.subheader("Análisis Temporal y Cumplimiento Cronológico")
        c1, c2 = st.columns(2)
        
        # Gráfica 1: Histórico del Municipio Seleccionado
        with c1:
            st.markdown("**Gráfica 1: Tendencia Histórica de Delitos vs Meta Línea Base**")
            df_muni_hist = df_anual[df_anual['municipio'] == municipio_sel].sort_values('anio')
            fig1, ax1 = plt.subplots(figsize=(6, 3.5))
            sns.lineplot(data=df_muni_hist, x='anio', y='total_delitos', marker='o', color='darkblue', label='Delitos Registrados', ax=ax1)
            ax1.axhline(12000, color='red', linestyle='--', label='Meta Objetivo Anual')
            ax1.legend()
            st.pyplot(fig1)
            
        # Gráfica 2: Distribución por Barras de Incidentes Anuales
        with c2:
            st.markdown("**Gráfica 2: Comparativa de Volumen por Periodo**")
            fig2, ax2 = plt.subplots(figsize=(6, 3.5))
            sns.barplot(data=df_muni_hist, x='anio', y='total_delitos', palette='Blues_d', ax=ax2)
            st.pyplot(fig2)
            
        # Formatear estacionalidad mensual para el municipio seleccionado
        df_raw_muni = df_raw[df_raw['municipio'] == municipio_sel]
        meses = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']
        df_meses_melt = df_raw_muni.melt(id_vars=['municipio', 'anio'], value_vars=meses, var_name='Mes', value_name='Total')
        df_meses_agrupado = df_meses_melt.groupby('Mes')['Total'].sum().reindex(meses).reset_index()
        
        c3, c4 = st.columns(2)
        # Gráfica 3: Estacionalidad acumulada por Mes
        with c3:
            st.markdown("**Gráfica 3: Comportamiento Acumulado Mensual**")
            fig3, ax3 = plt.subplots(figsize=(6, 3.5))
            sns.barplot(data=df_meses_agrupado, x='Mes', y='Total', palette='viridis', ax=ax3)
            plt.xticks(rotation=45)
            st.pyplot(fig3)
            
        # Gráfica 4: Gráfica de Línea Mensual
        with c4:
            st.markdown("**Gráfica 4: Variabilidad Mensual del Delito**")
            fig4, ax4 = plt.subplots(figsize=(6, 3.5))
            sns.lineplot(data=df_meses_agrupado, x='Mes', y='Total', marker='s', color='green', ax=ax4)
            plt.xticks(rotation=45)
            st.pyplot(fig4)

    with tab2:
        st.subheader("Análisis de Competitividad y Comportamiento Geográfico")
        df_geo_filtrado = df_anual[df_anual['anio'] == anio_sel].sort_values(by='total_delitos', ascending=False)
        
        c5, c6 = st.columns(2)
        # Gráfica 5: Top 10 Municipios con más delincuencia
        with c5:
            st.markdown(f"**Gráfica 5: Top 10 Municipios con Mayor Incidencia en {anio_sel}**")
            fig5, ax5 = plt.subplots(figsize=(6, 3.5))
            sns.barplot(data=df_geo_filtrado.head(10), x='total_delitos', y='municipio', palette='flare', ax=ax5)
            st.pyplot(fig5)
            
        # Gráfica 6: Municipios más seguros
        with c6:
            st.markdown(f"**Gráfica 6: Municipios con Menor Incidencia Registrada en {anio_sel}**")
            fig6, ax6 = plt.subplots(figsize=(6, 3.5))
            sns.barplot(data=df_geo_filtrado.tail(10), x='total_delitos', y='municipio', palette='crest', ax=ax6)
            st.pyplot(fig6)
            
        c7, c8 = st.columns(2)
        # Gráfica 7: Distribución de densidad
        with c7:
            st.markdown("**Gráfica 7: Histograma de Frecuencia de Delitos a Nivel Estatal**")
            fig7, ax7 = plt.subplots(figsize=(6, 3.5))
            sns.histplot(data=df_geo_filtrado, x='total_delitos', kde=True, color='purple', ax=ax7)
            st.pyplot(fig7)
            
        # Gráfica 8: Proporción de cumplimiento de metas
        with c8:
            st.markdown("**Gráfica 8: Estatus de Cumplimiento General de Metas del Estado**")
            fig8, ax8 = plt.subplots(figsize=(6, 3.5))
            df_anual[df_anual['anio'] == anio_sel]['estatus_meta'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], ax=ax8)
            ax8.set_ylabel('')
            st.pyplot(fig8)

    with tab3:
        st.subheader("Análisis de Segmentación Jurídica")
        c9, c10 = st.columns(2)
        
        # Gráfica 9: Top Bienes Jurídicos Afectados
        with c9:
            st.markdown("**Gráfica 9: Distribución de Bienes Jurídicos Macrorregión**")
            df_bienes = df_delitos.groupby('bien_juridico')['total_incidentes'].sum().reset_index().sort_values('total_incidentes', ascending=False)
            fig9, ax9 = plt.subplots(figsize=(6, 3.5))
            sns.barplot(data=df_bienes.head(5), x='total_incidentes', y='bien_juridico', palette='magma', ax=ax9)
            st.pyplot(fig9)
            
        # Gráfica 10: Top de Delitos Específicos cometidos en el Estado
        with c10:
            st.markdown("**Gráfica 10: Top 10 Delitos Específicos en Guanajuato**")
            df_del_top = df_delitos.sort_values('total_incidentes', ascending=False)
            fig10, ax10 = plt.subplots(figsize=(6, 3.5))
            sns.barplot(data=df_del_top.head(10), x='total_incidentes', y='tipo_delito', palette='rocket', ax=ax10)
            st.pyplot(fig10)