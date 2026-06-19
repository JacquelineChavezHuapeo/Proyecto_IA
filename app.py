# Cargamos librerias
import streamlit as st
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler,FunctionTransformer, MultiLabelBinarizer
from sklearn.covariance import EllipticEnvelope
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score,f1_score, confusion_matrix, roc_auc_score,mean_absolute_error, mean_squared_error, r2_score

# Configuración
st.set_page_config(page_title="Análisis Seguro Auto", page_icon="🚗", layout="wide")
os.system("cls")

st.image("aseguradora.jpg", width=250)
st.title("App interactiva para análisis de pólizas en IRHEKUA Seguros")
st.divider()
with st.container():
        st.header("Contexto del problema")
st.markdown("""
    El seguro de automóvil es una de las líneas de negocio más expuestas a la variabilidad del riesgo.
    La correcta clasificación de un asegurado entre *perfil de riesgo alto* y perfil estándar impacta
    directamente en la rentabilidad de la cartera, la fijación de primas y la reserva técnica.

    La evaluación de riesgo depende en gran medida de variables tradicionales como la edad del conductor, el historial de siniestros y el tipo de vehículo. 
    Sin embargo, la base de pólizas de IRHEKUA Seguros contiene información crediticia, geográfica, de comportamiento y de uso del vehículo.""")
st.divider()

with st.container():
        st.header("Objetivo de la App")
st.markdown("""
    Esta aplicación tiene como propósito construir un pipeline sobre la cartera de pólizas de seguro de auto de IRHEKUA Seguros, que nos permita:

    1. *Explorar* la distribución y calidad de las variables disponibles en la base de pólizas.
    2. *Preprocesar* los datos: imputación de valores faltantes, detección y tratamiento de outliers,
       transformaciones y escalamiento.
    3. *Codificar* variables categóricas (nominales, ordinales y binarias) para su uso en modelos.
    4. *Modelar* el riesgo para predecir la variable riesgo_alto y estimar el costo_esperado_anual_mxn por póliza.

    El resultado esperado es un conjunto de métricas, modelos y visualizaciones que sean claves para la toma de decisiones.""")
st.divider()
st.markdown("Análisis y modelado de pólizas de seguro de auto. Carga tu base de datos para comenzar.")
#cargar base de datos
dataset = st.file_uploader(label="Sube el archivo CSV de pólizas", type=["csv"])
if dataset is None:
    st.stop()

st.write("Tu dataset se ha cargado correctamente 😃")
df = pd.read_csv(dataset)
st.write(df.head())
st.divider()
st.write("Descripción General de la base de datos:")
col1, col2 = st.columns(2)
col1.metric("Filas", df.shape[0])
col2.metric("Columnas", df.shape[1])
with st.expander("Descripción estadística"):
    st.dataframe(df.describe())
st.divider()

# 
@st.cache_data
def preprocesar(df_raw):
    df2 = df_raw.copy()

    # Imputación numérica 
    imputer = SimpleImputer(strategy="median")
    df2["score_crediticio"]   = imputer.fit_transform(df2[["score_crediticio"]]).ravel()
    df2["puntaje_riesgo_zona"] = imputer.fit_transform(df2[["puntaje_riesgo_zona"]]).ravel()

    moda_imputer = SimpleImputer(strategy="most_frequent")
    df2["segmento_marca"]       = moda_imputer.fit_transform(df2[["segmento_marca"]]).ravel()
    df2["mantenimiento_al_dia"] = moda_imputer.fit_transform(df2[["mantenimiento_al_dia"]]).ravel()
    df2["ocupacion"]            = moda_imputer.fit_transform(df2[["ocupacion"]]).ravel()

    # KNN para ingreso_mensual_mxn
    columnas_knn = ["ingreso_mensual_mxn", "dias_hasta_renovacion", "puntaje_riesgo_zona",
                    "prima_mensual_mxn", "deducible_pct", "edad_conductor", "edad_vehiculo_anios"]
    features_knn = df2[columnas_knn]
    mean_k = features_knn.mean()
    std_k  = features_knn.std().replace(0, 1)
    standardized = (features_knn - mean_k) / std_k
    knn_imputer = KNNImputer(n_neighbors=5)
    imputado = pd.DataFrame(knn_imputer.fit_transform(standardized),
                            columns=columnas_knn, index=df2.index)
    for col in columnas_knn:
        df2[col] = imputado[col] * std_k[col] + mean_k[col]

    #
    df2["km_por_anio"] = df2["km_anuales"] / df2["edad_vehiculo_anios"].replace(0, np.nan)

    # Detección de outliers
    cols_out = ["edad_conductor", "antiguedad_cliente_anios", "ingreso_mensual_mxn",
                "score_crediticio", "prima_mensual_mxn", "suma_asegurada_mxn",
                "deducible_pct", "historial_siniestros_3_anios", "km_anuales",
                "edad_vehiculo_anios", "dias_hasta_renovacion", "puntaje_riesgo_zona",
                "numero_siniestros_12m", "costo_esperado_anual_mxn"]
    outlier_detector = EllipticEnvelope(contamination=0.1)
    outlier_detector.fit(df2[cols_out])
    df2["outlier_elliptic"] = outlier_detector.predict(df2[cols_out])

    #Transformación log 
    for col in ["prima_mensual_mxn", "suma_asegurada_mxn", "ingreso_mensual_mxn"]:
        df2[col] = df2[col].clip(lower=0.01)
    log_t = FunctionTransformer(np.log)
    df2["log_prima_mensual_mxn"]   = log_t.transform(df2[["prima_mensual_mxn"]])
    df2["log_suma_asegurada_mxn"]  = log_t.transform(df2[["suma_asegurada_mxn"]])
    df2["log_ingreso_mensual_mxn"] = log_t.transform(df2[["ingreso_mensual_mxn"]])

    # Discretización
    df2["edad_conductor_bin"] = np.digitize(df2["edad_conductor"], bins=[25, 40, 66], right=True)

    # Escalamiento 
    minmax = MinMaxScaler()
    df2[["deducible_pct", "score_crediticio"]] = minmax.fit_transform(df2[["deducible_pct", "score_crediticio"]])

    standard = StandardScaler()
    df2[["puntaje_riesgo_zona"]] = standard.fit_transform(df2[["puntaje_riesgo_zona"]])

    robust = RobustScaler()
    cols_robust = ["log_ingreso_mensual_mxn", "log_prima_mensual_mxn", "log_suma_asegurada_mxn"]
    df2[cols_robust] = robust.fit_transform(df2[cols_robust])

    # Codificación categóricas nominales
    df_nominal = df2[["sexo", "estado_civil", "ocupacion", "zona_residencia", "region",
                       "tipo_vehiculo", "uso_vehiculo", "metodo_pago", "canal_venta"]]
    encoded_features = []
    for n in df_nominal.columns:
        mlb = MultiLabelBinarizer()
        columna = df_nominal[n].apply(lambda x: [x])
        trans = mlb.fit_transform(columna)
        col_df = pd.DataFrame(trans, columns=[f"{n}_{c}" for c in mlb.classes_], index=df_nominal.index)
        encoded_features.append(col_df)
    df_encoded_nominal = pd.concat(encoded_features, axis=1)

    # Codificación ordinales 
    escala_clase_costo    = {"Bajo": 0, "Medio": 1, "Alto": 2}
    escala_nivel_estudios = {"Secundaria": 0, "Preparatoria": 1, "Licenciatura": 2, "Posgrado": 3}
    escala_segmento_marca = {"Economico": 0, "Medio": 1, "Premium": 2}

    df2["nivel_estudios_enc"] = df2["nivel_estudios"].replace(escala_nivel_estudios)
    df2["segmento_marca_enc"] = df2["segmento_marca"].replace(escala_segmento_marca)
    df2["clase_costo_enc"]    = df2["clase_costo"].replace(escala_clase_costo)

    # Variables binarias 
    for col_bin in ["tiene_gps", "asistencia_vial", "mantenimiento_al_dia"]:
        df2[col_bin] = df2[col_bin].replace({"Si": 1, "No": 0})

    # matriz completa para modelos
    df_numericas = df2.select_dtypes(include="number")
    df_final = pd.concat([df_numericas, df_encoded_nominal], axis=1)

    # Eliminar duplicados de columnas
    df_final = df_final.loc[:, ~df_final.columns.duplicated()]

    for target in ["costo_esperado_anual_mxn", "riesgo_alto"]:
        if target in df_final.columns:
            col_data = df_final.pop(target)
            df_final[target] = col_data

    return df2, df_final, df_encoded_nominal

# preprocesamiento
with st.spinner("Preprocesando datos..."):
    df2, df_final, df_encoded_nominal = preprocesar(df)

# -----------------------------------------------------------------------------------------------------------------------
# SIDEBAR
opcion = st.sidebar.radio(
    "Selecciona una sección",
    ["—", "Exploración Variables", "Preprocesamiento de Variables",
     "Codificación de Variables Categóricas", "Reducción de Dimensionalidad",
     "Regresión Lineal", "Árboles y Random Forest", "Procesamiento de Imágenes"],
    index=0
)

# ----------------------------------------------------------------------------------------------------------------
# EXPLORACIÓN
if opcion == "Exploración Variables":
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋Tipos de variables", "❓ Valores faltantes", "📊 Histogramas",
        "📦 Boxplots", "🔗 Correlaciones", "⚖️ Balance riesgo_alto"
    ])

    with tab1:
        st.header("Tipos de datos")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total variables", len(df.columns))
        col2.metric("Variables Numéricas", len(df.select_dtypes(include="number").columns))
        col3.metric("Variables Categóricas", len(df.select_dtypes(exclude="number").columns))
        variable = st.selectbox("Selecciona una variable", df.columns)
        clasificacion = "Numérica" if pd.api.types.is_numeric_dtype(df[variable]) else "Categórica"
        st.write(f"**La variable {variable} es de tipo {clasificacion}**")
        st.write(df[variable].head(10))
        tipos = pd.DataFrame({
            "Variable": df.columns,
            "Tipo": df.dtypes.astype(str),
            "Clasificación": ["Numérica" if pd.api.types.is_numeric_dtype(df[col]) else "Categórica" for col in df.columns]
        })
        st.dataframe(tipos)

    with tab2:
        st.header("Variables con valores faltantes")
        vals = df.isnull().sum()
        pct  = (vals / len(df)) * 100
        df_falt = pd.DataFrame({"Faltantes": vals, "Porcentaje": pct})
        df_falt = df_falt[df_falt["Faltantes"] > 0].sort_values("Faltantes", ascending=False)
        st.dataframe(df_falt.style.format({"Porcentaje": "{:.2f}%"}), use_container_width=True)
        fig, ax = plt.subplots(figsize=(10, 4))
        df_falt["Porcentaje"].plot(kind="bar", ax=ax, color="#c6f093", edgecolor="white")
        ax.set_ylabel("% Faltantes")
        ax.set_title("Porcentaje de valores faltantes por variable")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab3:
        st.header("Histogramas")
        numericas = df.select_dtypes(include=np.number).columns
        variable = st.selectbox("Selecciona una variable", numericas, key="hist_var")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(df[variable], kde=True, ax=ax, color="#c6f093")
        ax.set_title(f"Histograma de {variable}"); ax.set_ylabel("Número de pólizas")
        st.pyplot(fig); plt.close()

    with tab4:
        st.header("Boxplots")
        numericas = df.select_dtypes(include=np.number).columns
        variable = st.selectbox("Selecciona variable", numericas, key="box_var")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(x=df[variable], ax=ax, color="#c6f093")
        ax.set_title(f"Boxplot de {variable}")
        st.pyplot(fig); plt.close()

    with tab5:
        st.header("Matriz de correlación")
        numericas = df.select_dtypes(include=np.number)
        for metodo, titulo in [("pearson", "Pearson"), ("spearman", "Spearman")]:
            st.subheader(f"Mapa de correlación {titulo}")
            corr = numericas.corr(method=metodo)
            fig = plt.figure(figsize=(15, 10))
            sns.heatmap(corr, annot=True, linewidths=1, cmap="Greens")
            st.pyplot(fig); plt.close()

    with tab6:
        st.subheader("Distribución de riesgo_alto")
        conteo = df["riesgo_alto"].value_counts()
        st.write(conteo)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(x=df["riesgo_alto"], ax=ax, color="#c6f093")
        ax.set_title("Balance de clases")
        st.pyplot(fig); plt.close()

# -----------------------------------------------------------------------------------------------------------------
# PREPROCESAMIENTO 
elif opcion == "Preprocesamiento de Variables":
    st.header("Preprocesamiento de datos")
    st.success(" El preprocesamiento se ejecutó automáticamente al cargar el dataset.")

    st.subheader("Métodos de imputación aplicados")
    resumen = pd.DataFrame({
        "Variable": ["score_crediticio", "puntaje_riesgo_zona", "segmento_marca",
                     "mantenimiento_al_dia", "ocupacion", "ingreso_mensual_mxn"],
        "Tipo": ["Numérica", "Numérica", "Categórica", "Categórica", "Categórica", "Numérica"],
        "Método": ["Mediana", "Mediana", "Moda", "Moda", "Moda", "KNN (k=5)"]
    })
    st.dataframe(resumen, use_container_width=True)

    st.subheader("Variable nueva: km_por_anio")
    st.info("km_anuales / edad_vehiculo_anios — mayor valor indica mayor exposición a siniestros.")
    st.dataframe(df2[["km_anuales", "edad_vehiculo_anios", "km_por_anio"]].head())
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df2["km_por_anio"].dropna(), kde=True, ax=ax, color="#c6f093")
    ax.set_title("Distribución de km_por_anio")
    st.pyplot(fig); plt.close()

    st.subheader("Outliers detectados (Elliptic Envelope)")
    n_out = (df2["outlier_elliptic"] == -1).sum()
    st.info("""Detección de outliers con Elliptic Envelope nos permite detectar combinaciones atípicas entre variables. Un cliente puede tener valores normales en cada variable por separado, pero su combinación puede resultar inusual.
        
Consideraciones:
- Usamos contamination=0.1, lo que significa que asumimos que aproximadamente el **10% de las pólizas** puede tener valores atípicos.
- Las variables se estandarizan antes del análisis para que variables con valores grandes no dominen sobre las de valores bajos. Después se devuelven a su escala original.
    
**¿Por qué transformamos y no eliminamos?**
            
 Los registros extremos corresponden a perfiles reales de asegurados. Eliminarlos sesgaría los datos. La transformación logarítmica
comprime las colas y acerca las distribuciones a la normal, y se aplica a: prima_mensual_mxn, suma_asegurada_mxn e ingreso_mensual_mxn.""")
    st.metric("Outliers detectados", n_out)
    st.dataframe(df2[df2["outlier_elliptic"] == -1].head(10))

    st.subheader("Transformaciones log aplicadas")
    st.dataframe(df2[["prima_mensual_mxn", "log_prima_mensual_mxn","suma_asegurada_mxn", "log_suma_asegurada_mxn","ingreso_mensual_mxn", "log_ingreso_mensual_mxn"]].head())

    st.subheader("Discretización de edad_conductor")
    st.info(""" **¿Por qué es necesario discretizar?**
    
    La discretización se realiza en la escala original de la variable.

    La variable discretizada es `edad_conductor`, lo que permite interpretar la edad de los 
    clientes como parte de grupos en lugar de un valor continuo, facilitando el análisis 
    por segmentos de riesgo.""")

    st.dataframe(df2[["edad_conductor", "edad_conductor_bin"]].head(10))

    st.subheader("Escalamiento aplicado")
    st.dataframe({"Escalador": ["MinMaxScaler", "StandardScaler", "RobustScaler"],
                  "Variables": ["deducible_pct, score_crediticio","puntaje_riesgo_zona","log_ingreso, log_prima, log_suma_asegurada"]})

# -----------------------------------------------------------------------------------------------------------------------
# CODIFICACIÓN CATEGÓRICAS

elif opcion == "Codificación de Variables Categóricas":
    st.header("Codificación de variables Categóricas")

    tab1, tab2, tab3 = st.tabs(["Nominales", "Ordinales", "Binarias"])

    with tab1:
        st.subheader("Variables Nominales (One-Hot Encoding)")
        st.write("sexo, estado_civil, ocupacion, zona_residencia, region, tipo_vehiculo, uso_vehiculo, metodo_pago, canal_venta")
        st.dataframe(df_encoded_nominal.head())
        corr_costo = pd.concat([df_encoded_nominal, df2["costo_esperado_anual_mxn"]], axis=1).corr()["costo_esperado_anual_mxn"].sort_values(ascending=False)
        st.write("Correlación con costo_esperado_anual_mxn")
        st.dataframe(corr_costo)
        corr_riesgo = pd.concat([df_encoded_nominal, df2["riesgo_alto"]], axis=1).corr()["riesgo_alto"].sort_values(ascending=False)
        st.write("Correlación con riesgo_alto")
        st.dataframe(corr_riesgo)

    with tab2:
        st.subheader("Variables Ordinales")
        st.write("nivel_estudios: Secundaria(0) Preparatoria(1) Licenciatura(2) Posgrado(3)")
        st.write("segmento_marca: Economico(0) Medio(1) Premium(2)")
        st.write("clase_costo:Bajo(0) Medio(1) Alto(2)")
        st.dataframe(df2[["nivel_estudios", "nivel_estudios_enc",
                           "segmento_marca", "segmento_marca_enc",
                           "clase_costo", "clase_costo_enc"]].head())

    with tab3:
        st.subheader("Variables Binarias (Si/No: 1/0)")
        st.dataframe(df2[["tiene_gps", "asistencia_vial", "mantenimiento_al_dia", "riesgo_alto"]].head())
        for col_bin in ["tiene_gps", "asistencia_vial", "mantenimiento_al_dia"]:
            c1, c2 = st.columns(2)
            c1.metric(f"{col_bin} — valor 0", int((df2[col_bin] == 0).sum()))
            c2.metric(f"{col_bin} — valor 1", int((df2[col_bin] == 1).sum()))

# --------------------------------------------------------------------------------------------------------------------
# PCA

elif opcion == "Reducción de Dimensionalidad":
    st.header("Reducción de Dimensionalidad (PCA)")

    num_cols = [c for c in df_final.select_dtypes(include=np.number).columns
                if c not in ["riesgo_alto", "costo_esperado_anual_mxn", "outlier_elliptic"]]
    matriz = df_final[num_cols].fillna(df_final[num_cols].median())

    scaler_pca = StandardScaler()
    mat_std = scaler_pca.fit_transform(matriz)

    n_comp = st.slider("Número de Componentes:", min_value=2, max_value=min(10, len(num_cols)), value=2)
    pca = PCA(n_components=n_comp, whiten=True)
    mat_pca = pca.fit_transform(mat_std)

    col1, col2, col3 = st.columns(3)
    col1.metric("Variables originales", len(num_cols))
    col2.metric("Componentes seleccionados", n_comp)
    col3.metric("Varianza explicada", f"{np.sum(pca.explained_variance_ratio_)*100:.2f}%")

    tab_res, tab_graf = st.tabs(["Varianza", "Gráfico PCA"])
    with tab_res:
        var_df = pd.DataFrame({
            "Componente": [f"PC{i+1}" for i in range(n_comp)],
            "Varianza Individual": pca.explained_variance_ratio_,
            "Varianza Acumulada": np.cumsum(pca.explained_variance_ratio_)
        })
        st.dataframe(var_df.style.format({
            "Varianza Individual": "{:.4f}", "Varianza Acumulada": "{:.4f}"
        }), use_container_width=True)

    with tab_graf:
        pca_df = pd.DataFrame(mat_pca[:, :2], columns=["PC1", "PC2"])
        pca_df["riesgo_alto"] = df["riesgo_alto"].values
        fig, ax = plt.subplots(figsize=(8, 5))
        scatter = ax.scatter(pca_df["PC1"], pca_df["PC2"], c=pca_df["riesgo_alto"],
                             cmap="viridis", alpha=0.6, edgecolor="white", linewidth=0.5)
        ax.legend(*scatter.legend_elements(), title="riesgo_alto")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.set_title("PCA de pólizas coloreado por riesgo_alto")
        ax.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig); plt.close()

# -----------------------------------------------------------------------------------------------------------------------
# Regresión Lineal
elif opcion == "Regresión Lineal":
    st.header("Modelado por Regresión Lineal")

    default_vars = ["log_suma_asegurada_mxn", "segmento_marca_enc",
                    "numero_siniestros_12m", "log_prima_mensual_mxn",
                    "historial_siniestros_3_anios"]

    todas_num = [c for c in df_final.select_dtypes(include=np.number).columns
                 if c not in ["costo_esperado_anual_mxn", "riesgo_alto", "outlier_elliptic"]]

    target_var = st.selectbox("Variable objetivo (Y):", ["costo_esperado_anual_mxn"])
    defaults_disponibles = [v for v in default_vars if v in todas_num]
    selected_features = st.multiselect("Variables predictoras (X):", options=todas_num,
                                        default=defaults_disponibles)

    if not selected_features:
        st.warning("Selecciona al menos una variable predictora.")
    else:
        data_reg = df_final[selected_features + [target_var]].dropna()
        X = data_reg[selected_features]
        y = data_reg[target_var]

        test_size = st.slider("Tamaño del conjunto de prueba:", 0.1, 0.5, 0.2, 0.05)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        model_lr = LinearRegression()
        model_lr.fit(X_train, y_train)
        y_pred = model_lr.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2   = r2_score(y_test, y_pred)

        c1, c2, c3 = st.columns(3)
        c1.metric("R²", f"{r2:.4f}")
        c2.metric("MAE", f"{mae:.2f}")
        c3.metric("RMSE", f"{rmse:.2f}")

        tab_coef, tab_graf = st.tabs(["Coeficientes", "Real vs Predicho"])
        with tab_coef:
            coef_df = pd.DataFrame({"Variable": selected_features, "Coeficiente": model_lr.coef_}).sort_values("Coeficiente", ascending=False)
            st.write(f"Intercepto: {model_lr.intercept_:.4f}")
            st.dataframe(coef_df, use_container_width=True)
        with tab_graf:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(y_test, y_pred, color="#c6f093", alpha=0.6, edgecolor="black")
            lims = [y_test.min(), y_test.max()]
            ax.plot(lims, lims, "r--", linewidth=2, label="Línea perfecta")
            ax.set_xlabel("Valores Reales"); ax.set_ylabel("Valores Predichos")
            ax.set_title(f"Regresión para {target_var}")
            ax.legend(); ax.grid(True, alpha=0.3)
            st.pyplot(fig); plt.close()

#-----------------------------------------------------------------------------------------------------------------
# ÁRBOLES Y RANDOM FOREST
elif opcion == "Árboles y Random Forest":
    st.header("Árboles de Decisión y Random Forest")

    features_reg = ["edad_conductor", "antiguedad_cliente_anios", "log_ingreso_mensual_mxn",
                    "score_crediticio", "log_prima_mensual_mxn", "log_suma_asegurada_mxn",
                    "deducible_pct", "historial_siniestros_3_anios", "km_anuales",
                    "edad_vehiculo_anios", "dias_hasta_renovacion", "puntaje_riesgo_zona",
                    "numero_siniestros_12m", "km_por_anio", "edad_conductor_bin"]
    features_clf = ["log_suma_asegurada_mxn", "segmento_marca_enc",
                    "numero_siniestros_12m", "log_prima_mensual_mxn",
                    "historial_siniestros_3_anios"]

    # Filtrar solo columnas que existan en df_final
    features_reg = [f for f in features_reg if f in df_final.columns]
    features_clf = [f for f in features_clf if f in df_final.columns]

    tab_reg, tab_clf = st.tabs(["Regresión (costo)", "Clasificación (riesgo_alto)"])

    with tab_reg:
        st.subheader("Predicción de costo_esperado_anual_mxn")
        data_r = df_final[features_reg + ["costo_esperado_anual_mxn"]].dropna()
        X_r = data_r[features_reg]; y_r = data_r["costo_esperado_anual_mxn"]
        Xtr, Xte, ytr, yte = train_test_split(X_r, y_r, test_size=0.2, random_state=42)

        dt_reg = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, min_samples_split=20, random_state=42)
        rf_reg = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
        dt_reg.fit(Xtr, ytr); rf_reg.fit(Xtr, ytr)

        for nombre, modelo in [("Decision Tree", dt_reg), ("Random Forest", rf_reg)]:
            pred = modelo.predict(Xte)
            st.write(f"**{nombre}** — MAE: {mean_absolute_error(yte, pred):.2f} | RMSE: {np.sqrt(mean_squared_error(yte, pred)):.2f} | R²: {r2_score(yte, pred):.4f}")

        st.subheader("Importancia de variables (Random Forest Regresión)")
        imp = pd.Series(rf_reg.feature_importances_, index=features_reg).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        imp.plot(kind="bar", ax=ax, color="#c6f093", edgecolor="black")
        ax.set_title("Feature Importance — Random Forest Regresión")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab_clf:
        st.subheader("Clasificación de riesgo_alto")
        data_c = df_final[features_clf + ["riesgo_alto"]].dropna()
        X_c = data_c[features_clf]; y_c = data_c["riesgo_alto"]
        Xtr, Xte, ytr, yte = train_test_split(X_c, y_c, test_size=0.2, random_state=42)

        dt_clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=42)
        rf_clf = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1)
        dt_clf.fit(Xtr, ytr); rf_clf.fit(Xtr, ytr)

        for nombre, modelo in [("Decision Tree", dt_clf), ("Random Forest", rf_clf)]:
            pred = modelo.predict(Xte)
            st.write(f"**{nombre}** — Accuracy: {accuracy_score(yte, pred):.4f} | Precision: {precision_score(yte, pred):.4f} | Recall: {recall_score(yte, pred):.4f} | F1: {f1_score(yte, pred):.4f}")
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(confusion_matrix(yte, pred), annot=True, fmt="d", cmap="Greens", ax=ax)
            ax.set_title(f"Matriz de confusión — {nombre}")
            st.pyplot(fig); plt.close()

        st.subheader("Importancia de variables (Random Forest Clasificación)")
        imp_c = pd.Series(rf_clf.feature_importances_, index=features_clf).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        imp_c.plot(kind="bar", ax=ax, color="#c6f093", edgecolor="black")
        ax.set_title("Feature Importance — Random Forest Clasificación")
        plt.tight_layout(); st.pyplot(fig); plt.close()
#-----------------------------------------------------------------------------------------------------------------------------------------------
# Imagenes
elif opcion == "Procesamiento de Imágenes":
    from PIL import Image, ImageFilter, ImageEnhance
    import io

    st.header("Procesamiento de Imágenes de Vehículos / Siniestros")
    imagen_cargada = st.file_uploader("Sube una imagen de vehículo o siniestro", type=["jpg", "jpeg", "png"])

    if imagen_cargada:
        img = Image.open(imagen_cargada).convert("RGB")
        st.subheader("Imagen original")
        st.image(img, use_container_width=True)

        st.subheader("Transformaciones")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.write("**Resize (300×200)**")
            st.image(img.resize((300, 200)))

        with col2:
            w, h = img.size
            st.write("**Crop (centro)**")
            st.image(img.crop((w//4, h//4, 3*w//4, 3*h//4)))

        with col3:
            st.write("**Blur**")
            st.image(img.filter(ImageFilter.GaussianBlur(radius=3)))

        with col4:
            st.write("**Sharpening**")
            st.image(ImageEnhance.Sharpness(img).enhance(3.0))

        st.subheader("Histograma de color")
        img_arr = np.array(img)
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, color in enumerate(["red", "green", "blue"]):
            ax.plot(np.histogram(img_arr[:,:,i], bins=256, range=(0,256))[0], color=color, alpha=0.7, label=color.capitalize())
        ax.set_title("Histograma de canales RGB"); ax.set_xlabel("Valor de pixel"); ax.set_ylabel("Frecuencia")
        ax.legend(); st.pyplot(fig); plt.close()
    else:
        st.info("Sube una imagen para ver las transformaciones disponibles.")
