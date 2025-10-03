import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve
import lightgbm as lgb
import os

# Diccionario de mapeo de columnas por misión
MAPPING_COLUMNAS = {
    "KEPLER": {
        "star_id": "kepid",
        "disposition": "koi_disposition",
        "orbital_period": "koi_period",
        "transit_duration": "koi_duration",
        "transit_depth": "koi_depth",
        "planet_radius": "koi_prad",
        "planet_eq_temp": "koi_teq",
        "insolation_flux": "koi_insol",
        "stellar_eff_temp": "koi_steff",
        "stellar_logg": "koi_slogg",
        "stellar_radius": "koi_srad",
        "score": "koi_score"
    },
    "TESS": {
        "star_id": "tid",
        "disposition": "tfopwg_disp",
        "orbital_period": "pl_orbper",
        "transit_duration": "pl_trandurh",
        "transit_depth": "pl_trandep",
        "planet_radius": "pl_rade",
        "planet_eq_temp": "pl_eqt",
        "insolation_flux": "pl_insol",
        "stellar_eff_temp": "st_teff",
        "stellar_logg": "st_logg",
        "stellar_radius": "st_rad",
        "score": "tce_score"  # Asumiendo que existe, si no se puede ajustar
    },
    "K2": {
        "star_id": "epic_hostname",
        "disposition": "disposition",
        "orbital_period": "pl_orbper",
        "transit_duration": "pl_trandur",
        "transit_depth": "pl_trandep",
        "planet_radius": "pl_rade",
        "planet_eq_temp": "pl_eqt",
        "insolation_flux": "pl_insol",
        "stellar_eff_temp": "st_teff",
        "stellar_logg": "st_logg",
        "stellar_radius": "st_rad",
        "score": "score"  # Asumiendo que existe, si no se puede ajustar
    }
}

# Valores de disposición por misión
DISPOSITION_VALUES = {
    "KEPLER": {
        "confirmed": "CONFIRMED",
        "false_positive": "FALSE POSITIVE",
        "candidate": "CANDIDATE"
    },
    "TESS": {
        "confirmed": "CP",  # Confirmed Planet
        "false_positive": "FP",  # False Positive
        "candidate": "PC"  # Planet Candidate
    },
    "K2": {
        "confirmed": "CONFIRMED",
        "false_positive": "FALSE POSITIVE",
        "candidate": "CANDIDATE"
    }
}

def seleccionar_mision():
    """
    Permite al usuario seleccionar el tipo de misión (KEPLER, TESS, K2)
    """
    print("=== Selección de Misión ===")
    print("\nSeleccione el tipo de misión de datos:")
    print("1. KEPLER")
    print("2. TESS")
    print("3. K2")
    
    while True:
        opcion = input("\nIngrese el número de opción (1-3): ").strip()
        if opcion == "1":
            return "KEPLER"
        elif opcion == "2":
            return "TESS"
        elif opcion == "3":
            return "K2"
        else:
            print("❌ Error: Opción inválida. Ingrese 1, 2 o 3.")

def renombrar_columnas(df, mision):
    """
    Renombra las columnas del DataFrame a un formato estándar usando el mapeo de la misión.
    """
    mapping_inverso = {v: k for k, v in MAPPING_COLUMNAS[mision].items()}
    
    # Columnas a renombrar que existen en el DataFrame
    columnas_a_renombrar = {col: mapping_inverso[col] for col in df.columns if col in mapping_inverso}
    
    if columnas_a_renombrar:
        df.rename(columns=columnas_a_renombrar, inplace=True)
        print(f"\n✅ Columnas estandarizadas para la misión {mision}.")
        # print(f"Mapeo aplicado: {columnas_a_renombrar}")
    
    return df

def solicitar_path_evaluar():
    """
    Solicita al usuario el path del archivo CSV a evaluar
    """
    print("\n=== Configuración de archivo a evaluar ===")
    
    while True:
        path_evaluar = input("Ingrese el path del archivo CSV con casos a evaluar: ").strip()
        path_evaluar = path_evaluar.replace('"', '')
        if os.path.exists(path_evaluar) and path_evaluar.endswith('.csv'):
            break
        else:
            print("❌ Error: El archivo no existe o no es un archivo CSV. Intente nuevamente.")
    
    return path_evaluar

def validar_csv(df, nombre_archivo, mision):
    """
    Valida que el CSV tenga las columnas necesarias según la misión seleccionada
    """
    print(f"\n--- Validando {nombre_archivo} para misión {mision} ---")
    
    # Obtener columnas requeridas según la misión
    # Ahora usamos los nombres estándar
    columnas_requeridas = [
        "disposition", 
        "orbital_period", 
        "transit_duration", 
        "transit_depth", 
        "planet_radius"
    ]
    
    # Agregar score si existe en el dataframe
    if "score" in df.columns:
        columnas_requeridas.append("score")
    
    print(f"Forma del dataset: {df.shape}")
    print(f"Columnas disponibles: {len(df.columns)}")
    
    # Verificar columnas requeridas
    columnas_faltantes = [col for col in columnas_requeridas if col not in df.columns]
    
    if columnas_faltantes:
        print(f"❌ Advertencia: Faltan las siguientes columnas: {columnas_faltantes}")
        print(f"Columnas estándar esperadas: {columnas_requeridas}")
        return False
    else:
        print("✅ Todas las columnas requeridas están presentes")
    
    # Verificar valores nulos en columnas importantes
    valores_nulos = df[columnas_requeridas].isnull().sum()
    print(f"\nValores nulos por columna:")
    for col, nulos in valores_nulos.items():
        print(f"  {col}: {nulos}")
    
    return True

def filtrar_datos_relevantes(df, mision, es_entrenamiento=True):
    """
    Filtra los datos relevantes según el tipo de dataset y la misión seleccionada
    """
    print(f"\n--- Filtrando datos relevantes ({'entrenamiento' if es_entrenamiento else 'evaluación'}) para misión {mision} ---")
    
    # Obtener columnas importantes según la misión
    cols_importantes = [
        "disposition", 
        "orbital_period", 
        "transit_duration", 
        "transit_depth", 
        "planet_radius"
    ]
    
    # Agregar score si existe
    if "score" in df.columns:
        cols_importantes.append("score")
    
    # Eliminar filas con valores nulos en columnas importantes
    df_clean = df.dropna(subset=cols_importantes).copy()
    print(f"Filas después de eliminar nulos: {df_clean.shape[0]} (de {df.shape[0]} originales)")
    
    disposition_col = "disposition"

    if es_entrenamiento:
        # Para entrenamiento, usar casos confirmados y falsos positivos según la misión
        confirmed_val = DISPOSITION_VALUES[mision]["confirmed"]
        false_positive_val = DISPOSITION_VALUES[mision]["false_positive"]
        # Incluir también los candidatos en el entrenamiento
        candidate_val = DISPOSITION_VALUES[mision]["candidate"]
        
        df_clean = df_clean[df_clean[disposition_col].isin([confirmed_val, false_positive_val, candidate_val])].copy()
        
        # Mapeo para clasificación multiclase (0, 1, 2)
        class_mapping = {false_positive_val: 0, candidate_val: 1, confirmed_val: 2}
        df_clean['is_exoplanet'] = df_clean[disposition_col].map(class_mapping)
        
        print(f"Casos de entrenamiento: {df_clean.shape[0]}")
        # Mostrar la distribución con etiquetas claras
        class_distribution = df_clean['is_exoplanet'].value_counts().sort_index()
        print(f"Distribución de clases: 0={false_positive_val}, 1={candidate_val}, 2={confirmed_val}")
        print(class_distribution.to_dict())

    else:
        # Para evaluación, mantener todos los casos
        print(f"Casos a evaluar: {df_clean.shape[0]}")
        if disposition_col in df_clean.columns:
            print(f"Valores de disposición encontrados: {df_clean[disposition_col].value_counts().to_dict()}")
    
    return df_clean

def main():
    """
    Función principal que ejecuta todo el pipeline de machine learning
    con selección de misión y archivo fijo de casos confirmados
    """
    print("=== Iniciando análisis de exoplanetas ===")
    
    # PASO 1: Seleccionar misión
    mision = seleccionar_mision()
    print(f"\n✅ Misión seleccionada: {mision}")
    
    # PASO 2: Solicitar path del archivo a evaluar
    path_evaluar = solicitar_path_evaluar()
    
    # PASO 3: Cargar y validar archivos CSV
    print("\n1. Cargando y validando archivos CSV...")
    
    # Cargar archivo fijo de casos confirmados
    path_confirmados = "casos_confirmados.csv"
    if not os.path.exists(path_confirmados):
        print(f"❌ Error: No se encontró el archivo {path_confirmados} en la carpeta raíz.")
        print("Por favor, asegúrese de que el archivo 'casos_confirmados.csv' esté en la misma carpeta que este script.")
        return None, None, None, None
    
    print(f"\nCargando archivo de casos confirmados: {path_confirmados}")
    df_confirmados = pd.read_csv(path_confirmados, comment='#')
    df_confirmados = renombrar_columnas(df_confirmados, "KEPLER") # Asumimos que este archivo es siempre KEPLER
    validar_csv(df_confirmados, "casos_confirmados", "KEPLER")
    
    # Cargar archivo de casos a evaluar
    print(f"\nCargando archivo de casos a evaluar: {path_evaluar}")
    df_evaluar = pd.read_csv(path_evaluar, comment='#')
    df_evaluar = renombrar_columnas(df_evaluar, mision)
    validar_csv(df_evaluar, "casos_evaluar", mision)
    
    # PASO 4: Filtrar datos relevantes
    print("\n2. Filtrando datos relevantes...")
    
    # Filtrar datos de entrenamiento (casos confirmados)
    df_train_clean = filtrar_datos_relevantes(df_confirmados, "KEPLER", es_entrenamiento=True)
    
    # Filtrar datos de evaluación (casos a evaluar)
    df_eval_clean = filtrar_datos_relevantes(df_evaluar, mision, es_entrenamiento=False)
    
    # PASO 5: Preparar características para entrenamiento
    print("\n3. Preparando características para entrenamiento...")
    
    # Preparar características de entrenamiento (X_train, y_train)
    features_train = df_train_clean.select_dtypes(include=np.number)
    
    # Eliminar columnas que no son características
    star_id_col = "star_id"
    columns_to_drop = [star_id_col, 'is_exoplanet']
    features_train = features_train.drop(columns=[col for col in columns_to_drop if col in features_train.columns], errors='ignore')
    
    X_train = features_train
    y_train = df_train_clean['is_exoplanet']
    
    print("Forma de las características de entrenamiento (X_train):", X_train.shape)
    print("Forma del objetivo de entrenamiento (y_train):", y_train.shape)
    print("\nDistribución de clases en entrenamiento:")
    print(y_train.value_counts())
    print(f"\nCaracterísticas utilizadas: {list(X_train.columns)}")
    
    # PASO 6: Selección de características (eliminar alta correlación)
    print("\n4. Seleccionando características...")
    
    corr_matrix = X_train.corr().abs()
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper_triangle.columns if any(upper_triangle[column] > 0.95)]
    
    X_train = X_train.drop(columns=to_drop)
    
    print(f"\nSe eliminaron {len(to_drop)} columnas por alta correlación: {to_drop}")
    print("Nueva forma de X_train:", X_train.shape)
    
    # PASO 7: Entrenamiento del modelo LightGBM
    print("\n5. Entrenando modelo LightGBM...")
    
    # Inicializar el modelo
    lgbm = lgb.LGBMClassifier(
        objective='multiclass',  # Cambiado a multiclase
        num_class=3,             # Especificar el número de clases
        random_state=42
    )
    
    # Entrenar el modelo
    lgbm.fit(X_train, y_train)
    
    print("\n¡Modelo LightGBM entrenado exitosamente!")
    
    # PASO 8: Evaluación de casos nuevos
    print("\n6. Evaluando casos nuevos...")
    
    # Preparar características de evaluación
    features_eval = df_eval_clean.select_dtypes(include=np.number)
    
    # Eliminar columnas que no son características
    columns_to_drop_eval = [star_id_col]
    features_eval = features_eval.drop(columns=[col for col in columns_to_drop_eval if col in features_eval.columns], errors='ignore')
    
    # Asegurar que las columnas coincidan con las de entrenamiento
    # Eliminar columnas que no están en X_train
    columns_to_drop = [col for col in features_eval.columns if col not in X_train.columns]
    features_eval = features_eval.drop(columns=columns_to_drop)
    
    # Agregar columnas faltantes con valores 0
    columns_to_add = [col for col in X_train.columns if col not in features_eval.columns]
    for col in columns_to_add:
        features_eval[col] = 0
    
    # Reordenar columnas para que coincidan con X_train
    features_eval = features_eval[X_train.columns]
    
    X_eval = features_eval
    print(f"Forma de las características de evaluación: {X_eval.shape}")
    
    # Realizar predicciones
    y_pred_eval = lgbm.predict(X_eval)
    y_pred_proba_eval = lgbm.predict_proba(X_eval) # Ahora devuelve probabilidades para las 3 clases
    
    # PASO 9: Mostrar resultados
    print("\n7. Resultados de la evaluación...")
    
    # Mapeo de predicción numérica a texto
    pred_text_mapping = {0: 'Falso Positivo', 1: 'Candidato', 2: 'Exoplaneta Confirmado'}
    
    # Crear DataFrame con resultados
    resultados = df_eval_clean.copy()
    resultados['prediccion'] = y_pred_eval
    # Extraer la probabilidad de cada clase
    resultados['prob_falso_positivo'] = y_pred_proba_eval[:, 0]
    resultados['prob_candidato'] = y_pred_proba_eval[:, 1]
    resultados['prob_exoplaneta'] = y_pred_proba_eval[:, 2] # Usaremos esta para el ranking
    resultados['prediccion_texto'] = resultados['prediccion'].map(pred_text_mapping)
    
    print(f"\n--- Resumen de Predicciones para misión {mision} ---")
    print(f"Total de casos evaluados: {len(resultados)}")
    pred_counts = resultados['prediccion_texto'].value_counts()
    print(f"Predicciones de Exoplanetas Confirmados: {pred_counts.get('Exoplaneta Confirmado', 0)}")
    print(f"Predicciones de Candidatos: {pred_counts.get('Candidato', 0)}")
    print(f"Predicciones de Falsos Positivos: {pred_counts.get('Falso Positivo', 0)}")

    # Mostrar casos con mayor probabilidad de ser exoplanetas
    print(f"\n--- Top 10 casos con mayor probabilidad de ser exoplanetas ---")
    
    period_col = "orbital_period"
    depth_col = "transit_depth"
    
    # Seleccionar columnas disponibles
    display_columns = [star_id_col, period_col, depth_col, 'prob_exoplaneta', 'prediccion_texto']
    available_columns = [col for col in display_columns if col in resultados.columns]
    
    top_exoplanetas = resultados.nlargest(10, 'prob_exoplaneta')[available_columns]
    print(top_exoplanetas.to_string(index=False))
    
    # PASO 9.1: Guardar resultados en CSV
    print("\nGuardando resultados en 'resultados_evaluacion.csv'...")
    try:
        df_export = pd.DataFrame()
        df_export['identificador_estrella'] = resultados.get(star_id_col, 'N/A')
        df_export['clasificacion_predicha'] = resultados['prediccion_texto']
        df_export['probabilidad_exoplaneta'] = resultados['prob_exoplaneta']
        
        # Guardar el archivo
        df_export.to_csv('resultados_evaluacion.csv', index=False)
        print("✅ Resultados guardados exitosamente.")
    
    except Exception as e:
        print(f"❌ Error al guardar el archivo CSV: {e}")


    # PASO 10: Crear visualizaciones
    print("\n8. Generando visualizaciones...")
    
    # Distribución de probabilidades
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    sns.histplot(resultados['prob_exoplaneta'], bins=30, kde=True, color='green')
    plt.title(f'Distribución de Probabilidades - Misión {mision}')
    plt.xlabel('Probabilidad')
    plt.ylabel('Conteo')
    
    plt.subplot(2, 2, 2)
    predicciones_counts = pd.Series(y_pred_eval).value_counts().sort_index()
    
    # Crear etiquetas dinámicamente basadas en las predicciones existentes (0, 1, 2)
    pie_labels = [pred_text_mapping.get(i, f'Clase {i}') for i in predicciones_counts.index]
    
    # Solo generar el gráfico si hay predicciones
    if not predicciones_counts.empty:
        plt.pie(predicciones_counts.values, labels=pie_labels, autopct='%1.1f%%')
    plt.title('Distribución de Predicciones')
    
    plt.subplot(2, 2, 3) # Scatter plot
    # Usar columnas estándar
    if period_col in resultados.columns and depth_col in resultados.columns:
        scatter = plt.scatter(resultados[period_col], resultados[depth_col], 
                            c=resultados['prob_exoplaneta'], cmap='viridis', alpha=0.6)
        plt.colorbar(scatter, label='Probabilidad de ser Exoplaneta')
        plt.xlabel('Período Orbital (estandarizado)')
        plt.ylabel('Profundidad del Tránsito (estandarizado)')
        plt.title(f'Período vs Profundidad - {mision}')
        plt.xscale('log') # Escala logarítmica para mejor visualización de períodos
        plt.yscale('log')

    plt.subplot(2, 2, 4)
    # Gráfico de importancia de características
    feature_imp = pd.DataFrame(sorted(zip(lgbm.feature_importances_, X_train.columns)), columns=['Valor','Característica'])
    top_features = feature_imp.nlargest(15, 'Valor')
    sns.barplot(x="Valor", y="Característica", data=top_features)
    plt.title('Top 15 Características Más Importantes')
    plt.xlabel('Importancia')
    plt.ylabel('Característica')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n=== Análisis completado exitosamente para misión {mision} ===")
    
    return lgbm, resultados, X_eval, y_pred_eval

if __name__ == "__main__":
    modelo, resultados, X_eval, y_pred_eval = main()
