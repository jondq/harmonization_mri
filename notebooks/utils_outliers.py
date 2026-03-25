import pandas as pd
import numpy as np
import seaborn as sb
import matplotlib.pyplot as plt
from scipy.stats import zscore, iqr
from scipy.signal import detrend


def filter_outliers(df, cols_interest, idx, cont_out, method, threshold,verbose):
    '''
    This function shows the outliers in a friendly way and presents statistical data,
    allowing outliers to be determined by row and by column.
    
    Arguments:
        df (pandas dataframe): df with original data
        cols_interest (list): column names to calculate outliers
        idx (str): the name of the index column
        cont_out (int): threshold for the number of outliers in 'num_outs'
        verbose (bool): Show graphical summary 
        method (str): method to calculate outliers: zscore, iqr, tukey, modified_zscore
        threshold (float): threshold for the outlier methods 
    
    Return:
        df (DataFrame): imput df with an extra column 'num_outs' with info of how many structures were outliers
        df_outs (DataFrame): DataFrame indicating outliers in cols_interest with 'idx' column


    @javelezg, @jeduque 29/09/2023
    '''

    arr_outs = np.zeros((df.shape[0], len(cols_interest)))
    df_outs = pd.DataFrame(arr_outs)

    # Asigna los nombres de columna deseado
    df_outs.columns = cols_interest
    
    for vol in cols_interest:
        _, outlier_indices = find_outliers(df, vol, method, threshold, True)
        df_outs.loc[outlier_indices, vol] = 1

    if verbose:
        sb.heatmap(df_outs)

        # Realizar la suma de todas las columnas
        suma_total = df_outs.sum()
        valores_colum = suma_total.values
        etiquetas_colum = suma_total.index
        
        # Crear un gráfico de torta
        plt.figure(figsize=(8, 8))  # Establecer el tamaño del gráfico (opcional)
        plt.pie(valores_colum, labels=etiquetas_colum, autopct='%1.1f%%', startangle=140)
        plt.title('Distribucion de los outliers por organo')  # Establecer el título (opcional)
        # Mostrar el gráfico
        plt.show()

    # Agrega la columna 'idx' al DataFrame df_outs
    df_outs[idx] = df[idx]

    # Crear una nueva columna llamada num_outs
    df_outs['num_outs'] = df_outs[cols_interest].sum(axis=1)

    if verbose:

        # Calcular el conteo de valores en la fila
        conteo = df_outs['num_outs'].value_counts()
        valores_row = conteo.values
        etiquetas_row = conteo.index
        
        # Crear un gráfico de torta
        plt.figure(figsize=(8, 8))  # Establecer el tamaño del gráfico (opcional)
        plt.pie(valores_row, labels=etiquetas_row, autopct='%1.1f%%', startangle=140)
        plt.title('Distribucion de sujetos por numero de outliers')  # Establecer el título (opcional)
        # Mostrar el gráfico
        plt.show()
    
    # Concatenar la columna "num_outs" de styled_df a df
    df = pd.concat([df, df_outs['num_outs']], axis=1)

    # Filtrar las filas donde "num_outs" sea mayor que count_out
    df_filtrado = df[df['num_outs'] < cont_out]
    df_outs_max= df[df['num_outs'] >= cont_out]

    return df, df_outs


def find_outliers(df, column, method='zscore', threshold=3, detr= True):
    '''
    Outliers filtering on the specified method, the function either uses 
    Z-score or Tukey's method or interquartile range method or modified Z-score method 
    to detect outliers in the standardized column. 
    zscore: utiliza el puntaje z. Cualquier valor que tenga un puntaje z absoluto mayor que el umbral especificado 
    se considera un outlier.
    iqr: utiliza el rango intercuartil (IQR). Cualquier valor que esté fuera del rango q1 - threshold*IQR a q3 + threshold*IQR 
    se considera un outlier, donde q1 y q3 son el primer y tercer cuartil de los datos normalizados.
    tukey: utiliza el criterio de Tukey. Cualquier valor que esté fuera del rango q1 - 1.5*IQR a q3 + 1.5*IQR s
    modified_zscore: utiliza el puntaje z modificado. Este método es similar al puntaje z estándar, pero utiliza 
    la mediana y la desviación mediana absoluta (MAD) en lugar de la media y std
    
    Arguments:
        df (pandas dataframe): df with original data
        column (str): column name to calculate outliers
        method (str): method to calculate outliers; zscore, iqr, tukey, modified_zscore
        threshold (float): threshold for the methods zscore, and modified_zscore
        detr (bool): detrend the data before get outliers

    Return:
        df_filtered (pandas df): filtered dataframe without outliers
        df.index[outliers] (numpy array): indexes of outliers
        
    '''

    data= df[column]
    
    #detrend data
    if detr: data= detrend(data)

    # Normalizar los datos
    df_norm = (data- data.mean()) / data.std()

    # Calcular los outliers según la metodología seleccionada
    if method == 'zscore':
        outliers = np.abs(zscore(df_norm)) > threshold
    elif method == 'iqr':
        q1, q3 = np.percentile(df_norm, [25, 75])
        iqr = q3 - q1
        outliers = (df_norm < q1 - threshold * iqr) | (df_norm > q3 + threshold * iqr)
    elif method == 'tukey':
        q1, q3 = np.percentile(df_norm, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = (df_norm < lower_bound) | (df_norm > upper_bound)
    elif method == 'modified_zscore':
        median = np.median(df_norm)
        med_abs_dev = np.median(np.abs(df_norm - median))
        modified_z_scores = 0.6745 * (df_norm - median) / med_abs_dev
        outliers = np.abs(modified_z_scores) > threshold
    else:
        raise ValueError('Método no válido')
    
    # Filtrar el dataframe y guardar los índices de los outliers
    df_filtered = df[~outliers]
    outlier_indices = df.index[outliers]
    
    return df_filtered, outlier_indices
