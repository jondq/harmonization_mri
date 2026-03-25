import os
import numpy as np
import nibabel as nib
from nilearn import plotting
import pandas as pd
import matplotlib.pyplot as plt
import re
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_curve, auc,
    accuracy_score, balanced_accuracy_score,
    f1_score, confusion_matrix, mean_absolute_error, root_mean_squared_error
)

from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.svm import SVR
import xgboost as xgb


def get_vals_mask_4d(image_path, mask_path):
    '''
    Extract values from a 4D NIfTI image within regions defined by a 3D mak and return a 2D array

    Parameters
    ----------
    image_path : str
        Path to the 4D NIfTI image (x, y, z, t).
    mask_path : str
        Path to the 3D NIfTI mask defining regions of interest (ROI).

    Returns
    -------
    numpy.ndarray
        2D array of shape (n_volumes, n_voxels), where each row contains
        voxel values from one 3D volume at locations where the mask > 0.

    Raises
    ------
    ValueError
        If the spatial dimensions of the image and mask do not match.

    @jeduque 28/11/2024
    '''
    # Load 4D NIfTI image and 3D NIfTI mask
    img_4d = nib.load(image_path).get_fdata()
    mask = nib.load(mask_path).get_fdata()
    
    if img_4d.shape[:3] != mask.shape:
        raise ValueError("... The spatial dimensions of the image and mask do not match")
    
    # Obtener el número de volúmenes (dimensión temporal)
    n_volumes = img_4d.shape[3]

    # Inicializar una lista para almacenar los resultados
    masked_vals_2d = []

    # Aplicar la máscara a cada volumen 3D
    for t in range(n_volumes):
        img_3d = img_4d[:, :, :, t]

        # Aplicar la máscara y obtener los valores donde la máscara es mayor a 0
        masked_vals = img_3d[mask > 0]
        masked_vals_2d.append(masked_vals)

    masked_vals_2d = np.array(masked_vals_2d)

    return masked_vals_2d


def plot_zscore(pth_file_nifti,pth_output_path):
    ''' 
    >> plot_zscore(pth_file_nifti,pth_output_path)

    Se genera la imagen umbralizada de -2 hacia abajo y 2 hacia arriba.

    Implementación del comando:
    En la terminal se coloca python seguido del nombre que contiene la función para graficar y la ruta del archivo NIfTI al cual
    se le genera la imagen .png. A continuación se muestra un ejemplo de implementación:

    python utils_VBM.py "/Users/..../GM_mod_merg_zscore_mask_T02_S4_R2.nii.gz" "/Users/..../carpeta_salida"

    Inputs:
        - pth_files_nifti: ruta de la imagen nifti del sujeto.
        - pth_output_path: ruta de la carpeta en donde se guarda la imagen de salida
    
    Returns:
        - imagen con extensión .png generada con el mismo nombre de la imagen de entrada.

    @lgarciam 17/06/2024    
    '''
    
    img = nib.load(pth_file_nifti)   # se carga el archivo de la imagen
    # Función para generar la imagen usando nilearn:
    plotting.plot_img_on_surf(img,               
            symmetric_cbar=False,     # límite por debajo y por encima no simétrico
            views=['lateral', 'medial'],  # vistas lateral y medial
            hemispheres=['left', 'right'],  # hemisferio izquierdo y derecho
            colorbar=True,                  # visualización de barra de colores
            threshold=2.0,                  # se muestran valores por debajo y encima de -2 y 2
            surf_mesh='fsaverage',          # obtener la imagen con alta resolución
            cmap='autumn',                  # mapa de colores: autumn
            title='gray matter z-score',    # título de la imagen
            output_file=pth_output_path+'/'+os.path.basename(pth_file_nifti).replace('.nii.gz', '.png') # guardar el archivo
            )  
    


def array_svm_classification_vbm(X1, X2, n_splits=5, n_components=None, plot=True, random_state=0):
    """
    Perform classification between two groups of VBM-derived feature arrays using a linear SVM.

    The function builds a scikit-learn pipeline that includes:
        - Standardization (StandardScaler)
        - Optional dimensionality reduction (TruncatedSVD or PCA)
        - Linear SVM classifier (LinearSVC with calibrated probabilities)

    Cross-validation is performed with StratifiedKFold to preserve class balance.
    ROC curves, AUC scores, and additional metrics are computed. The mean ROC curve
    and a 95% confidence band (pointwise, across folds) are optionally plotted.

    Parameters
    ----------
    X1 : numpy.ndarray
        Array of shape (n_subjects_group1, n_features), e.g. healthy controls.
    X2 : numpy.ndarray
        Array of shape (n_subjects_group2, n_features), e.g. patients.
    n_splits : int, optional
        Number of folds for StratifiedKFold cross-validation. Default is 5.
    n_components : int, float <1, or None, optional
        If None, no dimensionality reduction is applied.
        If float < 1, applies PCA to retain the given proportion of variance.
        If int, applies TruncatedSVD with the given number of components.
        Otherwise, raises ValueError.
    random_state : int, optional
        Random seed for reproducibility. Default is 0.
    plot : bool, optional
        If True, plots the mean ROC curve with 95% confidence interval.

    Returns
    -------
    results : dict
        Dictionary containing:
            - 'mean_auc': mean AUC across folds
            - 'std_auc': std AUC across folds
            - 'ci_auc': (low, high) 95% CI for mean AUC (normal approximation)
            - 'acc': mean accuracy across folds
            - 'bal_acc': mean balanced accuracy across folds
            - 'f1': mean F1-score across folds
            - 'conf_matrices': list of confusion matrices for each fold
            - 'aucs': list of AUCs for each fold
            - 'mean_fpr': array of FPR values used for interpolation
            - 'mean_tpr': mean TPR across folds at mean_fpr
            - 'tpr_ci_low': lower bound of 95% CI for TPR at each mean_fpr
            - 'tpr_ci_high': upper bound of 95% CI for TPR at each mean_fpr
            - 'y_true_cv': 1D array with true labels for all subjects (ordered as in X1/X2)
            - 'y_prob_cv': 1D array with out-of-sample predicted probabilities for the positive class
            - 'y_pred_cv': 1D array with out-of-sample predicted class labels
    
    @jeduque 14-09-2025, extended with 95% ROC CI
    """
    # Labels
    X = np.vstack([X1, X2])
    y = np.array([0]*X1.shape[0] + [1]*X2.shape[0])

    # Preallocate arrays for combined out-of-sample CV predictions and labels
    n_samples = X.shape[0]
    y_true_cv = np.zeros(n_samples, dtype=int)
    y_prob_cv = np.zeros(n_samples, dtype=float)
    y_pred_cv = np.zeros(n_samples, dtype=int)

    # Define pipeline
    steps = [('scaler', StandardScaler())]
    if n_components is not None:
        if isinstance(n_components, float):
            if n_components < 1.0:
                steps.append(('pca', PCA(n_components=n_components, random_state=random_state)))
            else:
                raise ValueError("If n_components is a float, it must be less than 1.0 (proportion of variance to retain).")
        elif isinstance(n_components, int):
            steps.append(('svd', TruncatedSVD(n_components=n_components, random_state=random_state)))
        else:
            raise ValueError("n_components must be None, an int, or a float <1.0")
    steps.append(('svm', CalibratedClassifierCV(LinearSVC(random_state=random_state), cv=3)))
    clf = Pipeline(steps)

    # CV
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Metrics storage
    aucs, accs, bal_accs, f1s, cms = [], [], [], [], []
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)

        # Store out-of-sample predictions and true labels for this fold
        y_true_cv[test_idx] = y_test
        y_prob_cv[test_idx] = y_prob
        y_pred_cv[test_idx] = y_pred

        # ROC
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)

        # Interpolate TPR at common FPR grid
        tpr_interp = np.interp(mean_fpr, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)

        # Metrics
        accs.append(accuracy_score(y_test, y_pred))
        bal_accs.append(balanced_accuracy_score(y_test, y_pred))
        f1s.append(f1_score(y_test, y_pred))
        cms.append(confusion_matrix(y_test, y_pred))

    # Convert TPRs to array: shape (n_splits, len(mean_fpr))
    tprs = np.array(tprs)

    # Mean ROC
    mean_tpr = tprs.mean(axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)

    # 95% CI for AUC (normal approximation over folds)
    ci_auc_low = mean_auc - 1.96 * std_auc / np.sqrt(n_splits)
    ci_auc_high = mean_auc + 1.96 * std_auc / np.sqrt(n_splits)

    # Pointwise 95% CI for TPR at each FPR
    std_tpr = tprs.std(axis=0)
    tpr_ci_low = np.maximum(mean_tpr - 1.96 * std_tpr, 0.0)
    tpr_ci_high = np.minimum(mean_tpr + 1.96 * std_tpr, 1.0)

    # Plot ROC with 95% CI band
    if plot:
        plt.figure(figsize=(7, 6))
        plt.plot(
            mean_fpr, mean_tpr, color='b',
            label=f"Mean ROC (AUC = {mean_auc:.2f} "
                  f"[{ci_auc_low:.2f}, {ci_auc_high:.2f}])"
        )
        plt.fill_between(
            mean_fpr, tpr_ci_low, tpr_ci_high,
            color='b', alpha=0.1, label="95% CI (TPR)"
        )
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve (SVM Classification) with 95% CI")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

    results = {
        'mean_auc': mean_auc,
        'std_auc': std_auc,
        'ci_auc': (ci_auc_low, ci_auc_high),
        'acc': np.mean(accs),
        'bal_acc': np.mean(bal_accs),
        'f1': np.mean(f1s),
        'conf_matrices': cms,
        'aucs': aucs,
        'mean_fpr': mean_fpr,
        'mean_tpr': mean_tpr,
        'tpr_ci_low': tpr_ci_low,
        'tpr_ci_high': tpr_ci_high,
        'y_true_cv': y_true_cv,
        'y_prob_cv': y_prob_cv,
        'y_pred_cv': y_pred_cv,
    }
    return results

def array_svm_classification_vbm_raw(X1, X2, n_splits=5, n_components=None, plot=True, random_state=0):
    """
    Perform classification between two groups of VBM-derived feature arrays using a linear SVM.

    The function builds a scikit-learn pipeline that includes:
        - Standardization (StandardScaler)
        - Optional dimensionality reduction (TruncatedSVD or PCA)
        - Linear SVM classifier (LinearSVC with calibrated probabilities)

    Cross-validation is performed with StratifiedKFold to preserve class balance.
    ROC curves, AUC scores, and additional metrics are computed.

    Parameters
    ----------
    X1 : numpy.ndarray
        Array of shape (n_subjects_group1, n_features), e.g. healthy controls.
    X2 : numpy.ndarray
        Array of shape (n_subjects_group2, n_features), e.g. patients.
    n_splits : int, optional
        Number of folds for StratifiedKFold cross-validation. Default is 5.
    n_components : int, float <1, or None, optional
        If None, no dimensionality reduction is applied.
        If float < 1, applies PCA to retain the given proportion of variance.
        If int, applies TruncatedSVD with the given number of components.
        Otherwise, raises ValueError.
    random_state : int, optional
        Random seed for reproducibility. Default is 0.

    Returns
    -------
    results : dict
        Dictionary containing:
            - 'mean_auc': mean AUC across folds
            - 'std_auc': std AUC across folds
            - 'acc': mean accuracy across folds
            - 'bal_acc': mean balanced accuracy across folds
            - 'f1': mean F1-score across folds
            - 'conf_matrices': list of confusion matrices for each fold
            - 'aucs': list of AUCs for each fold
            - 'y_true_cv': 1D array with true labels for all subjects (ordered as in X1/X2)
            - 'y_prob_cv': 1D array with out-of-sample predicted probabilities for the positive class for each subject
            - 'y_pred_cv': 1D array with out-of-sample predicted class labels
    
    @jeduque 14-09-2025
    """
    # Labels
    X = np.vstack([X1, X2])
    y = np.array([0]*X1.shape[0] + [1]*X2.shape[0])

    # Preallocate arrays for combined out-of-sample CV predictions and labels
    n_samples = X.shape[0]
    y_true_cv = np.zeros(n_samples, dtype=int)
    y_prob_cv = np.zeros(n_samples, dtype=float)
    y_pred_cv = np.zeros(n_samples, dtype=int)

    # Define pipeline
    steps = [('scaler', StandardScaler())]
    if n_components is not None:
        if isinstance(n_components, float):
            if n_components < 1.0:
                steps.append(('pca', PCA(n_components=n_components, random_state=random_state)))
            else:
                raise ValueError("If n_components is a float, it must be less than 1.0 (proportion of variance to retain).")
        elif isinstance(n_components, int):
            steps.append(('svd', TruncatedSVD(n_components=n_components, random_state=random_state)))
        else:
            raise ValueError("n_components must be None, an int, or a float <1.0")
    steps.append(('svm', CalibratedClassifierCV(LinearSVC(random_state=random_state), cv=3)))
    clf = Pipeline(steps)

    # CV
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Metrics storage
    aucs, accs, bal_accs, f1s, cms = [], [], [], [], []
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)

        # Store out-of-sample predictions and true labels for this fold
        y_true_cv[test_idx] = y_test
        y_prob_cv[test_idx] = y_prob
        y_pred_cv[test_idx] = y_pred

        # ROC
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0

        # Metrics
        accs.append(accuracy_score(y_test, y_pred))
        bal_accs.append(balanced_accuracy_score(y_test, y_pred))
        f1s.append(f1_score(y_test, y_pred))
        cms.append(confusion_matrix(y_test, y_pred))

    # Mean ROC
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)

    # Plot ROC
    if plot:
        plt.figure(figsize=(7,6))
        plt.plot(mean_fpr, mean_tpr, color='b', 
                label=f"Mean ROC (AUC = {mean_auc:.2f} ± {std_auc:.2f})")
        plt.plot([0,1],[0,1], linestyle='--', color='gray')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve (SVM Classification)")
        plt.legend()
        plt.show()

    results = {
        'mean_auc': mean_auc,
        'std_auc': std_auc,
        'acc': np.mean(accs),
        'bal_acc': np.mean(bal_accs),
        'f1': np.mean(f1s),
        'conf_matrices': cms,
        'aucs': aucs,
        'y_true_cv': y_true_cv,
        'y_prob_cv': y_prob_cv,
        'y_pred_cv': y_pred_cv,
    }
    return results



def get_vals_mask(mask,img):
    ''' 
    >> get_vals_mask(mask,img)

    Se vectorizan la máscara binaria y la imagen para seleccionar los valores de la imagen en donde la máscara toma el
    valor de 1. Retorna un arreglo de dimensión (1,x) en donde x corresponde al número de valores igual a 1 en la máscara.

    Inputs:
        - mask (objeto tipo NIfTI de la máscara): objeto de la máscara utilizada para aplicar a la imagen del sujeto
        - img (objeto tipo NIfTI de la imagen): objeto de la imagen del sujeto al que se le aplica la máscara

        ADVERTENCIA: mask e img deben tener igual dimension y estar en el mismo espacio, si no el arreglo
        retornado no arroja la información correcta.
    
    Returns:
        - array_data_image_masked (arreglo de numpy): arreglo con los valores de la imagen en los índices en donde la máscara 
        toma valores iguales a 1.

    @lgarciam 06/06/2024    
    '''
   
    data_mask = mask.get_fdata()                      # se obtienen los datos de la imagen
    vector_data_mask = data_mask.flatten()            # se colocan en un vector
    indices_mask = np.where(vector_data_mask != 0)[0] #indices_mask = np.where(vector_data_mask == 1)[0] # @jeduque, ==1 filtra más la imagen

    data_image = img.get_fdata()                             # se obtienen los datos de la imagen
    array_data_image = data_image.flatten()                  # se colocan en un vector
    array_data_image_masked = array_data_image[indices_mask] # se aplica la máscara a los valores de la imagen

    return array_data_image_masked   # arreglo con los valores de la imagen en donde la máscara toma valores de 1


def download_data_xnat(ss_xnat, parent_dir, project, subject, scan_info, res_info, resource_type, verbose=False):
    """
    ESTA FUNCIÓN ESTÁ MODIFICADA A PARTIR DE LA QUE SE ENCUENTRA EN UTILS DE PACKAGE SURA
    Esta función descarga archivos específicos de la carpeta 'resources' o 'scans' para un sujeto/proyecto en XNAT.
    
    Arguments:
        ss_xnat: Xnat session connected (xnatpy package)
        parent_dir (str): directorio para descargar recursos
        project (str): nombre del proyecto
        subject (dict) {'subject':subj_name, 'session':'subj-sess'}: nombre del sujeto y sesión
        scan_info (dict): información sobre el escaneo, puede incluir 'paparent'
        res_info (dict): {'parent':'FEAT','resources':list}: información del recurso a descargar
        resource_type (str): tipo de recurso ('scans' o 'resources')
        verbose (bool): modo detallado

    Returns:
        download_path (str): ruta del recurso descargado, None en caso contrario 
    
    @author: jeduque, 27/01/2023
    Modificaciones: 
    @lgarciam 11-03-2024: Corrección de bug resources.data['label'] por resources.label
    @lazea 3-10-2024: Acceso a la carpeta de resources, automatización para cualquier carpeta

    """

    down_path2 = None

    proj = ss_xnat.projects[project]
    try:
        subj = proj.subjects[subject['subject']]

        # Check subject session
        my_sess = None
        for sess in subj.experiments.listing:
            if subject['session'] in sess.data['label']:
                my_sess = sess
                if verbose: print(f'...session found: {sess.data["label"]}')
                break

        # Determinar si descargar de 'scans' o 'resources'
        if resource_type == 'scans':
            my_scan = None
            if my_sess:
                for scan in my_sess.scans.listing:  
                    for scans in scan_info['paparent']:
                        if scans in scan.data['series_description']:
                            my_scan = scan
                            if verbose: print(f'...scan found: {scan.data["series_description"]}')
                            break

            # Check resource parent
            if my_scan:
                my_resource = None
                for ress in my_scan.resources.listing:
                    if res_info['parent'] in ress.label:
                        my_resource = ress
                        if verbose: print(f'...resource found: {ress.label}')
                        break

        elif resource_type == 'resources':
            my_resource = None
            if my_sess:
                for ress in my_sess.resources.listing:
                    if res_info['parent'] in ress.label:
                        my_resource = ress
                        if verbose: print(f'...resource found: {ress.label}')
                        break

        # Definir la ruta para guardar el archivo solo en la carpeta de la sesión
        session_dir = os.path.join(parent_dir, subject['session'])
        if not os.path.isdir(session_dir):
            os.makedirs(session_dir)  # Crear la carpeta de la sesión

        # Descargar el archivo si se encontró el recurso
        
        def clean_string(input_string):
            # Elimina todos los caracteres invisibles y no imprimibles
            return re.sub(r'[^\x20-\x7E]', '', input_string)

        cleaned_resource = clean_string(res_info['resources']).strip()
        print(f'Cleaned resource: {cleaned_resource}')  # Verificar la limpieza

        if my_resource and my_sess:
            if verbose: print(my_resource.files.listing)
            for resource in my_resource.files.listing:
                cleaned_file_name = clean_string(os.path.basename(resource.path))
                print(f'Comparing: {cleaned_resource} with {cleaned_file_name}')
                if cleaned_resource == cleaned_file_name:
                    down_path = os.path.join(session_dir, os.path.basename(resource.path))
                    resource.download(down_path)  # Descargar el archivo
                    down_path2 = down_path
                    if verbose: print(f'...downloading: {down_path}')
                    break  # Detener el loop después de descargar el archivo correcto
                else:
                    if verbose: print(f"...file {cleaned_file_name} does not match {cleaned_resource}, skipping.")



        else:
            if verbose: print('... Warning: session subject or resource parent not found!')

    except Exception as e:
        if verbose: print(f'... Exception: {e}')

    return down_path2



def run_brain_age_model(X, Y, 
                        decomposition="none", 
                        n_comp_svd=100, prop_var_pca=0.8,  
                        model="lasso", 
                        test_size=0.2, 
                        random_state=1234):
    """
    Run brain age prediction with optional decomposition and regression model.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Input feature matrix (subjects x features).
    Y : pd.Series or np.ndarray
        Target variable (typically age).
    decomposition : str, optional
        Dimensionality reduction technique: 'none', 'pca', 'svd'.
    n_components : float or int, optional
        If float <1, proportion of variance/components to keep.
        If int, absolute number of components.
    model : str, optional
        Regression model: 'lasso', 'gpr', 'xgb'.
    test_size : float, optional
        Proportion of data for testing.
    random_state : int, optional
        Random seed for reproducibility.

    Preprocessing:
        Centering (demeaning) and any decomposition (PCA/SVD) are fit on the training split only,
        and the learned parameters (mean, decomposition components) are applied to the test split.

    Returns
    -------
    dict
        Dictionary with results: {'model':..., 'params':..., 'mae':..., 'mse':...}

    @jeduque 16/09/2025
    """

    # --- Step 1: Train-test split 
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state, shuffle=True
    )

    # --- Step 2: Center features using TRAIN statistics only (demean)
    train_mean = np.mean(X_train, axis=0)
    X_train = X_train - train_mean
    X_test = X_test - train_mean

    # --- Step 3: Optional decomposition (fit on TRAIN only, apply to TEST)
    if decomposition == "pca":
        pca = PCA(n_components=prop_var_pca, random_state=random_state)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

    elif decomposition == "svd":
        svd = TruncatedSVD(n_components=n_comp_svd, random_state=random_state)
        X_train = svd.fit_transform(X_train)
        X_test = svd.transform(X_test)

    elif decomposition == "none":
        pass
    else:
        raise ValueError("decomposition must be one of: 'none', 'pca', 'svd'")

    # --- Step 4: Model definitions
    if model == "lasso":
        reg = Lasso()
        param_grid = {"alpha": [0.001, 0.01, 0.1, 1, 10, 100]}
        grid = GridSearchCV(reg, param_grid, cv=5, scoring="neg_mean_squared_error")
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        best_params = grid.best_params_

    elif model == "gpr":
        # Use a pipeline with GPR only, no StandardScaler (centering already applied)
        kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-3, 1e3)) + WhiteKernel(noise_level=1.0)
        gpr = GaussianProcessRegressor(kernel=kernel)
        pipe = Pipeline([
            ("gpr", gpr)
        ])
        param_grid = {
            # For kernel = Product(ConstantKernel, RBF) + WhiteKernel, the structure is:
            # k1: Product(ConstantKernel, RBF)
            #   - k1__k1: ConstantKernel
            #   - k1__k2: RBF
            # k2: WhiteKernel
            "gpr__kernel__k1__k1__constant_value": [0.1, 0.5, 1, 10],
            "gpr__kernel__k1__k2__length_scale": [0.01, 0.1, 1, 10, 100],
            "gpr__kernel__k2__noise_level": [1e-5, 1e-3, 1e-1, 1],
        }
        grid = GridSearchCV(pipe, param_grid, cv=3, scoring="neg_mean_absolute_error")
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        best_params = grid.best_params_

    elif model == "svr":
        # SVR pipeline: optional PCA (if desired) -> SVR (no StandardScaler, centering done above)
        steps = []
        if prop_var_pca and decomposition == "pca":
            steps.append(('pca', PCA(n_components=prop_var_pca, random_state=random_state)))
        steps.append(('svr', SVR(kernel="rbf")))
        pipe = Pipeline(steps)
        param_grid = {
            "svr__C": [0.1, 1, 10, 100, 1000],
            "svr__gamma": ["scale", "auto", 1e-4, 1e-3, 1e-2, 0.1, 1],
            "svr__epsilon": [0.01, 0.05, 0.1, 0.2, 0.5, 1],
        }
        grid = GridSearchCV(pipe, param_grid, cv=3, scoring="neg_mean_absolute_error", n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        best_params = grid.best_params_

    elif model == "xgb":
        param_grid = {
            "n_estimators": [600, 800],
            "max_depth": [3, 4],
            "learning_rate": [0.01, 0.05],
            "subsample": [0.7, 0.85],
            "colsample_bytree": [0.85, 1.0],
        }
        grid = GridSearchCV(
            xgb.XGBRegressor(eval_metric="rmsle"),
            param_grid,
            cv=3,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        best_params = grid.best_params_

    else:
        raise ValueError("Model must be 'lasso', 'gpr', 'svr', or 'xgb'")

    # --- Step 5: Predictions and metrics
    y_pred = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = root_mean_squared_error(y_test, y_pred)

    return {
        "model": model,
        "model_obj": best_model,
        "decomposition": decomposition,
        "params": best_params,
        "mae": mae,
        "mse": mse,
    }


# --- K-fold cross-validation brain-age model with strict leakage control ---
def run_brain_age_model_cv(
    X, Y,
    model="lasso",
    best_params=None,
    decomposition="none",
    n_comp_svd=100,
    prop_var_pca=0.8,
    n_splits=5,
    random_state=1234,
):
    """
    Run brain-age estimation using K-fold cross-validation.

    This function assumes that model hyperparameters have already been selected
    (e.g., using run_brain_age_model) and are provided via `best_params`.

    Preprocessing (centering and optional decomposition) is performed INSIDE each
    CV fold: fitted on the training fold and applied to the test fold only.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Feature matrix (subjects x features).
    Y : pd.Series or np.ndarray
        Target variable (chronological age).
    model : str
        Regression model: 'lasso', 'svr', 'gpr', or 'xgb'.
    best_params : dict
        Dictionary of preselected hyperparameters for the chosen model.
    decomposition : str
        Dimensionality reduction: 'none', 'pca', or 'svd'.
    n_comp_svd : int
        Number of SVD components (if decomposition='svd').
    prop_var_pca : float
        Proportion of variance to retain (if decomposition='pca').
    n_splits : int
        Number of CV folds.
    random_state : int
        Random seed.

    Returns
    -------
    dict with keys:
        - 'y_true_cv': true ages (ordered as input)
        - 'y_pred_cv': out-of-sample predicted ages
        - 'mae_cv': mean MAE across folds
        - 'rmse_cv': mean RMSE across folds
        - 'mae_per_fold': list of MAE values per fold
    """

    X = np.asarray(X)
    Y = np.asarray(Y)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    # For stratification, discretize age into quantiles
    y_strat = pd.qcut(Y, q=n_splits, labels=False, duplicates='drop')

    y_true_cv = np.zeros_like(Y, dtype=float)
    y_pred_cv = np.zeros_like(Y, dtype=float)

    mae_folds = []
    rmse_folds = []

    for train_idx, test_idx in cv.split(X, y_strat):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = Y[train_idx], Y[test_idx]

        # --- Centering (TRAIN only)
        train_mean = X_train.mean(axis=0)
        X_train = X_train - train_mean
        X_test = X_test - train_mean

        # --- Decomposition (TRAIN only)
        if decomposition == "pca":
            pca = PCA(n_components=prop_var_pca, random_state=random_state)
            X_train = pca.fit_transform(X_train)
            X_test = pca.transform(X_test)

        elif decomposition == "svd":
            svd = TruncatedSVD(n_components=n_comp_svd, random_state=random_state)
            X_train = svd.fit_transform(X_train)
            X_test = svd.transform(X_test)

        elif decomposition != "none":
            raise ValueError("decomposition must be 'none', 'pca', or 'svd'")

        # --- Model instantiation with fixed hyperparameters
        if model == "lasso":
            reg = Lasso(**best_params)

        elif model == "svr":
            reg = SVR(**best_params)

        elif model == "gpr":
            reg = GaussianProcessRegressor(**best_params)

        elif model == "xgb":
            reg = xgb.XGBRegressor(**best_params)

        else:
            raise ValueError("Unsupported model type")

        reg.fit(X_train, y_train)
        y_pred = reg.predict(X_test)

        y_true_cv[test_idx] = y_test
        y_pred_cv[test_idx] = y_pred

        mae_folds.append(mean_absolute_error(y_test, y_pred))
        rmse_folds.append(root_mean_squared_error(y_test, y_pred))

    return {
        "y_true_cv": y_true_cv,
        "y_pred_cv": y_pred_cv,
        "mae_cv": np.mean(mae_folds),
        "rmse_cv": np.mean(rmse_folds),
        "mae_per_fold": mae_folds,
    }

def load_dfs_zscore_covs(pth_data, nm_fl, df_vols, pth_mask):
    """
    Load 4D z-score/covariate data for a set of subjects and extract masked voxel values.

    This function loads a 4D NIfTI image for each subject, applies a mask, and returns a 2D array
    where each row corresponds to a subject and each column corresponds to a masked voxel.

    Parameters
    ----------
    pth_data : str
        Path to the directory containing the NIfTI files.
    nm_fl : str
        File name pattern for 4D nifti image (.nii.gz) and log of merge with subjects (log file from my_merge function)
    df_vols : pandas.DataFrame
        DataFrame containing subject IDs and covariable info (age, sex, rm-model, ...).
    pth_mask : str
        Path to the 3D NIfTI mask file to be applied to 4D nifti file.

    Returns
    -------
    df_z: numpy.ndarray
        2D array of shape (n_subjects, n_voxels), where each row contains the masked voxel values
        for a subject.

    df_cov: pd.dataframe
        Dataframe with covariable info for df_z

    Examples
    --------
    >>> df_z_HC, df_cov_HC = load_dfs_zscore_covs(pth_data, '4D-GM-mod-merg-HC', df_vols, ptd_mask)

    @jeduque 2024-06-09
    """
    lst_covs= ['SITE','session','age','sex']
    df_log = pd.read_csv(pth_data / f'{nm_fl}.log', header=None, names=['path']) #log of fsl_merge
    df_log['session'] = df_log.path.apply(lambda x: x.split('/')[-3])
    print('... log file shape: ', df_log.shape)

    df_cov = pd.merge(
        df_log[['session']], df_vols[lst_covs],
        on= 'session', how='left'
    )
    print('... covariables DF:', df_cov.shape)

    df_z = get_vals_mask_4d(pth_data / f'{nm_fl}.nii.gz',pth_mask)
    #df_z = pd.DataFrame(array_)
    print('... z-score DF: ', df_z.shape)

    return df_z, df_cov




def plot_brain_age_prediction(df, x_col="age_true", y_col="age_pred_corr",
                              title="Brain Age Prediction vs True Age",
                              ci=0.95, color=None):
    """
    Plot age_true vs age_pred_corr with a linear regression line
    and a 95% confidence interval around the regression prediction.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns x_col and y_col.
    x_col : str
        Name of the true age column.
    y_col : str
        Name of the predicted age column (corrected).
    title : str
        Plot title.
    ci : float
        Confidence interval level (default 0.95).
    color : str or None
        Color for the regression line and CI band.
    """

    x = df[x_col].values.reshape(-1, 1)
    y = df[y_col].values

    # Fit simple linear regression model
    model = LinearRegression()
    model.fit(x, y)

    # Predictions for plotting
    x_sorted = np.linspace(x.min(), x.max(), 200).reshape(-1, 1)
    y_pred = model.predict(x_sorted)

    # Residual standard error
    residuals = y - model.predict(x)
    dof = len(y) - 2
    s_err = np.sqrt(np.sum(residuals**2) / dof)

    # t-value for confidence interval
    from scipy.stats import t
    t_val = t.ppf((1 + ci) / 2, dof)

    # Confidence bands for prediction
    ci_band = t_val * s_err * np.sqrt(1/len(y) + (x_sorted - x.mean())**2 / np.sum((x - x.mean())**2))

    ci_upper = y_pred + ci_band.flatten()
    ci_lower = y_pred - ci_band.flatten()

    # Plot
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.6)

    # Identity line
    plt.plot(x_sorted, x_sorted, "k--", label="Identity (y = x)")

    # Regression line
    plt.plot(x_sorted, y_pred, color="blue", lw=2, label="Regression line")

    # Confidence interval shading
    plt.fill_between(x_sorted.flatten(), ci_lower, ci_upper,
                     color="blue", alpha=0.2, label=f"{int(ci*100)}% CI")

    plt.xlabel("True Age")
    plt.ylabel("Predicted Age (Corrected)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"\nRegression equation:  y = {model.coef_[0]:.3f} * x + {model.intercept_:.3f}")
    print(f"Correlation (r): {np.corrcoef(df[x_col], df[y_col])[0,1]:.3f}")