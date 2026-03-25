import numpy as np

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score, cross_validate, RepeatedStratifiedKFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.svm import SVR
from scipy.stats import norm, kstest


class HarmonizationEvaluator:
    """
    Evaluate harmonization methods across multiple domains.

    This class is designed to be *scikit-learn flavored* and computationally practical,
    following the evaluation philosophy of Marzi et al. (2024) while providing lighter
    alternatives when the full XGBoost + 5000 permutations setup is too expensive.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Observed target variable (e.g., simulated hippocampal volume).
    age : array-like of shape (n_samples,), optional
        Age per subject (useful for biological preservation metrics).
    sex : array-like of shape (n_samples,), optional
        Sex per subject (useful for stratified analyses).
    site : array-like of shape (n_samples,)
        Site labels.
    mu_true : array-like of shape (n_samples,), optional
        Ground-truth mean curve used in simulation.
    sigma_true : array-like of shape (n_samples,), optional
        Ground-truth standard deviation curve used in simulation.
    """

    def __init__(self, y, site, age=None, sex=None, mu_true=None, sigma_true=None):
        self.y = np.asarray(y).reshape(-1)
        self.site = np.asarray(site).reshape(-1)
        self.age = None if age is None else np.asarray(age).reshape(-1)
        self.sex = None if sex is None else np.asarray(sex).reshape(-1)
        self.mu_true = None if mu_true is None else np.asarray(mu_true).reshape(-1)
        self.sigma_true = None if sigma_true is None else np.asarray(sigma_true).reshape(-1)

        if self.y.shape[0] != self.site.shape[0]:
            raise ValueError("y and site must have the same length.")

        # Encode site labels for sklearn classifiers
        self._site_encoder = LabelEncoder().fit(self.site)
        self.site_encoded = self._site_encoder.transform(self.site)
        self.site_labels = list(self._site_encoder.classes_)

    @property
    def n_sites(self):
        return len(self.site_labels)

    def site_removal_score(
        self,
        X_raw,
        X_harmonized,
        *,
        n_splits=5,
        n_repeats=20,
        n_perm=300,
        seed=42,
        n_jobs=-1,
        return_distributions=False,
    ):
        """Compute a lightweight, robust site-effect removal metric.

        This method implements a 'Marzi-lite' evaluation:
        - Train a *regularized multinomial logistic regression* classifier to predict site.
        - Use RepeatedStratifiedKFold to obtain a stable distribution of balanced accuracy.
        - Estimate a permutation-based p-value (with a reduced number of permutations)
          for testing whether the harmonized balanced accuracy is different from chance.

        Parameters
        ----------
        X_raw : array-like of shape (n_samples, n_features)
            Raw MRI-derived features.
        X_harmonized : array-like of shape (n_samples, n_features)
            Harmonized (or residual/z) features produced by the method under evaluation.
        n_splits : int
            Number of folds in Stratified CV.
        n_repeats : int
            Number of repetitions for Stratified CV.
        n_perm : int
            Number of permutations to build a null distribution (lighter than 5000).
        seed : int
            Random seed.
        n_jobs : int
            Parallel jobs for cross_val_score.
        return_distributions : bool
            If True, include per-fold and permutation distributions in the output.

        Returns
        -------
        dict
            Summary metrics including:
            - ba_raw_mean, ba_raw_sd
            - ba_harm_mean, ba_harm_sd
            - delta_ba (raw - harmonized)
            - chance_level (1 / n_sites)
            - p_perm (permutation test p-value for harmonized BA vs null)

        Notes
        -----
        Interpretation:
        - If p_perm >= 0.05 and ba_harm_mean is close to chance, the site effect can be
          considered removed from the harmonized features.
        - If p_perm < 0.05 but delta_ba > 0, the site effect is reduced but not eliminated.
        """

        X_raw = np.asarray(X_raw)
        X_harmonized = np.asarray(X_harmonized)

        # Accept both 1D (single feature) and 2D (multi-feature) inputs
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        if X_harmonized.ndim == 1:
            X_harmonized = X_harmonized.reshape(-1, 1)

        if X_raw.shape[0] != self.y.shape[0] or X_harmonized.shape[0] != self.y.shape[0]:
            raise ValueError("X_raw and X_harmonized must have the same number of rows as y.")

        cv = RepeatedStratifiedKFold(
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=seed,
        )

        # Fast, stable baseline classifier (no hyperparameter tuning)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                multi_class="multinomial",
            ),
        )

        # Observed distributions (per fold) for raw and harmonized
        scores_raw = cross_val_score(
            clf,
            X_raw,
            self.site_encoded,
            scoring="balanced_accuracy",
            cv=cv,
            n_jobs=n_jobs,
        )
        scores_harm = cross_val_score(
            clf,
            X_harmonized,
            self.site_encoded,
            scoring="balanced_accuracy",
            cv=cv,
            n_jobs=n_jobs,
        )

        ba_raw_mean = float(np.mean(scores_raw))
        ba_raw_sd = float(np.std(scores_raw, ddof=1))
        ba_harm_mean = float(np.mean(scores_harm))
        ba_harm_sd = float(np.std(scores_harm, ddof=1))

        chance = 1.0 / float(self.n_sites)
        delta_ba = ba_raw_mean - ba_harm_mean

        # Permutation test (lite): null distribution for harmonized BA
        rng = np.random.default_rng(seed)
        perm_scores = np.empty(int(n_perm), dtype=float)

        for b in range(int(n_perm)):
            y_perm = rng.permutation(self.site_encoded)
            perm_scores[b] = float(
                np.mean(
                    cross_val_score(
                        clf,
                        X_harmonized,
                        y_perm,
                        scoring="balanced_accuracy",
                        cv=cv,
                        n_jobs=n_jobs,
                    )
                )
            )

        # One-sided p-value: P(BA_null >= BA_obs)
        p_perm = (np.sum(perm_scores >= ba_harm_mean) + 1.0) / (len(perm_scores) + 1.0)

        out = {
            "ba_raw_mean": ba_raw_mean,
            "ba_raw_sd": ba_raw_sd,
            "ba_harm_mean": ba_harm_mean,
            "ba_harm_sd": ba_harm_sd,
            "delta_ba": float(delta_ba),
            "chance_level": float(chance),
            "p_perm": float(p_perm),
            "n_splits": int(n_splits),
            "n_repeats": int(n_repeats),
            "n_perm": int(n_perm),
        }

        if return_distributions:
            out["scores_raw"] = scores_raw
            out["scores_harm"] = scores_harm
            out["perm_scores"] = perm_scores

        return out

    def brain_age_prediction_score(
        self,
        X_raw,
        X_harmonized,
        *,
        estimator="svr_rbf",
        n_splits=5,
        n_repeats=20,
        seed=42,
        n_jobs=-1,
        return_distributions=False,
    ):
        """Evaluate biological preservation via brain-age prediction.

        This metric follows the philosophy used by Marzi et al. (2024): if a harmonization
        method removes unwanted site effects *without* removing biologically meaningful
        signal, then the ability to predict age from MRI-derived features should be
        preserved (or improved).

        We compute age-prediction performance for raw vs harmonized features using a
        repeated K-fold cross-validation scheme (scikit-learn flavored, robust).

        Parameters
        ----------
        X_raw : array-like of shape (n_samples, n_features)
            Raw MRI-derived features.
        X_harmonized : array-like of shape (n_samples, n_features)
            Harmonized (or residual/z) features produced by the method under evaluation.
        estimator : {'svr_rbf', 'ridge'}
            Regression model used for age prediction.
            - 'svr_rbf': Support Vector Regressor with RBF kernel (Marzi-like).
            - 'ridge': Ridge regression baseline (faster, strong linear baseline).
        n_splits : int
            Number of folds in K-fold CV.
        n_repeats : int
            Number of repetitions for K-fold CV.
        seed : int
            Random seed.
        n_jobs : int
            Parallel jobs for cross_validate.
        return_distributions : bool
            If True, include per-fold distributions in the output.

        Returns
        -------
        dict
            Summary metrics including:
            - mae_raw_mean, mae_raw_sd
            - mae_harm_mean, mae_harm_sd
            - delta_mae (raw - harmonized)
            - rmse_raw_mean, rmse_harm_mean
            - r2_raw_mean, r2_harm_mean

        Notes
        -----
        IMPORTANT: To avoid data leakage, do not include the age column itself inside
        X_raw / X_harmonized. Pass only MRI-derived predictors.

        Interpretation:
        - If delta_mae ~ 0 (or < 0) and rmse/r2 are preserved, harmonization is not
          removing age-related biological signal.
        - A large increase in MAE after harmonization suggests over-correction.
        """

        if self.age is None:
            raise ValueError(
                "HarmonizationEvaluator.age is None. Provide age at initialization to use this metric."
            )

        X_raw = np.asarray(X_raw)
        X_harmonized = np.asarray(X_harmonized)

        # Accept both 1D (single feature) and 2D (multi-feature) inputs
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        if X_harmonized.ndim == 1:
            X_harmonized = X_harmonized.reshape(-1, 1)

        if X_raw.shape[0] != self.age.shape[0] or X_harmonized.shape[0] != self.age.shape[0]:
            raise ValueError("X_raw and X_harmonized must have the same number of rows as age.")

        cv = RepeatedKFold(
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=seed,
        )

        if estimator == "svr_rbf":
            reg = SVR(kernel="rbf", gamma="scale", C=1.0, epsilon=0.1)
        elif estimator == "ridge":
            reg = Ridge(alpha=1.0, random_state=seed)
        else:
            raise ValueError("estimator must be one of {'svr_rbf', 'ridge'}." )

        pipe = make_pipeline(StandardScaler(), reg)

        scoring = {
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        }

        res_raw = cross_validate(
            pipe,
            X_raw,
            self.age,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            return_train_score=False,
        )

        res_harm = cross_validate(
            pipe,
            X_harmonized,
            self.age,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            return_train_score=False,
        )

        # sklearn returns negative MAE/RMSE when using 'neg_*' scorers
        mae_raw = -res_raw["test_mae"]
        mae_harm = -res_harm["test_mae"]
        rmse_raw = -res_raw["test_rmse"]
        rmse_harm = -res_harm["test_rmse"]
        r2_raw = res_raw["test_r2"]
        r2_harm = res_harm["test_r2"]

        out = {
            "estimator": estimator,
            "mae_raw_mean": float(np.mean(mae_raw)),
            "mae_raw_sd": float(np.std(mae_raw, ddof=1)),
            "mae_harm_mean": float(np.mean(mae_harm)),
            "mae_harm_sd": float(np.std(mae_harm, ddof=1)),
            "delta_mae": float(np.mean(mae_raw) - np.mean(mae_harm)),
            "rmse_raw_mean": float(np.mean(rmse_raw)),
            "rmse_harm_mean": float(np.mean(rmse_harm)),
            "delta_rmse": float(np.mean(rmse_raw) - np.mean(rmse_harm)),
            "r2_raw_mean": float(np.mean(r2_raw)),
            "r2_harm_mean": float(np.mean(r2_harm)),
            "delta_r2": float(np.mean(r2_harm) - np.mean(r2_raw)),
            "n_splits": int(n_splits),
            "n_repeats": int(n_repeats),
        }

        if return_distributions:
            out["mae_raw"] = mae_raw
            out["mae_harm"] = mae_harm
            out["rmse_raw"] = rmse_raw
            out["rmse_harm"] = rmse_harm
            out["r2_raw"] = r2_raw
            out["r2_harm"] = r2_harm

        return out

    def curve_fit_score(
        self,
        mu_hat,
        *,
        sigma_hat=None,
    ):
        """Evaluate fit to the ground-truth mean/std curves in simulated data.

        In the Bozek-style simulation, the ground truth is *distributional*: each sample i
        has a true mean mu_true[i] and a true standard deviation sigma_true[i] (often
        site-dependent). Observations y are draws from Normal(mu_true, sigma_true).

        Therefore, "fit to the true curve" should compare the model-estimated mean curve
        (mu_hat) against mu_true, and (optionally) the estimated dispersion (sigma_hat)
        against sigma_true. This avoids conflating model bias with observation noise.

        Parameters
        ----------
        mu_hat : array-like of shape (n_samples,)
            Model-estimated conditional mean (e.g., yhat from CP/HBR).
        sigma_hat : array-like of shape (n_samples,), optional
            Model-estimated conditional standard deviation. If provided, additional
            dispersion and percentile-based metrics are computed.

        Returns
        -------
        dict
            Metrics summarizing mean-curve fit (and optionally dispersion fit):
            - mae_mu, rmse_mu, r2_mu
            - (optional) mae_sigma, rmse_sigma
            - (optional) e1_global and per-percentile errors (E1-like)

        Notes
        -----
        Requirements:
        - self.mu_true must be provided at initialization.
        - If sigma_hat is provided, self.sigma_true must also be provided.
        """

        if self.mu_true is None:
            raise ValueError(
                "HarmonizationEvaluator.mu_true is None. Provide mu_true at initialization to use curve-fit metrics."
            )

        mu_hat = np.asarray(mu_hat).reshape(-1)
        mu_true = self.mu_true.reshape(-1)

        if mu_hat.shape[0] != mu_true.shape[0]:
            raise ValueError("mu_hat must have the same length as mu_true.")

        # Mean-curve fit metrics
        err_mu = mu_hat - mu_true
        mae_mu = float(np.mean(np.abs(err_mu)))
        rmse_mu = float(np.sqrt(np.mean(err_mu ** 2)))

        var_true = float(np.var(mu_true))
        r2_mu = float(1.0 - (np.var(err_mu) / var_true)) if var_true > 0 else np.nan

        out = {
            "mae_mu": round(mae_mu,3),
            "rmse_mu": round(rmse_mu,3),
            "r2_mu": round(r2_mu,3),
        }

        # Optional dispersion fit: only report dispersion metrics (no E1/E2/coverage/KS)
        if sigma_hat is not None:
            if self.sigma_true is None:
                raise ValueError(
                    "sigma_hat was provided but HarmonizationEvaluator.sigma_true is None. Provide sigma_true at initialization."
                )

            sigma_hat = np.asarray(sigma_hat).reshape(-1)
            sigma_true = self.sigma_true.reshape(-1)

            if sigma_hat.shape[0] != sigma_true.shape[0]:
                raise ValueError("sigma_hat must have the same length as sigma_true.")

            err_sigma = sigma_hat - sigma_true
            mae_s = float(np.mean(np.abs(err_sigma)))
            rmse_s = float(np.sqrt(np.mean(err_sigma ** 2)))
            out["mae_sigma"] = round(mae_s,3)
            out["rmse_sigma"] = round(rmse_s,3)

        return out
    

    def extreme_detection_score(
        self,
        mu_hat,
        *,
        sigma_hat,
        percentiles=(1, 5, 10),
        age_bins=10,
        per_site=False,
        return_distributions=False,
    ):
        """Evaluate tail behavior (extremes/deviations) against simulated ground truth.

        This method focuses on *extreme* percentiles (e.g., 1%, 5%, 10%), following the
        evaluation philosophy in Bozek et al. (2023), where clinical interpretability is
        tied to how accurately low-tail thresholds are estimated.

        Compared to `curve_fit_score`, this method emphasizes tail-specific metrics:
        - E1-like: absolute error between model and GT percentile curves
        - E2-like: deviation between nominal percentile p and the empirical percentile
                   induced by the model threshold under the GT distribution
        - coverage_95 and KS against N(0,1) for model z-scores (calibration proxies)

        The method can summarize errors globally and (optionally) stratify by age bins and
        by site. For age-bin summaries, it returns *median* (bias proxy) and *IQR*
        (variance proxy) of per-subject errors, as in Bozek-style bias/variance reporting.

        Parameters
        ----------
        mu_hat : array-like of shape (n_samples,)
            Model-estimated conditional mean.
        sigma_hat : array-like of shape (n_samples,)
            Model-estimated conditional standard deviation.
        percentiles : tuple of int
            Tail percentiles to evaluate (recommended: (1,5,10)).
        age_bins : int or sequence
            If int, number of equal-frequency bins (quantiles) on age.
            If sequence, explicit bin edges.
        per_site : bool
            If True, also compute stratified summaries per site.
        return_distributions : bool
            If True, return raw per-subject error arrays (can be large).

        Returns
        -------
        dict
            A dictionary with:
            - global: global tail metrics (E1/E2/coverage/KS)
            - by_age_bin: Bozek-style bias (median) and variance (IQR) summaries
                         for E1 and E2 across age bins
            - (optional) by_site: same summaries per site
        """

        if self.mu_true is None or self.sigma_true is None:
            raise ValueError(
                "mu_true and sigma_true are required at initialization to evaluate extremes."
            )
        if self.age is None:
            raise ValueError(
                "age is required at initialization to compute age-binned extreme metrics."
            )

        mu_true = self.mu_true.reshape(-1)
        sigma_true = self.sigma_true.reshape(-1)
        y_obs = self.y.reshape(-1)
        age = self.age.reshape(-1)

        mu_hat = np.asarray(mu_hat).reshape(-1)
        sigma_hat = np.asarray(sigma_hat).reshape(-1)

        if not (mu_hat.shape[0] == sigma_hat.shape[0] == mu_true.shape[0]):
            raise ValueError("mu_hat, sigma_hat, mu_true must have the same length.")

        # Model and GT z-scores
        z_true = (y_obs - mu_true) / sigma_true
        z_model = (y_obs - mu_hat) / sigma_hat

        # Global calibration proxies
        ks_stat, ks_p = kstest(z_model, "norm")
        coverage_95 = float(np.mean(np.abs(z_model) <= 1.96))

        # Build tail metrics per percentile
        pcts = [int(p) for p in percentiles]
        z_p = np.array([norm.ppf(p / 100.0) for p in pcts], dtype=float)

        # E1 per subject and percentile: |q_model - q_gt|
        q_gt = np.column_stack([mu_true + zp * sigma_true for zp in z_p])
        q_model = np.column_stack([mu_hat + zp * sigma_hat for zp in z_p])
        e1_abs = np.abs(q_model - q_gt)  # shape (N, P)

        # E2 per subject and percentile: |p_hat - p|
        # Under GT, threshold q_model corresponds to:
        #   p_hat = Phi((q_model - mu_true) / sigma_true)
        p_hat = norm.cdf((q_model - mu_true[:, None]) / sigma_true[:, None]) * 100.0
        e2_abs = np.abs(p_hat - np.array(pcts)[None, :])

        # Global summaries
        global_out = {
            "percentiles": pcts,
            "e1_global": float(e1_abs.mean()),
            "e1_by_percentile": {p: float(e1_abs[:, j].mean()) for j, p in enumerate(pcts)},
            "e2_global": float(e2_abs.mean()),
            "e2_by_percentile": {p: float(e2_abs[:, j].mean()) for j, p in enumerate(pcts)},
            "coverage_95": float(coverage_95),
            "ks_stat": float(ks_stat),
            "ks_p": float(ks_p),
        }

        def _median_iqr(arr_1d):
            med = float(np.median(arr_1d))
            q1 = float(np.percentile(arr_1d, 25))
            q3 = float(np.percentile(arr_1d, 75))
            return med, float(q3 - q1)

        # Age binning
        if isinstance(age_bins, int):
            # equal-frequency bins via quantiles
            edges = np.unique(np.quantile(age, np.linspace(0, 1, age_bins + 1)))
            # ensure at least 2 edges
            if edges.size < 2:
                edges = np.array([age.min(), age.max()])
        else:
            edges = np.asarray(age_bins, dtype=float)

        # Assign bins
        # bin index in [0, n_bins-1]
        bin_idx = np.clip(np.digitize(age, edges[1:-1], right=True), 0, len(edges) - 2)

        by_age = []
        for b in range(len(edges) - 1):
            m = bin_idx == b
            if not np.any(m):
                continue

            row = {
                "bin": int(b),
                "age_min": float(edges[b]),
                "age_max": float(edges[b + 1]),
                "n": int(np.sum(m)),
            }

            # Bozek-style: median (bias proxy) and IQR (variance proxy)
            for j, p in enumerate(pcts):
                med1, iqr1 = _median_iqr(e1_abs[m, j])
                med2, iqr2 = _median_iqr(e2_abs[m, j])
                row[f"e1_p{p}_median"] = med1
                row[f"e1_p{p}_iqr"] = iqr1
                row[f"e2_p{p}_median"] = med2
                row[f"e2_p{p}_iqr"] = iqr2

            by_age.append(row)

        out = {
            "global": global_out,
            "by_age_bin": by_age,
        }

        # Optional site stratification
        if per_site:
            sites = np.asarray(self.site).reshape(-1)
            by_site = {}
            for s in np.unique(sites):
                m = sites == s
                if not np.any(m):
                    continue

                s_dict = {
                    "n": int(np.sum(m)),
                    "global": {
                        "e1_global": float(e1_abs[m, :].mean()),
                        "e2_global": float(e2_abs[m, :].mean()),
                        "e1_by_percentile": {p: float(e1_abs[m, j].mean()) for j, p in enumerate(pcts)},
                        "e2_by_percentile": {p: float(e2_abs[m, j].mean()) for j, p in enumerate(pcts)},
                    },
                }
                by_site[str(s)] = s_dict
            out["by_site"] = by_site

        if return_distributions:
            out["_debug"] = {
                "e1_abs": e1_abs,
                "e2_abs": e2_abs,
                "z_true": z_true,
                "z_model": z_model,
                "bin_idx": bin_idx,
                "age_edges": edges,
            }

        return out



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