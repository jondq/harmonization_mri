
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from scipy.stats import f_oneway
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from statsmodels.nonparametric.smoothers_lowess import lowess


class SiteEffectDetector:
    """
    Class for detecting and visualizing site effects in multi-site data.
    """
    def __init__(self, X, sites, feat_names):
        """
        Initialize the SiteEffectDetector.

        Args:
            X (np.ndarray): Feature matrix of shape (n_samples, n_features).
            sites (array-like): Site labels of length n_samples.
        """
        self.X = np.asarray(X)
        self.sites = np.asarray(sites)
        self.site_labels = np.unique(self.sites)
        self.feat_names = feat_names
        self.label_encoder = LabelEncoder().fit(self.sites)
        self.encoded_sites = self.label_encoder.transform(self.sites)
        self.anova_site_effects(feature_names=self.feat_names)

    @staticmethod
    def _lowess_predict(x_train, y_train, x_grid, frac=0.25):
        """
        Fit LOWESS on (x_train, y_train) and interpolate predictions on x_grid.
        """
        fit = lowess(endog=y_train, exog=x_train, frac=frac, return_sorted=True)
        x_fit, y_fit = fit[:, 0], fit[:, 1]
        # LOWESS returns values at sorted x_train; we interpolate to x_grid
        return np.interp(x_grid, x_fit, y_fit)

    @staticmethod
    def _ensure_1d(a, name="array"):
        a = np.asarray(a).reshape(-1)
        if a.ndim != 1:
            raise ValueError(f"{name} must be 1D after reshape.")
        return a

    @staticmethod
    def _recognize_label(_, color, label):
        """
        Helper to annotate each ridge with the site label (FacetGrid map).
        """
        ax = plt.gca()
        ax.text(
            0, 0.2, str(label),
            fontweight="bold",
            color=color,
            ha="left",
            va="center",
            transform=ax.transAxes
        )

    def anova_site_effects(self, feature_names=None):
        """
        Perform one-way ANOVA for each feature to test for site effects.

        Args:
            feature_names (list, optional): Names of the features. If None, features are indexed numerically.

        Returns:
            pd.DataFrame: Table with F-value and p-value for each feature.
        """
        groups = [self.X[self.sites == site] for site in self.site_labels]
        results = []
        for i in range(self.X.shape[1]):
            feat_groups = [group[:, i] for group in groups]
            F, p = f_oneway(*feat_groups)
            name = feature_names[i] if feature_names is not None else f"feature_{i}"
            results.append({"feature": name, "F_value": F, "p_value": p})

        self.anova_res = pd.DataFrame(results).set_index(['feature'])
        return self.anova_res
    

    def site_classification_accuracy(self, cv=5):
        """
        Compute cross-validated accuracy of classifying site from features,
        and provide the expected chance level.

        Args:
            cv (int): Number of cross-validation folds.

        Returns:
            dict: {
                'scores': array of accuracies per fold,
                'mean_accuracy': float, mean accuracy across folds,
                'chance_level': float, expected accuracy by chance
            }
        """
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, solver='lbfgs')
        )
        scores = cross_val_score(clf, self.X, self.encoded_sites, cv=cv)

        # chance level = 1 / número de sitios
        chance_level = 1.0 / len(self.site_labels)

        return {
            "scores": scores,
            "mean_accuracy": scores.mean(),
            "chance_level": chance_level
        }

    def variance_explained(self, covariates=None):
        """
        Compute the proportion of variance in the data explained by site and/or other covariates.
        
        Args:
            covariates (pd.DataFrame, optional): Extra covariates (e.g., age, sex).
                If None, only site will be considered.
        
        Returns:
            dict: R² values for site, covariates, and combined model.
        """
        results = {}
        
        # Response variable: mean across features per subject
        y = self.X.mean(axis=1)
        
        # 1. Solo sitio
        site_onehot = pd.get_dummies(self.sites, drop_first=False)
        model = LinearRegression().fit(site_onehot, y)
        results["site"] = model.score(site_onehot, y)
    
        # 2. Otras covariables si están
        if covariates is not None:
            for col in covariates.columns:
                X_cov = covariates[[col]].values
                model = LinearRegression().fit(X_cov, y)
                results[col] = model.score(X_cov, y)
            
            # 3. Modelo combinado (sitio + todas las covariables)
            X_all = pd.concat([site_onehot, covariates], axis=1)
            model = LinearRegression().fit(X_all, y)
            results["site+covariates"] = model.score(X_all, y)
        
        return results

    def pca_visualization_data(self, n_components=2):
        """
        Compute PCA of the data for visualization.

        Args:
            n_components (int): Number of PCA components.
        Returns:
            np.ndarray: Projected data of shape (n_samples, n_components).
        """
        pca = PCA(n_components=n_components)
        return pca.fit_transform(self.X)

    def plot_pca_sites(self, n_components=2):
        """
        Plot a 2D PCA scatterplot colored by site.

        Args:
            n_components (int): Number of PCA components (default 2).
        """
        proj = self.pca_visualization_data(n_components=n_components)
        plt.figure(figsize=(7, 6))
        for i, site in enumerate(self.site_labels):
            mask = self.sites == site
            plt.scatter(proj[mask, 0], proj[mask, 1], label=str(site), alpha=0.7)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("PCA by Site")
        plt.legend(title="Site")
        plt.tight_layout()
        plt.show()

    def plot_feature_distributions(self, feature_idx):
        """
        Plot boxplots of a selected feature across sites.

        Args:
            feature_idx (int): Index of the feature to plot.
        """
        data = [self.X[self.sites == site, feature_idx] for site in self.site_labels]
        plt.figure(figsize=(8, 5))
        plt.boxplot(data, labels=[str(site) for site in self.site_labels])
        plt.xlabel("Site")
        plt.ylabel(f"Feature {feature_idx}")
        plt.title(f"Feature {feature_idx} Distribution by Site")
        plt.tight_layout()
        plt.show()

    
    def plot_feature_age_bands(
        self,
        age,
        feature_idx,
        feature_name=None,
        sites=None,
        age_grid=None,
        frac_mu=0.25,
        frac_sd=0.35,
        band_k=2.0,
        alpha_points=0.45,
        s_points=10,
        figsize=(12, 6),
        show=True,
        ax=None,
    ):
        """
        Plot, for each site:
        - scatter: feature vs age
        - smooth mean curve μ_s(age) estimated via LOWESS
        - band: μ_s(age) ± k * σ_s(age), where σ_s(age) is estimated by smoothing |residuals|

        Parameters
        ----------
        age : array-like of shape (n_samples,)
            Age per subject.
        feature_idx : int
            Column index in X to plot.
        feature_name : str, optional
            Label for y-axis/title. If None, uses "Feature {feature_idx}".
        sites : list-like, optional
            Subset of site labels to plot. If None, uses all.
        age_grid : array-like, optional
            Grid of ages to evaluate curves. If None, uses linspace(min(age), max(age), 200).
        frac_mu : float
            LOWESS smoothing fraction for mean curve.
        frac_sd : float
            LOWESS smoothing fraction for scale (|residual|). Usually a bit larger than frac_mu.
        band_k : float
            Band multiplier (2.0 ~ approx 95% if residuals ~ Normal).
        """

        age = self._ensure_1d(age, name="age")
        if len(age) != self.X.shape[0]:
            raise ValueError("age length must match number of rows in X.")

        y_all = self.X[:, feature_idx].reshape(-1)
        if feature_name is None:
            feature_name = f"Feature {feature_idx}"

        # choose sites
        if sites is None:
            sites = list(self.site_labels)
        else:
            sites = list(sites)

        # age grid
        if age_grid is None:
            age_grid = np.linspace(np.nanmin(age), np.nanmax(age), 200)
        else:
            age_grid = np.asarray(age_grid).reshape(-1)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)

        for s in sites:
            mask = (self.sites == s)
            x = age[mask]
            y = y_all[mask]

            # scatter
            ax.scatter(x, y, s=s_points, alpha=alpha_points, label=f"{s} data")

            # skip unstable fits if too small
            if np.sum(mask) < 30:
                continue

            # μ_s(age): fit on (x,y), predict on grid
            mu_grid = self._lowess_predict(x, y, age_grid, frac=frac_mu)

            # compute residuals at observed x using same smoother
            mu_at_x = self._lowess_predict(x, y, x, frac=frac_mu)
            resid = y - mu_at_x
            abs_resid = np.abs(resid)

            # smooth E|r| then convert to sigma via sqrt(pi/2)
            eabs_grid = self._lowess_predict(x, abs_resid, age_grid, frac=frac_sd)
            sd_grid = np.maximum(eabs_grid * np.sqrt(np.pi / 2.0), 1e-8)

            # mean curve
            ax.plot(age_grid, mu_grid, linewidth=2, label=f"{s} μ(age)")

            # band
            ax.fill_between(
                age_grid,
                mu_grid - band_k * sd_grid,
                mu_grid + band_k * sd_grid,
                alpha=0.15,
                label=f"{s} ±{band_k}σ"
            )

        ax.set_xlabel("Edad (años)")
        ax.set_ylabel(feature_name)
        #print(self.anova_res)
        fval = round(self.anova_res.loc[feature_name,'F_value'],3)
        pval = self.anova_res.loc[feature_name,'p_value']
        res_anova = f'ANOVA: p_val={round(pval,3)}, (F={fval})'
        if float(pval) < 0.001: res_anova = f'ANOVA: p_val<0.001, (F={fval})'
        ax.set_title(f"{feature_name}: μ(age) y bandas ±{band_k}σ por sitio. {res_anova}")
        ax.grid(True, alpha=0.2)
        ax.legend(ncols=2, fontsize=9)
        
        if show:
            plt.legend(facecolor='white', bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.show()

        return ax
    
    
    def plot_feature_density_by_site(self,
        feature_idx,
        feature_name=None,
        wtitle=None,
        bw_adjust=0.5,
        fill=True,
        alpha=1.0,
        linewidth=1.5,
        aspect=15,
        height=0.5,
        palette="husl",
        show=True
    ):
        """
        Ridgeline KDE plot of a selected feature across sites.

        Parameters
        ----------
        feature_idx : int
            Feature column index in X.
        feature_name : str, optional
            Feature name for x-axis label and plot title.
        bw_adjust : float
            Bandwidth adjustment for KDE (smaller -> more wiggly; larger -> smoother).
        fill : bool
            Whether to fill KDE area.
        alpha : float
            Alpha for filled KDE.
        linewidth : float
            Line width for KDE curves.
        aspect : float
            FacetGrid aspect ratio.
        height : float
            FacetGrid row height.
        palette : str
            Seaborn palette name or list of colors.
        """

        # Prepare DF for seaborn
        y = self.X[:, feature_idx].reshape(-1)
        if feature_name is None:
            feature_name = f"Feature {feature_idx}"

        df_plot = pd.DataFrame({
            "site": self.sites.astype(str),
            feature_name: y
        }).dropna()

        # Theme like your example (transparent axes facecolor)
        sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})

        # Palette based on number of sites
        pal = sns.color_palette(palette, df_plot["site"].nunique())

        # FacetGrid: one row per site
        g = sns.FacetGrid(
            df_plot,
            row="site",
            hue="site",
            aspect=aspect,
            height=height,
            palette=pal
        )

        # Draw the densities
        g.map(
            sns.kdeplot,
            feature_name,
            bw_adjust=bw_adjust,
            clip_on=False,
            fill=fill,
            alpha=alpha,
            linewidth=linewidth
        )
        # White outline (second pass)
        g.map(
            sns.kdeplot,
            feature_name,
            bw_adjust=bw_adjust,
            clip_on=False,
            color="w",
            lw=2
        )

        # Baseline
        g.refline(y=0, linewidth=2, linestyle="-", color=None, clip_on=False)

        # Labels per ridge
        g.map(self._recognize_label, feature_name)

        # Overlap subplots
        g.figure.subplots_adjust(hspace=-0.25)

        # Clean axes
        g.set_titles('')
        g.set(yticks=[], ylabel="")
        g.despine(bottom=True, left=True)

        # x label only on bottom
        g.set_xlabels(f'{wtitle} - {feature_name}')

        if show: plt.show()

        return g