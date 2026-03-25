import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_mu_true_vs_mu_hat(
    df_all: pd.DataFrame,
    *,
    age_col="age",
    mu_true_col="mu_true",
    mu_hat_col="mu_hat",
    model_col="model",
    prior_col="prior",
    site_col="site",
    n_age_bins=20,          # suavizado robusto: bins por cuantiles
    by_site=False,          # si quieres, opcional: curvas por sitio (más cargado)
    title="Curvas de media real ($\\mu_{real}$) vs estimadas ($\\hat{\\mu}$)",
    legend_outside=True,
    show_bands=False,
    sigma_true_col="sigma_true",
    sigma_hat_col="sigma_hat",
    smooth_window=5,
    shade_sd=2.0,
    alpha_band=0.12,
):
    """
    Plots GT μ_true (black thick line) and μ_hat lines for all model/prior pairs present.

    Styling:
      - GT μ_true is plotted as a black thick line.
      - Model/prior curves are plotted with solid lines, except 'CP' model which uses dashed linestyle.

    Optional:
      - If show_bands=True, adds ±(shade_sd·σ) bands for GT (if sigma_true_col exists) and for each model curve (if sigma_hat_col exists).

    Note:
      Users can pre-filter df_all before calling this function to obtain specific figures
      (e.g., Fig 3.2 by passing a dataframe with GT plus only the best model).

    Requirements:
      df_all must contain columns:
        [model, prior, age, mu_true, mu_hat]
      (site is optional unless by_site=True)
      sigma_true_col and sigma_hat_col are optional; if present and show_bands=True, used for shading ±SD bands.
    """

    df = df_all.copy()

    df[model_col] = df[model_col].astype(str).str.strip()
    df[prior_col] = df[prior_col].astype(str).str.strip()

    # --- Basic checks
    required = {age_col, mu_true_col, mu_hat_col, model_col, prior_col}
    missing = {col for col in required if col not in df.columns}
    if missing:
        raise ValueError(f"Missing columns in df_all: {missing}")

    dropna_cols = [age_col, mu_true_col, mu_hat_col, model_col, prior_col]
    if show_bands:
        if sigma_true_col in df.columns:
            dropna_cols.append(sigma_true_col)
        if sigma_hat_col in df.columns:
            dropna_cols.append(sigma_hat_col)
    df = df.dropna(subset=dropna_cols)

    pairs = df[[model_col, prior_col]].drop_duplicates().sort_values([model_col, prior_col])
    print(f"Unique model/prior pairs to plot: {len(pairs)}")
    # print(pairs.to_string(index=False))

    # --- Build age bins (quantile bins => robust to unbalanced age distributions)
    # Ensure unique bin edges
    q = np.linspace(0, 1, n_age_bins + 1)
    edges = np.unique(np.quantile(df[age_col].to_numpy(), q))
    if len(edges) < 3:
        # fallback to uniform bins if ages are too discrete
        edges = np.linspace(df[age_col].min(), df[age_col].max(), n_age_bins + 1)

    # Assign bins and bin centers
    df["_age_bin"] = np.digitize(df[age_col], edges[1:-1], right=True)
    df["_age_center"] = df["_age_bin"].map(
        {b: 0.5 * (edges[b] + edges[b + 1]) for b in range(len(edges) - 1)}
    )

    group_cols = ["_age_center", model_col, prior_col]
    if by_site:
        if site_col not in df.columns:
            raise ValueError(f"by_site=True but '{site_col}' not found in df.")
        group_cols.append(site_col)

    # --- Aggregate curves
    agg_dict = {
        "mu_true_mean": (mu_true_col, "mean"),
        "mu_hat_mean": (mu_hat_col, "mean"),
        "n": (mu_true_col, "size"),
    }
    if sigma_true_col in df.columns:
        agg_dict["sigma_true_mean"] = (sigma_true_col, "mean")
    if sigma_hat_col in df.columns:
        agg_dict["sigma_hat_mean"] = (sigma_hat_col, "mean")

    agg = df.groupby(group_cols, as_index=False).agg(**agg_dict)

    # --- Ground truth curve (same for all models; compute once per age_center)
    gt_agg_dict = {
        "mu_true_mean": (mu_true_col, "mean"),
    }
    if sigma_true_col in df.columns:
        gt_agg_dict["sigma_true_mean"] = (sigma_true_col, "mean")
    gt = (
        df.groupby("_age_center", as_index=False)
          .agg(**gt_agg_dict)
          .sort_values("_age_center")
    )

    def _smooth_series(x: pd.Series) -> pd.Series:
        if smooth_window is None or smooth_window <= 1:
            return x
        return x.rolling(window=int(smooth_window), center=True, min_periods=1).mean()

    # Smooth GT curves
    gt["mu_true_mean"] = _smooth_series(gt["mu_true_mean"])
    if "sigma_true_mean" in gt.columns:
        gt["sigma_true_mean"] = _smooth_series(gt["sigma_true_mean"])

    # --- Plot
    plt.figure(figsize=(11, 6))
    plt.plot(gt["_age_center"], gt["mu_true_mean"], color="black", linewidth=2, label="GT: $\\mu_{true}$")

    if show_bands and "sigma_true_mean" in gt.columns:
        plt.fill_between(
            gt["_age_center"],
            gt["mu_true_mean"] - shade_sd * gt["sigma_true_mean"],
            gt["mu_true_mean"] + shade_sd * gt["sigma_true_mean"],
            alpha=alpha_band,
            label=f"GT: ±{shade_sd:g}σ",
            color="black",
        )

    # Plot each model/prior
    # (If by_site=True, will plot more lines; keep alpha smaller)
    alpha = 0.85 if not by_site else 0.55

    uniq_cols = [model_col, prior_col] + ([site_col] if by_site else [])
    uniq = agg[uniq_cols].drop_duplicates().sort_values(uniq_cols)

    for _, row in uniq.iterrows():
        m = row[model_col]
        p = row[prior_col]
        if by_site:
            s = row[site_col]
            sub = agg[(agg[model_col] == m) & (agg[prior_col] == p) & (agg[site_col] == s)].sort_values("_age_center")
            label = f"{m} ~ {p} | site={s}"
        else:
            sub = agg[(agg[model_col] == m) & (agg[prior_col] == p)].sort_values("_age_center")
            label = f"{m} ~ {p}"

        # Smooth model curves
        sub = sub.copy()
        sub["mu_hat_mean"] = _smooth_series(sub["mu_hat_mean"])
        if "sigma_hat_mean" in sub.columns:
            sub["sigma_hat_mean"] = _smooth_series(sub["sigma_hat_mean"])

        linestyle = "--" if m == "CP" else "-"

        plt.plot(sub["_age_center"], sub["mu_hat_mean"], alpha=alpha, linewidth=1, linestyle=linestyle, label=label)

        if show_bands and "sigma_hat_mean" in sub.columns:
            plt.fill_between(
                sub["_age_center"],
                sub["mu_hat_mean"] - shade_sd * sub["sigma_hat_mean"],
                sub["mu_hat_mean"] + shade_sd * sub["sigma_hat_mean"],
                alpha=alpha_band,
                color=plt.gca().lines[-1].get_color(),
            )

    plt.xlabel("Edad (años)")
    plt.ylabel("Volumen hipocampal: media condicional")
    plt.title(title)
    plt.grid(True, alpha=0.25)

    if legend_outside:
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
        plt.tight_layout()
    else:
        plt.legend()
        plt.tight_layout()

    return plt.gcf()

def main_run():
    pth_data = Path.cwd().parent / 'data'

    mdls = ['HBR_hetero', 'HBR_hetero', 'HBR_hetero']
    priors = ['half_normal', 'half_t','gamma']
    scns = ['real', 'real']

    dfs = dict()
    dfs['CP'] = pd.read_csv(pth_data / '5.3_sim_real_CP_half_normal_31012026.csv')
    dfs['CP']['escenario'] = 'real'

    for mdl, prr, scn in zip(mdls,priors,scns):

        ffile= f'5.3_sim_{scn}_{mdl}_{prr}_31012026.csv'
        print(ffile)
        dfs[f'{mdl}|{prr}'] = pd.read_csv(pth_data / ffile)
        dfs[f'{mdl}|{prr}']['escenario'] = scn

    df_all = pd.concat(dfs.values(), ignore_index=True)

    _ = plot_mu_true_vs_mu_hat(df_all, smooth_window=1, show_bands=False)
