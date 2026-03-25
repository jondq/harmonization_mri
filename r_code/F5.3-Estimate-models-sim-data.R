# Dpendencies
# "rstan", "posterior"
#
# @jeduque, 10012026

library(rstan)
library(dplyr)
library(readr)
library(ggplot2)
library(posterior) # as_draws_df y summarize_draws
library(loo)
library(bayesplot)

setwd('~/Library/CloudStorage/OneDrive-SegurosSuramericana,S.A/projects/harmonizing_neuroimaging/r_code')

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

# 1. Load simulated data (Bozek-like ground truth)
file_path <- '../data/5.2-sim-data-4sites-real-05012026.csv'
data_sim <- read_csv(file_path)

#
# Preprocessing (recommended for Stan): standardize y and covariates, and keep raw values for export
y_mean <- mean(data_sim$y)
y_sd   <- sd(data_sim$y)

age_mean <- mean(data_sim$age)
age_sd   <- sd(data_sim$age)

data_sim <- data_sim %>%
  mutate(
    site = as.integer(site),
    # Standardized covariate (mean 0, sd 1)
    age_z = (age - age_mean) / age_sd,
    # Standardized outcome (mean 0, sd 1) for Stan fitting
    y_std = (y - y_mean) / y_sd
  )

# In simulation, train == test
df_tr  <- data_sim
df_tst <- data_sim

message("Dimensiones de los datos (simulación): ", nrow(df_tr), " filas, ", ncol(df_tr), " columnas.")
print(sample(df_tr))


run_hbr_hetero_sim <- function(df, prior_cfg, X_formula = ~ 1 + age_z) {
  message("... Processing HBR heteroscedastic | prior = ", prior_cfg$name)

  X <- model.matrix(X_formula, df)

  stan_data <- list(
    N = nrow(df),
    K = ncol(X),
    S = length(unique(df$site)),
    X = X,
    y = df$y_std,
    site_id = df$site,

    # Use same data for test
    N_test = nrow(df),
    X_test = X,
    site_id_test = df$site,
    y_test = df$y_std,

    # Prior selector
    prior_sigma_dist = prior_cfg$dist,
    prior_loc   = prior_cfg$loc,
    prior_scale = prior_cfg$scale,
    prior_df    = prior_cfg$df
  )

  stan(
    file = prior_cfg$stan_file,
    data = stan_data,
    chains = 4,
    iter = 2000,
    warmup = 1000,
    refresh = 0,
    seed = 123
  )
}

run_hbr_hetero_gamma_sim <- function(df, stan_file = "hbr_heterosc_gamma.stan", X_formula = ~ 1 + age_z) {
  message("... Processing HBR heteroscedastic (Gamma precision prior)")

  X <- model.matrix(X_formula, df)

  stan_data <- list(
    N = nrow(df),
    K = ncol(X),
    S = length(unique(df$site)),
    X = X,
    y = df$y_std,
    site_id = df$site,

    # Use same data for test
    N_test = nrow(df),
    X_test = X,
    site_id_test = df$site,
    y_test = df$y_std
  )

  stan(
    file = stan_file,
    data = stan_data,
    chains = 4,
    iter = 2000,
    warmup = 1000,
    refresh = 0,
    seed = 123
  )
}

run_hbr_homosced_sel_sim <- function(df, prior_cfg, stan_file = "hbr_homosc.stan", X_formula = ~ 1 + age_z) {
  message("... Processing HBR homoscedastic | prior = ", prior_cfg$name)

  X <- model.matrix(X_formula, df)

  stan_data <- list(
    N = nrow(df),
    K = ncol(X),
    J = length(unique(df$site)),
    site = df$site,
    X = X,
    y = df$y_std,

    # test = train
    N_test = nrow(df),
    site_test = df$site,
    X_test = X,
    y_test = df$y_std,

    # Prior selector for sigma[j]
    prior_sigma_dist = prior_cfg$dist,
    prior_loc   = prior_cfg$loc,
    prior_scale = prior_cfg$scale,
    prior_df    = prior_cfg$df
  )

  stan(
    file = stan_file,
    data = stan_data,
    chains = 4,
    iter = 2000,
    warmup = 1000,
    refresh = 0,
    seed = 123
  )
}

run_hbr_homosced_gamma_sim <- function(df, stan_file = "hbr_homosc_gamma.stan", X_formula = ~ 1 + age_z) {
  message("... Processing HBR homoscedastic (Gamma precision prior)")

  X <- model.matrix(X_formula, df)

  stan_data <- list(
    N = nrow(df),
    K = ncol(X),
    J = length(unique(df$site)),
    site = df$site,
    X = X,
    y = df$y_std,

    # test = train
    N_test = nrow(df),
    site_test = df$site,
    X_test = X,
    y_test = df$y_std
  )

  stan(
    file = stan_file,
    data = stan_data,
    chains = 4,
    iter = 2000,
    warmup = 1000,
    refresh = 0,
    seed = 123
  )
}

run_complete_pooling_sim <- function(df, X_formula = ~ 1 + age_z) {
  message("... Processing Complete Pooling")

  X <- model.matrix(X_formula, df)

  stan_data <- list(
    N = nrow(X),
    K = ncol(X),
    X = X,
    y = df$y_std,
    N_test = nrow(X),
    X_test = X,
    y_test = df$y_std
  )

  stan(
    file = "model_cp.stan",
    data = stan_data,
    chains = 4,
    iter = 2000,
    warmup = 1000,
    control = list(adapt_delta = 0.95, max_treedepth = 12),
    seed = 123,
    refresh = 0
  )
}

# ---------------------------------------------------------
# 2. Define priors and model grid
# ---------------------------------------------------------

prior_list <- list(
  half_normal = list(
    name = "HalfNormal",
    dist = 1, loc = 0, scale = 1, df = 3,
    stan_file = "hbr_heterosc.stan"
  ),
  lognormal = list(
    name = "LogNormal",
    dist = 2, loc = 0, scale = 0.5, df = 3,
    stan_file = "hbr_heterosc.stan"
  ),
  half_t = list(
    name = "HalfT",
    dist = 3, loc = 0, scale = 1, df = 3,
    stan_file = "hbr_heterosc.stan"
  )
)

model_grid <- expand.grid(
  model = c("CP", "HBR_hetero", "HBR_homo"),
  prior = c("half_normal", "lognormal", "half_t", "gamma"),
  stringsAsFactors = FALSE
) %>%
  filter(!(model == "CP" & prior != "half_normal"))

# ---------------------------------------------------------
# 3. Fit models
# ---------------------------------------------------------

results <- list()

wmodels <- c(3,5,7)
#wmodels <-seq_len(nrow(model_grid))

for (i in wmodels) { #seq_len(nrow(model_grid))

  cfg <- model_grid[i, ]
  message("Running model: ", cfg$model, " | prior: ", cfg$prior)

  if (cfg$model == "CP") {
    start_time <- Sys.time()
    fit <- run_complete_pooling_sim(df_tr)
    end_time <- Sys.time()
    elapsed_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))
    message("Completed: ", cfg$model, " | prior: ", cfg$prior,
            " | elapsed (min): ", round(elapsed_sec/60, 2))
  }

  if (cfg$model == "HBR_hetero") {
    if (cfg$prior == "gamma") {
      start_time <- Sys.time()
      fit <- run_hbr_hetero_gamma_sim(df_tr, stan_file = "hbr_heterosc_gamma.stan")
      end_time <- Sys.time()
      elapsed_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))
      message("Completed: ", cfg$model, " | prior: ", cfg$prior,
              " | elapsed (min): ", round(elapsed_sec/60, 2))
    } else {
      start_time <- Sys.time()
      fit <- run_hbr_hetero_sim(
        df_tr,
        prior_list[[cfg$prior]]
      )
      end_time <- Sys.time()
      elapsed_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))
      message("Completed: ", cfg$model, " | prior: ", cfg$prior,
              " | elapsed (min): ", round(elapsed_sec/60, 2))
    }
  }

  if (cfg$model == "HBR_homo") {
    if (cfg$prior == "gamma") {
      start_time <- Sys.time()
      fit <- run_hbr_homosced_gamma_sim(df_tr, stan_file = "hbr_homosc_gamma.stan")
      end_time <- Sys.time()
      elapsed_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))
      message("Completed: ", cfg$model, " | prior: ", cfg$prior,
              " | elapsed (min): ", round(elapsed_sec/60, 2))
    } else {
      start_time <- Sys.time()
      fit <- run_hbr_homosced_sel_sim(
        df_tr,
        prior_list[[cfg$prior]],
        stan_file = "hbr_homosc.stan"
      )
      end_time <- Sys.time()
      elapsed_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))
      message("Completed: ", cfg$model, " | prior: ", cfg$prior,
              " | elapsed (min): ", round(elapsed_sec/60, 2))
    }
  }

  # ---------------------------------------------------------
  # Extract posterior predictive summaries (common interface)
  # ---------------------------------------------------------

  post <- rstan::extract(fit)

  # ---------------------------------------------------------
  # MCMC convergence diagnostics
  # ---------------------------------------------------------

  # Summary including R-hat and ESS
  summ <- rstan::summary(fit)$summary
  summ_df <- as.data.frame(summ)

  # Extract key diagnostics
  rhat_vals <- summ_df$Rhat
  ess_bulk_vals <- summ_df$n_eff

  # Sampler diagnostics
  sampler_params <- rstan::get_sampler_params(fit, inc_warmup = FALSE)

  n_divergent <- sum(sapply(sampler_params, function(x) sum(x[, "divergent__"])))
  max_treedepth <- max(sapply(sampler_params, function(x) max(x[, "treedepth__"])))

  # Posterior means per observation in standardized (Stan) scale
  mu_hat_std <- colMeans(post$mu_hat_test)
  sigma_hat_std <- colMeans(post$sigma_hat_test)

  # Back-transform to original y scale for evaluation against ground truth
  mu_hat <- mu_hat_std * y_sd + y_mean
  sigma_hat <- sigma_hat_std * y_sd

  # Deterministic z-scores in original scale (equivalent to standardized-scale z)
  z_hat <- (df_tst$y - mu_hat) / sigma_hat

  # ---------------------------------------------------------
  # Export results for downstream evaluation in Python
  # ---------------------------------------------------------

  df_export <- tibble(
    run_id = i,
    model = cfg$model,
    prior = cfg$prior,
    site = df_tst$site,
    age = df_tst$age,
    y_true = df_tst$y,

    # Ground truth (simulation)
    mu_true = df_tst$mu,
    sigma_true = df_tst$sigma,
    z_true = (df_tst$y - df_tst$mu) / df_tst$sigma,

    # Posterior estimates
    mu_hat = mu_hat,
    sigma_hat = sigma_hat,
    z_hat = z_hat
  )

  # ---------------------------------------------------------
  # 4. MCMC convergence summary (one row per run)
  # ---------------------------------------------------------

  df_convergence <- tibble(
    run_id = i,
    model = cfg$model,
    prior = cfg$prior,
    # Convergence diagnostics
    rhat_max = max(rhat_vals, na.rm = TRUE),
    rhat_mean = mean(rhat_vals, na.rm = TRUE),
    rhat_sd = sd(rhat_vals, na.rm = TRUE),
    ess_min = min(ess_bulk_vals, na.rm = TRUE),
    ess_median = median(ess_bulk_vals, na.rm = TRUE),
    ess_sd = sd(ess_bulk_vals, na.rm = TRUE),
    n_divergent = n_divergent,
    max_treedepth = max_treedepth,
    time_min = round(elapsed_sec/60, 2)
  )
  print(df_convergence)
  
  # Export summary
  out_file <- sprintf('../data/5.3_sim_real_mcmc_convergence_%s_%s_31012026.csv',cfg$model, cfg$prior)
  write_csv(df_convergence,out_file)
  
  out_file <- sprintf('../data/5.3_sim_real_%s_%s_31012026.csv',cfg$model, cfg$prior)
  write_csv(df_export, out_file)
  
  #results[[i]] <- list(
   # model = cfg$model,
    #prior = cfg$prior,
    #fit = fit,
    #post = post,
  #)

}
