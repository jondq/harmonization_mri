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
options(mc.cores = parallel::detectCores())
rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

setwd('~/Library/CloudStorage/OneDrive-SegurosSuramericana,S.A/projects/harmonizing_neuroimaging/r_code')


# Select vol & output_file
pth_data <- '../data/'

features_to_run <- c("brain2icv","vol_CSF","vol_GM","vol_WM","vol_hipp","vol_accu",
                     "vol_amyg","vol_caud","vol_pall","vol_puta","vol_tha")

# 1. Load data ---------
df_tr <- readr::read_csv(paste0(pth_data, "61-vols-train-20022026.csv"), show_col_types = FALSE)
df_te <- readr::read_csv(paste0(pth_data, "61-vols-test-20022026.csv"), show_col_types = FALSE)


# 2.Functions --------
prepare_data <- function(df_train, df_test, y_col){
  # Create stable site mapping
  site_levels <- sort(unique(df_train$site))
  site_map <- setNames(seq_along(site_levels), site_levels)  # name -> id 1..S
  
  df_train <- df_train |>
    dplyr::mutate(
      site_id = unname(site_map[as.character(site)])
    )
  
  site_chr_te <- as.character(df_test$site)
  unknown_sites_te <- setdiff(unique(site_chr_te), names(site_map))
  
  if (length(unknown_sites_te) > 0) {
    stop("Unknown site values in df_test (not seen in training): ", paste(unknown_sites_te, collapse = ", "))
  }
  
  df_test <- df_test |>
    dplyr::mutate(
      site_id = unname(site_map[site_chr_te])
    )
  
  # standardize y and covariates, and keep raw values for export
  y_mean <- mean(df_train[[y_col]])
  y_sd <- stats::sd(df_train[[y_col]])
  
  age_mean <- mean(df_train$age)
  age_sd <- stats::sd(df_train$age)
  
  df_train <- df_train |>
    dplyr::mutate(
      y_raw = .data[[y_col]],
      age_z = (age - age_mean) / age_sd,
      y_std = (y_raw - y_mean) / y_sd
    )
  
  df_test <- df_test |>
    dplyr::mutate(
      y_raw = .data[[y_col]],
      age_z = (age - age_mean) / age_sd,
      y_std = (y_raw - y_mean) / y_sd
    )
  
  res <- list(df_tr= df_train, df_te = df_test, y_mean=y_mean, y_sd=y_sd, y_col=y_col)
  return(res)
}


run_hbr_homos <- function(df, df_te, prior_cfg, stan_file = "hbr_homosc.stan", X_formula = ~ 1 + age_z + sex) {
  message("... Processing HBR homoscedastic | prior = ", prior_cfg$name)
  
  X <- model.matrix(X_formula, df)
  X_te <- model.matrix(X_formula, df_te)
  
  stan_data <- list(
    N = nrow(df),
    K = ncol(X),
    J = max(df$site_id),
    site = df$site_id,
    X = X,
    y = df$y_std,
    
    # test = train
    N_test = nrow(df_te),
    site_test = df_te$site_id,
    X_test = X_te,
    y_test = df_te$y_std,
    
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

run_complete_pooling <- function(df, df_te, X_formula = ~ 1 + age_z + sex) {
  message("... Processing Complete Pooling")

  X <- model.matrix(X_formula, df)
  X_te <- model.matrix(X_formula, df_te)
  
  stan_data <- list(
    N = nrow(X),
    K = ncol(X),
    X = X,
    y = df$y_std,
    
    N_test = nrow(X_te),
    X_test = X_te,
    y_test = df_te$y_std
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

# Define prior
half_normal = list(name = 'N+',dist = 1, loc = 0, scale = 1, df = 3)

# {3. Fit models} --------

results <- list()

for (feat in features_to_run) { 
  
  wmodel <- 'HBR_hom'
  wprior <- 'halfN'
  
  # Preprocess data
  df_pp <- prepare_data(df_tr, df_te, feat)
  df_tri <- df_pp$df_tr
  df_tei <- df_pp$df_te
  
  
  start_time <- Sys.time()
  # CP
  #fit <- run_complete_pooling(df_tri, df_tei)
  fit <- run_hbr_homos(df_tri, df_tei, half_normal)
  end_time <- Sys.time()
  elapsed_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))
  message("Completed: ",wmodel," - ",feat," | elapsed (min): ", round(elapsed_sec/60, 2))

  # Extract posterior predictive summaries (common interface)
  post <- rstan::extract(fit)
  
  # MCMC convergence diagnostics - Summary including R-hat and ESS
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
  z_hat <- colMeans(post$z_test)
  
  if (wmodel == 'CP'){y_hat_te <- colMeans(post$y_hat_test)}
  else if (wmodel == 'HBR_hom'){y_hat_te <- colMeans(post$yhat_test)}
  
  
  # Back-transform to original y scale for evaluation against ground truth
  mu_hat <- mu_hat_std * df_pp$y_sd + df_pp$y_mean
  sigma_hat <- sigma_hat_std * df_pp$y_sd

  # Export results for downstream evaluation in Python
  df_export <- df_te
  df_export$mu_hat = mu_hat
  df_export$sigma_hat = sigma_hat
  df_export$z_hat = z_hat
  df_export$y_hat_std = y_hat_te
  
  # ---------------------------------------------------------
  # 4. MCMC convergence summary (one row per run)
  # ---------------------------------------------------------
  
  df_convergence <- tibble(
    run_id = feat,
    model = wmodel,
    prior = wprior,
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
  out_file <- sprintf('../data/6.2_te_mcmc_converg_%s_%s_%s_21022026.csv',wmodel, wprior,feat)
  write_csv(df_convergence,out_file)
  
  out_file <- sprintf('../data/6.1_te_output_%s_%s_%s_21022026.csv',wmodel, wprior,feat)
  write_csv(df_export, out_file)
  
}
