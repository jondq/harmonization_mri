# Dpendencies
# "rstan", "posterior"
#
# @jeduque, 10072025

library(rstan)
library(dplyr)
library(readr)
library(ggplot2)
library(posterior) # as_draws_df y summarize_draws
library(loo)

setwd('~/Library/CloudStorage/OneDrive-SegurosSuramericana,S.A/projects/harmonizing_neuroimaging/r_code')

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

# 1. Load data
# train: simulated data (sites 0..3)
file_path <- '../data/50-sim-data-4sites.csv'
df_tr <- read_csv(file_path)
# Escalar 'age' (edad) para mejorar la convergencia del muestreador de Stan. (media 0, desviación estándar 1)
df_tr$age_scaled <- as.vector(scale(df_tr$age)) 

# test: local, HC, AD, PD
file_path <- '../data/50-sim-data-4sites-test.csv'
df_tst <- read_csv(file_path)
df_tst$age_scaled <- as.vector(scale(df_tst$age))  # Escalar 'age' 

message("Dimensiones de los datos (train): ", nrow(df_tr), " filas, ", ncol(df_tr), " columnas.")
print(sample(df_tr))

message("Dimensiones de los datos (test): ", nrow(df_tst), " filas, ", ncol(df_tst), " columnas.")
print(sample(df_tst))


run_hbr <- function(vol, df_tr, df_tst, X_formula){
  message("... Processing HBR for: ", vol)
  
  # Construir matrices X - covariables
  X_train <- model.matrix(X_formula, df_tr)
  X_test  <- model.matrix(X_formula, df_tst)
  
  sites = unique(df_tr$site)
  
  stan_data <- list(
    N = nrow(df_tr),
    K = ncol(X_train),
    S = length(sites),
    X = X_train,
    y = df_tr[[vol]],
    site_id = df_tr$site,
    N_test = nrow(df_tst),
    X_test = X_test,
    site_id_test = df_tst$site,
    y_test = df_tst[[vol]]
  )
  
  # fir model
  fit <- stan(
    file = "hbr_model_app2.stan",
    data = stan_data,
    chains = 4,
    iter = 2000,
    warmup = 1000,
    refresh = 0,
    seed = 123
  )
  
  # Get predictions and z-scores
  post <- rstan::extract(fit)
  y_hat_mean <- apply(post$y_hat_test, 2, mean)
  zscore_mean <- apply(post$z_test, 2, mean)
  atipico = abs(zscore_mean) > 1.96
  
  df_out <- df_tst %>%
    mutate(
      !!paste0("yhat_hbr_", vol) := y_hat_mean,
      !!paste0("z_hbr_", vol) := zscore_mean,
      !!paste0("out_ci95_hbr_", vol) := atipico
    )
  
  rstan::traceplot(fit, pars = c('mu_beta_mu', 'mu_beta_sigma'))
  return(list(fit = fit, df = df_out))
}

run_hbr_homosced <- function(vol, df_tr, df_tst, X_formula){
  message("... Processing HBR homosced for: ", vol)
  
  # Construir matrices X - covariables
  X_train <- model.matrix(X_formula, df_tr)
  X_test  <- model.matrix(X_formula, df_tst)
  
  sites = unique(df_tr$site)
  
  stan_data <- list(
    N = nrow(df_tr),
    K = ncol(X_train),
    J = length(sites),
    site = df_tr$site,
    X = X_train,
    y = df_tr[[vol]],
    N_test = nrow(df_tst),
    site_test = df_tst$site,
    X_test = X_test,
    y_test = df_tst[[vol]]
  )
  # fit model
  fit <- stan(
    file = "hbr_model_homosced.stan",
    data = stan_data,
    chains = 4,
    iter = 2000,
    warmup = 1000,
    refresh = 0,
    seed = 123
  )
  
  # Get predictions and z-scores
  post <- rstan::extract(fit)
  y_hat_mean <- apply(post$yhat_test, 2, mean)
  zscore_mean <- apply(post$z_test, 2, mean)
  atipico = abs(zscore_mean) > 2
  
  df_out <- df_tst %>%
    mutate(
      !!paste0("yhat_hbr_", vol) := y_hat_mean,
      !!paste0("z_hbr_", vol) := zscore_mean,
      !!paste0("out_ci95_hbr_", vol) := atipico
    )
  
  #rstan::traceplot(fit, pars = c('mu_beta_mu', 'mu_beta_sigma'))
  return(list(fit = fit, df = df_out))
}

run_complete_pooling <- function(var, df_train, df_test, X_formula) {
  message("... Processing complete-pooling for: ", var)
  
  # X matrix design
  X_train <- model.matrix(X_formula, df_train)
  X_test <- model.matrix(X_formula, df_test)
  
  stan_data <- list(
    N = nrow(X_train),
    K = ncol(X_train),
    X = X_train,
    y = df_train[[var]],
    N_test = nrow(X_test),
    X_test = X_test,
    y_test = df_test[[var]]
  )
  
  fit <- stan(
    file = "complete_pooling_model.stan",
    data = stan_data,
    chains = 4,
    iter = 2000,
    warmup = 1000,
    control = list(adapt_delta = 0.95, max_treedepth = 12),
    seed = 123,
    refresh = 0
  )
  
  post <- rstan::extract(fit)
  y_hat <- apply(post$y_hat_test, 2, mean)
  z_score <- apply(post$z_test, 2, mean)
  atipico <- abs(z_score) > 1.96
  
  df_out <- df_test %>%
    mutate(
      !!paste0("yhat_cp_", var) := y_hat,
      !!paste0("z_cp_", var) := z_score,
      !!paste0("out_ci95_cp_", var) := atipico
    )
  
  rstan::traceplot(fit, pars = c('beta_mu', 'beta_sigma'))
  return(list(fit = fit, df = df_out))
}

#Fitting Models  -------------- 
wvol= 'y'
X_formula <- ~ age_scaled + sex

# M1: Complete pooling with age and sex as covariates
res_cp <- run_complete_pooling(wvol, df_tr, df_tst, X_formula)

# M2: HBR with age and sex as covariates, site effect
res_hbr <- run_hbr(wvol, df_tr, df_tst, X_formula)

res_hbr_homosced <- run_hbr_homosced (wvol, df_tr, df_tst, X_formula)


write.csv(res_hbr_homosced$df, paste0("../data/02-test-zscores-hbr-origin-homosced",wvol,".csv"), row.names = FALSE)

# Compare models

log_lik_cp <- extract_log_lik(res_cp$fit, merge_chains = FALSE)
loo_cp <- loo(log_lik_cp)

log_lik_hbr <- extract_log_lik(res_hbr$fit, merge_chains = FALSE)
loo_hbr <- loo(log_lik_hbr)


log_lik_hbr3 <- extract_log_lik(res_hbr_homosced$fit, merge_chains = FALSE)
loo_hbr3 <- loo(log_lik_hbr3)

loo_cp
loo_hbr
loo_hbr3
loo_compare(loo_cp, loo_hbr,loo_hbr3)

# Guardar en CSV (opcional)
wvol <- 'vol_hipp_sim'
write.csv(res_cp$df, paste0("../data/51b-test-zscores-cp-",wvol,".csv"), row.names = FALSE)
write.csv(res_hbr$df, paste0("../data/51b-test-zscores-hbr-",wvol,".csv"), row.names = FALSE)
write.csv(res_hbr_homosced$df, paste0("../data/51b-test-zscores-hbr-origin-homosced",wvol,".csv"), row.names = FALSE)

