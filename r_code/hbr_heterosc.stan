//
// This Stan program defines a HBR - heteroscedastic version (site-specific mean and scale)
// Includes train + test prediction (y_hat_test) and z-scores (z_test), plus log_lik for PSIS-LOO.
//
// Definitions used throughout the project (for downstream evaluation):
//   mu_hat[i]    := E[y_i | X_i, site_i, posterior]  (conditional mean)
//   sigma_hat[i] := SD[y_i | X_i, site_i, posterior] (conditional scale; softplus link)
// In this file we expose these as generated quantities:
//   mu_hat_test (and y_hat_test as backward-compatible alias) and sigma_hat_test
//   y_rep_test: posterior predictive draw y~Normal(mu_hat_test, sigma_hat_test) per test observation
//
// Prior on global scale parameters (sigma_beta_mu, sigma_beta_sigma) is selectable via data:
//   prior_sigma_dist = 1  -> Half-Normal(0, prior_scale)  [default/baseline; strong regularization]
//   prior_sigma_dist = 2  -> LogNormal(prior_loc, prior_scale) [heavier right tail; allows noisier sites]
//   prior_sigma_dist = 3  -> Half-Student-t(prior_df, 0, prior_scale) [robust heavy tail; balanced]
//
// Recommended use:
//   - Half-Normal for stable baseline and well-calibrated z-scores
//   - Half-t for robustness to genuinely noisy/small sites
//   - LogNormal to stress-test sensitivity to long-tailed scale priors
//
// @jeduque 10-01-2026


// The input data is a vector 'y' of length 'N'.
data {
  int<lower=1> N;                // Observaciones de entrenamiento
  int<lower=1> K;                // Covariables
  int<lower=1> S;                // Número de sitios
  matrix[N, K] X;                // Diseño entrenamiento
  vector[N] y;                   // Respuesta entrenamiento
  array[N] int<lower=1, upper=S> site_id; // Sitio por observación entrenamiento - **rstan: int<lower=1, upper=S> site_id[N];

  // Datos de test
  int<lower=1> N_test;
  matrix[N_test, K] X_test;
  array[N_test] int<lower=1, upper=S> site_id_test; // int<lower=1, upper=S> site_id_test[N_test];
  vector[N_test] y_test; 

  // Prior selection for global scale parameters sigma_beta_mu and sigma_beta_sigma
  // 1 = Half-Normal(0, prior_scale)  (requires sigma_* declared <lower=0>)
  // 2 = LogNormal(prior_loc, prior_scale)
  // 3 = Half-Student-t(prior_df, 0, prior_scale) (requires sigma_* declared <lower=0>)
  int<lower=1, upper=3> prior_sigma_dist;
  real prior_loc;                 // location for LogNormal (ignored otherwise)
  real<lower=0> prior_scale;      // scale parameter for all options
  real<lower=1> prior_df;         // degrees of freedom for Half-t (ignored otherwise)
}

parameters {
  vector[K] mu_beta_mu;             // Media global de los coeficientes de la media
  vector[K] mu_beta_sigma;          // Media global de los coeficientes de la varianza

  vector<lower=0>[K] sigma_beta_mu;     // Desviaciones globales de los coeficientes de la media
  vector<lower=0>[K] sigma_beta_sigma;  // Desviaciones globales de los coeficientes de la varianza. vector<lower=0> elimina parte negativa para la varianza

  matrix[S, K] beta_mu_raw;         // Coeficientes por sitio para la media (sin escalar)
  matrix[S, K] beta_sigma_raw;      // Coeficientes por sitio para la varianza (sin escalar)
}



transformed parameters {
  matrix[S, K] beta_mu;
  matrix[S, K] beta_sigma;
  
  // Reconstrucción de los coeficientes reales beta_{site} a partir de sus versiones no centradas
  // beta_raw, usando las medias y desviaciones globales
  
  for (s in 1:S) {
    for (k in 1:K) {
      beta_mu[s, k] = mu_beta_mu[k] + sigma_beta_mu[k] * beta_mu_raw[s, k];
      beta_sigma[s, k] = mu_beta_sigma[k] + sigma_beta_sigma[k] * beta_sigma_raw[s, k];
    }
  }
}


// The model to be estimated. We model the output
model {
  // Priors hiperglobales
  mu_beta_mu ~ normal(0, 100);
  mu_beta_sigma ~ normal(0, 100);
  
  // Prior for global scale parameters (selectable)
  if (prior_sigma_dist == 1) {
    // Half-Normal via truncation from <lower=0>
    sigma_beta_mu ~ normal(0, prior_scale);
    sigma_beta_sigma ~ normal(0, prior_scale);
  } else if (prior_sigma_dist == 2) {
    // LogNormal on sigma (positive, right-skewed)
    sigma_beta_mu ~ lognormal(prior_loc, prior_scale);
    sigma_beta_sigma ~ lognormal(prior_loc, prior_scale);
  } else if (prior_sigma_dist == 3) {
    // Half-Student-t via truncation from <lower=0>
    sigma_beta_mu ~ student_t(prior_df, 0, prior_scale);
    sigma_beta_sigma ~ student_t(prior_df, 0, prior_scale);
  }

  // Priors no centrados
  to_vector(beta_mu_raw) ~ normal(0, 1);
  to_vector(beta_sigma_raw) ~ normal(0, 1);

  // Likelihood
  for (i in 1:N) {
    real mu = dot_product(X[i], beta_mu[site_id[i]]);
    real sigma = log1p_exp(dot_product(X[i], beta_sigma[site_id[i]])); // softplus
    y[i] ~ normal(mu, sigma);
  }
}

generated quantities {
  vector[N_test] mu_hat_test;      // conditional mean for each test observation
  vector[N_test] sigma_hat_test;   // conditional scale (SD) for each test observation
  vector[N_test] y_hat_test;       // alias of mu_hat_test (kept for backward compatibility)
  vector[N_test] y_rep_test;       // posterior predictive draw for each test observation
  vector[N_test] z_test;           // standardized residuals using mu_hat_test and sigma_hat_test
  vector[N] log_lik;               // pointwise log-likelihood for PSIS-LOO

  for (i in 1:N_test) {
    real mu_test = dot_product(X_test[i], beta_mu[site_id_test[i]]);
    real sigma_test = log1p_exp(dot_product(X_test[i], beta_sigma[site_id_test[i]])); // softplus
    mu_hat_test[i] = mu_test;
    sigma_hat_test[i] = sigma_test;
    y_hat_test[i] = mu_test;  // backward-compatible alias
    y_rep_test[i] = normal_rng(mu_test, sigma_test);  // posterior predictive draw
    z_test[i] = (y_test[i] - mu_test) / sigma_test;
  }

  for (i in 1:N) {
    real mu = dot_product(X[i], beta_mu[site_id[i]]);
    real sigma = log1p_exp(dot_product(X[i], beta_sigma[site_id[i]]));
    log_lik[i] = normal_lpdf(y[i] | mu, sigma);
  }
}
