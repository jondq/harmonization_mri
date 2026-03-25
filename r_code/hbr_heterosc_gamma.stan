//
// HBR (Hierarchical Bayesian Regression) - Heteroscedastic version (site-specific mean and scale)
// Definitions used throughout the project (for downstream evaluation):
//   mu_hat[i]    := E[y_i | X_i, site_i, posterior]  (conditional mean)
//   sigma_hat[i] := SD[y_i | X_i, site_i, posterior] (conditional scale; softplus link)
// In this file we expose these as generated quantities:
//   mu_hat_test (and y_hat_test as backward-compatible alias) and sigma_hat_test
//
// This variant uses a Gamma prior on the *precision* (inverse variance) of the hierarchical
// scale parameters that govern between-site variability in regression coefficients.
//
// Specifically, instead of placing a prior directly on sigma_beta_* (standard deviations),
// we place a prior on tau_beta_* = 1 / sigma_beta_*^2:
//
//   tau_beta_mu[k]    ~ Gamma(a_tau, b_tau)    =>  sigma_beta_mu[k]    = 1 / sqrt(tau_beta_mu[k])
//   tau_beta_sigma[k] ~ Gamma(a_tau, b_tau)    =>  sigma_beta_sigma[k] = 1 / sqrt(tau_beta_sigma[k])
//
// Motivation:
// - Gamma priors are classical for precisions and can be convenient for sensitivity analyses.
// - Compared to LogNormal / Half-t priors on sigma, Gamma-on-precision can induce different
//   shrinkage behavior (often stronger toward small between-site variability).
//
// Note: Very diffuse settings (e.g., Gamma(0.01, 0.01)) can yield challenging geometry.
// Consider calibrating (a_tau, b_tau) via prior predictive checks.
//
// @jeduque 10-01-2026

// The input data is a vector 'y' of length 'N'.
data {
  int<lower=1> N;                // Observaciones de entrenamiento
  int<lower=1> K;                // Covariables
  int<lower=1> S;                // Número de sitios
  matrix[N, K] X;                // Diseño entrenamiento
  vector[N] y;                   // Respuesta entrenamiento
  int<lower=1, upper=S> site_id[N]; // Sitio por observación entrenamiento

  // Datos de test
  int<lower=1> N_test;
  matrix[N_test, K] X_test;
  int<lower=1, upper=S> site_id_test[N_test];
  vector[N_test] y_test; 
}

parameters {
  vector[K] mu_beta_mu;             // Media global de los coeficientes de la media
  vector[K] mu_beta_sigma;          // Media global de los coeficientes de la varianza

  vector<lower=0>[K] tau_beta_mu;       // Precisión global (1/var) de los coeficientes de la media por covariable
  vector<lower=0>[K] tau_beta_sigma;    // Precisión global (1/var) de los coeficientes de la varianza por covariable

  matrix[S, K] beta_mu_raw;         // Coeficientes por sitio para la media (sin escalar)
  matrix[S, K] beta_sigma_raw;      // Coeficientes por sitio para la varianza (sin escalar)
}


transformed parameters {
  matrix[S, K] beta_mu;
  matrix[S, K] beta_sigma;
  vector<lower=0>[K] sigma_beta_mu;     // Desviación global derivada (sigma = 1/sqrt(tau))
  vector<lower=0>[K] sigma_beta_sigma;  // Desviación global derivada (sigma = 1/sqrt(tau))
  
  for (k in 1:K) {
    sigma_beta_mu[k] = inv_sqrt(tau_beta_mu[k]);
    sigma_beta_sigma[k] = inv_sqrt(tau_beta_sigma[k]);
  }
  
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

  // Priors gamma sobre la precisión (tau = 1/sigma^2) de la variabilidad entre-sitios
  tau_beta_mu ~ gamma(0.01, 0.01);
  tau_beta_sigma ~ gamma(0.01, 0.01);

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
  vector[N_test] z_test;           // standardized residuals using mu_hat_test and sigma_hat_test
  vector[N] log_lik;               // pointwise log-likelihood for PSIS-LOO

  for (i in 1:N_test) {
    real mu_test = dot_product(X_test[i], beta_mu[site_id_test[i]]);
    real sigma_test = log1p_exp(dot_product(X_test[i], beta_sigma[site_id_test[i]])); // softplus
    mu_hat_test[i] = mu_test;
    sigma_hat_test[i] = sigma_test;
    y_hat_test[i] = mu_test;  // backward-compatible alias
    z_test[i] = (y_test[i] - mu_test) / sigma_test;
  }

  for (i in 1:N) {
    real mu = dot_product(X[i], beta_mu[site_id[i]]);
    real sigma = log1p_exp(dot_product(X[i], beta_sigma[site_id[i]]));
    log_lik[i] = normal_lpdf(y[i] | mu, sigma);
  }
}

