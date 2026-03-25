//
// Complete Pooling (CP) normative model
// - Single population (ignores site/batch effects)
// - Heteroscedastic likelihood: both mean and scale depend on covariates
// - Includes train + test prediction (y_hat_test) and z-scores (z_test), plus log_lik for PSIS-LOO
//
// Notes for consistency with HBR models:
// - Uses the same 'softplus' transform for sigma as the HBR-heteroscedastic model:
//     sigma = log(1 + exp(eta_sigma))
// - Priors are weakly informative assuming y and covariates are standardized.
//
// Definitions used throughout the project (for downstream evaluation):
//   mu_hat[i]    := E[y_i | X_i, posterior]  (conditional mean; no site effects)
//   sigma_hat[i] := SD[y_i | X_i, posterior] (conditional scale; softplus link)
// In this file we expose these as generated quantities:
//   mu_hat_test (and y_hat_test as backward-compatible alias) and sigma_hat_test.
//
// @jeduque, 10012026
//

data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;

  int<lower=1> N_test;
  matrix[N_test, K] X_test;
  vector[N_test] y_test;
}

parameters {
  vector[K] beta_mu;
  vector[K] beta_sigma;
}

model {
  // Weakly informative priors (recommended when y and X are standardized)
  beta_mu ~ normal(0, 1);
  beta_sigma ~ normal(0, 1);

  for (i in 1:N) {
    real mu = dot_product(X[i], beta_mu);
    real sigma = log1p_exp(dot_product(X[i], beta_sigma));  // softplus
    y[i] ~ normal(mu, sigma);
  }
}

generated quantities {
  vector[N_test] mu_hat_test;      // conditional mean for each test observation
  vector[N_test] sigma_hat_test;   // conditional scale (SD) for each test observation
  vector[N_test] y_hat_test;       // alias of mu_hat_test (backward compatibility)
  vector[N_test] z_test;           // standardized residuals
  vector[N] log_lik;               // pointwise log-likelihood for PSIS-LOO

  for (i in 1:N_test) {
    real mu_test = dot_product(X_test[i], beta_mu);
    real sigma_test = log1p_exp(dot_product(X_test[i], beta_sigma));  // softplus (consistent with training)
    mu_hat_test[i] = mu_test;
    sigma_hat_test[i] = sigma_test;
    y_hat_test[i] = mu_test;  // backward-compatible alias
    z_test[i] = (y_test[i] - mu_test) / sigma_test;
  }
  for (i in 1:N){
    real mu = dot_product(X[i], beta_mu);
    real sigma = log1p_exp(dot_product(X[i], beta_sigma));  // softplus
    log_lik[i] = normal_lpdf(y[i] | mu, sigma);
  }
  
  
}

